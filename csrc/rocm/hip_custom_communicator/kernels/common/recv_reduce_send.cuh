#pragma once

// recv_reduce_send: a two-shot's middle phase, by its protocol. Each phase
// leaf (recv_reduce_send_simple_push, recv_reduce_send_simple_pull) does all
// its protocol does, top to bottom: its wait, where its parts are, their
// loads, their sum, where the sum goes, its stores and its post.
// THE NEXT PRIMITIVES (next::, send.cuh's) are a phase a call; the per-tile
// recv_reduce_send, a tile a call between two syncs, is the fused two-shots'.

#include "reduce.cuh"
#include "common.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// The per-tile functions, a tile of a two-shot's middle each, a protocol
// each: between the sync its parts were sent before and the sync its sum is
// read after. Each does all its protocol does for the tile, top to bottom,
// and shares no code with the other: its step, where its parts are, their
// loads, their sum in registers, where the sum goes and its stores. `cols`
// columns of this rank's tile, TILE_N the most, at the block's k-th row of
// the phase; `place` the tile's first element in the tensor it is of, flat
// over its sizes. ZERO_COPY changes one step, where a part is read from.

// simple_push's tile: every writer's part read from this rank's inbox at the
// writer's slot (ZERO_COPY: from the writer's registered input), summed, and
// the sum stored into every rank's inbox at this rank's slot.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool ZERO_COPY>
DINLINE void recv_reduce_send_simple_push(ProtocolBuffers& protocol_buffers,
                                          int cols, int64_t place, int k) {
  static_assert(BLOCK_Y == 1, "a Simple tile is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  const int tid = static_cast<int>(threadIdx.x);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot || k < 0 ||
       k >= protocol_buffers.inbox_size_m || cols < 0 || cols > TILE_N))
    internal::check_failed();
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
  // the wave's slot once a launch, then sync's.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  if (protocol_buffers.step == 0)
    protocol_buffers.step = __scoped_atomic_load_n(
        protocol_buffers.steps_ptr +
            int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
            int64_t{wave} * protocol_buffers.steps_stride_wave,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  // The block's own region (REGIONS): the parts in the step's bank, the sum
  // into the next step's (sync).
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block;
  [[maybe_unused]] const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  // An empty tile has nothing to sum or send.
  if (cols < kPackElems) return;
  // The tile's row and row offset in the input (a zero-copy tile is within
  // one row of it).
  [[maybe_unused]] int row = 0, col = 0;
  if constexpr (ZERO_COPY) {
    row = static_cast<int>(place / protocol_buffers.inputs_size_n);
    col =
        static_cast<int>(place - int64_t{row} * protocol_buffers.inputs_size_n);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (protocol_buffers.inputs_ptr_array == nullptr ||
         protocol_buffers.inputs_ptr_array_size != WORLD ||
         protocol_buffers.inputs_stride_n != 1 ||
         protocol_buffers.inputs_size_n % kPackElems != 0 || place < 0 ||
         row >= protocol_buffers.inputs_size_m ||
         col + cols > protocol_buffers.inputs_size_n))
      internal::check_failed();
  }
  // Every writer's part of the tile, from this rank on, a thread its packs,
  // summed in registers. A pack past the tile reads the tile's last: it goes
  // nowhere.
  const int last = cols / kPackElems - 1;
  float acc[kPacks][kPackElems];
#pragma unroll
  for (int c = 0; c < WORLD; ++c) {
    const int writer = (self + c) % WORLD;
    // One source for the block: its address is scalar.
    const char* source;
    if constexpr (ZERO_COPY)
      // The part where it was written, the writer's registered input
      // (ProtocolBuffers' inputs): nothing was sent.
      source = reinterpret_cast<const char*>(
          ptr_array_at<const DTYPE>(protocol_buffers.inputs_ptr_array,
                                    protocol_buffers.inputs_ptr_array_size,
                                    writer) +
          int64_t{row} * protocol_buffers.inputs_stride_m +
          int64_t{col} * protocol_buffers.inputs_stride_n);
    else
      // The part the writer sent: in this rank's inbox, at the writer's slot.
      source =
          ptr_array_at(protocol_buffers.inbox_ptr_array,
                       protocol_buffers.inbox_ptr_array_size, self) +
          from_region +
          (int64_t{k} * stride_m + int64_t{writer} * stride_slot * stride_n) *
              int64_t{sizeof(DTYPE)};
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      uint32_t offset =
          static_cast<uint32_t>(n < last ? n : last) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1))) W*)(source + offset);
      DTYPE got[kPackElems];
      __builtin_memcpy(got, &raw, sizeof(V));
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        acc[p][j] = c == 0 ? static_cast<float>(got[j])
                           : acc[p][j] + static_cast<float>(got[j]);
    }
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  DTYPE sum[kPacks][kPackElems];
#pragma unroll
  for (int p = 0; p < kPacks; ++p)
#pragma unroll
    for (int j = 0; j < kPackElems; ++j)
      sum[p][j] = static_cast<DTYPE>(acc[p][j]);
#pragma unroll
  for (int r = 0; r < WORLD; ++r) {
    // One receiver for the block: its inbox's address is scalar.
    char* const to =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, r) +
        to_region +
        (int64_t{k} * stride_m + int64_t{self} * stride_slot * stride_n) *
            int64_t{sizeof(DTYPE)};
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      if (n >= cols / kPackElems) continue;
      uint32_t offset = static_cast<uint32_t>(n) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      W raw;
      __builtin_memcpy(&raw, sum[p], sizeof(V));
      *(__attribute__((address_space(1))) W*)(to + offset) = raw;
    }
  }
}

// simple_pull's tile: every writer's part read from the writer's own inbox
// at this rank's slot (ZERO_COPY: from the writer's registered input),
// summed, and the sum stored once, into this rank's own inbox at its own
// slot, where every rank reads it.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool ZERO_COPY>
DINLINE void recv_reduce_send_simple_pull(ProtocolBuffers& protocol_buffers,
                                          int cols, int64_t place, int k) {
  static_assert(BLOCK_Y == 1, "a Simple tile is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  const int tid = static_cast<int>(threadIdx.x);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot || k < 0 ||
       k >= protocol_buffers.inbox_size_m || cols < 0 || cols > TILE_N))
    internal::check_failed();
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
  // the wave's slot once a launch, then sync's.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  if (protocol_buffers.step == 0)
    protocol_buffers.step = __scoped_atomic_load_n(
        protocol_buffers.steps_ptr +
            int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
            int64_t{wave} * protocol_buffers.steps_stride_wave,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  // The block's own region (REGIONS): the parts in the step's bank, the sum
  // into the next step's (sync).
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block;
  [[maybe_unused]] const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  // An empty tile has nothing to sum or send.
  if (cols < kPackElems) return;
  // The tile's row and row offset in the input (a zero-copy tile is within
  // one row of it).
  [[maybe_unused]] int row = 0, col = 0;
  if constexpr (ZERO_COPY) {
    row = static_cast<int>(place / protocol_buffers.inputs_size_n);
    col =
        static_cast<int>(place - int64_t{row} * protocol_buffers.inputs_size_n);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (protocol_buffers.inputs_ptr_array == nullptr ||
         protocol_buffers.inputs_ptr_array_size != WORLD ||
         protocol_buffers.inputs_stride_n != 1 ||
         protocol_buffers.inputs_size_n % kPackElems != 0 || place < 0 ||
         row >= protocol_buffers.inputs_size_m ||
         col + cols > protocol_buffers.inputs_size_n))
      internal::check_failed();
  }
  // Every writer's part of the tile, from this rank on, a thread its packs,
  // summed in registers. A pack past the tile reads the tile's last: it goes
  // nowhere.
  const int last = cols / kPackElems - 1;
  float acc[kPacks][kPackElems];
#pragma unroll
  for (int c = 0; c < WORLD; ++c) {
    const int writer = (self + c) % WORLD;
    // One source for the block: its address is scalar.
    const char* source;
    if constexpr (ZERO_COPY)
      // The part where it was written, the writer's registered input
      // (ProtocolBuffers' inputs): nothing was sent.
      source = reinterpret_cast<const char*>(
          ptr_array_at<const DTYPE>(protocol_buffers.inputs_ptr_array,
                                    protocol_buffers.inputs_ptr_array_size,
                                    writer) +
          int64_t{row} * protocol_buffers.inputs_stride_m +
          int64_t{col} * protocol_buffers.inputs_stride_n);
    else
      // The part the writer holds for this rank: in the writer's own inbox,
      // at this rank's slot.
      source =
          ptr_array_at(protocol_buffers.inbox_ptr_array,
                       protocol_buffers.inbox_ptr_array_size, writer) +
          from_region +
          (int64_t{k} * stride_m + int64_t{self} * stride_slot * stride_n) *
              int64_t{sizeof(DTYPE)};
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      uint32_t offset =
          static_cast<uint32_t>(n < last ? n : last) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1))) W*)(source + offset);
      DTYPE got[kPackElems];
      __builtin_memcpy(got, &raw, sizeof(V));
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        acc[p][j] = c == 0 ? static_cast<float>(got[j])
                           : acc[p][j] + static_cast<float>(got[j]);
    }
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  DTYPE sum[kPacks][kPackElems];
#pragma unroll
  for (int p = 0; p < kPacks; ++p)
#pragma unroll
    for (int j = 0; j < kPackElems; ++j)
      sum[p][j] = static_cast<DTYPE>(acc[p][j]);
  // This rank's own inbox: its address is scalar.
  char* const to =
      ptr_array_at(protocol_buffers.inbox_ptr_array,
                   protocol_buffers.inbox_ptr_array_size, self) +
      to_region +
      (int64_t{k} * stride_m + int64_t{self} * stride_slot * stride_n) *
          int64_t{sizeof(DTYPE)};
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int n = tid + p * BLOCK_X;
    if (n >= cols / kPackElems) continue;
    uint32_t offset = static_cast<uint32_t>(n) * uint32_t{sizeof(V)};
    asm volatile("" : "+v"(offset));
    W raw;
    __builtin_memcpy(&raw, sum[p], sizeof(V));
    *(__attribute__((address_space(1))) W*)(to + offset) = raw;
  }
}

}  // namespace internal

// A two-shot's recv_reduce_send, a tile of it, between the sync its parts
// were sent before and the sync its sum is read after: every rank's part of
// this rank's tile (`cols` columns from `place`, the tile's first element in
// the tensor it is of, flat over its sizes; TILE_N the most a tile holds)
// summed, and the sum sent to every rank, at the block's k-th row of the
// phase. It only picks PROTOCOL's function; ZERO_COPY (nothing was sent
// before the first sync, and the parts are read from each rank's registered
// input) is a step of that function's.
template <Protocol PROTOCOL, typename DTYPE, int WORLD, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool ZERO_COPY>
DINLINE void recv_reduce_send(ProtocolBuffers& protocol_buffers, int cols,
                              int64_t place, int k) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "a two-shot tile is simple_push's or simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_reduce_send_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X,
                                           BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                           ZERO_COPY>(protocol_buffers, cols,
                                                      place, k);
  else
    internal::recv_reduce_send_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X,
                                           BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                           ZERO_COPY>(protocol_buffers, cols,
                                                      place, k);
}

}  // namespace hip_custom_communicator
