#pragma once

// recv_reduce_send: a two-shot's middle phase, by its protocol. Each phase
// leaf (recv_reduce_send_simple_push, recv_reduce_send_simple_pull) does all
// its protocol does, top to bottom: its wait, where its parts are, their
// loads, their sum, where the sum goes, its stores and its post.
// THE NEXT PRIMITIVES (next::, send.cuh's) are a phase a call; the per-tile
// recv_reduce_send, a tile a call between two syncs, is the fused two-shots'.

#include "reduce.cuh"
#include "utils.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// The per-tile leaves, a tile of a two-shot's middle each: between the sync
// its parts were sent before and the sync its sum is read after. Each does
// all its protocol does for the tile, top to bottom, and shares no code with
// another: its step, where its parts are, their loads, their sum, where the
// sum goes and its stores. `cols` columns of this rank's tile, TILE_N the
// most, at the block's k-th row of the phase; `place` the tile's first
// element in the tensor it is of, flat over its sizes (a zero-copy leaf's).

// simple_push, the parts copied: every writer's part read from this rank's
// inbox at the writer's slot, a lane group a writer; the sum to every rank,
// each lane group's into its writer's inbox at this rank's slot.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_send_simple_push_copy(
    ProtocolBuffers& protocol_buffers, int cols, int64_t place, int k) {
  static_assert(BLOCK_Y == 1, "a Simple tile is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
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
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  constexpr int kPacks =
      (TILE_N + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  // A lane group a writer, from this rank on.
  const int w = (self + tid / kLanes) % WORLD;
  // A read is at least a pack, past the end when the tile is empty here:
  // those values go nowhere.
  const int read = max(cols, kPackElems);
  (void)place;
  // This rank's inbox: its address is scalar.
  const DTYPE* const from =
      reinterpret_cast<const DTYPE*>(
          ptr_array_at(protocol_buffers.inbox_ptr_array,
                       protocol_buffers.inbox_ptr_array_size, self) +
          from_region) +
      int64_t{k} * stride_m + int64_t{w} * stride_slot * stride_n;
  DTYPE got[kPacks][kPackElems];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int n = tid % kLanes + p * kLanes;
    const int at = n < read / kPackElems ? n : read / kPackElems - 1;
    uint32_t offset = static_cast<uint32_t>(at) * uint32_t{sizeof(V)};
    asm volatile("" : "+v"(offset));
    const W raw = *(const __attribute__((address_space(1)))
                    W*)(reinterpret_cast<const char*>(from) + offset);
    __builtin_memcpy(got[p], &raw, sizeof(V));
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  // The lane groups' parts summed through shared memory: each thread its
  // packs' sum over the writers, in the lane groups' order.
  __shared__ V part[WORLD][kPacks][kLanes];
  const int mine = tid % kLanes;
#pragma unroll
  for (int p = 0; p < kPacks; ++p)
    __builtin_memcpy(&part[tid / kLanes][p][mine], got[p], sizeof(V));
  __syncthreads();
  DTYPE sum[kPacks][kPackElems];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    float x[kPackElems];
    V v = part[0][p][mine];
#pragma unroll
    for (int j = 0; j < kPackElems; ++j)
      x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
    for (int r = 1; r < WORLD; ++r) {
      v = part[r][p][mine];
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        x[j] = x[j] + static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
    }
#pragma unroll
    for (int j = 0; j < kPackElems; ++j) sum[p][j] = static_cast<DTYPE>(x[j]);
  }
  __syncthreads();
  // The sum into writer w's inbox at this rank's slot: one inbox for the
  // wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);
  DTYPE* const to =
      reinterpret_cast<DTYPE*>(
          static_cast<char*>(
              __builtin_amdgcn_ballot_w64(w != first_rank) == 0
                  ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                                 protocol_buffers.inbox_ptr_array_size,
                                 first_rank)
                  : lane_ptr_array_at<void, WORLD>(
                        protocol_buffers.inbox_ptr_array,
                        protocol_buffers.inbox_ptr_array_size, w)) +
          to_region) +
      int64_t{k} * stride_m + int64_t{self} * stride_slot * stride_n;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = tid % kLanes + p * kLanes;
    if (c >= cols / kPackElems) continue;
    uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
    asm volatile("" : "+v"(offset));
    W raw;
    __builtin_memcpy(&raw, sum[p], sizeof(V));
    *(__attribute__((address_space(1)))
      W*)(reinterpret_cast<char*>(to) + offset) = raw;
  }
}

// simple_push, zero-copy: every writer's part read from its registered
// input, a thread its packs, summed in registers; the sum to every rank's
// inbox at this rank's slot, a thread its packs. No shared memory.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_send_simple_push_zero_copy(
    ProtocolBuffers& protocol_buffers, int cols, int64_t place, int k) {
  static_assert(BLOCK_Y == 1, "a Simple tile is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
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
  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  if (cols < kPackElems) return;
  // Every writer's part where it is, its registered input (ProtocolBuffers'
  // inputs), the tile within one row of it: a thread its packs of the tile
  // from each writer, from this rank on, summed in registers.
  const int64_t inputs_stride_m = protocol_buffers.inputs_stride_m,
                inputs_stride_n = protocol_buffers.inputs_stride_n;
  const int inputs_size_n = protocol_buffers.inputs_size_n;
  const int row = static_cast<int>(place / inputs_size_n);
  const int col = static_cast<int>(place - int64_t{row} * inputs_size_n);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (protocol_buffers.inputs_ptr_array == nullptr ||
       protocol_buffers.inputs_ptr_array_size != WORLD ||
       inputs_stride_n != 1 || inputs_size_n % kPackElems != 0 || place < 0 ||
       row >= protocol_buffers.inputs_size_m || col + cols > inputs_size_n))
    internal::check_failed();
  // A pack past the tile reads the tile's last: it goes nowhere.
  const int last = cols / kPackElems - 1;
  float acc[kPacks][kPackElems];
#pragma unroll
  for (int c = 0; c < WORLD; ++c) {
    // One writer for the block: its input's address is scalar.
    const DTYPE* const source =
        ptr_array_at<const DTYPE>(protocol_buffers.inputs_ptr_array,
                                  protocol_buffers.inputs_ptr_array_size,
                                  (self + c) % WORLD) +
        int64_t{row} * inputs_stride_m + int64_t{col} * inputs_stride_n;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      uint32_t offset =
          static_cast<uint32_t>(n < last ? n : last) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw = *(const __attribute__((address_space(1)))
                      W*)(reinterpret_cast<const char*>(source) + offset);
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

// simple_pull, the parts copied: every writer's part read from the writer's own
// inbox at this rank's slot, a lane group a writer; the sum stored once, into
// this rank's own inbox at its own slot, where every rank reads it.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_send_simple_pull_copy(
    ProtocolBuffers& protocol_buffers, int cols, int64_t place, int k) {
  static_assert(BLOCK_Y == 1, "a Simple tile is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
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
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  constexpr int kPacks =
      (TILE_N + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  // A lane group a writer, from this rank on.
  const int w = (self + tid / kLanes) % WORLD;
  // A read is at least a pack, past the end when the tile is empty here:
  // those values go nowhere.
  const int read = max(cols, kPackElems);
  (void)place;
  // Writer w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);
  const DTYPE* const from =
      reinterpret_cast<const DTYPE*>(
          static_cast<const char*>(
              __builtin_amdgcn_ballot_w64(w != first_rank) == 0
                  ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                                 protocol_buffers.inbox_ptr_array_size,
                                 first_rank)
                  : lane_ptr_array_at<void, WORLD>(
                        protocol_buffers.inbox_ptr_array,
                        protocol_buffers.inbox_ptr_array_size, w)) +
          from_region) +
      int64_t{k} * stride_m + int64_t{self} * stride_slot * stride_n;
  DTYPE got[kPacks][kPackElems];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int n = tid % kLanes + p * kLanes;
    const int at = n < read / kPackElems ? n : read / kPackElems - 1;
    uint32_t offset = static_cast<uint32_t>(at) * uint32_t{sizeof(V)};
    asm volatile("" : "+v"(offset));
    const W raw = *(const __attribute__((address_space(1)))
                    W*)(reinterpret_cast<const char*>(from) + offset);
    __builtin_memcpy(got[p], &raw, sizeof(V));
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  // The lane groups' parts summed through shared memory: each thread its
  // packs' sum over the writers, in the lane groups' order.
  __shared__ V part[WORLD][kPacks][kLanes];
  const int mine = tid % kLanes;
#pragma unroll
  for (int p = 0; p < kPacks; ++p)
    __builtin_memcpy(&part[tid / kLanes][p][mine], got[p], sizeof(V));
  __syncthreads();
  DTYPE sum[kPacks][kPackElems];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    float x[kPackElems];
    V v = part[0][p][mine];
#pragma unroll
    for (int j = 0; j < kPackElems; ++j)
      x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
    for (int r = 1; r < WORLD; ++r) {
      v = part[r][p][mine];
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        x[j] = x[j] + static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
    }
#pragma unroll
    for (int j = 0; j < kPackElems; ++j) sum[p][j] = static_cast<DTYPE>(x[j]);
  }
  __syncthreads();
  // The sum once, from the lane group whose writer is this rank, into this
  // rank's own inbox at its own slot: its address is scalar.
  DTYPE* const to =
      reinterpret_cast<DTYPE*>(
          ptr_array_at(protocol_buffers.inbox_ptr_array,
                       protocol_buffers.inbox_ptr_array_size, self) +
          to_region) +
      int64_t{k} * stride_m + int64_t{self} * stride_slot * stride_n;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = tid % kLanes + p * kLanes;
    if (w != self || c >= cols / kPackElems) continue;
    uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
    asm volatile("" : "+v"(offset));
    W raw;
    __builtin_memcpy(&raw, sum[p], sizeof(V));
    *(__attribute__((address_space(1)))
      W*)(reinterpret_cast<char*>(to) + offset) = raw;
  }
}

// simple_pull, zero-copy: every writer's part read from its registered
// input, a thread its packs, summed in registers; the sum stored once, into
// this rank's own inbox at its own slot, a thread its packs. No shared
// memory.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_send_simple_pull_zero_copy(
    ProtocolBuffers& protocol_buffers, int cols, int64_t place, int k) {
  static_assert(BLOCK_Y == 1, "a Simple tile is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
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
  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  if (cols < kPackElems) return;
  // Every writer's part where it is, its registered input (ProtocolBuffers'
  // inputs), the tile within one row of it: a thread its packs of the tile
  // from each writer, from this rank on, summed in registers.
  const int64_t inputs_stride_m = protocol_buffers.inputs_stride_m,
                inputs_stride_n = protocol_buffers.inputs_stride_n;
  const int inputs_size_n = protocol_buffers.inputs_size_n;
  const int row = static_cast<int>(place / inputs_size_n);
  const int col = static_cast<int>(place - int64_t{row} * inputs_size_n);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (protocol_buffers.inputs_ptr_array == nullptr ||
       protocol_buffers.inputs_ptr_array_size != WORLD ||
       inputs_stride_n != 1 || inputs_size_n % kPackElems != 0 || place < 0 ||
       row >= protocol_buffers.inputs_size_m || col + cols > inputs_size_n))
    internal::check_failed();
  // A pack past the tile reads the tile's last: it goes nowhere.
  const int last = cols / kPackElems - 1;
  float acc[kPacks][kPackElems];
#pragma unroll
  for (int c = 0; c < WORLD; ++c) {
    // One writer for the block: its input's address is scalar.
    const DTYPE* const source =
        ptr_array_at<const DTYPE>(protocol_buffers.inputs_ptr_array,
                                  protocol_buffers.inputs_ptr_array_size,
                                  (self + c) % WORLD) +
        int64_t{row} * inputs_stride_m + int64_t{col} * inputs_stride_n;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      uint32_t offset =
          static_cast<uint32_t>(n < last ? n : last) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw = *(const __attribute__((address_space(1)))
                      W*)(reinterpret_cast<const char*>(source) + offset);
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

// simple_push's tile: it only picks the leaf, by whether the parts were
// copied into the inbox or are read where they are.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool ZERO_COPY>
DINLINE void recv_reduce_send_simple_push(ProtocolBuffers& protocol_buffers,
                                          int cols, int64_t place, int k) {
  if constexpr (ZERO_COPY)
    recv_reduce_send_simple_push_zero_copy<DTYPE, WORLD, TILE_N, BLOCK_X,
                                           BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        protocol_buffers, cols, place, k);
  else
    recv_reduce_send_simple_push_copy<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                      WAVE_SIZE, PACK_BYTES>(protocol_buffers,
                                                             cols, place, k);
}

// simple_pull's tile: it only picks the leaf, by whether the parts were
// copied into the inbox or are read where they are.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool ZERO_COPY>
DINLINE void recv_reduce_send_simple_pull(ProtocolBuffers& protocol_buffers,
                                          int cols, int64_t place, int k) {
  if constexpr (ZERO_COPY)
    recv_reduce_send_simple_pull_zero_copy<DTYPE, WORLD, TILE_N, BLOCK_X,
                                           BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        protocol_buffers, cols, place, k);
  else
    recv_reduce_send_simple_pull_copy<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                      WAVE_SIZE, PACK_BYTES>(protocol_buffers,
                                                             cols, place, k);
}

namespace next {

// A simple_push two-shot recv_reduce_send: the phase's wait, then each of the
// phase's tiles of this rank's slice, every writer's part of it read from
// this rank's inbox at the writer's slot (a lane group a writer, w), in the
// step's bank, summed across the lane groups (reduce), and the sum sent to
// every rank (BROADCAST: each lane group's to its w), into w's inbox at this
// rank's slot, in the next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL>
DINLINE void recv_reduce_send_simple_push(int size_m, int size_n,
                                          ProtocolBuffers& protocol_buffers,
                                          int first, int tiles, int slice) {
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = int64_t{size_m} * size_n;
  const int share_me = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{self} * slice)));
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;

  // The phase's wait: every peer's post of the phase before (its tail from
  // this block's peer, in this rank's counters, COUNTERS), then the step
  // advanced to it. The step is read from the wave's slot if this is the
  // launch's first Simple call (0), and the block's next is written to every
  // slot of the block (STEPS), wave 0 a lane a slot, while the posts travel:
  // the slots are read at the next launch's start. A peer that has passed
  // this wait may already have posted the next phase (it cannot pass that
  // without this block's post), so either is here.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE && kStepWaves <= WAVE_SIZE,
                "a peer and a step slot a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  const uint32_t last =
      protocol_buffers.step != 0
          ? protocol_buffers.step
          : __scoped_atomic_load_n(
                block_steps +
                    int64_t{wave} * protocol_buffers.steps_stride_wave,
                __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const uint32_t next = last + 1u;
  if (tid < kStepWaves)
    __scoped_atomic_store_n(
        block_steps + int64_t{tid} * protocol_buffers.steps_stride_wave, next,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         tid >= protocol_buffers.counters_size_peer))
      internal::check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        ptr_array_at(protocol_buffers.counters_ptr_array,
                     protocol_buffers.counters_ptr_array_size, self) +
        static_cast<int64_t>(Counter::tail) *
            protocol_buffers.counters_stride_kind +
        int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
        int64_t{tid} * protocol_buffers.counters_stride_peer;
    const uint32_t after = next + 1u;
    uint32_t* const status_ptr = protocol_buffers.status_ptr;
    const int64_t status_stride_field = protocol_buffers.status_stride_field;
    const uint64_t t0 = wall_clock64();
    for (uint32_t n = 1;; ++n) {
      const uint32_t seen =
          __scoped_atomic_load_n(mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      const bool here = seen == next || seen == after;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && seen != last && !here)
        internal::check_failed();
      if (__builtin_amdgcn_ballot_w64(!here) == 0) break;
      if ((n & 255u) != 0) continue;
      const uint64_t waited = wall_clock64() - t0;
      const bool aborted =
          __scoped_atomic_load_n(
              status_ptr + static_cast<int64_t>(StatusField::abort) *
                               status_stride_field,
              __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0;
      if (__builtin_amdgcn_ballot_w64(aborted) == 0 &&
          waited <= protocol_buffers.timeout_ticks)
        continue;
      if (!aborted && !here)
        give_up(status_ptr, status_stride_field,
                protocol_buffers.status_size_field, Where::peer_barrier, self,
                static_cast<uint32_t>(tid), seen, next, waited);
      __builtin_amdgcn_endpgm();
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;

  // The block's own regions (a chunk a slot): the read tiles', in the step's
  // bank (the wait's); the sent ones', in the next step's.
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block;
  const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;

  // This rank's own inbox: its address is scalar.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
      from_region;

  // Receiver w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);
  char* const output =
      static_cast<char*>(
          __builtin_amdgcn_ballot_w64(w != first_rank) == 0
              ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, first_rank)
              : lane_ptr_array_at<void, WORLD>(
                    protocol_buffers.inbox_ptr_array,
                    protocol_buffers.inbox_ptr_array_size, w)) +
      to_region;
  // Read at writer w's slot; sent at this rank's.
  const int64_t from_slot = int64_t{w} * stride_slot;
  const int64_t to_slot = int64_t{self} * stride_slot;

  // The phase's tiles.
  for (int tile = first, k = 0; k < per_phase && tile < tiles;
       tile += grid, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    const int lo = tile * kTileN;
    const int end_me = min(share_me, lo + kTileN);
    // A recv reads at least a pack, past the end when the share is empty
    // here: those values go nowhere.
    const int read_me = max(end_me - lo, kPackElems);
    DTYPE got[1][kPacks][kPackElems];
    // A pack past the tile reads the tile's last: it goes nowhere.
    const DTYPE* const from =
        reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid % kLanes + p * kLanes;
      const int col = n < read_me / kPackElems ? n : read_me / kPackElems - 1;
      uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1)))
            W*)(reinterpret_cast<const char*>(from + from_slot * stride_n) +
                offset);
      __builtin_memcpy(got[0][p], &raw, sizeof(V));
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    DTYPE sum[1][kPacks][kPackElems];
    reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(got[0], sum[0]);
    // The same sum from every lane group.
    const int cols = max(end_me - lo, 0);
    DTYPE* const to = reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int c = tid % kLanes + p * kLanes;
      if (c >= cols / kPackElems) continue;
      uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      W raw;
      __builtin_memcpy(&raw, sum[0][p], sizeof(V));
      *(__attribute__((address_space(1)))
        W*)(reinterpret_cast<char*>(to + to_slot * stride_n) + offset) = raw;
    }
  }

  // The phase posted: the block's stores and loads landed (the inboxes are
  // uncached, so a store that landed is in memory: the post needs no release;
  // a load that landed is a read the next phase's writer may overwrite), then
  // one more to each peer's tail, a lane a peer. The next wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         self >= protocol_buffers.counters_size_peer))
      internal::check_failed();
    uint32_t* const theirs = lane_ptr_array_at<uint32_t, WORLD>(
        protocol_buffers.counters_ptr_array,
        protocol_buffers.counters_ptr_array_size, tid);
    (void)__scoped_atomic_fetch_add(
        theirs +
            static_cast<int64_t>(Counter::tail) *
                protocol_buffers.counters_stride_kind +
            int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
            int64_t{self} * protocol_buffers.counters_stride_peer,
        1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// A simple_pull two-shot recv_reduce_send: the phase's wait, then each of the
// phase's tiles of this rank's slice, every writer's part of it read from the
// writer's own inbox at this rank's slot (a lane group a writer, w), in the
// step's bank, or with ZERO_COPY from the writer's registered input
// (ProtocolBuffers' inputs: its send wrote nothing) in the input's layout;
// summed across the lane groups (reduce), and the sum stored once, into this
// rank's own inbox at its own slot (BROADCAST: every rank reads it there, from
// the lanes whose w is this rank; the others' share is that store), in the
// next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool ZERO_COPY>
DINLINE void recv_reduce_send_simple_pull(int size_m, int size_n,
                                          ProtocolBuffers& protocol_buffers,
                                          int first, int tiles, int slice) {
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = int64_t{size_m} * size_n;
  const int share_me = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{self} * slice)));
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;

  // The phase's wait: every peer's post of the phase before (its tail from
  // this block's peer, in this rank's counters, COUNTERS), then the step
  // advanced to it. The step is read from the wave's slot if this is the
  // launch's first Simple call (0), and the block's next is written to every
  // slot of the block (STEPS), wave 0 a lane a slot, while the posts travel:
  // the slots are read at the next launch's start. A peer that has passed
  // this wait may already have posted the next phase (it cannot pass that
  // without this block's post), so either is here.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE && kStepWaves <= WAVE_SIZE,
                "a peer and a step slot a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  const uint32_t last =
      protocol_buffers.step != 0
          ? protocol_buffers.step
          : __scoped_atomic_load_n(
                block_steps +
                    int64_t{wave} * protocol_buffers.steps_stride_wave,
                __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const uint32_t next = last + 1u;
  if (tid < kStepWaves)
    __scoped_atomic_store_n(
        block_steps + int64_t{tid} * protocol_buffers.steps_stride_wave, next,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         tid >= protocol_buffers.counters_size_peer))
      internal::check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        ptr_array_at(protocol_buffers.counters_ptr_array,
                     protocol_buffers.counters_ptr_array_size, self) +
        static_cast<int64_t>(Counter::tail) *
            protocol_buffers.counters_stride_kind +
        int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
        int64_t{tid} * protocol_buffers.counters_stride_peer;
    const uint32_t after = next + 1u;
    uint32_t* const status_ptr = protocol_buffers.status_ptr;
    const int64_t status_stride_field = protocol_buffers.status_stride_field;
    const uint64_t t0 = wall_clock64();
    for (uint32_t n = 1;; ++n) {
      const uint32_t seen =
          __scoped_atomic_load_n(mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      const bool here = seen == next || seen == after;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && seen != last && !here)
        internal::check_failed();
      if (__builtin_amdgcn_ballot_w64(!here) == 0) break;
      if ((n & 255u) != 0) continue;
      const uint64_t waited = wall_clock64() - t0;
      const bool aborted =
          __scoped_atomic_load_n(
              status_ptr + static_cast<int64_t>(StatusField::abort) *
                               status_stride_field,
              __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0;
      if (__builtin_amdgcn_ballot_w64(aborted) == 0 &&
          waited <= protocol_buffers.timeout_ticks)
        continue;
      if (!aborted && !here)
        give_up(status_ptr, status_stride_field,
                protocol_buffers.status_size_field, Where::peer_barrier, self,
                static_cast<uint32_t>(tid), seen, next, waited);
      __builtin_amdgcn_endpgm();
    }
    // ZERO_COPY: the reads that follow are of data written before the
    // launch, so no acquire is needed.
    if constexpr (!ZERO_COPY) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;

  // The block's own regions (a chunk a slot): the read tiles', in the step's
  // bank (the wait's); the sent ones', in the next step's.
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block;
  const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;

  // This rank's own inbox, where the sum is stored: its address is scalar.
  char* const output =
      ptr_array_at(protocol_buffers.inbox_ptr_array,
                   protocol_buffers.inbox_ptr_array_size, self) +
      to_region;
  // Read at this rank's slot; the sum stored at its own too.
  const int64_t from_slot = int64_t{self} * stride_slot;
  const int64_t to_slot = int64_t{self} * stride_slot;
  [[maybe_unused]] const void* inbox = nullptr;
  [[maybe_unused]] const DTYPE* source = nullptr;
  if constexpr (ZERO_COPY) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (protocol_buffers.inputs_ptr_array == nullptr ||
         protocol_buffers.inputs_ptr_array_size != WORLD ||
         protocol_buffers.inputs_stride_n != 1 ||
         protocol_buffers.inputs_size_n % kPackElems != 0 ||
         (CONTIGUOUS && protocol_buffers.inputs_stride_m !=
                            int64_t{protocol_buffers.inputs_size_n} *
                                protocol_buffers.inputs_stride_n)))
      internal::check_failed();
    // Writer w's input, a writer a lane group.
    source = lane_ptr_array_at<const DTYPE, WORLD>(
        protocol_buffers.inputs_ptr_array,
        protocol_buffers.inputs_ptr_array_size, w);
  } else {
    // Writer w's inbox: one for the wave, its address scalar, or one a lane.
    const int first_rank = __builtin_amdgcn_readfirstlane(w);
    inbox = static_cast<const char*>(
                __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                        protocol_buffers.inbox_ptr_array_size == 1
                    ? protocol_buffers.inbox_ptr_array[0]
                : __builtin_amdgcn_ballot_w64(w != first_rank) == 0
                    ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                                   protocol_buffers.inbox_ptr_array_size,
                                   first_rank)
                    : lane_ptr_array_at<void, WORLD>(
                          protocol_buffers.inbox_ptr_array,
                          protocol_buffers.inbox_ptr_array_size, w)) +
            from_region;
  }

  // The phase's tiles.
  for (int tile = first, k = 0; k < per_phase && tile < tiles;
       tile += grid, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    const int lo = tile * kTileN;
    const int end_me = min(share_me, lo + kTileN);
    // A recv reads at least a pack, past the end when the share is empty
    // here: those values go nowhere.
    const int read_me = max(end_me - lo, kPackElems);
    DTYPE got[1][kPacks][kPackElems];
    if constexpr (ZERO_COPY) {
      // A pack past the tile or the input reads the last pack of both, which
      // is the input's: those values go nowhere. Counted from `place` (the
      // tile's packs are few), so a pack's clamp is one 32-bit min.
      const int64_t place = int64_t{self} * slice + lo;
      const int64_t left = int64_t{protocol_buffers.inputs_size_m} *
                               protocol_buffers.inputs_size_n -
                           place;
      const int last =
          static_cast<int>((read_me < left ? int64_t{read_me} : left) /
                           kPackElems) -
          1;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = tid % kLanes + p * kLanes;
        const int64_t e = place + int64_t{n < last ? n : last} * kPackElems;
        const DTYPE* at;
        if constexpr (CONTIGUOUS) {
          at = source + e;
        } else {
          const int64_t row = e < (int64_t{1} << 31)
                                  ? int64_t{static_cast<uint32_t>(e) /
                                            static_cast<uint32_t>(
                                                protocol_buffers.inputs_size_n)}
                                  : e / protocol_buffers.inputs_size_n;
          at = source + row * protocol_buffers.inputs_stride_m +
               (e - row * protocol_buffers.inputs_size_n) *
                   protocol_buffers.inputs_stride_n;
        }
        const W raw = *(const __attribute__((address_space(1))) W*)(at);
        __builtin_memcpy(got[0][p], &raw, sizeof(V));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    } else {
      // A pack past the tile reads the tile's last: it goes nowhere.
      const DTYPE* const from =
          reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = tid % kLanes + p * kLanes;
        const int col = n < read_me / kPackElems ? n : read_me / kPackElems - 1;
        uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(offset));
        const W raw =
            *(const __attribute__((address_space(1)))
              W*)(reinterpret_cast<const char*>(from + from_slot * stride_n) +
                  offset);
        __builtin_memcpy(got[0][p], &raw, sizeof(V));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    DTYPE sum[1][kPacks][kPackElems];
    reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(got[0], sum[0]);
    // The same sum from every lane group.
    const int cols = max(end_me - lo, 0);
    DTYPE* const to = reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int c = tid % kLanes + p * kLanes;
      if (w != self || c >= cols / kPackElems) continue;
      uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      W raw;
      __builtin_memcpy(&raw, sum[0][p], sizeof(V));
      *(__attribute__((address_space(1)))
        W*)(reinterpret_cast<char*>(to + to_slot * stride_n) + offset) = raw;
    }
  }

  // The phase posted: the block's stores and loads landed (the inboxes are
  // uncached, so a store that landed is in memory: the post needs no release;
  // a load that landed is a read the next phase's writer may overwrite), then
  // one more to each peer's tail, a lane a peer. The next wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         self >= protocol_buffers.counters_size_peer))
      internal::check_failed();
    uint32_t* const theirs = lane_ptr_array_at<uint32_t, WORLD>(
        protocol_buffers.counters_ptr_array,
        protocol_buffers.counters_ptr_array_size, tid);
    (void)__scoped_atomic_fetch_add(
        theirs +
            static_cast<int64_t>(Counter::tail) *
                protocol_buffers.counters_stride_kind +
            int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
            int64_t{self} * protocol_buffers.counters_stride_peer,
        1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

}  // namespace next

}  // namespace internal

// A two-shot's recv_reduce_send, a tile of it, between the sync its parts
// were sent before and the sync its sum is read after: every rank's part of
// this rank's tile (`cols` columns from `place`, the tile's first element in
// the tensor it is of, flat over its sizes; TILE_N the most a tile holds)
// summed, and the sum sent to every rank, at the block's k-th row of the
// phase. It only picks PROTOCOL's function, which picks its leaf by
// ZERO_COPY: zero-copy where nothing was sent before the first sync and the
// parts are read from each rank's registered input.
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

namespace next {

// A two-shot's recv_reduce_send, a phase of it: the phase's wait, then the
// block's tiles first, first + grid, ... of this rank's slice (tiles of
// them, a slice `slice` elements of the size_m x size_n input), every rank's
// part of each read, summed and the sum sent to every rank, by PROTOCOL's
// leaf, then the phase posted once. The wait advances the step.
template <Protocol PROTOCOL, typename DTYPE, int WORLD, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS,
          bool TAIL, bool ZERO_COPY>
DINLINE void recv_reduce_send(int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int first,
                              int tiles, int slice) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "a two-shot phase is simple_push's or simple_pull's (ll's and lamport's "
      "come with the one-shot's)");
  static_assert(!ZERO_COPY || PROTOCOL == Protocol::simple_pull,
                "ZERO_COPY is simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::next::recv_reduce_send_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X,
                                                 BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                                 CONTIGUOUS, TAIL>(
        size_m, size_n, protocol_buffers, first, tiles, slice);
  else
    internal::next::recv_reduce_send_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X,
                                                 BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                                 CONTIGUOUS, TAIL, ZERO_COPY>(
        size_m, size_n, protocol_buffers, first, tiles, slice);
}

}  // namespace next

}  // namespace hip_custom_communicator
