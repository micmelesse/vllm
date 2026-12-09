#pragma once

// load_send: a fused two-shot's first phase, a tile of it, by its protocol.
// Before the first sync: every rank's share of this rank's tile is read
// from the input and written where that rank will read it. One pass over
// the tile. Each protocol's function does all of it, top to bottom, and
// shares no code with the other.

#include "common.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// A row's columns are WORLD shares of `slice`, share w rank w's to sum; the
// tile is TILE_N columns of every share from `lo`, at the block's k-th row
// of the phase, in row `row` of the size_n-wide input. A thread holds its
// packs of each share's tile in turn, so each share's addresses are scalar.

// simple_push's tile: share w's part goes into rank w's inbox, at this rank's
// slot.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES>
DINLINE void load_send_simple_push(ProtocolBuffers& protocol_buffers, int k,
                                   int row, int lo, int slice, int size_n,
                                   const DTYPE* input_ptr,
                                   int64_t input_stride_m,
                                   int64_t input_stride_n) {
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
       k >= protocol_buffers.inbox_size_m || lo < 0 || row < 0 ||
       input_stride_n != 1))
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
  // The block's own region (REGIONS): the parts go into the next step's
  // bank, the one the sync after this makes the step's.
  const int64_t to_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
#pragma unroll
  for (int w = 0; w < WORLD; ++w) {
    // Share w's columns of the tile; the last share is cut at the row's end.
    const int share = max(0, min(slice, size_n - w * slice));
    const int cols = min(share, lo + TILE_N) - lo;
    if (cols < kPackElems) continue;
    const char* const source = reinterpret_cast<const char*>(
        input_ptr + int64_t{row} * input_stride_m +
        (int64_t{w} * slice + lo) * input_stride_n);
    // Rank w reads it in its own inbox, at this rank's slot.
    char* const to =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, w) +
        to_region +
        (int64_t{k} * stride_m + int64_t{self} * stride_slot * stride_n) *
            int64_t{sizeof(DTYPE)};
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      if (n >= cols / kPackElems) continue;
      uint32_t offset = static_cast<uint32_t>(n) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1))) W*)(source + offset);
      *(__attribute__((address_space(1))) W*)(to + offset) = raw;
    }
  }
}

// simple_pull's tile: share w's part goes into this rank's own inbox, at w's
// slot.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES>
DINLINE void load_send_simple_pull(ProtocolBuffers& protocol_buffers, int k,
                                   int row, int lo, int slice, int size_n,
                                   const DTYPE* input_ptr,
                                   int64_t input_stride_m,
                                   int64_t input_stride_n) {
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
       k >= protocol_buffers.inbox_size_m || lo < 0 || row < 0 ||
       input_stride_n != 1))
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
  // The block's own region (REGIONS): the parts go into the next step's
  // bank, the one the sync after this makes the step's.
  const int64_t to_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
#pragma unroll
  for (int w = 0; w < WORLD; ++w) {
    // Share w's columns of the tile; the last share is cut at the row's end.
    const int share = max(0, min(slice, size_n - w * slice));
    const int cols = min(share, lo + TILE_N) - lo;
    if (cols < kPackElems) continue;
    const char* const source = reinterpret_cast<const char*>(
        input_ptr + int64_t{row} * input_stride_m +
        (int64_t{w} * slice + lo) * input_stride_n);
    // Rank w reads it in this rank's inbox, at w's slot.
    char* const to =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, self) +
        to_region +
        (int64_t{k} * stride_m + int64_t{w} * stride_slot * stride_n) *
            int64_t{sizeof(DTYPE)};
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      if (n >= cols / kPackElems) continue;
      uint32_t offset = static_cast<uint32_t>(n) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1))) W*)(source + offset);
      *(__attribute__((address_space(1))) W*)(to + offset) = raw;
    }
  }
}

}  // namespace internal

// A fused two-shot's first phase, a tile of it, before the first sync: every
// rank's share of this rank's tile read from the input and written where
// that rank reads it. It only picks PROTOCOL's function. A zero-copy launch
// sends nothing and does not call it.
template <Protocol PROTOCOL, typename DTYPE, int WORLD, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void load_send(ProtocolBuffers& protocol_buffers, int k, int row,
                       int lo, int slice, int size_n, const DTYPE* input_ptr,
                       int64_t input_stride_m, int64_t input_stride_n) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "a two-shot tile is simple_push's or simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::load_send_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                    WAVE_SIZE, PACK_BYTES>(
        protocol_buffers, k, row, lo, slice, size_n, input_ptr, input_stride_m,
        input_stride_n);
  else
    internal::load_send_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                    WAVE_SIZE, PACK_BYTES>(
        protocol_buffers, k, row, lo, slice, size_n, input_ptr, input_stride_m,
        input_stride_n);
}

}  // namespace hip_custom_communicator
