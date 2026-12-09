#pragma once

// recv_reduce_copy: a fused two-shot's last phase, a tile of it, by its
// protocol. After the sync the sums were sent before: every rank's sum of
// its share of the tile is read where its protocol left it, the residual's
// tile is added, the result is stored, and its squares are returned for the
// row's norm. One pass over the tile: nothing is stored to be read again.
// Each protocol's function does all of it, top to bottom, and shares no code
// with the other.

#include "common.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// A row's columns are WORLD shares of `slice`, share w rank w's sum; the
// tile is TILE_N columns of every share from `lo`, at the block's k-th row
// of the phase, in row `row` of the size_n-wide tensors. A thread holds its
// packs of each share's tile in turn, so each share's addresses are scalar.
// RESIDUAL: the residual's tile is added; the result goes to output_ptr.
// The return: this thread's part of the squares of what was stored.

// simple_push's tile: rank w's sum is in this rank's inbox, at w's slot.
template <bool RESIDUAL, typename DTYPE, int WORLD, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE float recv_reduce_copy_simple_push(
    ProtocolBuffers& protocol_buffers, int k, int row, int lo, int slice,
    int size_n, const DTYPE* residual_ptr, int64_t residual_stride_m,
    int64_t residual_stride_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n) {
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
       output_stride_n != 1 || (RESIDUAL && residual_stride_n != 1)))
    internal::check_failed();
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  // The block's own region (REGIONS): the sums are in the step's bank, the
  // step the sync before this left.
  const int64_t from_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  float squares = 0.0f;
#pragma unroll
  for (int w = 0; w < WORLD; ++w) {
    // Share w's columns of the tile; the last share is cut at the row's end.
    const int share = max(0, min(slice, size_n - w * slice));
    const int cols = min(share, lo + TILE_N) - lo;
    if (cols < kPackElems) continue;
    const int last = cols / kPackElems - 1;
    // The sum rank w sent: in this rank's inbox, at w's slot.
    const char* const source =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, self) +
        from_region +
        (int64_t{k} * stride_m + int64_t{w} * stride_slot * stride_n) *
            int64_t{sizeof(DTYPE)};
    const int64_t column = int64_t{w} * slice + lo;
    [[maybe_unused]] const char* const residual = reinterpret_cast<const char*>(
        residual_ptr + int64_t{row} * residual_stride_m +
        column * residual_stride_n);
    char* const to = reinterpret_cast<char*>(
        output_ptr + int64_t{row} * output_stride_m + column * output_stride_n);
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      // A pack past the tile reads the tile's last: it goes nowhere.
      uint32_t offset =
          static_cast<uint32_t>(n < last ? n : last) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1))) W*)(source + offset);
      DTYPE got[kPackElems];
      __builtin_memcpy(got, &raw, sizeof(V));
      DTYPE res[kPackElems];
      if constexpr (RESIDUAL) {
        const W raw_res =
            *(const __attribute__((address_space(1))) W*)(residual + offset);
        __builtin_memcpy(res, &raw_res, sizeof(V));
      }
      DTYPE added[kPackElems];
      float pack_squares = 0.0f;
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float v = static_cast<float>(got[j]);
        if constexpr (RESIDUAL) v += static_cast<float>(res[j]);
        added[j] = static_cast<DTYPE>(v);
        // The stored value's square: the norm is of the row as stored.
        const float a = static_cast<float>(added[j]);
        pack_squares = fmaf(a, a, pack_squares);
      }
      if (n > last) continue;
      squares += pack_squares;
      W raw_added;
      __builtin_memcpy(&raw_added, added, sizeof(V));
      *(__attribute__((address_space(1))) W*)(to + offset) = raw_added;
    }
  }
  return squares;
}

// simple_pull's tile: rank w's sum is in rank w's own inbox, at its own slot.
template <bool RESIDUAL, typename DTYPE, int WORLD, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE float recv_reduce_copy_simple_pull(
    ProtocolBuffers& protocol_buffers, int k, int row, int lo, int slice,
    int size_n, const DTYPE* residual_ptr, int64_t residual_stride_m,
    int64_t residual_stride_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n) {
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
       output_stride_n != 1 || (RESIDUAL && residual_stride_n != 1)))
    internal::check_failed();
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  // The block's own region (REGIONS): the sums are in the step's bank, the
  // step the sync before this left.
  const int64_t from_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  float squares = 0.0f;
#pragma unroll
  for (int w = 0; w < WORLD; ++w) {
    // Share w's columns of the tile; the last share is cut at the row's end.
    const int share = max(0, min(slice, size_n - w * slice));
    const int cols = min(share, lo + TILE_N) - lo;
    if (cols < kPackElems) continue;
    const int last = cols / kPackElems - 1;
    // The sum rank w holds for every rank: in w's own inbox, at w's slot.
    const char* const source =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, w) +
        from_region +
        (int64_t{k} * stride_m + int64_t{w} * stride_slot * stride_n) *
            int64_t{sizeof(DTYPE)};
    const int64_t column = int64_t{w} * slice + lo;
    [[maybe_unused]] const char* const residual = reinterpret_cast<const char*>(
        residual_ptr + int64_t{row} * residual_stride_m +
        column * residual_stride_n);
    char* const to = reinterpret_cast<char*>(
        output_ptr + int64_t{row} * output_stride_m + column * output_stride_n);
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid + p * BLOCK_X;
      // A pack past the tile reads the tile's last: it goes nowhere.
      uint32_t offset =
          static_cast<uint32_t>(n < last ? n : last) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1))) W*)(source + offset);
      DTYPE got[kPackElems];
      __builtin_memcpy(got, &raw, sizeof(V));
      DTYPE res[kPackElems];
      if constexpr (RESIDUAL) {
        const W raw_res =
            *(const __attribute__((address_space(1))) W*)(residual + offset);
        __builtin_memcpy(res, &raw_res, sizeof(V));
      }
      DTYPE added[kPackElems];
      float pack_squares = 0.0f;
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float v = static_cast<float>(got[j]);
        if constexpr (RESIDUAL) v += static_cast<float>(res[j]);
        added[j] = static_cast<DTYPE>(v);
        // The stored value's square: the norm is of the row as stored.
        const float a = static_cast<float>(added[j]);
        pack_squares = fmaf(a, a, pack_squares);
      }
      if (n > last) continue;
      squares += pack_squares;
      W raw_added;
      __builtin_memcpy(&raw_added, added, sizeof(V));
      *(__attribute__((address_space(1))) W*)(to + offset) = raw_added;
    }
  }
  return squares;
}

}  // namespace internal

// A fused two-shot's last phase, a tile of it, after the sync the sums were
// sent before: every rank's sum of its share of the tile read, the residual's
// tile added (RESIDUAL), the result stored to output_ptr, and this thread's
// part of the stored values' squares returned. It only picks PROTOCOL's
// function.
template <Protocol PROTOCOL, bool RESIDUAL, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE float recv_reduce_copy(ProtocolBuffers& protocol_buffers, int k,
                               int row, int lo, int slice, int size_n,
                               const DTYPE* residual_ptr,
                               int64_t residual_stride_m,
                               int64_t residual_stride_n, DTYPE* output_ptr,
                               int64_t output_stride_m,
                               int64_t output_stride_n) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "a two-shot tile is simple_push's or simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    return internal::recv_reduce_copy_simple_push<RESIDUAL, DTYPE, WORLD,
                                                  TILE_N, BLOCK_X, BLOCK_Y,
                                                  WAVE_SIZE, PACK_BYTES>(
        protocol_buffers, k, row, lo, slice, size_n, residual_ptr,
        residual_stride_m, residual_stride_n, output_ptr, output_stride_m,
        output_stride_n);
  else
    return internal::recv_reduce_copy_simple_pull<RESIDUAL, DTYPE, WORLD,
                                                  TILE_N, BLOCK_X, BLOCK_Y,
                                                  WAVE_SIZE, PACK_BYTES>(
        protocol_buffers, k, row, lo, slice, size_n, residual_ptr,
        residual_stride_m, residual_stride_n, output_ptr, output_stride_m,
        output_stride_n);
}

}  // namespace hip_custom_communicator
