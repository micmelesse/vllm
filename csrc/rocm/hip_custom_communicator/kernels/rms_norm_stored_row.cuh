#pragma once

// RMSNorm of a row from where it is stored, its squares already summed.

#include "common/load.cuh"
#include "common/reduce.cuh"
#include "common/store.cuh"
#include "common/common.cuh"
#include "common/types.cuh"
#include "rms_normalize.cuh"

namespace hip_custom_communicator {

// A row normalized from where it is stored: its squares are in the block's
// threads (each its part), so the scale is one reduce; then the row read a
// tile at a time, normalized and stored to the output.
template <typename DTYPE, typename WEIGHT_DTYPE, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void rms_norm_stored_row(
    int offs_m, float squares, const DTYPE* input_ptr, int64_t input_stride_m,
    int64_t input_stride_n, int input_size_m, int input_size_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n, float eps) {
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  constexpr int kSpan = kPacks * kPackElems * BLOCK_X;
  const int m = input_size_m, n = input_size_n;
  const float inv_hidden = 1.0f / static_cast<float>(n);
  float total[1][1] = {{squares}};
  reduce<1, BLOCK_X, WAVE_SIZE, ReduceAxis::all>(total, total);
  float scale[1] = {rsqrtf(total[0][0] * inv_hidden + eps)};
  for (int c = 0; c < n; c += kSpan) {
    DTYPE stored[1][kPacks][kPackElems];
    load<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        input_ptr, 0, 0, input_stride_m, input_stride_n, 1, m, n, m, n, stored,
        offs_m, c, 1);
    WEIGHT_DTYPE w[1][kPacks][kPackElems];
    load<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        weight_ptr, 0, 0, 0, weight_stride_n, 1, 1, n, 1, n, w, 0, c, 1);
    float value[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        value[0][p][j] = static_cast<float>(stored[0][p][j]);
    DTYPE normed[1][kPacks][kPackElems];
    rms_normalize<BLOCK_X, BLOCK_Y, WAVE_SIZE>(
        value, scale, w, normed, eps, inv_hidden, n, c, NormPart::apply, true,
        Layout::tile);
    store<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        normed, output_ptr, 0, 0, output_stride_m, output_stride_n, 1, m, n, m,
        n, offs_m, c, 1);
  }
}

}  // namespace hip_custom_communicator
