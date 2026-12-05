#pragma once

// All-reduce fused with RMSNorm, with or without a residual add.

#include "common/dequantize.cuh"
#include "common/load.cuh"
#include "common/quantize.cuh"
#include "common/recv.cuh"
#include "common/recv_reduce_send.cuh"
#include "common/reduce.cuh"
#include "common/send.cuh"
#include "common/store.cuh"
#include "common/types.cuh"
#include "rms_normalize.cuh"

namespace hip_custom_communicator {

enum class AllReduceAddRmsNormKernelAlgorithm { one_shot, two_shot };

template <bool RESIDUAL, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          typename DTYPE, typename WEIGHT_DTYPE, int ROWS, int K, int P>
DINLINE void all_reduce_add_rms_norm_rows(
    int offs_m, const DTYPE (&sum)[ROWS][K][P],
    const WEIGHT_DTYPE (&w)[1][K][P], int input_size_m, int input_size_n,
    const DTYPE* residual_ptr, int64_t residual_stride_m,
    int64_t residual_stride_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n, DTYPE* residual_output_ptr,
    int64_t residual_output_stride_m, int64_t residual_output_stride_n,
    float eps) {
  const int m = input_size_m, n = input_size_n;
  const float inv_hidden = 1.0f / static_cast<float>(n);
  DTYPE res[ROWS][K][P];
  if constexpr (RESIDUAL)
    load<1, ROWS, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        residual_ptr, 0, 0, residual_stride_m, residual_stride_n, 1, m, n, m, n,
        res, offs_m, 0, 1);
  float s[ROWS][K][P];
  DTYPE added[ROWS][K][P];
#pragma unroll
  for (int i = 0; i < ROWS; ++i)
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j) {
        s[i][k][j] = static_cast<float>(sum[i][k][j]);
        if constexpr (RESIDUAL) s[i][k][j] += static_cast<float>(res[i][k][j]);
        added[i][k][j] = static_cast<DTYPE>(s[i][k][j]);
      }
  if constexpr (RESIDUAL)
    store<1, ROWS, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        added, residual_output_ptr, 0, 0, residual_output_stride_m,
        residual_output_stride_n, 1, m, n, m, n, offs_m, 0, 1);
  float scale[ROWS];
  DTYPE normed[ROWS][K][P];
  rms_normalize<BLOCK_X, BLOCK_Y, WAVE_SIZE>(s, scale, w, normed, eps,
                                             inv_hidden, n, 0, NormPart::row,
                                             true, Layout::tile);
  store<1, ROWS, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
      normed, output_ptr, 0, 0, output_stride_m, output_stride_n, 1, m, n, m, n,
      offs_m, 0, 1);
}

template <bool RESIDUAL, typename DTYPE, typename WEIGHT_DTYPE, int TILE_M,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          bool CHUNKED>
DINLINE void all_reduce_add_rms_norm_rows(
    int offs_m, const DTYPE* input_ptr, int64_t input_stride_m,
    int64_t input_stride_n, int input_size_m, int input_size_n,
    const DTYPE* residual_ptr, int64_t residual_stride_m,
    int64_t residual_stride_n, const WEIGHT_DTYPE* weight_ptr,
    int64_t weight_stride_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n, DTYPE* residual_output_ptr,
    int64_t residual_output_stride_m, int64_t residual_output_stride_n,
    float eps) {
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;

  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  constexpr int kSpan = kPacks * kPackElems * BLOCK_X;
  const int m = input_size_m, n = input_size_n;
  const float inv_hidden = 1.0f / static_cast<float>(n);
  if constexpr (CHUNKED) {
    float scale[TILE_M];
    for (int i = 0; i < TILE_M; ++i) scale[i] = 0.0f;
    for (int c = 0; c < n; c += kSpan) {
      DTYPE x[TILE_M][kPacks][kPackElems], res[TILE_M][kPacks][kPackElems];
      load<1, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
          input_ptr, 0, 0, input_stride_m, input_stride_n, 1, m, n, m, n, x,
          offs_m, c, 1);
      if constexpr (RESIDUAL)
        load<1, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
            residual_ptr, 0, 0, residual_stride_m, residual_stride_n, 1, m, n,
            m, n, res, offs_m, c, 1);
      float s[TILE_M][kPacks][kPackElems];
#pragma unroll
      for (int i = 0; i < TILE_M; ++i)
#pragma unroll
        for (int k = 0; k < kPacks; ++k)
#pragma unroll
          for (int j = 0; j < kPackElems; ++j) {
            s[i][k][j] = static_cast<float>(x[i][k][j]);
            if constexpr (RESIDUAL)
              s[i][k][j] += static_cast<float>(res[i][k][j]);
          }
      WEIGHT_DTYPE unused_w[1][kPacks][kPackElems];
      DTYPE unused_out[TILE_M][kPacks][kPackElems];
      rms_normalize<BLOCK_X, BLOCK_Y, WAVE_SIZE>(
          s, scale, unused_w, unused_out, eps, inv_hidden, n, c, NormPart::wide,
          true, Layout::tile);
    }

    for (int c = 0; c < n; c += kSpan) {
      DTYPE x[TILE_M][kPacks][kPackElems], res[TILE_M][kPacks][kPackElems];
      load<1, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
          input_ptr, 0, 0, input_stride_m, input_stride_n, 1, m, n, m, n, x,
          offs_m, c, 1);
      if constexpr (RESIDUAL)
        load<1, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
            residual_ptr, 0, 0, residual_stride_m, residual_stride_n, 1, m, n,
            m, n, res, offs_m, c, 1);
      float s[TILE_M][kPacks][kPackElems];
      DTYPE added[TILE_M][kPacks][kPackElems];
#pragma unroll
      for (int i = 0; i < TILE_M; ++i)
#pragma unroll
        for (int k = 0; k < kPacks; ++k)
#pragma unroll
          for (int j = 0; j < kPackElems; ++j) {
            s[i][k][j] = static_cast<float>(x[i][k][j]);
            if constexpr (RESIDUAL)
              s[i][k][j] += static_cast<float>(res[i][k][j]);
            added[i][k][j] = static_cast<DTYPE>(s[i][k][j]);
          }
      if constexpr (RESIDUAL)
        store<1, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
            added, residual_output_ptr, 0, 0, residual_output_stride_m,
            residual_output_stride_n, 1, m, n, m, n, offs_m, c, 1);
      WEIGHT_DTYPE w[1][kPacks][kPackElems];
      load<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
          weight_ptr, 0, 0, 0, weight_stride_n, 1, 1, n, 1, n, w, 0, c, 1);
      DTYPE normed[TILE_M][kPacks][kPackElems];
      rms_normalize<BLOCK_X, BLOCK_Y, WAVE_SIZE>(
          s, scale, w, normed, eps, inv_hidden, n, c, NormPart::apply, true,
          Layout::tile);
      store<1, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
          normed, output_ptr, 0, 0, output_stride_m, output_stride_n, 1, m, n,
          m, n, offs_m, c, 1);
    }
  } else {
    DTYPE x[TILE_M][kPacks][kPackElems];
    load<1, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        input_ptr, 0, 0, input_stride_m, input_stride_n, 1, m, n, m, n, x,
        offs_m, 0, 1);
    WEIGHT_DTYPE w[1][kPacks][kPackElems];
    load<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        weight_ptr, 0, 0, 0, weight_stride_n, 1, 1, n, 1, n, w, 0, 0, 1);
    all_reduce_add_rms_norm_rows<RESIDUAL, BLOCK_X, BLOCK_Y, WAVE_SIZE>(
        offs_m, x, w, m, n, residual_ptr, residual_stride_m, residual_stride_n,
        output_ptr, output_stride_m, output_stride_n, residual_output_ptr,
        residual_output_stride_m, residual_output_stride_n, eps);
  }
}

template <Protocol PROTOCOL, bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL>
DINLINE void all_reduce_add_rms_norm_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, ProtocolBuffers& protocol_buffers,
    float eps) {
  // A phase a call of each primitive, a rows walk (block b takes rows b, b +
  // grid, ..., so a row is whole in the block that took it): the block's tiles
  // to every rank (send_all, which posts), every rank's copy of each summed and
  // stored into the output (recv_reduce_copy, which waits and advances the
  // step); then each row whose last tile the phase had, normalized from the
  // output (a tile at a time when CHUNKED). A phase is as many tiles as a
  // chunk has rows (a tile a row, ProtocolBuffers' inbox_size_m).
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "the Simple protocols' fused one-shot is exact, a row a tile");
  constexpr int kPackElems =
      kTilePackElems<PROTOCOL, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  const int m = input_size_m, n = input_size_n;
  const int tiles_n = (n + kTileN - 1) / kTileN;
  const int tiles = rows_walk_tiles(m, tiles_n);
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;
  for (int first = blockIdx.x; first < tiles; first += per_phase * grid) {
    next::send_all<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X, BLOCK_Y,
                   WAVE_SIZE, PACK_BYTES, Walk::rows>(
        input_ptr, input_stride_m, input_stride_n, m, n, protocol_buffers,
        first, tiles);
    next::recv_reduce_copy<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X,
                           BLOCK_Y, WAVE_SIZE, PACK_BYTES, Walk::rows>(
        output_ptr, output_stride_m, output_stride_n, m, n, protocol_buffers,
        first, tiles);
    for (int tile = first, k = 0; k < per_phase && tile < tiles;
         tile += grid, ++k) {
      const int2 at = rows_walk_at(tile, tiles_n);
      if (at.y != tiles_n - 1) continue;
      // The row's sums are in the output, each tile stored by its threads.
      __syncthreads();
      all_reduce_add_rms_norm_rows<RESIDUAL, DTYPE, WEIGHT_DTYPE, 1, TILE_N,
                                   BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                   CHUNKED>(
          at.x, output_ptr, output_stride_m, output_stride_n, m, n,
          residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
          weight_stride_n, output_ptr, output_stride_m, output_stride_n,
          residual_output_ptr, residual_output_stride_m,
          residual_output_stride_n, eps);
    }
  }
}

template <Protocol PROTOCOL, bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL>
DINLINE void all_reduce_add_rms_norm_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, ProtocolBuffers& protocol_buffers,
    float eps) {
  // A row's columns are WORLD shares, share w rank w's. Two phases, each a
  // sync: the reduce-scatter (share w's tiles to rank w, this rank's from
  // every rank, summed) and the all-gather (the sums to every rank, share w's
  // tiles from rank w). Each lane group talks to one
  // peer, w. The gathered row is stored and
  // normalized there, a tile at a time.
  // INT4: a share is whole groups, and a lane holds a group a
  // round; the parts go quantized, are summed in float from their
  // dequantized values, and the sum goes quantized again.
  static_assert(TILE_M == 1,
                "the Simple protocols' fused two-shot is a row a tile");
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  static_assert(!QUANTIZE_INT4 || kPackElems * kInt4GroupPacks == kInt4Group,
                "a group is kInt4GroupPacks packs");
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN =
      QUANTIZE_INT4 ? kLanes * kInt4Group
                    : (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  const int m = input_size_m, n = input_size_n;
  const int units =
      QUANTIZE_INT4 ? static_cast<int>(int4_groups(n)) : n / kPackElems;
  const int slice = (units + WORLD - 1) / WORLD * kUnit;
  const int tiles_a_row = (slice + kTileN - 1) / kTileN;
  // A phase a call of each primitive, a rows walk (block b takes rows b, b +
  // grid, ..., a row's tiles of each share in order): the block's tiles to
  // their ranks (send, which posts), each tile's parts summed and the sum to
  // every rank (recv_reduce_send, which waits, then posts), each tile's sums
  // stored into the output (recv, which waits); then each row whose last
  // tile the phase had, normalized from the output.
  const int tiles = rows_walk_tiles(m, tiles_a_row);
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;
  for (int first = blockIdx.x; first < tiles; first += per_phase * grid) {
    next::send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
               WAVE_SIZE, PACK_BYTES, false, TAIL, false, Walk::rows>(
        input_ptr, input_stride_m, input_stride_n, m, n, protocol_buffers,
        first, tiles, slice);
    next::recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N,
                           BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, false, TAIL,
                           false, Walk::rows>(m, n, protocol_buffers, first,
                                              tiles, slice);
    next::recv<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
               WAVE_SIZE, PACK_BYTES, false, TAIL, Walk::rows>(
        output_ptr, output_stride_m, output_stride_n, m, n, protocol_buffers,
        first, tiles, slice);
    for (int tile = first, k = 0; k < per_phase && tile < tiles;
         tile += grid, ++k) {
      const int2 at = rows_walk_at(tile, tiles_a_row);
      if (at.y != tiles_a_row - 1) continue;
      // The row is in the output, each share stored by its lane group.
      __syncthreads();
      all_reduce_add_rms_norm_rows<RESIDUAL, DTYPE, WEIGHT_DTYPE, 1, TILE_N,
                                   BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                   CHUNKED>(
          at.x, output_ptr, output_stride_m, output_stride_n, m, n,
          residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
          weight_stride_n, output_ptr, output_stride_m, output_stride_n,
          residual_output_ptr, residual_output_stride_m,
          residual_output_stride_n, eps);
    }
  }
}

template <AllReduceAddRmsNormKernelAlgorithm ALGORITHM, Protocol PROTOCOL,
          bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, int WAVES_PER_EU,
          bool CHUNKED, bool TAIL>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y, WAVES_PER_EU)
    all_reduce_add_rms_norm(
        const DTYPE* __restrict__ input_ptr, int64_t input_stride_m,
        int64_t input_stride_n, int input_size_m, int input_size_n,
        const DTYPE* residual_ptr, int64_t residual_stride_m,
        int64_t residual_stride_n, int residual_size_m, int residual_size_n,
        const WEIGHT_DTYPE* __restrict__ weight_ptr, int64_t weight_stride_n,
        int weight_size_n, DTYPE* output_ptr, int64_t output_stride_m,
        int64_t output_stride_n, int output_size_m, int output_size_n,
        DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
        int64_t residual_output_stride_n, int residual_output_size_m,
        int residual_output_size_n, ProtocolBuffers protocol_buffers,
        float eps) {
  // The fused kernels are the Simple protocols' (a phase's wait and post):
  // simple_push or simple_pull.
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the fused add_rms_norm is simple_push or simple_pull");
  if constexpr (ALGORITHM == AllReduceAddRmsNormKernelAlgorithm::one_shot)
    all_reduce_add_rms_norm_one_shot<
        PROTOCOL, RESIDUAL, QUANTIZE_INT4, DTYPE, WEIGHT_DTYPE, WORLD, TILE_M,
        TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CHUNKED, TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, output_ptr, output_stride_m, output_stride_n,
        residual_output_ptr, residual_output_stride_m, residual_output_stride_n,
        protocol_buffers, eps);
  else if constexpr (ALGORITHM == AllReduceAddRmsNormKernelAlgorithm::two_shot)
    all_reduce_add_rms_norm_two_shot<
        PROTOCOL, RESIDUAL, QUANTIZE_INT4, DTYPE, WEIGHT_DTYPE, WORLD, TILE_M,
        TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CHUNKED, TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, output_ptr, output_stride_m, output_stride_n,
        residual_output_ptr, residual_output_stride_m, residual_output_stride_n,
        protocol_buffers, eps);
}

}  // namespace hip_custom_communicator
