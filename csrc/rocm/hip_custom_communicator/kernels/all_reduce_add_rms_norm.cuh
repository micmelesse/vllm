#pragma once

// All-reduce fused with RMSNorm, with or without a residual add.

#include "common/common.cuh"
#include "common/load.cuh"
#include "common/store.cuh"
#include "common/types.cuh"
#include "primitives/recv_copy.cuh"
#include "primitives/recv_reduce_add_rms_norm_copy.cuh"
#include "primitives/recv_reduce_copy.cuh"
#include "primitives/recv_reduce_send.cuh"
#include "primitives/send.cuh"
#include "primitives/send_all.cuh"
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
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "the Simple protocols' fused one-shot is exact, a row a tile");
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  const int m = input_size_m, n = input_size_n;
  // THE CHUNKING. The block takes a band of whole rows, block b the b-th, so
  // a row's norm is its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
  if constexpr (!CHUNKED) {
    // A row is one range, whole in the block's registers: the row to every
    // rank (send_all), then every rank's copy of it summed, the residual
    // added and the norm taken there, the output written
    // (recv_reduce_add_rms_norm_copy). The ranks meet only inside the two.
    for (int row = row0; row < row1; ++row) {
      send_all<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X, BLOCK_Y,
               WAVE_SIZE, PACK_BYTES>(input_ptr, input_stride_m, input_stride_n,
                                      m, n, protocol_buffers, row * n, n);
      recv_reduce_add_rms_norm_copy<PROTOCOL, RESIDUAL, false, DTYPE,
                                    WEIGHT_DTYPE, WORLD, 1, TILE_N, BLOCK_X,
                                    BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
          output_ptr, output_stride_m, output_stride_n, m, n, residual_ptr,
          residual_stride_m, residual_stride_n, weight_ptr, weight_stride_n,
          residual_output_ptr, residual_output_stride_m,
          residual_output_stride_n, eps, protocol_buffers, row * n, n);
    }
  } else {
    // A row wider than the block's registers: a step carries as many elements
    // as the block's inbox slot holds; each range to every rank (send_all),
    // every rank's copy of it summed and stored (recv_reduce_copy); then each
    // row's norm from the stored sums.
    const int range = protocol_buffers.inbox_size_m * kTileN;
    for (int offset = row0 * n; offset < row1 * n; offset += range) {
      const int count = min(range, row1 * n - offset);
      send_all<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X, BLOCK_Y,
               WAVE_SIZE, PACK_BYTES>(input_ptr, input_stride_m, input_stride_n,
                                      m, n, protocol_buffers, offset, count);
      recv_reduce_copy<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X,
                       BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
          output_ptr, output_stride_m, output_stride_n, m, n, protocol_buffers,
          offset, count);
    }
    __syncthreads();
    for (int row = row0; row < row1; ++row)
      all_reduce_add_rms_norm_rows<RESIDUAL, DTYPE, WEIGHT_DTYPE, 1, TILE_N,
                                   BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                   CHUNKED>(
          row, output_ptr, output_stride_m, output_stride_n, m, n, residual_ptr,
          residual_stride_m, residual_stride_n, weight_ptr, weight_stride_n,
          output_ptr, output_stride_m, output_stride_n, residual_output_ptr,
          residual_output_stride_m, residual_output_stride_n, eps);
  }
}

template <Protocol PROTOCOL, bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL,
          bool ZERO_COPY>
DINLINE void all_reduce_add_rms_norm_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, ProtocolBuffers& protocol_buffers,
    float eps) {
  static_assert(TILE_M == 1,
                "the Simple protocols' fused two-shot is a row a tile");
  static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                "an INT4 part is quantized on the send, so it is not the "
                "source");
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  // What a group of threads moves a trip: a rank's share of a row's tile.
  constexpr int kShareN = (TILE_N + WORLD - 1) / WORLD;
  constexpr int kTileN =
      QUANTIZE_INT4 ? BLOCK_X / WORLD * kInt4Group
                    : (kShareN + kPackElems - 1) / kPackElems * kPackElems;
  // The registered input is read in place by simple_pull's primitives only;
  // simple_push copies its parts into the inbox.
  constexpr bool kZeroCopy = ZERO_COPY && PROTOCOL == Protocol::simple_pull;
  const int m = input_size_m, n = input_size_n;
  // THE CHUNKING. The block takes a band of whole rows, block b the b-th, so
  // a row's norm is its block's. A step carries one part a peer, as many
  // elements as the block's inbox slot holds: whole rows a range where a
  // row's parts fit a step, else a piece of a row.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
  const int step = WORLD * protocol_buffers.inbox_size_m * kTileN;
  const int range = step >= n ? step / n * n : step;
  // Each range: every rank its part (send), the parts that came summed and
  // the sum to every rank (recv_reduce_send), the sums stored (recv_copy).
  // The ranks meet only inside the three. Then each row's norm, from the
  // stored sums.
  for (int offset = row0 * n; offset < row1 * n; offset += range) {
    const int count = min(range, row1 * n - offset);
    send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X, BLOCK_Y,
         WAVE_SIZE, PACK_BYTES, false, TAIL, kZeroCopy>(
        input_ptr, input_stride_m, input_stride_n, m, n, protocol_buffers,
        offset, count);
    recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X,
                     BLOCK_Y, WAVE_SIZE, PACK_BYTES, false, TAIL, kZeroCopy>(
        m, n, protocol_buffers, offset, count);
    recv_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X, BLOCK_Y,
              WAVE_SIZE, PACK_BYTES, false, TAIL>(
        output_ptr, output_stride_m, output_stride_n, m, n, protocol_buffers,
        offset, count);
  }
  // The rows are in the output, each part stored by its group of threads.
  __syncthreads();
  for (int row = row0; row < row1; ++row)
    all_reduce_add_rms_norm_rows<RESIDUAL, DTYPE, WEIGHT_DTYPE, 1, TILE_N,
                                 BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                 CHUNKED>(
        row, output_ptr, output_stride_m, output_stride_n, m, n, residual_ptr,
        residual_stride_m, residual_stride_n, weight_ptr, weight_stride_n,
        output_ptr, output_stride_m, output_stride_n, residual_output_ptr,
        residual_output_stride_m, residual_output_stride_n, eps);
}

template <AllReduceAddRmsNormKernelAlgorithm ALGORITHM, Protocol PROTOCOL,
          bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, int WAVES_PER_EU,
          bool CHUNKED, bool TAIL, bool ZERO_COPY>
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
  // Every stage's sends and recvs meet at a sync between them (sync.cuh),
  // which a Simple protocol needs: simple_push or simple_pull.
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
    all_reduce_add_rms_norm_two_shot<PROTOCOL, RESIDUAL, QUANTIZE_INT4, DTYPE,
                                     WEIGHT_DTYPE, WORLD, TILE_M, TILE_N,
                                     BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                     CHUNKED, TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, output_ptr, output_stride_m, output_stride_n,
        residual_output_ptr, residual_output_stride_m, residual_output_stride_n,
        protocol_buffers, eps);
}

}  // namespace hip_custom_communicator
