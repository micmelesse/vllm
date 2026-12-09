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
#include "common/sync.cuh"
#include "common/common.cuh"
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
  // One phase: this rank's tiles to every rank, a sync, every rank's from
  // each, summed and normalized.
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "the Simple protocols' fused one-shot is exact, a row a tile");
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  constexpr int kSpan = kPacks * kPackElems * BLOCK_X;
  const int m = input_size_m, n = input_size_n;
  WEIGHT_DTYPE w[1][kPacks][kPackElems];
  if constexpr (!CHUNKED)
    load<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        weight_ptr, 0, 0, 0, weight_stride_n, 1, 1, n, 1, n, w, 0, 0, 1);
  // A phase at a time (a chunk's rows of tiles, a tile a row): each of its
  // tiles to every rank (the k-th its k), a sync, then every rank's copy of
  // each, summed.
  const int spans = (n + kSpan - 1) / kSpan;
  const int stride_m = static_cast<int>(gridDim.x) * TILE_M;
  const int first_m = static_cast<int>(blockIdx.x) * TILE_M;
  const int tiles =
      first_m < m ? (m - first_m + stride_m - 1) / stride_m * spans : 0;
  const int per_phase = protocol_buffers.inbox_size_m;
  for (int first = 0; first < tiles; first += per_phase) {
    const int last = min(tiles, first + per_phase);
    for (int q = first, k = 0; q < last; ++q, ++k) {
      const int row = first_m + q / spans * stride_m, c = q % spans * kSpan;
      DTYPE mine[TILE_M][kPacks][kPackElems];
      load<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
          input_ptr, 0, 0, input_stride_m, input_stride_n, 1, m, n, m, n, mine,
          row, c, 1);
      send<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
           Layout::tile>(mine, protocol_buffers, 0, WORLD, 1, min(kSpan, n - c),
                         int64_t{row} * n + c, k);
    }
    sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
    for (int q = first, k = 0; q < last; ++q, ++k) {
      const int row = first_m + q / spans * stride_m, c = q % spans * kSpan;
      DTYPE copies[WORLD][TILE_M][kPacks][kPackElems];
      recv<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
           Layout::tile>(protocol_buffers, 0, 1, min(kSpan, n - c),
                         int64_t{row} * n + c, k, copies);
      DTYPE sum[TILE_M][kPacks][kPackElems];
#pragma unroll
      for (int i = 0; i < TILE_M; ++i)
#pragma unroll
        for (int p = 0; p < kPacks; ++p)
#pragma unroll
          for (int j = 0; j < kPackElems; ++j) {
            float acc = static_cast<float>(copies[0][i][p][j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r)
              acc += static_cast<float>(copies[r][i][p][j]);
            sum[i][p][j] = static_cast<DTYPE>(acc);
          }

      if constexpr (CHUNKED)
        store<1, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
            sum, output_ptr, 0, 0, output_stride_m, output_stride_n, 1, m, n, m,
            n, row, c, 1);
      else
        all_reduce_add_rms_norm_rows<RESIDUAL, BLOCK_X, BLOCK_Y, WAVE_SIZE>(
            row, sum, w, m, n, residual_ptr, residual_stride_m,
            residual_stride_n, output_ptr, output_stride_m, output_stride_n,
            residual_output_ptr, residual_output_stride_m,
            residual_output_stride_n, eps);
      if constexpr (CHUNKED)
        if (q % spans == spans - 1)
          all_reduce_add_rms_norm_rows<RESIDUAL, DTYPE, WEIGHT_DTYPE, TILE_M,
                                       TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                       PACK_BYTES, CHUNKED>(
              row, output_ptr, output_stride_m, output_stride_n, m, n,
              residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
              weight_stride_n, output_ptr, output_stride_m, output_stride_n,
              residual_output_ptr, residual_output_stride_m,
              residual_output_stride_n, eps);
    }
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
    int rank, float eps) {
  // A row's columns are WORLD shares, share w rank w's. Two phases, each a
  // sync: the reduce-scatter (share w's tiles to rank w, this rank's from
  // every rank, summed) and the all-gather (the sums to every rank, share w's
  // tiles from rank w). Each lane group talks to one
  // peer, w. An exact row's residual is added as each gathered tile
  // arrives and the row is normalized from what was stored; an INT4 row is
  // stored and then added and normalized, a tile at a time.
  // INT4: a share is whole groups, and a lane holds a group a
  // round; the parts go quantized, are summed in float from their
  // dequantized values, and the sum goes quantized again.
  static_assert(TILE_M == 1,
                "the Simple protocols' fused two-shot is a row a tile");
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  static_assert(!QUANTIZE_INT4 || kPackElems * kInt4GroupPacks == kInt4Group,
                "a group is kInt4GroupPacks packs");
  // ZERO_COPY: the first shot's parts are read where they are, each
  // writer's registered input (a captured launch's), so nothing is sent
  // for it; the sum still goes by PROTOCOL.
  static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                "an INT4 part is quantized on the send, so it is not the "
                "source");
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  // TILE_N is a row's tile; a rank's share of it is a WORLD-th, and a lane
  // group holds that share's tile, not the row's.
  constexpr int kShareN = (TILE_N + WORLD - 1) / WORLD;
  constexpr int kTileN =
      QUANTIZE_INT4 ? kLanes * kInt4Group
                    : (kShareN + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  const int m = input_size_m, n = input_size_n;
  const int units =
      QUANTIZE_INT4 ? static_cast<int>(int4_groups(n)) : n / kPackElems;
  const int slice = (units + WORLD - 1) / WORLD * kUnit;
  // The INT4 payload's scales follow every slot's and row's values.
  const int w = (rank + static_cast<int>(threadIdx.x) / kLanes) % WORLD;
  // A share is slice long, the last one cut at the row's end.
  const int share_w = max(0, min(slice, n - w * slice));
  const int share_me = max(0, min(slice, n - rank * slice));
  // A phase at a time (a chunk's rows of tiles, a tile a row): each of its
  // tiles (the k-th its k) through the reduce-scatter, a sync, the sums through
  // the all-gather, a sync, then each stored, a row normalized at its last
  // tile.
  const int tiles_a_row = (slice + kTileN - 1) / kTileN;
  const int first_m = static_cast<int>(blockIdx.x);
  const int stride_m = static_cast<int>(gridDim.x);
  const int tiles =
      first_m < m ? (m - first_m + stride_m - 1) / stride_m * tiles_a_row : 0;
  const int per_phase = protocol_buffers.inbox_size_m;
  // An exact row's squares, this thread's part, summed as its tiles arrive.
  float row_squares = 0.0f;
  for (int first = 0; first < tiles; first += per_phase) {
    const int last = min(tiles, first + per_phase);
    if constexpr (!ZERO_COPY)
      for (int q = first, k = 0; q < last; ++q, ++k) {
        const int row = first_m + q / tiles_a_row * stride_m;
        const int lo = q % tiles_a_row * kTileN;
        const int end_w = min(share_w, lo + kTileN);
        if constexpr (QUANTIZE_INT4) {
          DTYPE part[1][kInt4GroupPacks][kPackElems] = {};
          if (end_w > lo)
            load<WORLD, WORLD, BLOCK_X, WAVE_SIZE, false, Layout::group_flat,
                 TAIL>(input_ptr, w, slice, input_stride_m, input_stride_n,
                       WORLD, m, n, m, end_w, part, row, lo, 1);
          send<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
               Layout::group_run, TAIL>(part, protocol_buffers, w, 1, 1,
                                        max(end_w - lo, 0),
                                        int64_t{row} * n + w * slice + lo, k);
        } else {
          DTYPE part[1][kPacks][kPackElems] = {};
          if (end_w > lo)
            load<WORLD, 1, BLOCK_X, WAVE_SIZE, false, Layout::flat>(
                input_ptr, w, slice, input_stride_m, input_stride_n, WORLD, m,
                n, m, end_w, part, row, lo, 1);
          send<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
               Layout::run>(part, protocol_buffers, w, 1, 1, max(end_w - lo, 0),
                            int64_t{row} * n + w * slice + lo, k);
        }
      }
    sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL, ZERO_COPY>(
        protocol_buffers);
    if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
      // Each tile summed by one lane group, every rank's part of it in each
      // thread, summed in registers, quantized once and sent to every rank:
      // lane group g takes the phase's tiles g, g + WORLD, ..., so no shared
      // memory is needed and a sum is quantized once, not once a lane group.
      const int g = static_cast<int>(threadIdx.x) / kLanes;
      for (int q0 = first; q0 < last; q0 += WORLD) {
        const int q = q0 + g, k = q - first;
        if (q >= last) continue;
        const int row = first_m + q / tiles_a_row * stride_m;
        const int lo = q % tiles_a_row * kTileN;
        const int end_me = min(share_me, lo + kTileN);
        // A recv reads at least a group, past the end when the share is
        // empty here: those values go nowhere.
        const int read_me = max(end_me - lo, kInt4Group);
        uint32_t got[WORLD][1][kInt4GroupPacks][2];
#pragma unroll
        for (int i = 0; i < WORLD; ++i)
          recv<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
               Layout::group_run, TAIL>(
              protocol_buffers, (rank + i) % WORLD, 1, read_me,
              int64_t{row} * n + rank * slice + lo, k,
              reinterpret_cast<uint32_t (&)[1][1][kInt4GroupPacks][2]>(got[i]));
        float sum[1][kInt4GroupPacks][kPackElems];
        dequantize<DTYPE>(got, sum);
        uint32_t payload[1][kInt4GroupPacks][2];
        quantize(sum, payload);
#pragma unroll
        for (int i = 0; i < WORLD; ++i)
          send<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
               Layout::group_run, TAIL>(
              payload, protocol_buffers, (rank + i) % WORLD, 1, 1,
              max(end_me - lo, 0), int64_t{row} * n + rank * slice + lo, k);
      }
    } else {
      for (int q = first, k = 0; q < last; ++q, ++k) {
        const int row = first_m + q / tiles_a_row * stride_m;
        const int lo = q % tiles_a_row * kTileN;
        const int end_me = min(share_me, lo + kTileN);
        if constexpr (QUANTIZE_INT4) {
          // A recv reads at least a group, past the end when the share is
          // empty here: those values go nowhere.
          const int read_me = max(end_me - lo, kInt4Group);
          uint32_t got[1][1][kInt4GroupPacks][2];
          recv<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
               Layout::group_run, TAIL>(protocol_buffers, w, 1, read_me,
                                        int64_t{row} * n + rank * slice + lo, k,
                                        got);
          DTYPE parts[kInt4GroupPacks][kPackElems];
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p)
            dequantize(got[0][0][p], parts[p]);
          float sum[1][kInt4GroupPacks][kPackElems];
          reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(parts, sum[0]);
          send<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
               Layout::group_run, TAIL>(
              sum, protocol_buffers, w, 1, 1, max(end_me - lo, 0),
              int64_t{row} * n + rank * slice + lo, k);
        } else {
          recv_reduce_send<PROTOCOL, DTYPE, WORLD, kTileN, BLOCK_X, BLOCK_Y,
                           WAVE_SIZE, PACK_BYTES, ZERO_COPY>(
              protocol_buffers, max(end_me - lo, 0),
              int64_t{row} * n + rank * slice + lo, k);
        }
      }
    }
    sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
    for (int q = first, k = 0; q < last; ++q, ++k) {
      const int row = first_m + q / tiles_a_row * stride_m;
      const int lo = q % tiles_a_row * kTileN;
      const int end_w = min(share_w, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        const int read_w = max(end_w - lo, kInt4Group);
        uint32_t words[1][1][kInt4GroupPacks][2];
        recv<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
             Layout::group_run, TAIL>(protocol_buffers, w, 1, read_w,
                                      int64_t{row} * n + w * slice + lo, k,
                                      words);
        DTYPE out[1][kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int p = 0; p < kInt4GroupPacks; ++p)
          dequantize(words[0][0][p], out[0][p]);
        store<WORLD, WORLD, BLOCK_X, WAVE_SIZE, false, Layout::group_flat,
              TAIL>(out, output_ptr, w, slice, output_stride_m, output_stride_n,
                    WORLD, m, n, m, end_w, row, lo, 1);
      } else {
        const int read_w = max(end_w - lo, kPackElems);
        DTYPE out[1][kPacks][kPackElems];
        recv<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
             Layout::run, false, false, true>(protocol_buffers, w, 1, read_w,
                                              int64_t{row} * n + w * slice + lo,
                                              k, out);
        // The add is here, on the tile as it arrives: the residual's tile
        // read once, the sum stored once (the residual's output, or the
        // output when there is none), and its squares kept for the row's
        // scale. So the norm reads the row once, not twice.
        DTYPE res[1][kPacks][kPackElems] = {};
        if constexpr (RESIDUAL)
          if (end_w > lo)
            load<WORLD, 1, BLOCK_X, WAVE_SIZE, false, Layout::flat>(
                residual_ptr, w, slice, residual_stride_m, residual_stride_n,
                WORLD, m, n, m, end_w, res, row, lo, 1);
        DTYPE added[1][kPacks][kPackElems];
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          float squares = 0.0f;
#pragma unroll
          for (int j = 0; j < kPackElems; ++j) {
            float v = static_cast<float>(out[0][p][j]);
            if constexpr (RESIDUAL) v += static_cast<float>(res[0][p][j]);
            added[0][p][j] = static_cast<DTYPE>(v);
            // The stored value's square: the norm is of the row as stored.
            const float a = static_cast<float>(added[0][p][j]);
            squares = fmaf(a, a, squares);
          }
          // A pack past the share's end holds nothing (store's own clip).
          const int c = lo / kPackElems +
                        static_cast<int>(threadIdx.x) % kLanes + p * kLanes;
          row_squares += c < end_w / kPackElems ? squares : 0.0f;
        }
        store<WORLD, 1, BLOCK_X, WAVE_SIZE, false, Layout::flat>(
            added, RESIDUAL ? residual_output_ptr : output_ptr, w, slice,
            RESIDUAL ? residual_output_stride_m : output_stride_m,
            RESIDUAL ? residual_output_stride_n : output_stride_n, WORLD, m, n,
            m, end_w, row, lo, 1);
        // A row's last tile: the row's sum is stored and its squares are in
        // the block's threads. The scale, then the row normalized a tile at
        // a time.
        if (q % tiles_a_row == tiles_a_row - 1) {
          __syncthreads();
          float total[1][1] = {{row_squares}};
          row_squares = 0.0f;
          reduce<1, BLOCK_X, WAVE_SIZE, ReduceAxis::all>(total, total);
          float scale[1] = {rsqrtf(total[0][0] / static_cast<float>(n) + eps)};
          constexpr int kRowPacks =
              (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
          constexpr int kSpan = kRowPacks * kPackElems * BLOCK_X;
          for (int c = 0; c < n; c += kSpan) {
            DTYPE stored[1][kRowPacks][kPackElems];
            load<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
                RESIDUAL ? residual_output_ptr : output_ptr, 0, 0,
                RESIDUAL ? residual_output_stride_m : output_stride_m,
                RESIDUAL ? residual_output_stride_n : output_stride_n, 1, m, n,
                m, n, stored, row, c, 1);
            WEIGHT_DTYPE weight[1][kRowPacks][kPackElems];
            load<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
                weight_ptr, 0, 0, 0, weight_stride_n, 1, 1, n, 1, n, weight, 0,
                c, 1);
            float value[1][kRowPacks][kPackElems];
#pragma unroll
            for (int p = 0; p < kRowPacks; ++p)
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                value[0][p][j] = static_cast<float>(stored[0][p][j]);
            DTYPE normed[1][kRowPacks][kPackElems];
            rms_normalize<BLOCK_X, BLOCK_Y, WAVE_SIZE>(
                value, scale, weight, normed, eps, 1.0f / static_cast<float>(n),
                n, c, NormPart::apply, true, Layout::tile);
            store<1, 1, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
                normed, output_ptr, 0, 0, output_stride_m, output_stride_n, 1,
                m, n, m, n, row, c, 1);
          }
        }
      }
      // INT4, a row's last tile: the row is in output, each share stored by
      // its lane group; the norm reads it a tile at a time.
      if (QUANTIZE_INT4 && q % tiles_a_row == tiles_a_row - 1) {
        __syncthreads();
        all_reduce_add_rms_norm_rows<RESIDUAL, DTYPE, WEIGHT_DTYPE, 1, TILE_N,
                                     BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                     CHUNKED>(
            row, output_ptr, output_stride_m, output_stride_n, m, n,
            residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
            weight_stride_n, output_ptr, output_stride_m, output_stride_n,
            residual_output_ptr, residual_output_stride_m,
            residual_output_stride_n, eps);
      }
    }
  }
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
        protocol_buffers, protocol_buffers.rank, eps);
}

}  // namespace hip_custom_communicator
