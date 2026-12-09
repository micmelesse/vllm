#pragma once

// All-reduce fused with AttnRes and its RMSNorm.

#include "attn_res.cuh"
#include "common/dequantize.cuh"
#include "common/load.cuh"
#include "common/quantize.cuh"
#include "common/recv.cuh"
#include "common/reduce.cuh"
#include "common/send.cuh"
#include "common/store.cuh"
#include "common/sync.cuh"
#include "common/types.cuh"

namespace hip_custom_communicator {

enum class AllReduceAddAttnResRmsNormAlgorithm { one_shot, two_shot };

template <int TILE_K, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, typename DTYPE,
          int ROWS, int K, int P>
DINLINE void all_reduce_add_attn_res_rms_norm_rows(
    int offs_m, const DTYPE (&sum)[ROWS][K][P], int input_size_m,
    int input_size_n, const DTYPE* prefix_ptr, int64_t prefix_stride_m,
    int64_t prefix_stride_n, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    int num_blocks, float eps, float output_eps) {
  const float inv_hidden = 1.0f / static_cast<float>(input_size_n);
  attn_res<TILE_K, BLOCK_X, BLOCK_Y, WAVE_SIZE, Layout::tile, false>(
      sum, prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
      blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
      norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
      output_norm_weight_ptr, output_norm_weight_stride_n, prefix_output_ptr,
      prefix_output_stride_m, prefix_output_stride_n, output_ptr,
      output_stride_m, output_stride_n, block_output_ptr, block_output_stride_m,
      block_output_stride_n, input_size_m, input_size_n, offs_m, 0, num_blocks,
      eps, output_eps, inv_hidden);
}

template <typename DTYPE, int TILE_M, int TILE_N, int TILE_K, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CHUNKED>
DINLINE void all_reduce_add_attn_res_rms_norm_rows(
    int offs_m, const DTYPE* input_ptr, int64_t input_stride_m,
    int64_t input_stride_n, int input_size_m, int input_size_n,
    const DTYPE* prefix_ptr, int64_t prefix_stride_m, int64_t prefix_stride_n,
    const DTYPE* blocks_ptr, int64_t blocks_stride_m, int64_t blocks_stride_r,
    int64_t blocks_stride_n, const DTYPE* norm_weight_ptr,
    int64_t norm_weight_stride_n, const DTYPE* qk_weight_ptr,
    int64_t qk_weight_stride_n, const DTYPE* output_norm_weight_ptr,
    int64_t output_norm_weight_stride_n, DTYPE* prefix_output_ptr,
    int64_t prefix_output_stride_m, int64_t prefix_output_stride_n,
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    DTYPE* block_output_ptr, int64_t block_output_stride_m,
    int64_t block_output_stride_n, int num_blocks, float eps,
    float output_eps) {
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  const float inv_hidden = 1.0f / static_cast<float>(input_size_n);
  attn_res<TILE_K, BLOCK_X, BLOCK_Y, WAVE_SIZE, Layout::tile, false, TILE_M,
           kPacks, kPackElems, CHUNKED>(
      input_ptr, input_stride_m, input_stride_n, prefix_ptr, prefix_stride_m,
      prefix_stride_n, blocks_ptr, blocks_stride_m, blocks_stride_r,
      blocks_stride_n, norm_weight_ptr, norm_weight_stride_n, qk_weight_ptr,
      qk_weight_stride_n, output_norm_weight_ptr, output_norm_weight_stride_n,
      prefix_output_ptr, prefix_output_stride_m, prefix_output_stride_n,
      output_ptr, output_stride_m, output_stride_n, block_output_ptr,
      block_output_stride_m, block_output_stride_n, input_size_m, input_size_n,
      offs_m, 0, num_blocks, eps, output_eps, inv_hidden);
}

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int TILE_K, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL>
DINLINE void all_reduce_add_attn_res_rms_norm_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, const DTYPE* prefix_ptr,
    int64_t prefix_stride_m, int64_t prefix_stride_n, const DTYPE* blocks_ptr,
    int64_t blocks_stride_m, int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    ProtocolBuffers& protocol_buffers, int num_blocks, float eps,
    float output_eps) {
  // One phase: this rank's tiles to every rank, a sync, every rank's from
  // each, summed and normalized.
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "the Simple protocols' fused one-shot is exact, a row a tile");
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kPacks =
      (TILE_N + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
  constexpr int kSpan = kPacks * kPackElems * BLOCK_X;
  const int m = input_size_m, n = input_size_n;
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
        all_reduce_add_attn_res_rms_norm_rows<TILE_K, BLOCK_X, BLOCK_Y,
                                              WAVE_SIZE>(
            row, sum, m, n, prefix_ptr, prefix_stride_m, prefix_stride_n,
            blocks_ptr, blocks_stride_m, blocks_stride_r, blocks_stride_n,
            norm_weight_ptr, norm_weight_stride_n, qk_weight_ptr,
            qk_weight_stride_n, output_norm_weight_ptr,
            output_norm_weight_stride_n, prefix_output_ptr,
            prefix_output_stride_m, prefix_output_stride_n, output_ptr,
            output_stride_m, output_stride_n, block_output_ptr,
            block_output_stride_m, block_output_stride_n, num_blocks, eps,
            output_eps);
      if constexpr (CHUNKED)
        if (q % spans == spans - 1)
          all_reduce_add_attn_res_rms_norm_rows<DTYPE, TILE_M, TILE_N, TILE_K,
                                                BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                                PACK_BYTES, CHUNKED>(
              row, output_ptr, output_stride_m, output_stride_n, m, n,
              prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
              blocks_stride_m, blocks_stride_r, blocks_stride_n,
              norm_weight_ptr, norm_weight_stride_n, qk_weight_ptr,
              qk_weight_stride_n, output_norm_weight_ptr,
              output_norm_weight_stride_n, prefix_output_ptr,
              prefix_output_stride_m, prefix_output_stride_n, output_ptr,
              output_stride_m, output_stride_n, block_output_ptr,
              block_output_stride_m, block_output_stride_n, num_blocks, eps,
              output_eps);
    }
  }
}

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int TILE_K, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL,
          bool ZERO_COPY>
DINLINE void all_reduce_add_attn_res_rms_norm_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, const DTYPE* prefix_ptr,
    int64_t prefix_stride_m, int64_t prefix_stride_n, const DTYPE* blocks_ptr,
    int64_t blocks_stride_m, int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    ProtocolBuffers& protocol_buffers, int rank, int num_blocks, float eps,
    float output_eps) {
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
        } else if constexpr (ZERO_COPY && PROTOCOL == Protocol::simple_push) {
          // The first shot in registers: a thread its packs of this rank's
          // share, every writer's part of them read where it is (from this
          // rank on, the order the copy's lane groups sum in) and summed;
          // the sum to every rank, where its lane group reads it.
          constexpr int kSharePacks =
              (kTileN + kPackElems * BLOCK_X - 1) / (kPackElems * BLOCK_X);
          if (end_me > lo) {
            DTYPE parts[WORLD][1][kSharePacks][kPackElems];
            internal::recv_simple_pull<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                       false, Layout::tile, false, true, false>(
                protocol_buffers, rank, 1, end_me - lo,
                int64_t{row} * n + rank * slice + lo, k, parts);
            DTYPE sum[1][kSharePacks][kPackElems];
#pragma unroll
            for (int p = 0; p < kSharePacks; ++p)
#pragma unroll
              for (int j = 0; j < kPackElems; ++j) {
                float acc = static_cast<float>(parts[0][0][p][j]);
#pragma unroll
                for (int r = 1; r < WORLD; ++r)
                  acc += static_cast<float>(parts[r][0][p][j]);
                sum[0][p][j] = static_cast<DTYPE>(acc);
              }
            send<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
                 Layout::tile>(sum, protocol_buffers, 0, WORLD, 1, end_me - lo,
                               int64_t{row} * n + rank * slice + lo, k);
          }
        } else {
          // A recv reads at least a pack, past the end when the share is
          // empty here: those values go nowhere.
          const int read_me = max(end_me - lo, kPackElems);
          DTYPE got[1][kPacks][kPackElems];
          if constexpr (ZERO_COPY)
            internal::recv_simple_pull<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                       false, Layout::flat, false, true, false>(
                protocol_buffers, w, 1, read_me,
                int64_t{row} * n + rank * slice + lo, k, got);
          else
            recv<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
                 Layout::run>(protocol_buffers, w, 1, read_me,
                              int64_t{row} * n + rank * slice + lo, k, got);
          DTYPE sum[1][kPacks][kPackElems];
          reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(got[0], sum[0]);
          send<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
               Layout::run, false, false, true>(
              sum, protocol_buffers, w, 1, 1, max(end_me - lo, 0),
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
        store<WORLD, 1, BLOCK_X, WAVE_SIZE, false, Layout::flat>(
            out, output_ptr, w, slice, output_stride_m, output_stride_n, WORLD,
            m, n, m, end_w, row, lo, 1);
      }
      // A row's last tile: the row is in output, each share stored by its
      // lane group; the norm reads it a tile at a time.
      if (q % tiles_a_row == tiles_a_row - 1) {
        __syncthreads();
        all_reduce_add_attn_res_rms_norm_rows<DTYPE, 1, TILE_N, TILE_K, BLOCK_X,
                                              BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                              CHUNKED>(
            row, output_ptr, output_stride_m, output_stride_n, m, n, prefix_ptr,
            prefix_stride_m, prefix_stride_n, blocks_ptr, blocks_stride_m,
            blocks_stride_r, blocks_stride_n, norm_weight_ptr,
            norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
            output_norm_weight_ptr, output_norm_weight_stride_n,
            prefix_output_ptr, prefix_output_stride_m, prefix_output_stride_n,
            output_ptr, output_stride_m, output_stride_n, block_output_ptr,
            block_output_stride_m, block_output_stride_n, num_blocks, eps,
            output_eps);
      }
    }
  }
}

template <AllReduceAddAttnResRmsNormAlgorithm ALGORITHM, Protocol PROTOCOL,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int TILE_K, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          int WAVES_PER_EU, bool CHUNKED, bool TAIL, bool ZERO_COPY>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y, WAVES_PER_EU)
    all_reduce_add_attn_res_rms_norm(
        const DTYPE* __restrict__ input_ptr, int64_t input_stride_m,
        int64_t input_stride_n, int input_size_m, int input_size_n,
        const DTYPE* __restrict__ prefix_ptr, int64_t prefix_stride_m,
        int64_t prefix_stride_n, int prefix_size_m, int prefix_size_n,
        const DTYPE* __restrict__ blocks_ptr, int64_t blocks_stride_m,
        int64_t blocks_stride_r, int64_t blocks_stride_n, int blocks_size_m,
        int blocks_size_r, int blocks_size_n,
        const DTYPE* __restrict__ norm_weight_ptr, int64_t norm_weight_stride_n,
        int norm_weight_size_n, const DTYPE* __restrict__ qk_weight_ptr,
        int64_t qk_weight_stride_n, int qk_weight_size_n,
        const DTYPE* __restrict__ output_norm_weight_ptr,
        int64_t output_norm_weight_stride_n, int output_norm_weight_size_n,
        DTYPE* __restrict__ prefix_output_ptr, int64_t prefix_output_stride_m,
        int64_t prefix_output_stride_n, int prefix_output_size_m,
        int prefix_output_size_n, DTYPE* output_ptr, int64_t output_stride_m,
        int64_t output_stride_n, int output_size_m, int output_size_n,
        DTYPE* __restrict__ block_output_ptr, int64_t block_output_stride_m,
        int64_t block_output_stride_n, int block_output_size_m,
        int block_output_size_n, ProtocolBuffers protocol_buffers,
        int num_blocks, float eps, float output_eps) {
  // Every stage's sends and recvs meet at a sync between them (sync.cuh),
  // which a Simple protocol needs: simple_push or simple_pull.
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the fused add_attn_res_rms_norm is simple_push or simple_pull");
  if constexpr (ALGORITHM == AllReduceAddAttnResRmsNormAlgorithm::one_shot)
    all_reduce_add_attn_res_rms_norm_one_shot<
        PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, TILE_K, BLOCK_X,
        BLOCK_Y, WAVE_SIZE, PACK_BYTES, CHUNKED, TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
        blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
        norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
        output_norm_weight_ptr, output_norm_weight_stride_n, prefix_output_ptr,
        prefix_output_stride_m, prefix_output_stride_n, output_ptr,
        output_stride_m, output_stride_n, block_output_ptr,
        block_output_stride_m, block_output_stride_n, protocol_buffers,
        num_blocks, eps, output_eps);
  else if constexpr (ALGORITHM == AllReduceAddAttnResRmsNormAlgorithm::two_shot)
    all_reduce_add_attn_res_rms_norm_two_shot<
        PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, TILE_K, BLOCK_X,
        BLOCK_Y, WAVE_SIZE, PACK_BYTES, CHUNKED, TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
        blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
        norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
        output_norm_weight_ptr, output_norm_weight_stride_n, prefix_output_ptr,
        prefix_output_stride_m, prefix_output_stride_n, output_ptr,
        output_stride_m, output_stride_n, block_output_ptr,
        block_output_stride_m, block_output_stride_n, protocol_buffers,
        protocol_buffers.rank, num_blocks, eps, output_eps);
}

}  // namespace hip_custom_communicator
