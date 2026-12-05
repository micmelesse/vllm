#pragma once

// All-reduce fused with AttnRes and its RMSNorm.

#include "attn_res.cuh"
#include "common/dequantize.cuh"
#include "common/load.cuh"
#include "common/quantize.cuh"
#include "common/recv.cuh"
#include "common/recv_reduce_send.cuh"
#include "common/reduce.cuh"
#include "common/send.cuh"
#include "common/store.cuh"
#include "common/types.cuh"

namespace hip_custom_communicator {

enum class AllReduceAddAttnResRmsNormAlgorithm { one_shot, two_shot };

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
      all_reduce_add_attn_res_rms_norm_rows<DTYPE, 1, TILE_N, TILE_K, BLOCK_X,
                                            BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                            CHUNKED>(
          at.x, output_ptr, output_stride_m, output_stride_n, m, n, prefix_ptr,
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

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int TILE_K, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL>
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
    ProtocolBuffers& protocol_buffers, int num_blocks, float eps,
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
      all_reduce_add_attn_res_rms_norm_rows<DTYPE, 1, TILE_N, TILE_K, BLOCK_X,
                                            BLOCK_Y, WAVE_SIZE, PACK_BYTES,
                                            CHUNKED>(
          at.x, output_ptr, output_stride_m, output_stride_n, m, n, prefix_ptr,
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

template <AllReduceAddAttnResRmsNormAlgorithm ALGORITHM, Protocol PROTOCOL,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int TILE_K, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          int WAVES_PER_EU, bool CHUNKED, bool TAIL>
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
  // The fused kernels are the Simple protocols' (a phase's wait and post):
  // simple_push or simple_pull.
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
}

}  // namespace hip_custom_communicator
