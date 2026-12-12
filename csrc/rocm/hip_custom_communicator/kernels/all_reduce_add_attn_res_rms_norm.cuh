#pragma once

// All-reduce fused with AttnRes and its RMSNorm.

#include "primitives/add_attn_res_rms_norm.cuh"
#include "primitives/constants.cuh"
#include "primitives/types.cuh"
#include "primitives/recv_copy.cuh"
#include "primitives/recv_reduce_copy.cuh"
#include "primitives/recv_reduce_send.cuh"
#include "primitives/send.cuh"
#include "primitives/send_all.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::all_reduce_add_attn_res_rms_norm {

using namespace primitives::types;
using namespace primitives::constants;
using primitives::add_attn_res_rms_norm::add_attn_res_rms_norm;
using primitives::recv_copy::recv_copy;
using primitives::recv_reduce_copy::recv_reduce_copy;
using primitives::recv_reduce_send::recv_reduce_send;
using primitives::send::send;
using primitives::send_all::send_all;

enum class Algorithm { one_shot, two_shot };

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int TILE_K, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL>
DINLINE void one_shot(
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
    ProtocolBuffers& protocol_buffers, int chunk_size_m, int num_blocks,
    float eps, float output_eps) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "the fused one-shot is exact, a row a tile");
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  const int m = input_size_m, n = input_size_n;
  // THE CHUNKING. The block takes a band of whole rows, block b the b-th, so
  // a row's residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
  // A step is one range: a whole row where the block's registers hold one
  // (the op's step is taken there), else as many elements as the block's
  // inbox slot holds. Each range to every rank (send_all), then every rank's
  // copy of it summed and the op's step taken on the rows that end in it
  // (recv_reduce_add_attn_res_rms_norm_copy). The ranks meet only inside the
  // two.
  const int range = CHUNKED ? chunk_size_m * kTileN : n;
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
  // The block's last step, the Lamport leaves' alone: read by the first,
  // advanced by the recv.
  uint32_t last_step = kStepNotRead;
  for (int offset = row0 * n; offset < row1 * n; offset += range) {
    const int count = min(range, row1 * n - offset);
    send_all<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X, BLOCK_Y,
             WAVE_SIZE, PACK_BYTES, 0>(input_ptr, input_stride_m,
                                       input_stride_n, m, n, protocol_buffers,
                                       last_step, offset, count);
    recv_reduce_copy<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X, BLOCK_Y,
                     WAVE_SIZE, PACK_BYTES, 0>(
        input_ptr, input_stride_m, input_stride_n, output_ptr, output_stride_m,
        output_stride_n, m, n, protocol_buffers, last_step, offset, count);
    // THE OP, on the rows whose last element this chunk held.
    add_attn_res_rms_norm<TILE_K, CHUNKED, DTYPE, TILE_N, BLOCK_X, WAVE_SIZE,
                          PACK_BYTES>(
        offset / n, (offset + count) / n, prefix_ptr, prefix_stride_m,
        blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
        qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
        prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
        block_output_stride_m, m, n, num_blocks, eps, output_eps);
  }
}

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int TILE_K, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL,
          bool ZERO_COPY>
DINLINE void two_shot(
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
    ProtocolBuffers& protocol_buffers, const InputsBuffer& inputs_buffer,
    int chunk_size_m, int num_blocks, float eps, float output_eps) {
  static_assert(TILE_M == 1, "the fused two-shot is a row a tile");
  static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                "an INT4 part is quantized on the send, so it is not the "
                "source");
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  // What a group of threads moves a trip: a rank's share of a row's tile.
  constexpr int kShareN = (TILE_N + WORLD - 1) / WORLD;
  constexpr int kTileN =
      QUANTIZE_INT4 ? BLOCK_X / WORLD * kInt4Group
                    : (kShareN + kPackElems - 1) / kPackElems * kPackElems;
  const int m = input_size_m, n = input_size_n;
  // THE CHUNKING. The block takes a band of whole rows, block b the b-th, so
  // a row's residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
  // A step carries one part a peer, as many elements as the block's inbox
  // slot holds: whole rows a range where a row's parts fit a step, else a
  // piece of a row.
  const int step = WORLD * chunk_size_m * kTileN;
  const int range = step >= n ? step / n * n : step;
  // Each range: every rank its part (send), the parts that came summed and
  // the sum to every rank (recv_reduce_send), the sums stored and the op's
  // step taken on the rows that end in the range
  // (recv_add_attn_res_rms_norm_copy). The ranks meet only inside the three.
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
  // The block's last step, the Lamport leaves' alone: read by the first,
  // advanced by the recvs.
  uint32_t last_step = kStepNotRead;
  for (int offset = row0 * n; offset < row1 * n; offset += range) {
    const int count = min(range, row1 * n - offset);
    send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X, BLOCK_Y,
         WAVE_SIZE, PACK_BYTES, false, TAIL, ZERO_COPY, 0>(
        input_ptr, input_stride_m, input_stride_n, m, n, protocol_buffers,
        last_step, offset, count);
    recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X,
                     BLOCK_Y, WAVE_SIZE, PACK_BYTES, false, TAIL, ZERO_COPY, 0>(
        input_ptr, input_stride_m, input_stride_n, output_ptr, output_stride_m,
        output_stride_n, m, n, protocol_buffers, last_step, inputs_buffer,
        offset, count);
    recv_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X, BLOCK_Y,
              WAVE_SIZE, PACK_BYTES, false, TAIL, 0>(
        output_ptr, output_stride_m, output_stride_n, m, n, protocol_buffers,
        last_step, offset, count);
    // THE OP, on the rows whose last element this chunk held.
    add_attn_res_rms_norm<TILE_K, CHUNKED, DTYPE, TILE_N, BLOCK_X, WAVE_SIZE,
                          PACK_BYTES>(
        offset / n, (offset + count) / n, prefix_ptr, prefix_stride_m,
        blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
        qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
        prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
        block_output_stride_m, m, n, num_blocks, eps, output_eps);
  }
}

template <Algorithm ALGORITHM, Protocol PROTOCOL, bool QUANTIZE_INT4,
          typename DTYPE, int WORLD, int TILE_M, int TILE_N, int TILE_K,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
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
        InputsBuffer inputs_buffer, int chunk_size_m, int num_blocks, float eps,
        float output_eps) {
  // The ranks meet inside the primitives (primitives/): a Simple protocol's.
  // Lamport's leaves take its knob (bytes_per_thread) a wave a peer, which
  // this kernel does not pass yet (docs/plans/configs_from_the_leaves.md):
  // its calls pass 0, and builds.py builds no fused Lamport config.
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the fused add_attn_res_rms_norm is simple_push or simple_pull until it "
      "passes "
      "Lamport's knob");
  if constexpr (ALGORITHM == Algorithm::one_shot)
    one_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, TILE_K,
             BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CHUNKED, TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
        blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
        norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
        output_norm_weight_ptr, output_norm_weight_stride_n, prefix_output_ptr,
        prefix_output_stride_m, prefix_output_stride_n, output_ptr,
        output_stride_m, output_stride_n, block_output_ptr,
        block_output_stride_m, block_output_stride_n, protocol_buffers,
        chunk_size_m, num_blocks, eps, output_eps);
  else if constexpr (ALGORITHM == Algorithm::two_shot)
    two_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, TILE_K,
             BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CHUNKED, TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
        blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
        norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
        output_norm_weight_ptr, output_norm_weight_stride_n, prefix_output_ptr,
        prefix_output_stride_m, prefix_output_stride_n, output_ptr,
        output_stride_m, output_stride_n, block_output_ptr,
        block_output_stride_m, block_output_stride_n, protocol_buffers,
        inputs_buffer, chunk_size_m, num_blocks, eps, output_eps);
}

// The instances the build compiles, each in its build's own file (builds.py):
// declared, so that no file that names one instantiates it.
#include "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_instances.inc"

}  // namespace
   // hip_custom_communicator::kernels::all_reduce_add_attn_res_rms_norm
