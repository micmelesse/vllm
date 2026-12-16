#pragma once

// All-reduce fused with AttnRes and its RMSNorm: a kernel a protocol. A
// kernel's template parameters are its config's fields, in the config's
// order (hip_custom_communicator.json), then the instance's world and dtype,
// then the variants the host picks a call: CHUNKED (a row is more than the
// block's tile), TAIL (INT4: a row ends in a partial group), ZERO_COPY (the
// input is registered). Everything else a kernel needs is derived at its top,
// from those alone.
//
// THE STRUCTURE, the same for every protocol, top down:
//   all_reduce_add_attn_res_rms_norm_<protocol>: the kernel; takes the block's
//     share of the tensor, calls its algorithm, then runs the op.
//   all_reduce_add_attn_res_rms_norm_<protocol>_<algorithm>: the order of the
//     sends and receives, primitives alone.
//   <primitive>::<protocol> (primitives/): moves the data and sees it arrive.

#include "primitives/add_attn_res_rms_norm.cuh"
#include "primitives/common.cuh"
#include "primitives/constants.cuh"
#include "primitives/types.cuh"
#include "primitives/recv.cuh"
#include "primitives/recv_reduce.cuh"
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
namespace recv = primitives::recv;
namespace recv_reduce = primitives::recv_reduce;
namespace recv_reduce_send = primitives::recv_reduce_send;
namespace send = primitives::send;
namespace send_all = primitives::send_all;

enum class Algorithm { one_shot, two_shot };

// SIMPLE_PUSH, ONE-SHOT, of rows r0 to r1: to every rank, then every rank's
// copy summed into the stage. Exact.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE>
DINLINE void all_reduce_add_attn_res_rms_norm_simple_push_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int m, int n, DTYPE* shared_stage, SimplePushBuffers& buffers, int r0,
    int r1) {
  constexpr int kElemsPerBlock = static_cast<int>(
      primitives::common::bytes_per_block(THREADS_PER_BLOCK, BYTES_PER_THREAD) /
      sizeof(DTYPE));
  const int offset = r0 * n, count = (r1 - r0) * n;
  send_all::simple_push<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerBlock,
                        THREADS_PER_BLOCK, 1, kWaveSize, kPackBytes>(
      input_ptr, input_stride_m, input_stride_n, m, n, buffers, offset, count);
  recv_reduce::simple_push<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerBlock,
                           THREADS_PER_BLOCK, 1, kWaveSize, kPackBytes>(
      shared_stage, int64_t{r0} * n, m, n, buffers, offset, count);
}

// SIMPLE_PUSH, TWO-SHOT, of rows r0 to r1 in WORLD parts: every rank its part,
// the parts that came summed and the sum to every rank, the sums into the
// stage. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE, bool TAIL, bool ZERO_COPY>
DINLINE void all_reduce_add_attn_res_rms_norm_simple_push_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int m, int n, DTYPE* shared_stage, SimplePushBuffers& buffers,
    const ZeroCopyInputs& zero_copy_inputs, int r0, int r1) {
  constexpr int kElemsPerUnit = kUnitN<DTYPE, QUANTIZE_INT4>;
  constexpr int kElemsPerLaneGroup =
      static_cast<int>(primitives::common::elems_per_pass(
          true, WORLD, THREADS_PER_BLOCK, BYTES_PER_THREAD, sizeof(DTYPE)));
  const int offset = r0 * n, count = (r1 - r0) * n;
  const primitives::common::Part part = primitives::common::part(
      offset, count, kElemsPerUnit, WORLD, kElemsPerLaneGroup);
  send::simple_push<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK, false,
                    TAIL, ZERO_COPY, QUANTIZE_INT4>(
      input_ptr, input_stride_m, input_stride_n, m, n, buffers, part);
  recv_reduce_send::simple_push<DTYPE, WORLD, BYTES_PER_THREAD,
                                THREADS_PER_BLOCK, false, TAIL, ZERO_COPY,
                                QUANTIZE_INT4>(m, n, buffers, zero_copy_inputs,
                                               part);
  recv::simple_push<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK, TAIL,
                    QUANTIZE_INT4>(shared_stage, int64_t{r0} * n, buffers,
                                   part);
}

// SIMPLE_PUSH. A block is one row of threads_per_block threads; a tile is
// threads_per_block by bytes_per_thread of a row. One-shot: exact. Two-shot:
// exact or INT4.
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, int ATTN_RES_BLOCKS_PER_STEP, int WAVES_PER_EU,
          int BYTES_PER_STEP, int WORLD, typename DTYPE, bool CHUNKED,
          bool TAIL, bool ZERO_COPY>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, WAVES_PER_EU)
    all_reduce_add_attn_res_rms_norm_simple_push(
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
        int block_output_size_n, SimplePushBuffers buffers,
        ZeroCopyInputs zero_copy_inputs, int num_blocks, float eps,
        float output_eps) {
  constexpr int kBlockX = THREADS_PER_BLOCK;
  constexpr int kElemsPerBlock = static_cast<int>(
      primitives::common::bytes_per_block(THREADS_PER_BLOCK, BYTES_PER_THREAD) /
      sizeof(DTYPE));
  const int m = input_size_m, n = input_size_n;
  // The block takes a band of whole rows, block b the b-th, so a row's
  // residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_per_band = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_per_band);
  const int row1 = min(m, row0 + rows_per_band);
  // THE STAGE (common.cuh): one step's sums, as many whole rows of the
  // band as bytes_per_step holds (rows_per_step; the host refuses a row past
  // a step: row_past_step).
  constexpr int kElemsPerStep =
      BYTES_PER_STEP / static_cast<int>(sizeof(DTYPE));
  static_assert(kElemsPerStep > 0, "a step holds an element");
  __shared__ __attribute__((aligned(16))) DTYPE shared_stage[kElemsPerStep];
  const int rows_per_step = min(
      rows_per_band, primitives::common::rows_per_step(
                         BYTES_PER_STEP, n * static_cast<int>(sizeof(DTYPE))));
  // A wide row's logits: the launch's dynamic shared memory, sized by the
  // launch's blocks.
  extern __shared__ float shared_logits[];
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
  static_assert(ALGORITHM == Algorithm::two_shot || (!TAIL && !ZERO_COPY),
                "the one-shot's input is copied, its last group whole");
  static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                "an INT4 part is quantized on the send, so it is not the "
                "source");
  // A step: the exchange of its rows, their sums into the stage, one sync
  // round; then the op on them.
  for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
    const int r1 = min(row1, r0 + rows_per_step);
    if constexpr (ALGORITHM == Algorithm::one_shot)
      all_reduce_add_attn_res_rms_norm_simple_push_one_shot<
          QUANTIZE_INT4, BYTES_PER_THREAD, THREADS_PER_BLOCK, WORLD>(
          input_ptr, input_stride_m, input_stride_n, m, n, shared_stage,
          buffers, r0, r1);
    else
      all_reduce_add_attn_res_rms_norm_simple_push_two_shot<
          QUANTIZE_INT4, BYTES_PER_THREAD, THREADS_PER_BLOCK, WORLD, DTYPE,
          TAIL, ZERO_COPY>(input_ptr, input_stride_m, input_stride_n, m, n,
                           shared_stage, buffers, zero_copy_inputs, r0, r1);
    // THE OP, on the step's rows, their sums in the stage.
    add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE,
                          kElemsPerBlock, kBlockX, 1, kWaveSize, kPackBytes>(
        r0, r1, shared_stage, shared_logits, prefix_ptr, prefix_stride_m,
        blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
        qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
        prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
        block_output_stride_m, m, n, num_blocks, eps, output_eps);
  }
}

// SIMPLE_PULL, ONE-SHOT, of rows r0 to r1: to every rank, then every rank's
// copy summed into the stage. Exact.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE>
DINLINE void all_reduce_add_attn_res_rms_norm_simple_pull_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int m, int n, DTYPE* shared_stage, SimplePullBuffers& buffers, int r0,
    int r1) {
  constexpr int kElemsPerBlock = static_cast<int>(
      primitives::common::bytes_per_block(THREADS_PER_BLOCK, BYTES_PER_THREAD) /
      sizeof(DTYPE));
  const int offset = r0 * n, count = (r1 - r0) * n;
  send_all::simple_pull<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerBlock,
                        THREADS_PER_BLOCK, 1, kWaveSize, kPackBytes>(
      input_ptr, input_stride_m, input_stride_n, m, n, buffers, offset, count);
  recv_reduce::simple_pull<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerBlock,
                           THREADS_PER_BLOCK, 1, kWaveSize, kPackBytes>(
      shared_stage, int64_t{r0} * n, m, n, buffers, offset, count);
}

// SIMPLE_PULL, TWO-SHOT, of rows r0 to r1 in WORLD parts: every rank its part,
// the parts that came summed and the sum to every rank, the sums into the
// stage. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE, bool TAIL, bool ZERO_COPY>
DINLINE void all_reduce_add_attn_res_rms_norm_simple_pull_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int m, int n, DTYPE* shared_stage, SimplePullBuffers& buffers,
    const ZeroCopyInputs& zero_copy_inputs, int r0, int r1) {
  constexpr int kElemsPerUnit = kUnitN<DTYPE, QUANTIZE_INT4>;
  constexpr int kElemsPerLaneGroup =
      static_cast<int>(primitives::common::elems_per_pass(
          true, WORLD, THREADS_PER_BLOCK, BYTES_PER_THREAD, sizeof(DTYPE)));
  const int offset = r0 * n, count = (r1 - r0) * n;
  const primitives::common::Part part = primitives::common::part(
      offset, count, kElemsPerUnit, WORLD, kElemsPerLaneGroup);
  send::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK, false,
                    TAIL, ZERO_COPY, QUANTIZE_INT4>(
      input_ptr, input_stride_m, input_stride_n, m, n, buffers, part);
  recv_reduce_send::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD,
                                THREADS_PER_BLOCK, false, TAIL, ZERO_COPY,
                                QUANTIZE_INT4>(m, n, buffers, zero_copy_inputs,
                                               part);
  recv::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK, TAIL,
                    QUANTIZE_INT4>(shared_stage, int64_t{r0} * n, buffers,
                                   part);
}

// SIMPLE_PULL: simple_push's, the peers' data read from them.
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, int ATTN_RES_BLOCKS_PER_STEP, int WAVES_PER_EU,
          int BYTES_PER_STEP, int WORLD, typename DTYPE, bool CHUNKED,
          bool TAIL, bool ZERO_COPY>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, WAVES_PER_EU)
    all_reduce_add_attn_res_rms_norm_simple_pull(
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
        int block_output_size_n, SimplePullBuffers buffers,
        ZeroCopyInputs zero_copy_inputs, int num_blocks, float eps,
        float output_eps) {
  constexpr int kBlockX = THREADS_PER_BLOCK;
  constexpr int kElemsPerBlock = static_cast<int>(
      primitives::common::bytes_per_block(THREADS_PER_BLOCK, BYTES_PER_THREAD) /
      sizeof(DTYPE));
  const int m = input_size_m, n = input_size_n;
  // The block takes a band of whole rows, block b the b-th, so a row's
  // residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_per_band = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_per_band);
  const int row1 = min(m, row0 + rows_per_band);
  // THE STAGE (common.cuh): one step's sums, as many whole rows of the
  // band as bytes_per_step holds (rows_per_step; the host refuses a row past
  // a step: row_past_step).
  constexpr int kElemsPerStep =
      BYTES_PER_STEP / static_cast<int>(sizeof(DTYPE));
  static_assert(kElemsPerStep > 0, "a step holds an element");
  __shared__ __attribute__((aligned(16))) DTYPE shared_stage[kElemsPerStep];
  const int rows_per_step = min(
      rows_per_band, primitives::common::rows_per_step(
                         BYTES_PER_STEP, n * static_cast<int>(sizeof(DTYPE))));
  // A wide row's logits: the launch's dynamic shared memory, sized by the
  // launch's blocks.
  extern __shared__ float shared_logits[];
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
  static_assert(ALGORITHM == Algorithm::two_shot || (!TAIL && !ZERO_COPY),
                "the one-shot's input is copied, its last group whole");
  static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                "an INT4 part is quantized on the send, so it is not the "
                "source");
  // A step: the exchange of its rows, their sums into the stage, one sync
  // round; then the op on them.
  for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
    const int r1 = min(row1, r0 + rows_per_step);
    if constexpr (ALGORITHM == Algorithm::one_shot)
      all_reduce_add_attn_res_rms_norm_simple_pull_one_shot<
          QUANTIZE_INT4, BYTES_PER_THREAD, THREADS_PER_BLOCK, WORLD>(
          input_ptr, input_stride_m, input_stride_n, m, n, shared_stage,
          buffers, r0, r1);
    else
      all_reduce_add_attn_res_rms_norm_simple_pull_two_shot<
          QUANTIZE_INT4, BYTES_PER_THREAD, THREADS_PER_BLOCK, WORLD, DTYPE,
          TAIL, ZERO_COPY>(input_ptr, input_stride_m, input_stride_n, m, n,
                           shared_stage, buffers, zero_copy_inputs, r0, r1);
    // THE OP, on the step's rows, their sums in the stage.
    add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE,
                          kElemsPerBlock, kBlockX, 1, kWaveSize, kPackBytes>(
        r0, r1, shared_stage, shared_logits, prefix_ptr, prefix_stride_m,
        blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
        qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
        prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
        block_output_stride_m, m, n, num_blocks, eps, output_eps);
  }
}

// LL, ONE-SHOT, of rows r0 to r1, an exchange (a group's pass: LL's inbox holds
// a row a block) at a time: to every rank, then every rank's copy summed into
// the stage. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int PEERS_PER_GROUP, int WORLD, typename DTYPE>
DINLINE void all_reduce_add_attn_res_rms_norm_ll_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int m, int n, DTYPE* shared_stage, LlBuffers& buffers, int r0, int r1) {
  constexpr int kBlockY = WORLD / PEERS_PER_GROUP;
  constexpr int kBlockX = THREADS_PER_BLOCK / kBlockY;
  constexpr int kElemsPerGroup =
      kBlockX * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  constexpr int kElemsPerExchange = primitives::common::ll_elems_per_exchange(
      QUANTIZE_INT4, kBlockX, BYTES_PER_THREAD,
      static_cast<int>(sizeof(DTYPE)));
  for (int offset = r0 * n; offset < r1 * n; offset += kElemsPerExchange) {
    const int count = min(kElemsPerExchange, r1 * n - offset);
    send_all::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX, kBlockY,
                 kWaveSize, kPackBytes>(input_ptr, input_stride_m,
                                        input_stride_n, m, n, buffers, offset,
                                        count);
    recv_reduce::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX,
                    kBlockY, kWaveSize, kPackBytes>(
        shared_stage, int64_t{r0} * n, m, n, buffers, offset, count);
  }
}

// LL, TWO-SHOT, of rows r0 to r1, an exchange (a group's pass a peer) at a
// time: every rank its part, the parts that came summed and the sum to every
// rank, the sums into the stage. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE>
DINLINE void all_reduce_add_attn_res_rms_norm_ll_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int m, int n, DTYPE* shared_stage, LlBuffers& buffers, uint32_t& last_step,
    int r0, int r1) {
  constexpr int kBlockX = THREADS_PER_BLOCK / WORLD;
  constexpr int kElemsPerGroup = primitives::common::ll_elems_per_exchange(
      QUANTIZE_INT4, kBlockX, BYTES_PER_THREAD,
      static_cast<int>(sizeof(DTYPE)));
  constexpr int kElemsPerExchange = WORLD * kElemsPerGroup;
  for (int offset = r0 * n; offset < r1 * n; offset += kElemsPerExchange) {
    const int count = min(kElemsPerExchange, r1 * n - offset);
    const primitives::common::Part part = primitives::common::part(
        offset, count, kUnitN<DTYPE, QUANTIZE_INT4>, WORLD, kElemsPerGroup);
    send::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX, kPackBytes>(
        input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
        part);
    primitives::common::LlPacks<primitives::common::kLlPacks<
        QUANTIZE_INT4, DTYPE, kElemsPerGroup, kBlockX, kPackBytes>>
        own;
    recv_reduce_send::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX,
                         kPackBytes>(input_ptr, input_stride_m, input_stride_n,
                                     m, n, buffers, last_step, part, own);
    recv::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX, kPackBytes>(
        shared_stage, int64_t{r0} * n, buffers, last_step, part, own);
  }
}

// LL: the one-shot and the two-shot (peers_per_group 1), exact or INT4. A block
// is WORLD / PEERS_PER_GROUP groups (rows) of threads, each group
// PEERS_PER_GROUP peers'; a group's pass is its threads by bytes_per_thread. An
// LL line is half data, so a pack is no wider than a line's payload. The op's
// step takes the block's threads flat.
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, int PEERS_PER_GROUP,
          int ATTN_RES_BLOCKS_PER_STEP, int WAVES_PER_EU, int BYTES_PER_STEP,
          int WORLD, typename DTYPE, bool CHUNKED>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, WAVES_PER_EU)
    all_reduce_add_attn_res_rms_norm_ll(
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
        int block_output_size_n, LlBuffers buffers, int num_blocks, float eps,
        float output_eps) {
  constexpr int kGroupsPerBlock = WORLD / PEERS_PER_GROUP;
  constexpr int kBlockX = THREADS_PER_BLOCK / kGroupsPerBlock;
  constexpr int kBlockY = kGroupsPerBlock;
  constexpr int kElemsPerGroup =
      kBlockX * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  // The op's, what its span is made of.
  constexpr int kElemsPerOp = primitives::common::ll_elems_per_op(
      ALGORITHM == Algorithm::two_shot, WORLD, kElemsPerGroup);
  const int m = input_size_m, n = input_size_n;
  // The block takes a band of whole rows, block b the b-th, so a row's
  // residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_per_band = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_per_band);
  const int row1 = min(m, row0 + rows_per_band);
  // THE STAGE (common.cuh): one step's sums, as many whole rows of the
  // band as bytes_per_step holds (rows_per_step; the host refuses a row past
  // a step: row_past_step).
  constexpr int kElemsPerStep =
      BYTES_PER_STEP / static_cast<int>(sizeof(DTYPE));
  static_assert(kElemsPerStep > 0, "a step holds an element");
  __shared__ __attribute__((aligned(16))) DTYPE shared_stage[kElemsPerStep];
  const int rows_per_step = min(
      rows_per_band, primitives::common::rows_per_step(
                         BYTES_PER_STEP, n * static_cast<int>(sizeof(DTYPE))));
  // A wide row's logits: the launch's dynamic shared memory, sized by the
  // launch's blocks.
  extern __shared__ float shared_logits[];
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
  static_assert(ALGORITHM == Algorithm::one_shot || PEERS_PER_GROUP == 1,
                "a two-shot's group is a peer's");
  // The block's last step, the two-shot's: read by the first leaf, advanced by
  // the recvs.
  [[maybe_unused]] uint32_t last_step = kStepNotRead;
  // A step: the exchanges of its rows, their sums into the stage; then the op
  // on them.
  for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
    const int r1 = min(row1, r0 + rows_per_step);
    if constexpr (ALGORITHM == Algorithm::one_shot)
      all_reduce_add_attn_res_rms_norm_ll_one_shot<
          QUANTIZE_INT4, BYTES_PER_THREAD, THREADS_PER_BLOCK, PEERS_PER_GROUP,
          WORLD>(input_ptr, input_stride_m, input_stride_n, m, n, shared_stage,
                 buffers, r0, r1);
    else
      all_reduce_add_attn_res_rms_norm_ll_two_shot<
          QUANTIZE_INT4, BYTES_PER_THREAD, THREADS_PER_BLOCK, WORLD>(
          input_ptr, input_stride_m, input_stride_n, m, n, shared_stage,
          buffers, last_step, r0, r1);
    // THE OP, on the step's rows, their sums in the stage.
    add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE, kElemsPerOp,
                          kBlockX, kBlockY, kWaveSize, kPackBytes>(
        r0, r1, shared_stage, shared_logits, prefix_ptr, prefix_stride_m,
        blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
        qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
        prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
        block_output_stride_m, m, n, num_blocks, eps, output_eps);
  }
}

// LAMPORT, ONE-SHOT, of rows r0 to r1, an exchange (a wave's part) at a time:
// to every rank, then every rank's copy summed into the stage. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int WORLD, typename DTYPE>
DINLINE void all_reduce_add_attn_res_rms_norm_lamport_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int m, int n, DTYPE* shared_stage, const LamportBuffers& buffers,
    uint32_t& last_step, int r0, int r1) {
  constexpr int kElemsPerExchange =
      primitives::common::lamport_elems_per_exchange(
          false, WORLD, BYTES_PER_THREAD, static_cast<int>(sizeof(DTYPE)));
  for (int offset = r0 * n; offset < r1 * n; offset += kElemsPerExchange) {
    const int count = min(kElemsPerExchange, r1 * n - offset);
    send_all::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD>(
        input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
        offset, count);
    recv_reduce::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD>(
        input_ptr, input_stride_m, input_stride_n, shared_stage,
        int64_t{r0} * n, m, n, buffers, last_step, offset, count);
  }
}

// When the op's own rows are brought near: 1 before the first sends, 2 after.
constexpr int kWarm = 1;

// THE OP'S OWN ROWS BROUGHT INTO THE CACHE, the values dropped: a load a
// 128-byte line of each tensor the op reads after the exchange. A wave takes a
// tensor, or two: the prefix, the three weights, the earlier blocks.
template <typename DTYPE>
DINLINE void warm(const DTYPE* prefix_ptr, int64_t prefix_stride_m,
                  const DTYPE* norm_weight_ptr, const DTYPE* qk_weight_ptr,
                  const DTYPE* output_norm_weight_ptr, const DTYPE* blocks_ptr,
                  int64_t blocks_stride_m, int64_t blocks_stride_r,
                  int num_blocks, int row, int n) {
  constexpr int kLineElems = 128 / static_cast<int>(sizeof(DTYPE));
  const int lane = static_cast<int>(threadIdx.x);
  const int wave =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  for (int source = wave; source < 4 + num_blocks;
       source += static_cast<int>(blockDim.y)) {
    const DTYPE* from =
        source == 0   ? (prefix_ptr == nullptr
                             ? nullptr
                             : prefix_ptr + int64_t{row} * prefix_stride_m)
        : source == 1 ? norm_weight_ptr
        : source == 2 ? qk_weight_ptr
        : source == 3 ? output_norm_weight_ptr
                      : blocks_ptr + int64_t{source - 4} * blocks_stride_r +
                            int64_t{row} * blocks_stride_m;
    if (from == nullptr) continue;
    for (int at = lane * kLineElems; at < n; at += kWaveSize * kLineElems)
      (void)*reinterpret_cast<const volatile uint32_t*>(from + at);
  }
}

// LAMPORT, TWO-SHOT, of rows r0 to r1, an exchange (a part a peer) at a time:
// every rank its part, the parts that came summed and the sum to every rank,
// the sums into the stage. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int WORLD, typename DTYPE,
          typename AFTER_SEND>
DINLINE void all_reduce_add_attn_res_rms_norm_lamport_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int m, int n, DTYPE* shared_stage, const LamportBuffers& buffers,
    uint32_t& last_step, int r0, int r1, const AFTER_SEND& after_send) {
  constexpr int kElemsPerPart =
      kWaveSize * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  constexpr int kElemsPerExchange =
      primitives::common::lamport_elems_per_exchange(
          true, WORLD, BYTES_PER_THREAD, static_cast<int>(sizeof(DTYPE)));
  for (int offset = r0 * n; offset < r1 * n; offset += kElemsPerExchange) {
    const int count = min(kElemsPerExchange, r1 * n - offset);
    const primitives::common::Part part = primitives::common::part(
        offset, count, kUnitN<DTYPE, QUANTIZE_INT4>, WORLD, kElemsPerPart);
    send::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD>(
        input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
        part);
    if (offset == r0 * n) after_send();
    primitives::common::LamportUnits<QUANTIZE_INT4, BYTES_PER_THREAD> own;
    recv_reduce_send::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD>(
        input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
        part, own);
    recv::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD>(
        shared_stage, int64_t{r0} * n, buffers, last_step, part, own);
  }
}

// LAMPORT: exact, 16-byte packs, or INT4, a group a thread; a block a wave a
// peer (64 by WORLD threads). A part is what a wave moves, 64 threads by
// bytes_per_thread (16 or 32, an inbox row of 2048 bytes; INT4 64). A step is a
// part (one-shot) or WORLD parts (two-shot); a range, whole rows (common.cuh).
// The op's step takes the block's threads flat, a tile of 64 by WORLD threads
// by bytes_per_thread.
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int ATTN_RES_BLOCKS_PER_STEP, int WAVES_PER_EU, int BYTES_PER_STEP,
          int WORLD, typename DTYPE, bool CHUNKED>
__global__ void __launch_bounds__(kWaveSize* WORLD, WAVES_PER_EU)
    all_reduce_add_attn_res_rms_norm_lamport(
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
        int block_output_size_n, LamportBuffers buffers, int num_blocks,
        float eps, float output_eps) {
  static_assert(primitives::common::lamport_bytes_per_thread_fits(
                    QUANTIZE_INT4, BYTES_PER_THREAD),
                "a Lamport part is 64 threads of 16 or 32 bytes, INT4 of 64");
  // The op's, the block's threads by its own bytes a thread.
  constexpr int kElemsPerBlock =
      WORLD * kWaveSize *
      primitives::common::lamport_op_bytes_per_thread(BYTES_PER_THREAD) /
      static_cast<int>(sizeof(DTYPE));
  const int m = input_size_m, n = input_size_n;
  // The block takes a band of whole rows, block b the b-th, so a row's
  // residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_per_band = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_per_band);
  const int row1 = min(m, row0 + rows_per_band);
  // THE STAGE (common.cuh): one step's sums, as many whole rows of the
  // band as bytes_per_step holds (rows_per_step; the host refuses a row past
  // a step: row_past_step).
  constexpr int kElemsPerStep =
      BYTES_PER_STEP / static_cast<int>(sizeof(DTYPE));
  static_assert(kElemsPerStep > 0, "a step holds an element");
  __shared__ __attribute__((aligned(16))) DTYPE shared_stage[kElemsPerStep];
  const int rows_per_step = min(
      rows_per_band, primitives::common::rows_per_step(
                         BYTES_PER_STEP, n * static_cast<int>(sizeof(DTYPE))));
  // A wide row's logits: the launch's dynamic shared memory, sized by the
  // launch's blocks.
  extern __shared__ float shared_logits[];
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
  // The block's last step: read by the first leaf, advanced by the recvs.
  uint32_t last_step = kStepNotRead;
  // A step: the exchanges of its rows, their sums into the stage; then the op
  // on them.
  for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
    const int r1 = min(row1, r0 + rows_per_step);
    const auto warm_rows = [&] {
      for (int row = r0; row < r1; ++row)
        warm(prefix_ptr, prefix_stride_m, norm_weight_ptr, qk_weight_ptr,
             output_norm_weight_ptr, blocks_ptr, blocks_stride_m,
             blocks_stride_r, num_blocks, row, n);
    };
    if constexpr (kWarm == 1) warm_rows();
    if constexpr (ALGORITHM == Algorithm::one_shot)
      all_reduce_add_attn_res_rms_norm_lamport_one_shot<
          QUANTIZE_INT4, BYTES_PER_THREAD, WORLD>(
          input_ptr, input_stride_m, input_stride_n, m, n, shared_stage,
          buffers, last_step, r0, r1);
    else
      all_reduce_add_attn_res_rms_norm_lamport_two_shot<
          QUANTIZE_INT4, BYTES_PER_THREAD, WORLD>(
          input_ptr, input_stride_m, input_stride_n, m, n, shared_stage,
          buffers, last_step, r0, r1, [&] {
            if constexpr (kWarm == 2) warm_rows();
          });
    // THE OP, on the step's rows, their sums in the stage.
    add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE,
                          kElemsPerBlock, kWaveSize, WORLD, kWaveSize,
                          kPackBytes>(
        r0, r1, shared_stage, shared_logits, prefix_ptr, prefix_stride_m,
        blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
        qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
        prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
        block_output_stride_m, m, n, num_blocks, eps, output_eps);
  }
}

// The instances the build compiles, each in its build's own file (builds.py):
// declared, so that no file that names one instantiates it.
#include "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_instances.inc"

}  // namespace
   // hip_custom_communicator::kernels::all_reduce_add_attn_res_rms_norm
