#pragma once

// All-reduce fused with AttnRes and its RMSNorm: a kernel a protocol. A
// kernel's template parameters are its config's fields, in the config's
// order (hip_custom_communicator.json), then the instance's world and dtype,
// then the variants the host picks a call: CHUNKED (a row is more than the
// block's tile), TAIL (INT4: a row ends in a partial group), ZERO_COPY (the
// input is registered). Everything else a kernel needs is derived at its top,
// from those alone.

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
  if constexpr (ALGORITHM == Algorithm::one_shot) {
    static_assert(!QUANTIZE_INT4 && !TAIL && !ZERO_COPY,
                  "the one-shot is exact, its input copied");
    // A step: to every rank (send_all), every rank's copy summed into the
    // stage (recv_reduce), one sync round over the step's rows; then the op
    // on them.
    for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
      const int r1 = min(row1, r0 + rows_per_step);
      const int offset = r0 * n, count = (r1 - r0) * n;
      send_all::simple_push<false, DTYPE, WORLD, kElemsPerBlock, kBlockX, 1,
                            kWaveSize, kPackBytes>(input_ptr, input_stride_m,
                                                   input_stride_n, m, n,
                                                   buffers, offset, count);
      recv_reduce::simple_push<false, DTYPE, WORLD, kElemsPerBlock, kBlockX, 1,
                               kWaveSize, kPackBytes>(
          shared_stage, int64_t{r0} * n, m, n, buffers, offset, count);
      // THE OP, on the step's rows, their sums in the stage.
      add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE,
                            kElemsPerBlock, kBlockX, 1, kWaveSize, kPackBytes>(
          r0, r1, shared_stage, shared_logits, prefix_ptr, prefix_stride_m,
          blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
          qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
          prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
          block_output_stride_m, m, n, num_blocks, eps, output_eps);
    }
  } else {
    static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                  "an INT4 part is quantized on the send, so it is not the "
                  "source");
    constexpr int kElemsPerUnit = kSimpleUnitN<DTYPE, QUANTIZE_INT4>;
    constexpr int kElemsPerLaneGroup =
        static_cast<int>(primitives::common::elems_per_pass(
            true, WORLD, THREADS_PER_BLOCK, BYTES_PER_THREAD, sizeof(DTYPE)));
    // A step: the step's rows in WORLD parts, every rank its part (send),
    // the parts that came summed and the sum to every rank
    // (recv_reduce_send), the sums into the stage (recv), one sync round;
    // then the op on them.
    for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
      const int r1 = min(row1, r0 + rows_per_step);
      const int offset = r0 * n, count = (r1 - r0) * n;
      const primitives::common::Part part = primitives::common::part(
          offset, count, kElemsPerUnit, WORLD, kElemsPerLaneGroup);
      send::simple_push<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK,
                        false, TAIL, ZERO_COPY, QUANTIZE_INT4>(
          input_ptr, input_stride_m, input_stride_n, m, n, buffers, part);
      recv_reduce_send::simple_push<DTYPE, WORLD, BYTES_PER_THREAD,
                                    THREADS_PER_BLOCK, false, TAIL, ZERO_COPY,
                                    QUANTIZE_INT4>(m, n, buffers,
                                                   zero_copy_inputs, part);
      recv::simple_push<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK, TAIL,
                        QUANTIZE_INT4>(shared_stage, int64_t{r0} * n, buffers,
                                       part);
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
  if constexpr (ALGORITHM == Algorithm::one_shot) {
    static_assert(!QUANTIZE_INT4 && !TAIL && !ZERO_COPY,
                  "the one-shot is exact, its input copied");
    // A step: to every rank (send_all), every rank's copy summed into the
    // stage (recv_reduce), one sync round over the step's rows; then the op
    // on them.
    for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
      const int r1 = min(row1, r0 + rows_per_step);
      const int offset = r0 * n, count = (r1 - r0) * n;
      send_all::simple_pull<false, DTYPE, WORLD, kElemsPerBlock, kBlockX, 1,
                            kWaveSize, kPackBytes>(input_ptr, input_stride_m,
                                                   input_stride_n, m, n,
                                                   buffers, offset, count);
      recv_reduce::simple_pull<false, DTYPE, WORLD, kElemsPerBlock, kBlockX, 1,
                               kWaveSize, kPackBytes>(
          shared_stage, int64_t{r0} * n, m, n, buffers, offset, count);
      // THE OP, on the step's rows, their sums in the stage.
      add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE,
                            kElemsPerBlock, kBlockX, 1, kWaveSize, kPackBytes>(
          r0, r1, shared_stage, shared_logits, prefix_ptr, prefix_stride_m,
          blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
          qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
          prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
          block_output_stride_m, m, n, num_blocks, eps, output_eps);
    }
  } else {
    static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                  "an INT4 part is quantized on the send, so it is not the "
                  "source");
    constexpr int kElemsPerUnit = kSimpleUnitN<DTYPE, QUANTIZE_INT4>;
    constexpr int kElemsPerLaneGroup =
        static_cast<int>(primitives::common::elems_per_pass(
            true, WORLD, THREADS_PER_BLOCK, BYTES_PER_THREAD, sizeof(DTYPE)));
    // A step: the step's rows in WORLD parts, every rank its part (send),
    // the parts that came summed and the sum to every rank
    // (recv_reduce_send), the sums into the stage (recv), one sync round;
    // then the op on them.
    for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
      const int r1 = min(row1, r0 + rows_per_step);
      const int offset = r0 * n, count = (r1 - r0) * n;
      const primitives::common::Part part = primitives::common::part(
          offset, count, kElemsPerUnit, WORLD, kElemsPerLaneGroup);
      send::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK,
                        false, TAIL, ZERO_COPY, QUANTIZE_INT4>(
          input_ptr, input_stride_m, input_stride_n, m, n, buffers, part);
      recv_reduce_send::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD,
                                    THREADS_PER_BLOCK, false, TAIL, ZERO_COPY,
                                    QUANTIZE_INT4>(m, n, buffers,
                                                   zero_copy_inputs, part);
      recv::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK, TAIL,
                        QUANTIZE_INT4>(shared_stage, int64_t{r0} * n, buffers,
                                       part);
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
}

// LL: the one-shot, exact or INT4. A block is WORLD / PEERS_PER_GROUP groups
// (rows) of threads, each group PEERS_PER_GROUP peers'; a group's pass is its
// threads by bytes_per_thread. An LL line is half data,
// so a pack is no wider than a line's payload. The op's step takes the
// block's threads flat.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int PEERS_PER_GROUP, int ATTN_RES_BLOCKS_PER_STEP, int WAVES_PER_EU,
          int BYTES_PER_STEP, int WORLD, typename DTYPE, bool CHUNKED>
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
  // A step: as many of LL's exchanges (a group's pass: LL's inbox holds a
  // row a block) as cover the step's rows, then the op on them.
  constexpr int kElemsPerExchange = primitives::common::ll_elems_per_exchange(
      QUANTIZE_INT4, kBlockX, BYTES_PER_THREAD,
      static_cast<int>(sizeof(DTYPE)));
  for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
    const int r1 = min(row1, r0 + rows_per_step);
    for (int offset = r0 * n; offset < r1 * n; offset += kElemsPerExchange) {
      const int count = min(kElemsPerExchange, r1 * n - offset);
      send_all::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX,
                   kBlockY, kWaveSize, kPackBytes>(input_ptr, input_stride_m,
                                                   input_stride_n, m, n,
                                                   buffers, offset, count);
      recv_reduce::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX,
                      kBlockY, kWaveSize, kPackBytes>(
          shared_stage, int64_t{r0} * n, m, n, buffers, offset, count);
    }
    // THE OP, on the step's rows, their sums in the stage.
    add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE,
                          kElemsPerGroup, kBlockX, kBlockY, kWaveSize,
                          kPackBytes>(
        r0, r1, shared_stage, shared_logits, prefix_ptr, prefix_stride_m,
        blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
        qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
        prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
        block_output_stride_m, m, n, num_blocks, eps, output_eps);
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
  static_assert(
      QUANTIZE_INT4
          ? BYTES_PER_THREAD == primitives::common::kLamportInt4BytesPerThread
          : BYTES_PER_THREAD == 16 || BYTES_PER_THREAD == 32,
      "a Lamport part is 64 threads of 16 or 32 bytes, INT4 of 64");
  constexpr int kElemsPerPart =
      kWaveSize * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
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
  // A step: as many of Lamport's exchanges (a wave's part, one-shot; a part
  // a peer, two-shot) as cover the step's rows, then the op on them.
  constexpr int kElemsPerExchange =
      primitives::common::lamport_elems_per_exchange(
          ALGORITHM == Algorithm::two_shot, WORLD, BYTES_PER_THREAD,
          static_cast<int>(sizeof(DTYPE)));
  // The block's last step: read by the first leaf, advanced by the recvs.
  uint32_t last_step = kStepNotRead;
  for (int r0 = row0; r0 < row1; r0 += rows_per_step) {
    const int r1 = min(row1, r0 + rows_per_step);
    for (int offset = r0 * n; offset < r1 * n; offset += kElemsPerExchange) {
      const int count = min(kElemsPerExchange, r1 * n - offset);
      if constexpr (QUANTIZE_INT4 && ALGORITHM == Algorithm::one_shot) {
        send_all::lamport_int4(input_ptr, input_stride_m, input_stride_n, m, n,
                               buffers, last_step, offset, count);
        recv_reduce::lamport_int4<DTYPE, WORLD>(
            input_ptr, input_stride_m, input_stride_n, shared_stage,
            int64_t{r0} * n, m, n, buffers, last_step, offset, count);
      } else if constexpr (QUANTIZE_INT4) {
        const primitives::common::Part part = primitives::common::part(
            offset, count, kInt4Group, WORLD, kElemsPerPart);
        send::lamport_int4(input_ptr, input_stride_m, input_stride_n, m, n,
                           buffers, last_step, part);
        primitives::common::LamportInt4Unit own;
        recv_reduce_send::lamport_int4<DTYPE, WORLD>(
            input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
            part, own);
        recv::lamport_int4(shared_stage, int64_t{r0} * n, buffers, last_step,
                           part, own);
      } else if constexpr (ALGORITHM == Algorithm::one_shot) {
        send_all::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
            input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
            offset, count);
        recv_reduce::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
            input_ptr, input_stride_m, input_stride_n, shared_stage,
            int64_t{r0} * n, m, n, buffers, last_step, offset, count);
      } else {
        const primitives::common::Part part = primitives::common::part(
            offset, count, kPackBytes / static_cast<int>(sizeof(DTYPE)), WORLD,
            kElemsPerPart);
        send::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(input_ptr, input_stride_m,
                                                      input_stride_n, m, n,
                                                      buffers, last_step, part);
        u32x4 own[BYTES_PER_THREAD / 16];
        recv_reduce_send::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
            input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
            part, own);
        recv::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
            shared_stage, int64_t{r0} * n, buffers, last_step, part, own);
      }
    }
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
