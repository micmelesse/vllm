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
using primitives::add_attn_res_rms_norm::add_attn_res_rms_norm_after_blocks;
using primitives::add_attn_res_rms_norm::attn_res_blocks;
using primitives::add_attn_res_rms_norm::carry_slot;
namespace recv_copy = primitives::recv_copy;
namespace recv_reduce_copy = primitives::recv_reduce_copy;
namespace recv_reduce_send = primitives::recv_reduce_send;
namespace send = primitives::send;
namespace send_all = primitives::send_all;

enum class Algorithm { one_shot, two_shot };

// SIMPLE_PUSH. A block is one row of threads_per_block threads; a tile is
// threads_per_block by bytes_per_thread of a row. One-shot: exact. Two-shot:
// exact or INT4.
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, int ATTN_RES_BLOCKS_PER_STEP, int WAVES_PER_EU,
          int WORLD, typename DTYPE, bool CHUNKED, bool TAIL, bool ZERO_COPY>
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
  constexpr int kTileN =
      THREADS_PER_BLOCK * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  constexpr int kPackElems = traits<DTYPE, kPackBytes>::N;
  // A step's rows: as many as a chunk of the inbox holds (REGIONS).
  const int chunk_size_m = buffers.inbox.size_m;
  const int m = input_size_m, n = input_size_n;
  // The block takes a band of whole rows, block b the b-th, so a row's
  // residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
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
    // A range is a whole row where the block's registers hold one (!CHUNKED),
    // else chunk_size_m tiles. Each: to every rank (send_all), every rank's
    // copy summed and stored (recv_reduce_copy), the op on the rows that end
    // in it.
    constexpr int kRangeTileN =
        (kTileN + kPackElems - 1) / kPackElems * kPackElems;
    const int range = CHUNKED ? chunk_size_m * kRangeTileN : n;
    for (int offset = row0 * n; offset < row1 * n; offset += range) {
      const int count = min(range, row1 * n - offset);
      send_all::simple_push<false, DTYPE, WORLD, 1, kTileN, kBlockX, 1,
                            kWaveSize, kPackBytes>(input_ptr, input_stride_m,
                                                   input_stride_n, m, n,
                                                   buffers, offset, count);
      recv_reduce_copy::simple_push<false, DTYPE, WORLD, 1, kTileN, kBlockX, 1,
                                    kWaveSize, kPackBytes>(
          output_ptr, output_stride_m, output_stride_n, m, n, buffers, offset,
          count);
      // THE OP, on the rows whose last element this range held.
      add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE, kTileN,
                            kBlockX, 1, kWaveSize, kPackBytes>(
          offset / n, (offset + count) / n, prefix_ptr, prefix_stride_m,
          blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
          qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
          prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
          block_output_stride_m, m, n, num_blocks, eps, output_eps);
    }
  } else {
    static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                  "an INT4 part is quantized on the send, so it is not the "
                  "source");
    // A part is a rank's share of a row's tile; a step is one part a peer,
    // up to chunk_size_m of the slot's rows: whole rows a range where a row's
    // parts fit a step, else a piece of a row. Each: every rank its part
    // (send), the parts that came summed and the sum to every rank
    // (recv_reduce_send), the sums stored (recv_copy), the op on the rows
    // that end in it.
    constexpr int kShareN = (kTileN + WORLD - 1) / WORLD;
    constexpr int kPartN =
        QUANTIZE_INT4 ? kBlockX / WORLD * kInt4Group
                      : (kShareN + kPackElems - 1) / kPackElems * kPackElems;
    const int step = WORLD * chunk_size_m * kPartN;
    const int range = step >= n ? step / n * n : step;
    for (int offset = row0 * n; offset < row1 * n; offset += range) {
      const int count = min(range, row1 * n - offset);
      send::simple_push<DTYPE, WORLD, kPartN, kBlockX, 1, kWaveSize, kPackBytes,
                        false, TAIL, ZERO_COPY, QUANTIZE_INT4>(
          input_ptr, input_stride_m, input_stride_n, m, n, buffers, offset,
          count);
      recv_reduce_send::simple_push<DTYPE, WORLD, kPartN, kBlockX, 1, kWaveSize,
                                    kPackBytes, false, TAIL, ZERO_COPY,
                                    QUANTIZE_INT4>(
          m, n, buffers, zero_copy_inputs, offset, count);
      recv_copy::simple_push<DTYPE, WORLD, kPartN, kBlockX, 1, kWaveSize,
                             kPackBytes, false, TAIL, QUANTIZE_INT4>(
          output_ptr, output_stride_m, output_stride_n, m, n, buffers, offset,
          count);
      // THE OP, on the rows whose last element this range held.
      add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE, kTileN,
                            kBlockX, 1, kWaveSize, kPackBytes>(
          offset / n, (offset + count) / n, prefix_ptr, prefix_stride_m,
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
          int WORLD, typename DTYPE, bool CHUNKED, bool TAIL, bool ZERO_COPY>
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
  constexpr int kTileN =
      THREADS_PER_BLOCK * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  constexpr int kPackElems = traits<DTYPE, kPackBytes>::N;
  // A step's rows: as many as a chunk of the inbox holds (REGIONS).
  const int chunk_size_m = buffers.inbox.size_m;
  const int m = input_size_m, n = input_size_n;
  // The block takes a band of whole rows, block b the b-th, so a row's
  // residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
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
    // A range is a whole row where the block's registers hold one (!CHUNKED),
    // else chunk_size_m tiles. Each: to every rank (send_all), every rank's
    // copy summed and stored (recv_reduce_copy), the op on the rows that end
    // in it.
    constexpr int kRangeTileN =
        (kTileN + kPackElems - 1) / kPackElems * kPackElems;
    const int range = CHUNKED ? chunk_size_m * kRangeTileN : n;
    for (int offset = row0 * n; offset < row1 * n; offset += range) {
      const int count = min(range, row1 * n - offset);
      send_all::simple_pull<false, DTYPE, WORLD, 1, kTileN, kBlockX, 1,
                            kWaveSize, kPackBytes>(input_ptr, input_stride_m,
                                                   input_stride_n, m, n,
                                                   buffers, offset, count);
      recv_reduce_copy::simple_pull<false, DTYPE, WORLD, 1, kTileN, kBlockX, 1,
                                    kWaveSize, kPackBytes>(
          output_ptr, output_stride_m, output_stride_n, m, n, buffers, offset,
          count);
      // THE OP, on the rows whose last element this range held.
      add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE, kTileN,
                            kBlockX, 1, kWaveSize, kPackBytes>(
          offset / n, (offset + count) / n, prefix_ptr, prefix_stride_m,
          blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
          qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
          prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
          block_output_stride_m, m, n, num_blocks, eps, output_eps);
    }
  } else {
    static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                  "an INT4 part is quantized on the send, so it is not the "
                  "source");
    // A part is a rank's share of a row's tile; a step is one part a peer,
    // up to chunk_size_m of the slot's rows: whole rows a range where a row's
    // parts fit a step, else a piece of a row. Each: every rank its part
    // (send), the parts that came summed and the sum to every rank
    // (recv_reduce_send), the sums stored (recv_copy), the op on the rows
    // that end in it. ZERO_COPY: the parts are read from
    // each rank's registered input where they lie.
    constexpr int kShareN = (kTileN + WORLD - 1) / WORLD;
    constexpr int kPartN =
        QUANTIZE_INT4 ? kBlockX / WORLD * kInt4Group
                      : (kShareN + kPackElems - 1) / kPackElems * kPackElems;
    const int step = WORLD * chunk_size_m * kPartN;
    const int range = step >= n ? step / n * n : step;
    for (int offset = row0 * n; offset < row1 * n; offset += range) {
      const int count = min(range, row1 * n - offset);
      send::simple_pull<DTYPE, WORLD, kPartN, kBlockX, 1, kWaveSize, kPackBytes,
                        false, TAIL, ZERO_COPY, QUANTIZE_INT4>(
          input_ptr, input_stride_m, input_stride_n, m, n, buffers, offset,
          count);
      recv_reduce_send::simple_pull<DTYPE, WORLD, kPartN, kBlockX, 1, kWaveSize,
                                    kPackBytes, false, TAIL, ZERO_COPY,
                                    QUANTIZE_INT4>(
          m, n, buffers, zero_copy_inputs, offset, count);
      recv_copy::simple_pull<DTYPE, WORLD, kPartN, kBlockX, 1, kWaveSize,
                             kPackBytes, false, TAIL, QUANTIZE_INT4>(
          output_ptr, output_stride_m, output_stride_n, m, n, buffers, offset,
          count);
      // THE OP, on the rows whose last element this range held.
      add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE, kTileN,
                            kBlockX, 1, kWaveSize, kPackBytes>(
          offset / n, (offset + count) / n, prefix_ptr, prefix_stride_m,
          blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
          qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
          prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
          block_output_stride_m, m, n, num_blocks, eps, output_eps);
    }
  }
}

// LL: the one-shot, exact. A block is rows_per_block rows of
// threads_per_block / rows_per_block threads, each row a share of the peers;
// a row's tile is its threads by bytes_per_thread. An LL line is half data,
// so a pack is no wider than a line's payload. The op's step takes the
// block's threads flat.
template <int BYTES_PER_THREAD, int THREADS_PER_BLOCK, int ROWS_PER_BLOCK,
          int ATTN_RES_BLOCKS_PER_STEP, int WAVES_PER_EU, int WORLD,
          typename DTYPE, bool CHUNKED>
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
  constexpr int kBlockX = THREADS_PER_BLOCK / ROWS_PER_BLOCK;
  constexpr int kBlockY = ROWS_PER_BLOCK;
  constexpr int kTileN =
      kBlockX * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  constexpr int kPackElems =
      (kPackBytes < kLinePayloadBytes ? kPackBytes : kLinePayloadBytes) /
      static_cast<int>(sizeof(DTYPE));
  constexpr int kRangeTileN =
      (kTileN + kPackElems - 1) / kPackElems * kPackElems;
  const int m = input_size_m, n = input_size_n;
  // The block takes a band of whole rows, block b the b-th, so a row's
  // residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
  // A range is a whole row where the block's registers hold one (!CHUNKED),
  // else a tile: LL's inbox holds a row a block.
  const int range = CHUNKED ? kRangeTileN : n;
  for (int offset = row0 * n; offset < row1 * n; offset += range) {
    const int count = min(range, row1 * n - offset);
    send_all::ll<false, DTYPE, WORLD, 1, kTileN, kBlockX, kBlockY, kWaveSize,
                 kPackBytes>(input_ptr, input_stride_m, input_stride_n, m, n,
                             buffers, offset, count);
    recv_reduce_copy::ll<false, DTYPE, WORLD, 1, kTileN, kBlockX, kBlockY,
                         kWaveSize, kPackBytes>(output_ptr, output_stride_m,
                                                output_stride_n, m, n, buffers,
                                                offset, count);
    // THE OP, on the rows whose last element this range held.
    add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE, kTileN,
                          kBlockX, kBlockY, kWaveSize, kPackBytes>(
        offset / n, (offset + count) / n, prefix_ptr, prefix_stride_m,
        blocks_ptr, blocks_stride_m, blocks_stride_r, norm_weight_ptr,
        qk_weight_ptr, output_norm_weight_ptr, prefix_output_ptr,
        prefix_output_stride_m, output_ptr, output_stride_m, block_output_ptr,
        block_output_stride_m, m, n, num_blocks, eps, output_eps);
  }
}

// LAMPORT: exact, 16-byte packs, a block a wave a peer (64 by WORLD threads).
// A part is what a wave moves, 64 threads by bytes_per_thread (16 or 32, an
// inbox row of 2048 bytes). A range is a part (one-shot) or WORLD parts
// (two-shot), whole rows where they fit it. The op's step takes the block's
// threads flat, a tile of 64 by WORLD threads by bytes_per_thread.
template <Algorithm ALGORITHM, int BYTES_PER_THREAD,
          int ATTN_RES_BLOCKS_PER_STEP, int WAVES_PER_EU, int WORLD,
          typename DTYPE, bool CHUNKED>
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
  static_assert(BYTES_PER_THREAD == 16 || BYTES_PER_THREAD == 32,
                "a Lamport part is 64 threads of 16 or 32 bytes");
  constexpr int kPartN =
      kWaveSize * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  constexpr int kStep =
      ALGORITHM == Algorithm::one_shot ? kPartN : WORLD * kPartN;
  constexpr int kOpTileN = WORLD * kPartN;
  const int m = input_size_m, n = input_size_n;
  // The block takes a band of whole rows, block b the b-th, so a row's
  // residual and norms are its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
  const int range = kStep >= n ? kStep / n * n : kStep;
  // A range of one whole row: the softmax over the earlier blocks runs after
  // the send, while the peers' parts travel (attn_res_blocks), and the op
  // after the receives does the rest.
  const bool whole_row = !CHUNKED && range == n;
  // The block's last step: read by the first leaf, advanced by the recvs.
  uint32_t last_step = kStepNotRead;
  for (int offset = row0 * n; offset < row1 * n; offset += range) {
    const int count = min(range, row1 * n - offset);
    const auto blocks_while_waiting = [&]() {
      if constexpr (!CHUNKED) {
        if (whole_row)
          attn_res_blocks<ATTN_RES_BLOCKS_PER_STEP, DTYPE, kOpTileN, kWaveSize,
                          WORLD, kWaveSize, kPackBytes>(
              carry_slot<DTYPE, kOpTileN, kWaveSize, WORLD, kPackBytes>(),
              offset / n, blocks_ptr, blocks_stride_m, blocks_stride_r,
              norm_weight_ptr, qk_weight_ptr, m, n, num_blocks, eps);
      }
    };
    if constexpr (ALGORITHM == Algorithm::one_shot) {
      send_all::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
          input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
          offset, count);
      blocks_while_waiting();
      recv_reduce_copy::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
          input_ptr, input_stride_m, input_stride_n, output_ptr,
          output_stride_m, output_stride_n, m, n, buffers, last_step, offset,
          count);
    } else {
      send::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
          input_ptr, input_stride_m, input_stride_n, m, n, buffers, last_step,
          offset, count);
      blocks_while_waiting();
      recv_reduce_send::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
          input_ptr, input_stride_m, input_stride_n, output_ptr,
          output_stride_m, output_stride_n, m, n, buffers, last_step, offset,
          count);
      recv_copy::lamport<DTYPE, WORLD, BYTES_PER_THREAD>(
          output_ptr, output_stride_m, output_stride_n, m, n, buffers,
          last_step, offset, count);
    }
    if constexpr (!CHUNKED) {
      if (whole_row) {
        add_attn_res_rms_norm_after_blocks<ATTN_RES_BLOCKS_PER_STEP, DTYPE,
                                           kOpTileN, kWaveSize, WORLD,
                                           kWaveSize, kPackBytes>(
            carry_slot<DTYPE, kOpTileN, kWaveSize, WORLD, kPackBytes>(),
            offset / n, prefix_ptr, prefix_stride_m, blocks_ptr,
            blocks_stride_m, blocks_stride_r, norm_weight_ptr, qk_weight_ptr,
            output_norm_weight_ptr, prefix_output_ptr, prefix_output_stride_m,
            output_ptr, output_stride_m, block_output_ptr,
            block_output_stride_m, m, n, num_blocks, eps, output_eps);
        continue;
      }
    }
    // THE OP, on the rows whose last element this range held.
    add_attn_res_rms_norm<ATTN_RES_BLOCKS_PER_STEP, CHUNKED, DTYPE, kOpTileN,
                          kWaveSize, WORLD, kWaveSize, kPackBytes>(
        offset / n, (offset + count) / n, prefix_ptr, prefix_stride_m,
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
