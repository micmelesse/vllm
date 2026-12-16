#pragma once

// All-reduce kernels, one a protocol. A kernel's template parameters are its
// config's fields, in the config's order (hip_custom_communicator.json), then
// the instance's world and dtype, then the variants the host picks a call.
// Everything else a kernel needs is derived at its top, from those alone.
//
// THE STRUCTURE, the same for every protocol, top down:
//   all_reduce_<protocol>: the kernel; takes the block's
//     share of the tensor, calls its algorithm.
//   all_reduce_<protocol>_<algorithm>: the order of the
//     sends and receives, primitives alone.
//   <primitive>::<protocol> (primitives/): moves the data and sees it arrive.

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

namespace hip_custom_communicator::kernels::all_reduce {

using namespace primitives::types;
using namespace primitives::constants;
namespace recv_copy = primitives::recv_copy;
namespace recv_reduce_copy = primitives::recv_reduce_copy;
namespace recv_reduce_send = primitives::recv_reduce_send;
namespace send = primitives::send;
namespace send_all = primitives::send_all;

enum class Algorithm {
  one_shot,
  two_shot,
};

// SIMPLE_PUSH, ONE-SHOT, of the block's band. Exact.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE>
DINLINE void all_reduce_simple_push_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    SimplePushBuffers& buffers) {
  constexpr int kBlockX = THREADS_PER_BLOCK;
  constexpr int kElemsPerBlock = static_cast<int>(
      primitives::common::bytes_per_block(THREADS_PER_BLOCK, BYTES_PER_THREAD) /
      sizeof(DTYPE));
  // THE STEP (common.cuh, THE SPLIT): at most passes_per_inbox_tile passes of
  // the block, the inbox's rows (it holds one step a bank, REGIONS). Block b
  // takes its band of the tensor, row-major, in equal steps (BAND).
  const int passes_per_inbox_tile = buffers.inbox.size_m;
  const int elems_per_inbox_tile = passes_per_inbox_tile * kElemsPerBlock;
  const int grid = static_cast<int>(gridDim.x);
  const int elems_per_call = input_size_m * input_size_n;
  constexpr int kElemsPerUnit = kUnitN<DTYPE, QUANTIZE_INT4>;
  // Each step: to every rank (send_all), then every rank's copy summed
  // and stored (recv_reduce_copy).
  const primitives::common::Band band = primitives::common::band(
      static_cast<int>(blockIdx.x), grid, elems_per_call, kElemsPerUnit,
      elems_per_inbox_tile);
  for (int offset = band.begin; offset < band.end;
       offset += band.elems_per_step) {
    const int count = min(band.elems_per_step, band.end - offset);
    send_all::simple_push<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerBlock, kBlockX,
                          1, kWaveSize, kPackBytes>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        buffers, offset, count);
    recv_reduce_copy::simple_push<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerBlock,
                                  kBlockX, 1, kWaveSize, kPackBytes>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, buffers, offset, count);
  }
}

// SIMPLE_PUSH, TWO-SHOT, of the block's band. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE, bool CONTIGUOUS, bool TAIL>
DINLINE void all_reduce_simple_push_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    SimplePushBuffers& buffers, const ZeroCopyInputs& zero_copy_inputs) {
  constexpr int kElemsPerBlock = static_cast<int>(
      primitives::common::bytes_per_block(THREADS_PER_BLOCK, BYTES_PER_THREAD) /
      sizeof(DTYPE));
  // THE STEP (common.cuh, THE SPLIT): at most passes_per_inbox_tile passes of
  // the block, the inbox's rows (it holds one step a bank, REGIONS). Block b
  // takes its band of the tensor, row-major, in equal steps (BAND).
  const int passes_per_inbox_tile = buffers.inbox.size_m;
  const int elems_per_inbox_tile = passes_per_inbox_tile * kElemsPerBlock;
  const int grid = static_cast<int>(gridDim.x);
  const int elems_per_call = input_size_m * input_size_n;
  constexpr int kElemsPerUnit = kUnitN<DTYPE, QUANTIZE_INT4>;
  constexpr int kElemsPerLaneGroup =
      static_cast<int>(primitives::common::elems_per_pass(
          true, WORLD, THREADS_PER_BLOCK, BYTES_PER_THREAD, sizeof(DTYPE)));
  // Each step: every rank its part (send), the parts that came summed and
  // the sum to every rank (recv_reduce_send), the sums stored (recv_copy).
  const primitives::common::Band band = primitives::common::band(
      static_cast<int>(blockIdx.x), grid, elems_per_call, kElemsPerUnit,
      elems_per_inbox_tile);
  for (int offset = band.begin; offset < band.end;
       offset += band.elems_per_step) {
    const int count = min(band.elems_per_step, band.end - offset);
    const primitives::common::Part part = primitives::common::part(
        offset, count, kElemsPerUnit, WORLD, kElemsPerLaneGroup);
    send::simple_push<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK,
                      CONTIGUOUS, TAIL, false, QUANTIZE_INT4>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        buffers, part);
    recv_reduce_send::simple_push<DTYPE, WORLD, BYTES_PER_THREAD,
                                  THREADS_PER_BLOCK, CONTIGUOUS, TAIL, false,
                                  QUANTIZE_INT4>(
        input_size_m, input_size_n, buffers, zero_copy_inputs, part);
    recv_copy::simple_push<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK,
                           CONTIGUOUS, TAIL, QUANTIZE_INT4>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, buffers, part);
  }
}

// SIMPLE_PUSH. A block is one row of threads_per_block threads; a tile is
// threads_per_block by bytes_per_thread. One-shot: exact. Two-shot: exact or
// INT4; CONTIGUOUS (the tensor is one run) and TAIL (INT4: a row ends in a
// partial group) are the host's, from the call.
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, int WAVES_PER_EU, int WORLD, typename DTYPE,
          bool CONTIGUOUS, bool TAIL>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, WAVES_PER_EU)
    all_reduce_simple_push(const DTYPE* __restrict__ input_ptr,
                           int64_t input_stride_m, int64_t input_stride_n,
                           int input_size_m, int input_size_n,
                           DTYPE* __restrict__ output_ptr,
                           int64_t output_stride_m, int64_t output_stride_n,
                           int output_size_m, int output_size_n,
                           SimplePushBuffers buffers,
                           ZeroCopyInputs zero_copy_inputs) {
#if HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER
  const uint64_t timer_start = wall_clock64();
#endif
  static_assert(ALGORITHM == Algorithm::two_shot || (!CONTIGUOUS && !TAIL),
                "the one-shot's last group is sent whole");
  if constexpr (ALGORITHM == Algorithm::one_shot)
    all_reduce_simple_push_one_shot<QUANTIZE_INT4, BYTES_PER_THREAD,
                                    THREADS_PER_BLOCK, WORLD>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, buffers);
  else
    all_reduce_simple_push_two_shot<QUANTIZE_INT4, BYTES_PER_THREAD,
                                    THREADS_PER_BLOCK, WORLD, DTYPE, CONTIGUOUS,
                                    TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, buffers,
        zero_copy_inputs);
#if HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER
  if (threadIdx.x == 0 && blockIdx.x % 64 == 0)
    printf(
        "wait_timer simple_push rank %d block %u step %u total %llu "
        "waited_reduce "
        "%llu waited_copy %llu\n",
        buffers.rank, blockIdx.x, buffers.step,
        static_cast<unsigned long long>(wall_clock64() - timer_start),
        static_cast<unsigned long long>(buffers.waited_reduce),
        static_cast<unsigned long long>(buffers.waited_copy));
#endif
}

// SIMPLE_PULL, ONE-SHOT, of the block's band. Exact.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE>
DINLINE void all_reduce_simple_pull_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    SimplePullBuffers& buffers) {
  constexpr int kBlockX = THREADS_PER_BLOCK;
  constexpr int kElemsPerBlock = static_cast<int>(
      primitives::common::bytes_per_block(THREADS_PER_BLOCK, BYTES_PER_THREAD) /
      sizeof(DTYPE));
  // THE STEP (common.cuh, THE SPLIT): at most passes_per_inbox_tile passes of
  // the block, the inbox's rows (it holds one step a bank, REGIONS). Block b
  // takes its band of the tensor, row-major, in equal steps (BAND).
  const int passes_per_inbox_tile = buffers.inbox.size_m;
  const int elems_per_inbox_tile = passes_per_inbox_tile * kElemsPerBlock;
  const int grid = static_cast<int>(gridDim.x);
  const int elems_per_call = input_size_m * input_size_n;
  constexpr int kElemsPerUnit = kUnitN<DTYPE, QUANTIZE_INT4>;
  // Each step: to every rank (send_all), then every rank's copy summed
  // and stored (recv_reduce_copy).
  const primitives::common::Band band = primitives::common::band(
      static_cast<int>(blockIdx.x), grid, elems_per_call, kElemsPerUnit,
      elems_per_inbox_tile);
  for (int offset = band.begin; offset < band.end;
       offset += band.elems_per_step) {
    const int count = min(band.elems_per_step, band.end - offset);
    send_all::simple_pull<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerBlock, kBlockX,
                          1, kWaveSize, kPackBytes>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        buffers, offset, count);
    recv_reduce_copy::simple_pull<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerBlock,
                                  kBlockX, 1, kWaveSize, kPackBytes>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, buffers, offset, count);
  }
}

// SIMPLE_PULL, TWO-SHOT, of the block's band. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
DINLINE void all_reduce_simple_pull_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    SimplePullBuffers& buffers, const ZeroCopyInputs& zero_copy_inputs) {
  constexpr int kElemsPerBlock = static_cast<int>(
      primitives::common::bytes_per_block(THREADS_PER_BLOCK, BYTES_PER_THREAD) /
      sizeof(DTYPE));
  // THE STEP (common.cuh, THE SPLIT): at most passes_per_inbox_tile passes of
  // the block, the inbox's rows (it holds one step a bank, REGIONS). Block b
  // takes its band of the tensor, row-major, in equal steps (BAND).
  const int passes_per_inbox_tile = buffers.inbox.size_m;
  const int elems_per_inbox_tile = passes_per_inbox_tile * kElemsPerBlock;
  const int grid = static_cast<int>(gridDim.x);
  const int elems_per_call = input_size_m * input_size_n;
  constexpr int kElemsPerUnit = kUnitN<DTYPE, QUANTIZE_INT4>;
  constexpr int kElemsPerLaneGroup =
      static_cast<int>(primitives::common::elems_per_pass(
          true, WORLD, THREADS_PER_BLOCK, BYTES_PER_THREAD, sizeof(DTYPE)));
  // Each step: every rank its part (send), the parts that came summed and
  // the sum to every rank (recv_reduce_send), the sums stored (recv_copy).
  const primitives::common::Band band = primitives::common::band(
      static_cast<int>(blockIdx.x), grid, elems_per_call, kElemsPerUnit,
      elems_per_inbox_tile);
  for (int offset = band.begin; offset < band.end;
       offset += band.elems_per_step) {
    const int count = min(band.elems_per_step, band.end - offset);
    const primitives::common::Part part = primitives::common::part(
        offset, count, kElemsPerUnit, WORLD, kElemsPerLaneGroup);
    send::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK,
                      CONTIGUOUS, TAIL, ZERO_COPY, QUANTIZE_INT4>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        buffers, part);
    recv_reduce_send::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD,
                                  THREADS_PER_BLOCK, CONTIGUOUS, TAIL,
                                  ZERO_COPY, QUANTIZE_INT4>(
        input_size_m, input_size_n, buffers, zero_copy_inputs, part);
    recv_copy::simple_pull<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK,
                           CONTIGUOUS, TAIL, QUANTIZE_INT4>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, buffers, part);
  }
}

// SIMPLE_PULL: simple_push's, the peers' data read from them. ZERO_COPY (an
// exact two-shot whose input is registered): the parts are read from each
// rank's input where they lie; the host's, from the call.
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, int WAVES_PER_EU, int WORLD, typename DTYPE,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, WAVES_PER_EU)
    all_reduce_simple_pull(const DTYPE* __restrict__ input_ptr,
                           int64_t input_stride_m, int64_t input_stride_n,
                           int input_size_m, int input_size_n,
                           DTYPE* __restrict__ output_ptr,
                           int64_t output_stride_m, int64_t output_stride_n,
                           int output_size_m, int output_size_n,
                           SimplePullBuffers buffers,
                           ZeroCopyInputs zero_copy_inputs) {
#if HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER
  const uint64_t timer_start = wall_clock64();
#endif
  static_assert(
      ALGORITHM == Algorithm::two_shot || (!CONTIGUOUS && !TAIL && !ZERO_COPY),
      "the one-shot's input is copied, its last group whole");
  static_assert(!ZERO_COPY || !QUANTIZE_INT4, "zero-copy is exact");
  if constexpr (ALGORITHM == Algorithm::one_shot)
    all_reduce_simple_pull_one_shot<QUANTIZE_INT4, BYTES_PER_THREAD,
                                    THREADS_PER_BLOCK, WORLD>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, buffers);
  else
    all_reduce_simple_pull_two_shot<QUANTIZE_INT4, BYTES_PER_THREAD,
                                    THREADS_PER_BLOCK, WORLD, DTYPE, CONTIGUOUS,
                                    TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, buffers,
        zero_copy_inputs);
#if HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER
  if (threadIdx.x == 0 && blockIdx.x % 64 == 0)
    printf(
        "wait_timer simple_pull rank %d block %u step %u total %llu "
        "waited_reduce "
        "%llu waited_copy %llu\n",
        buffers.rank, blockIdx.x, buffers.step,
        static_cast<unsigned long long>(wall_clock64() - timer_start),
        static_cast<unsigned long long>(buffers.waited_reduce),
        static_cast<unsigned long long>(buffers.waited_copy));
#endif
}

// LL, ONE-SHOT, of the block's exchanges. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int PEERS_PER_GROUP, int WORLD, typename DTYPE>
DINLINE void all_reduce_ll_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n, LlBuffers& buffers) {
  constexpr int kGroupsPerBlock = WORLD / PEERS_PER_GROUP;
  constexpr int kBlockX = THREADS_PER_BLOCK / kGroupsPerBlock;
  constexpr int kBlockY = kGroupsPerBlock;
  constexpr int kElemsPerGroup =
      kBlockX * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  constexpr int kPackElems =
      QUANTIZE_INT4
          ? traits<DTYPE, kPackBytes>::N
          : (kPackBytes < kLinePayloadBytes ? kPackBytes : kLinePayloadBytes) /
                static_cast<int>(sizeof(DTYPE));
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  // An exchange is a group's pass, whole units: LL's inbox holds a row a
  // block.
  constexpr int kElemsPerExchange =
      (kElemsPerGroup + kUnit - 1) / kUnit * kUnit;
  const int grid = static_cast<int>(gridDim.x);
  const int total = input_size_m * input_size_n;
  for (int offset = static_cast<int>(blockIdx.x) * kElemsPerExchange;
       offset < total; offset += grid * kElemsPerExchange) {
    const int count = min(kElemsPerExchange, total - offset);
    send_all::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX, kBlockY,
                 kWaveSize, kPackBytes>(input_ptr, input_stride_m,
                                        input_stride_n, input_size_m,
                                        input_size_n, buffers, offset, count);
    recv_reduce_copy::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX,
                         kBlockY, kWaveSize, kPackBytes>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, buffers, offset, count);
  }
}

// LL, TWO-SHOT, of the block's exchanges, a group's pass a peer each. Exact or
// INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE>
DINLINE void all_reduce_ll_two_shot(const DTYPE* input_ptr,
                                    int64_t input_stride_m,
                                    int64_t input_stride_n, int input_size_m,
                                    int input_size_n, DTYPE* output_ptr,
                                    int64_t output_stride_m,
                                    int64_t output_stride_n, LlBuffers& buffers,
                                    uint32_t& last_step) {
  constexpr int kBlockX = THREADS_PER_BLOCK / WORLD;
  constexpr int kElemsPerGroup = primitives::common::ll_elems_per_exchange(
      QUANTIZE_INT4, kBlockX, BYTES_PER_THREAD,
      static_cast<int>(sizeof(DTYPE)));
  constexpr int kElemsPerExchange = WORLD * kElemsPerGroup;
  const int grid = static_cast<int>(gridDim.x);
  const int total = input_size_m * input_size_n;
  for (int offset = static_cast<int>(blockIdx.x) * kElemsPerExchange;
       offset < total; offset += grid * kElemsPerExchange) {
    const int count = min(kElemsPerExchange, total - offset);
    const primitives::common::Part part = primitives::common::part(
        offset, count, kUnitN<DTYPE, QUANTIZE_INT4>, WORLD, kElemsPerGroup);
    send::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX, kPackBytes>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        buffers, last_step, part);
    primitives::common::LlPacks<primitives::common::kLlPacks<
        QUANTIZE_INT4, DTYPE, kElemsPerGroup, kBlockX, kPackBytes>>
        own;
    recv_reduce_send::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX,
                         kPackBytes>(input_ptr, input_stride_m, input_stride_n,
                                     input_size_m, input_size_n, buffers,
                                     last_step, part, own);
    recv_copy::ll<QUANTIZE_INT4, DTYPE, WORLD, kElemsPerGroup, kBlockX,
                  kPackBytes>(output_ptr, output_stride_m, output_stride_n,
                              input_size_m, input_size_n, buffers, last_step,
                              part, own);
  }
}

// LL: the one-shot and the two-shot (peers_per_group 1), exact or INT4. A block
// is WORLD / PEERS_PER_GROUP groups (rows) of threads, each group
// PEERS_PER_GROUP peers'; a group's pass is its threads by bytes_per_thread. An
// LL line is half data, so an exact pack is no wider than a line's payload.
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, int PEERS_PER_GROUP, int WAVES_PER_EU,
          int WORLD, typename DTYPE>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, WAVES_PER_EU)
    all_reduce_ll(const DTYPE* __restrict__ input_ptr, int64_t input_stride_m,
                  int64_t input_stride_n, int input_size_m, int input_size_n,
                  DTYPE* __restrict__ output_ptr, int64_t output_stride_m,
                  int64_t output_stride_n, int output_size_m, int output_size_n,
                  LlBuffers buffers) {
  static_assert(ALGORITHM == Algorithm::one_shot || PEERS_PER_GROUP == 1,
                "a two-shot's group is a peer's");
  // The block's last step, the two-shot's: read by the first leaf, advanced by
  // the recvs.
  [[maybe_unused]] uint32_t last_step = kStepNotRead;
  if constexpr (ALGORITHM == Algorithm::one_shot)
    all_reduce_ll_one_shot<QUANTIZE_INT4, BYTES_PER_THREAD, THREADS_PER_BLOCK,
                           PEERS_PER_GROUP, WORLD>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, buffers);
  else
    all_reduce_ll_two_shot<QUANTIZE_INT4, BYTES_PER_THREAD, THREADS_PER_BLOCK,
                           WORLD>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, buffers, last_step);
}

// LAMPORT, ONE-SHOT, of the block's exchanges, a part each. Exact or INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE>
DINLINE void all_reduce_lamport_one_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    const LamportBuffers& buffers, uint32_t& last_step) {
  constexpr int kElemsPerPart = THREADS_PER_BLOCK / WORLD * BYTES_PER_THREAD /
                                static_cast<int>(sizeof(DTYPE));
  constexpr int kRange = kElemsPerPart;
  const int grid = static_cast<int>(gridDim.x);
  const int total = input_size_m * input_size_n;
  for (int offset = static_cast<int>(blockIdx.x) * kRange; offset < total;
       offset += grid * kRange) {
    const int count = min(kRange, total - offset);
    send_all::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD,
                      THREADS_PER_BLOCK>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        buffers, last_step, offset, count);
    recv_reduce_copy::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD,
                              THREADS_PER_BLOCK>(
        input_ptr, input_stride_m, input_stride_n, output_ptr, output_stride_m,
        output_stride_n, input_size_m, input_size_n, buffers, last_step, offset,
        count);
  }
}

// LAMPORT, TWO-SHOT, of the block's exchanges, WORLD parts each. Exact or
// INT4.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD, int THREADS_PER_BLOCK,
          int WORLD, typename DTYPE>
DINLINE void all_reduce_lamport_two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    const LamportBuffers& buffers, uint32_t& last_step) {
  constexpr int kElemsPerPart = THREADS_PER_BLOCK / WORLD * BYTES_PER_THREAD /
                                static_cast<int>(sizeof(DTYPE));
  constexpr int kRange = WORLD * kElemsPerPart;
  const int grid = static_cast<int>(gridDim.x);
  const int total = input_size_m * input_size_n;
  for (int offset = static_cast<int>(blockIdx.x) * kRange; offset < total;
       offset += grid * kRange) {
    const int count = min(kRange, total - offset);
    const primitives::common::Part part = primitives::common::part(
        offset, count, kUnitN<DTYPE, QUANTIZE_INT4>, WORLD, kElemsPerPart);
    send::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD,
                  THREADS_PER_BLOCK>(input_ptr, input_stride_m, input_stride_n,
                                     input_size_m, input_size_n, buffers,
                                     last_step, part);
    // This rank's own part is read from the input and its sum kept in
    // registers, then stored with the peers': a rank's own part crosses no
    // inbox.
    primitives::common::LamportUnits<QUANTIZE_INT4, BYTES_PER_THREAD> own;
    recv_reduce_send::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD,
                              THREADS_PER_BLOCK>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        buffers, last_step, part, own);
    recv_copy::lamport<QUANTIZE_INT4, DTYPE, WORLD, BYTES_PER_THREAD,
                       THREADS_PER_BLOCK>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, buffers, last_step, part, own);
  }
}

// LAMPORT: exact, 16-byte packs, or INT4 groups; a block
// THREADS_PER_BLOCK / WORLD threads a peer, whole waves. A part is what a
// peer's threads move, by bytes_per_thread, within an inbox row; the host's
// grid covers the tensor with ranges of a part (one-shot) or WORLD parts
// (two-shot).
template <Algorithm ALGORITHM, bool QUANTIZE_INT4, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, int WAVES_PER_EU, int WORLD, typename DTYPE>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, WAVES_PER_EU)
    all_reduce_lamport(const DTYPE* __restrict__ input_ptr,
                       int64_t input_stride_m, int64_t input_stride_n,
                       int input_size_m, int input_size_n,
                       DTYPE* __restrict__ output_ptr, int64_t output_stride_m,
                       int64_t output_stride_n, int output_size_m,
                       int output_size_n, LamportBuffers buffers) {
  static_assert(primitives::common::lamport_bytes_per_thread_fits(
                    QUANTIZE_INT4, BYTES_PER_THREAD),
                "a Lamport thread moves whole packs, or whole INT4 groups");
  static_assert(primitives::common::lamport_threads_per_block_fits(
                    THREADS_PER_BLOCK, WORLD),
                "a Lamport block is whole waves a peer");
  // The block's last step: read by the first leaf, advanced by the recvs.
  uint32_t last_step = kStepNotRead;
  // The kernel's arguments its leaves use, named here so that their loads
  // are issued at once with the range's. Loaded where each is first used, a
  // thread waited for them four times before its first send (643, 409, 355
  // and 304 cycles at 8 tokens).
  asm volatile("" ::"r"(input_ptr), "r"(input_stride_n), "r"(output_ptr),
               "r"(buffers.rank), "r"(buffers.inbox.own),
               "r"(buffers.inbox.stride_slot), "r"(buffers.inbox.stride_m),
               "r"(buffers.inbox.size_m), "r"(buffers.steps.ptr),
               "r"(buffers.steps.stride_block));
  if constexpr (ALGORITHM == Algorithm::one_shot)
    all_reduce_lamport_one_shot<QUANTIZE_INT4, BYTES_PER_THREAD,
                                THREADS_PER_BLOCK, WORLD>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, buffers, last_step);
  else
    all_reduce_lamport_two_shot<QUANTIZE_INT4, BYTES_PER_THREAD,
                                THREADS_PER_BLOCK, WORLD>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, buffers, last_step);
}

// The instances the build compiles, each in its build's own file (builds.py):
// declared, so that no file that names one instantiates it.
#include "hip_custom_communicator_all_reduce_instances.inc"

}  // namespace hip_custom_communicator::kernels::all_reduce
