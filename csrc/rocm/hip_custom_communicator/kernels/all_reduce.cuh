#pragma once

// All-reduce kernels, one function per algorithm.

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
using primitives::recv_copy::recv_copy;
using primitives::recv_reduce_copy::recv_reduce_copy;
using primitives::recv_reduce_send::recv_reduce_send;
using primitives::send::send;
using primitives::send_all::send_all;

enum class Algorithm {
  one_shot,
  two_shot,
};

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL, int BYTES_PER_THREAD>
DINLINE void one_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                      int64_t input_stride_n, int input_size_m,
                      int input_size_n, DTYPE* output_ptr,
                      int64_t output_stride_m, int64_t output_stride_n,
                      ProtocolBuffers& protocol_buffers, int chunk_size_m) {
  // Lamport's knob, the bytes a thread moves of a part (the host's, from the
  // config); the other protocols do not read it. A Lamport build is a wave a
  // peer, exact, 16-byte packs.
  constexpr int kBytesPerThread = BYTES_PER_THREAD;
  static_assert(PROTOCOL != Protocol::lamport ||
                    (TILE_M == 1 && !QUANTIZE_INT4 && PACK_BYTES == 16 &&
                     BLOCK_X == WAVE_SIZE && BLOCK_Y == WORLD &&
                     kBytesPerThread > 0 && kBytesPerThread % 16 == 0),
                "a Lamport build is a wave a peer of whole packs");
  // THE CHUNKING. A step carries as many elements as the block's inbox slot
  // holds (its rows of kTileN; LL and Lamport: one row), or fewer so that
  // every block has a range. Block b takes ranges b, b + grid, ... of the
  // tensor, row-major.
  constexpr int kPackElems =
      kTilePackElems<PROTOCOL, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  const int grid = static_cast<int>(gridDim.x);
  const int total = input_size_m * input_size_n;
  // Lamport's range is what a wave moves, a part a peer: a constant, the
  // host's grid covering the tensor with it.
  int range = 64 * kBytesPerThread / static_cast<int>(sizeof(DTYPE));
  if constexpr (PROTOCOL != Protocol::lamport) {
    const int spread = ((total + kTileN - 1) / kTileN + grid - 1) / grid;
    range = max(1, min(chunk_size_m, spread)) * kTileN;
  }
  // Each range: the range to every rank (send_all), then every rank's copy of
  // it summed and stored (recv_reduce_copy). The ranks meet only inside the
  // two.
  // The block's last step, the Lamport leaves' alone: read by the first,
  // advanced by the recv.
  uint32_t last_step = kStepNotRead;
  // Lamport: the kernel's arguments its leaves use, named here so that their
  // loads are issued at once with the range's. Loaded where each is first
  // used, a thread waited for them four times before its first send (643,
  // 409, 355 and 304 cycles at 8 tokens).
  if constexpr (PROTOCOL == Protocol::lamport) {
    const LamportBuffers& buffers = protocol_buffers.lamport;
    asm volatile("" ::"r"(input_ptr), "r"(input_stride_n), "r"(output_ptr),
                 "r"(buffers.rank), "r"(buffers.inbox.own),
                 "r"(buffers.inbox.stride_slot), "r"(buffers.inbox.stride_m),
                 "r"(buffers.inbox.size_m), "r"(buffers.steps.ptr),
                 "r"(buffers.steps.stride_block));
  }
  for (int offset = static_cast<int>(blockIdx.x) * range; offset < total;
       offset += grid * range) {
    const int count = min(range, total - offset);
    send_all<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X,
             BLOCK_Y, WAVE_SIZE, PACK_BYTES, kBytesPerThread>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, last_step, offset, count);
    recv_reduce_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                     BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, kBytesPerThread>(
        input_ptr, input_stride_m, input_stride_n, output_ptr, output_stride_m,
        output_stride_n, input_size_m, input_size_n, protocol_buffers,
        last_step, offset, count);
  }
}

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY,
          int BYTES_PER_THREAD>
DINLINE void two_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                      int64_t input_stride_n, int input_size_m,
                      int input_size_n, DTYPE* output_ptr,
                      int64_t output_stride_m, int64_t output_stride_n,
                      ProtocolBuffers& protocol_buffers,
                      const InputsBuffer& inputs_buffer, int chunk_size_m) {
  static_assert(PROTOCOL != Protocol::ll, "LL has no two-shot");
  // Lamport's knob, the bytes a thread moves of a part (the host's, from the
  // config); the other protocols do not read it. A Lamport build is a wave a
  // peer, exact, 16-byte packs.
  constexpr int kBytesPerThread = BYTES_PER_THREAD;
  static_assert(PROTOCOL != Protocol::lamport ||
                    (TILE_M == 1 && !QUANTIZE_INT4 && PACK_BYTES == 16 &&
                     BLOCK_X == WAVE_SIZE && BLOCK_Y == WORLD &&
                     kBytesPerThread > 0 && kBytesPerThread % 16 == 0),
                "a Lamport build is a wave a peer of whole packs");

  static_assert(!ZERO_COPY || !QUANTIZE_INT4, "zero-copy is exact");
  // THE CHUNKING. A step carries one part a peer: as many elements as the
  // block's inbox slot holds (its rows of kTileN), or fewer so that every
  // block has a range. A range is WORLD parts; block b takes ranges b,
  // b + grid, ... of the tensor, row-major.
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN =
      QUANTIZE_INT4 ? BLOCK_X / WORLD * kInt4Group
                    : (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  const int grid = static_cast<int>(gridDim.x);
  const int total = input_size_m * input_size_n;
  // Lamport's range is what the waves move, a part a peer: a constant, the
  // host's grid covering the tensor with it.
  int range = WORLD * 64 * kBytesPerThread / static_cast<int>(sizeof(DTYPE));
  if constexpr (PROTOCOL != Protocol::lamport) {
    const int spread =
        ((total + grid * WORLD - 1) / (grid * WORLD) + kUnit - 1) / kUnit *
        kUnit;
    const int part = min(chunk_size_m * kTileN, spread);
    range = WORLD * part;
  }
  // Each range: every rank its part (send), the parts that came summed and
  // the sum to every rank (recv_reduce_send), the sums stored (recv_copy).
  // The ranks meet only inside the three. ZERO_COPY: the parts are read from
  // each rank's registered input where they lie.
  // The block's last step, the Lamport leaves' alone: read by the first,
  // advanced by the recvs.
  uint32_t last_step = kStepNotRead;
  // Lamport: the kernel's arguments its leaves use, named here so that their
  // loads are issued at once with the range's. Loaded where each is first
  // used, a thread waited for them four times before its first send (643,
  // 409, 355 and 304 cycles at 8 tokens).
  if constexpr (PROTOCOL == Protocol::lamport) {
    const LamportBuffers& buffers = protocol_buffers.lamport;
    asm volatile("" ::"r"(input_ptr), "r"(input_stride_n), "r"(output_ptr),
                 "r"(buffers.rank), "r"(buffers.inbox.own),
                 "r"(buffers.inbox.stride_slot), "r"(buffers.inbox.stride_m),
                 "r"(buffers.inbox.size_m), "r"(buffers.steps.ptr),
                 "r"(buffers.steps.stride_block));
  }
  for (int offset = static_cast<int>(blockIdx.x) * range; offset < total;
       offset += grid * range) {
    const int count = min(range, total - offset);
    send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
         WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, ZERO_COPY, kBytesPerThread>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, last_step, offset, count);
    recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X,
                     BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                     ZERO_COPY, kBytesPerThread>(
        input_ptr, input_stride_m, input_stride_n, output_ptr, output_stride_m,
        output_stride_n, input_size_m, input_size_n, protocol_buffers,
        last_step, inputs_buffer, offset, count);
    recv_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
              WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, kBytesPerThread>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, last_step, offset, count);
  }
}

template <Algorithm ALGORITHM, Protocol PROTOCOL, bool QUANTIZE_INT4,
          typename DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, int WAVES_PER_EU,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY, int BYTES_PER_THREAD>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y, WAVES_PER_EU)
    all_reduce(const DTYPE* __restrict__ input_ptr, int64_t input_stride_m,
               int64_t input_stride_n, int input_size_m, int input_size_n,
               DTYPE* __restrict__ output_ptr, int64_t output_stride_m,
               int64_t output_stride_n, int output_size_m, int output_size_n,
               ProtocolBuffers protocol_buffers, InputsBuffer inputs_buffer,
               int chunk_size_m) {
  // ZERO_COPY: the launch's input is registered (ProtocolBuffers' inputs), the
  // two-shot's reduce-scatter's source; a one-shot would need a wait before it
  // returns, so it has none yet.
  static_assert(!ZERO_COPY || ALGORITHM == Algorithm::two_shot,
                "zero-copy is the two-shot's");
  if constexpr (ALGORITHM == Algorithm::one_shot)
    one_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X,
             BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
             BYTES_PER_THREAD>(input_ptr, input_stride_m, input_stride_n,
                               input_size_m, input_size_n, output_ptr,
                               output_stride_m, output_stride_n,
                               protocol_buffers, chunk_size_m);
  else if constexpr (ALGORITHM == Algorithm::two_shot)
    two_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X,
             BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, ZERO_COPY,
             BYTES_PER_THREAD>(input_ptr, input_stride_m, input_stride_n,
                               input_size_m, input_size_n, output_ptr,
                               output_stride_m, output_stride_n,
                               protocol_buffers, inputs_buffer, chunk_size_m);
}

// The instances the build compiles, each in its build's own file (builds.py):
// declared, so that no file that names one instantiates it.
#include "hip_custom_communicator_all_reduce_instances.inc"

}  // namespace hip_custom_communicator::kernels::all_reduce
