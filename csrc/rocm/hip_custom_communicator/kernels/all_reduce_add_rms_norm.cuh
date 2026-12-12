#pragma once

// All-reduce fused with RMSNorm, with or without a residual add.

#include "primitives/add_rms_norm.cuh"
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

namespace hip_custom_communicator::kernels::all_reduce_add_rms_norm {

using namespace primitives::types;
using namespace primitives::constants;
using primitives::add_rms_norm::add_rms_norm;
using primitives::recv_copy::recv_copy;
using primitives::recv_reduce_copy::recv_reduce_copy;
using primitives::recv_reduce_send::recv_reduce_send;
using primitives::send::send;
using primitives::send_all::send_all;

enum class Algorithm { one_shot, two_shot };

template <Protocol PROTOCOL, bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL,
          int BYTES_PER_THREAD>
DINLINE void one_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                      int64_t input_stride_n, int input_size_m,
                      int input_size_n, const DTYPE* residual_ptr,
                      int64_t residual_stride_m, int64_t residual_stride_n,
                      const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n,
                      DTYPE* output_ptr, int64_t output_stride_m,
                      int64_t output_stride_n, DTYPE* residual_output_ptr,
                      int64_t residual_output_stride_m,
                      int64_t residual_output_stride_n,
                      ProtocolBuffers& protocol_buffers, int chunk_size_m,
                      float eps) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "the fused one-shot is exact, a row a tile");
  // Lamport's knob, the bytes a thread moves of a part (the host's, from the
  // config); the other protocols do not read it. A Lamport build is a wave a
  // peer, exact, 16-byte packs.
  constexpr int kBytesPerThread = BYTES_PER_THREAD;
  static_assert(
      PROTOCOL != Protocol::lamport ||
          (PACK_BYTES == 16 && BLOCK_X == WAVE_SIZE && BLOCK_Y == WORLD &&
           kBytesPerThread > 0 && kBytesPerThread % 16 == 0),
      "a Lamport build is a wave a peer of whole packs");
  constexpr int kPackElems =
      kTilePackElems<PROTOCOL, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  const int m = input_size_m, n = input_size_n;
  // THE CHUNKING. The block takes a band of whole rows, block b the b-th, so
  // a row's norm is its block's.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
  // A step is one range: a whole row where the block's registers hold one
  // (the op's step is taken there), else as many elements as the block's
  // inbox slot holds (LL: a tile). Lamport's is what a wave moves (a wave a
  // peer, each the whole range), whole rows where they fit it. Each range to
  // every rank (send_all), then every rank's copy of it summed and stored
  // (recv_reduce_copy), then the op's step on the rows that end in it. The
  // ranks meet only inside the two.
  int range = CHUNKED ? chunk_size_m * kTileN : n;
  if constexpr (PROTOCOL == Protocol::lamport) {
    const int moved = 64 * kBytesPerThread / static_cast<int>(sizeof(DTYPE));
    range = moved >= n ? moved / n * n : moved;
  }
  (void)residual_stride_n;
  (void)weight_stride_n;
  (void)residual_output_stride_n;
  // The block's last step, the Lamport leaves' alone: read by the first,
  // advanced by the recv.
  uint32_t last_step = kStepNotRead;
  for (int offset = row0 * n; offset < row1 * n; offset += range) {
    const int count = min(range, row1 * n - offset);
    send_all<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X, BLOCK_Y,
             WAVE_SIZE, PACK_BYTES, kBytesPerThread>(
        input_ptr, input_stride_m, input_stride_n, m, n, protocol_buffers,
        last_step, offset, count);
    recv_reduce_copy<PROTOCOL, false, DTYPE, WORLD, 1, TILE_N, BLOCK_X, BLOCK_Y,
                     WAVE_SIZE, PACK_BYTES, kBytesPerThread>(
        input_ptr, input_stride_m, input_stride_n, output_ptr, output_stride_m,
        output_stride_n, m, n, protocol_buffers, last_step, offset, count);
    // THE OP, on the rows whose last element this chunk held.
    add_rms_norm<CHUNKED, RESIDUAL, DTYPE, WEIGHT_DTYPE, TILE_N, BLOCK_X,
                 BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        offset / n, (offset + count) / n, output_ptr, output_stride_m, n,
        residual_ptr, residual_stride_m, weight_ptr, residual_output_ptr,
        residual_output_stride_m, eps);
  }
}

template <Protocol PROTOCOL, bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CHUNKED, bool TAIL,
          bool ZERO_COPY, int BYTES_PER_THREAD>
DINLINE void two_shot(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int input_size_m, int input_size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n, DTYPE* output_ptr,
    int64_t output_stride_m, int64_t output_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, ProtocolBuffers& protocol_buffers,
    const InputsBuffer& inputs_buffer, int chunk_size_m, float eps) {
  static_assert(TILE_M == 1, "the fused two-shot is a row a tile");
  static_assert(PROTOCOL != Protocol::ll, "LL has no two-shot");
  // Lamport's knob, the bytes a thread moves of a part (the host's, from the
  // config); the other protocols do not read it. A Lamport build is a wave a
  // peer, exact, 16-byte packs.
  constexpr int kBytesPerThread = BYTES_PER_THREAD;
  static_assert(PROTOCOL != Protocol::lamport ||
                    (!QUANTIZE_INT4 && PACK_BYTES == 16 &&
                     BLOCK_X == WAVE_SIZE && BLOCK_Y == WORLD &&
                     kBytesPerThread > 0 && kBytesPerThread % 16 == 0),
                "a Lamport build is a wave a peer of whole packs");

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
  // a row's norm is its block's. A step carries one part a peer, as many
  // elements as the block's inbox slot holds: whole rows a range where a
  // row's parts fit a step, else a piece of a row.
  const int grid = static_cast<int>(gridDim.x);
  const int rows_a_block = (m + grid - 1) / grid;
  const int row0 = min(m, static_cast<int>(blockIdx.x) * rows_a_block);
  const int row1 = min(m, row0 + rows_a_block);
  // Lamport's step is what the waves move, a part a peer.
  int step = WORLD * chunk_size_m * kTileN;
  if constexpr (PROTOCOL == Protocol::lamport)
    step = WORLD * 64 * kBytesPerThread / static_cast<int>(sizeof(DTYPE));
  const int range = step >= n ? step / n * n : step;
  // Each range: every rank its part (send), the parts that came summed and
  // the sum to every rank (recv_reduce_send), the sums stored and the op's
  // step taken on the rows that end in the range (recv_add_rms_norm_copy).
  // The ranks meet only inside the three.
  (void)residual_stride_n;
  (void)weight_stride_n;
  (void)residual_output_stride_n;
  // The block's last step, the Lamport leaves' alone: read by the first,
  // advanced by the recvs.
  uint32_t last_step = kStepNotRead;
  for (int offset = row0 * n; offset < row1 * n; offset += range) {
    const int count = min(range, row1 * n - offset);
    send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X, BLOCK_Y,
         WAVE_SIZE, PACK_BYTES, false, TAIL, ZERO_COPY, kBytesPerThread>(
        input_ptr, input_stride_m, input_stride_n, m, n, protocol_buffers,
        last_step, offset, count);
    recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X,
                     BLOCK_Y, WAVE_SIZE, PACK_BYTES, false, TAIL, ZERO_COPY,
                     kBytesPerThread>(input_ptr, input_stride_m, input_stride_n,
                                      output_ptr, output_stride_m,
                                      output_stride_n, m, n, protocol_buffers,
                                      last_step, inputs_buffer, offset, count);
    recv_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, kTileN, BLOCK_X, BLOCK_Y,
              WAVE_SIZE, PACK_BYTES, false, TAIL, kBytesPerThread>(
        output_ptr, output_stride_m, output_stride_n, m, n, protocol_buffers,
        last_step, offset, count);
    // THE OP, on the rows whose last element this chunk held.
    add_rms_norm<CHUNKED, RESIDUAL, DTYPE, WEIGHT_DTYPE, TILE_N, BLOCK_X,
                 BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        offset / n, (offset + count) / n, output_ptr, output_stride_m, n,
        residual_ptr, residual_stride_m, weight_ptr, residual_output_ptr,
        residual_output_stride_m, eps);
  }
}

template <Algorithm ALGORITHM, Protocol PROTOCOL, bool RESIDUAL,
          bool QUANTIZE_INT4, typename DTYPE, typename WEIGHT_DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, int WAVES_PER_EU, bool CHUNKED, bool TAIL,
          bool ZERO_COPY, int BYTES_PER_THREAD>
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
        InputsBuffer inputs_buffer, int chunk_size_m, float eps) {
  // The ranks meet inside the primitives (primitives/), each protocol's
  // leaves; Lamport's take its knob, the bytes a thread moves of a part.
  if constexpr (ALGORITHM == Algorithm::one_shot)
    one_shot<PROTOCOL, RESIDUAL, QUANTIZE_INT4, DTYPE, WEIGHT_DTYPE, WORLD,
             TILE_M, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CHUNKED,
             TAIL, BYTES_PER_THREAD>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, output_ptr, output_stride_m, output_stride_n,
        residual_output_ptr, residual_output_stride_m, residual_output_stride_n,
        protocol_buffers, chunk_size_m, eps);
  else if constexpr (ALGORITHM == Algorithm::two_shot)
    two_shot<PROTOCOL, RESIDUAL, QUANTIZE_INT4, DTYPE, WEIGHT_DTYPE, WORLD,
             TILE_M, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CHUNKED,
             TAIL, ZERO_COPY, BYTES_PER_THREAD>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, output_ptr, output_stride_m, output_stride_n,
        residual_output_ptr, residual_output_stride_m, residual_output_stride_n,
        protocol_buffers, inputs_buffer, chunk_size_m, eps);
}

// The instances the build compiles, each in its build's own file (builds.py):
// declared, so that no file that names one instantiates it.
#include "hip_custom_communicator_all_reduce_add_rms_norm_instances.inc"

}  // namespace hip_custom_communicator::kernels::all_reduce_add_rms_norm
