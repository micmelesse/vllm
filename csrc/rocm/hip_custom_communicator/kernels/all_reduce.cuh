#pragma once

// All-reduce kernels, one function per algorithm.

#include "common/common.cuh"
#include "common/types.cuh"
#include "primitives/recv_copy.cuh"
#include "primitives/recv_reduce_copy.cuh"
#include "primitives/recv_reduce_send.cuh"
#include "primitives/send.cuh"
#include "primitives/send_all.cuh"

namespace hip_custom_communicator {

enum class AllReduceAlgorithm {
  one_shot,
  two_shot,
};

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL>
DINLINE void all_reduce_one_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                                 int64_t input_stride_n, int input_size_m,
                                 int input_size_n, DTYPE* output_ptr,
                                 int64_t output_stride_m,
                                 int64_t output_stride_n,
                                 ProtocolBuffers& protocol_buffers) {
  // THE CHUNKING. A piece is kTileN elements of one row; a step carries as
  // many pieces as the block's inbox slot has rows (LL and Lamport: one), or
  // fewer so that every block has a range. A range is consecutive pieces of
  // one row; block b takes ranges b, b + grid, ..., row-major.
  constexpr int kPackElems =
      kTilePackElems<PROTOCOL, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  constexpr bool kSimple =
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull;
  const int grid = static_cast<int>(gridDim.x);
  const int pieces_a_row = (input_size_n + kTileN - 1) / kTileN;
  const int pieces_a_step = kSimple ? protocol_buffers.inbox_size_m : 1;
  const int spread = (input_size_m * pieces_a_row + grid - 1) / grid;
  const int pieces = max(1, min(min(pieces_a_step, pieces_a_row), spread));
  const int ranges_a_row = (pieces_a_row + pieces - 1) / pieces;
  // Each range: the range to every rank (send_all), then every rank's copy of
  // it summed and stored (recv_reduce_copy). The ranks meet only inside the
  // two.
  for (int range = static_cast<int>(blockIdx.x);
       range < input_size_m * ranges_a_row; range += grid) {
    const int row = range / ranges_a_row;
    const int col = (range - row * ranges_a_row) * pieces * kTileN;
    const int offset = row * input_size_n + col;
    const int count = min(pieces * kTileN, input_size_n - col);
    next::send_all<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                   BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, offset, count);
    next::recv_reduce_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
                           TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, offset, count);
  }
}

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
DINLINE void all_reduce_two_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                                 int64_t input_stride_n, int input_size_m,
                                 int input_size_n, DTYPE* output_ptr,
                                 int64_t output_stride_m,
                                 int64_t output_stride_n,
                                 ProtocolBuffers& protocol_buffers) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the two-shot is simple_push or simple_pull");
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
  const int spread =
      ((total + grid * WORLD - 1) / (grid * WORLD) + kUnit - 1) / kUnit * kUnit;
  const int part = min(protocol_buffers.inbox_size_m * kTileN, spread);
  const int range = WORLD * part;
  // Each range: every rank its part (send), the parts that came summed and
  // the sum to every rank (recv_reduce_send), the sums stored (recv_copy).
  // The ranks meet only inside the three. ZERO_COPY: the parts are read from
  // each rank's registered input where they lie.
  for (int offset = static_cast<int>(blockIdx.x) * range; offset < total;
       offset += grid * range) {
    const int count = min(range, total - offset);
    next::send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
               WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, offset, count);
    next::recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N,
                           BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                           TAIL, ZERO_COPY>(input_size_m, input_size_n,
                                            protocol_buffers, offset, count);
    next::recv_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X,
                    BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, offset, count);
  }
}

template <AllReduceAlgorithm ALGORITHM, Protocol PROTOCOL, bool QUANTIZE_INT4,
          typename DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, int WAVES_PER_EU,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y, WAVES_PER_EU)
    all_reduce(const DTYPE* __restrict__ input_ptr, int64_t input_stride_m,
               int64_t input_stride_n, int input_size_m, int input_size_n,
               DTYPE* __restrict__ output_ptr, int64_t output_stride_m,
               int64_t output_stride_n, int output_size_m, int output_size_n,
               ProtocolBuffers protocol_buffers) {
  // ZERO_COPY: the launch's input is registered (ProtocolBuffers' inputs), the
  // two-shot's reduce-scatter's source; a one-shot would need a sync before it
  // returns, so it has none yet.
  static_assert(!ZERO_COPY || ALGORITHM == AllReduceAlgorithm::two_shot,
                "zero-copy is the two-shot's");
  if constexpr (ALGORITHM == AllReduceAlgorithm::one_shot)
    all_reduce_one_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                        TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, protocol_buffers);
  else if constexpr (ALGORITHM == AllReduceAlgorithm::two_shot)
    all_reduce_two_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                        TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, protocol_buffers);
}

}  // namespace hip_custom_communicator
