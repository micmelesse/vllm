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
  // A chunk at a time: the block's chunk to every rank (send_all), then every
  // rank's copy of it summed and stored (recv_reduce_copy). The ranks meet
  // only inside the two.
  const int chunks = one_shot_chunks<PROTOCOL, Partition::tiles, QUANTIZE_INT4,
                                     DTYPE, TILE_M, TILE_N, PACK_BYTES>(
      input_size_m, input_size_n, protocol_buffers);
  for (int chunk = 0; chunk < chunks; ++chunk) {
    next::send_all<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                   BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, chunk);
    next::recv_reduce_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
                           TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, chunk);
  }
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
  // A chunk at a time: each rank its share of the block's chunk (send), the
  // shares that came summed and the sum to every rank (recv_reduce_send), the
  // sums stored (recv_copy). The ranks meet only inside the three. ZERO_COPY:
  // the shares are read from each rank's registered input where they lie.
  const int chunks = two_shot_chunks<Partition::tiles, QUANTIZE_INT4, DTYPE,
                                     WORLD, TILE_N, BLOCK_X, PACK_BYTES, TAIL>(
      input_size_m, input_size_n, protocol_buffers);
  for (int chunk = 0; chunk < chunks; ++chunk) {
    next::send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
               WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, chunk);
    next::recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N,
                           BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                           TAIL, ZERO_COPY>(input_size_m, input_size_n,
                                            protocol_buffers, chunk);
    next::recv_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X,
                    BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, chunk);
  }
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
