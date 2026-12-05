#pragma once

// All-reduce kernels, one function per algorithm.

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
  constexpr int kPackElems =
      kTilePackElems<PROTOCOL, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  const int tiles_n = (input_size_n + kTileN - 1) / kTileN;
  const int tiles = (input_size_m + TILE_M - 1) / TILE_M * tiles_n;
  const int grid = static_cast<int>(gridDim.x);
  // A phase a call of each primitive: the block's tiles of it to every rank
  // (send_all, which posts a Simple phase), then every rank's copy of each,
  // summed and stored (recv_reduce_copy, which waits on a Simple phase, polls
  // LL's and Lamport's data, and advances the step). A Simple phase is as
  // many tiles as a chunk has rows (a tile a row, ProtocolBuffers'
  // inbox_size_m); LL's and Lamport's, one.
  constexpr bool kSimple =
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull;
  const int per_phase = kSimple ? protocol_buffers.inbox_size_m : 1;
  for (int first = blockIdx.x; first < tiles; first += per_phase * grid) {
    next::send_all<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                   BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, first, tiles);
    next::recv_reduce_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
                           TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, first, tiles);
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
  const int grid = static_cast<int>(gridDim.x);
  // Two phases, each a sync: the reduce-scatter (slice w's tiles to rank w,
  // this rank's tiles from every rank, summed) and the all-gather (the sums
  // to every rank, slice w's tiles from rank w). Each lane group talks to
  // one peer, w; a block's k-th tile is k in every phase, and its place in
  // the tensor slice w's (or this rank's) start and its offset. ZERO_COPY: the
  // reduce-scatter's tiles are the input's, read by each peer where they are
  // (the input is written before the launch, so the first sync says they are
  // there; the second, before the all-gather, that every peer has read them).
  // The all-gather's sums are made in the kernel and sent as ever.
  // A phase a call of each primitive: the block's tiles of it to their ranks
  // (send, which posts), each tile's parts summed and the sum to every rank
  // (recv_reduce_send, which waits, then posts), each tile's sums stored
  // (recv, which waits). Each wait advances the step. INT4: a lane holds a
  // group a round, the shares are whole groups; the parts go quantized, are
  // summed in float from their dequantized values, and the sum goes
  // quantized again.
  static_assert(!ZERO_COPY || !QUANTIZE_INT4, "zero-copy is exact");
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
  const int64_t total = int64_t{input_size_m} * input_size_n;
  const int64_t units = TAIL ? (total + kUnit - 1) / kUnit : total / kUnit;
  const int slice = static_cast<int>((units + WORLD - 1) / WORLD * kUnit);
  const int tiles = (slice + kTileN - 1) / kTileN;
  // A phase at a time: a chunk's rows of tiles, a tile a row.
  const int per_phase = protocol_buffers.inbox_size_m;
  for (int first = blockIdx.x; first < tiles; first += per_phase * grid) {
    next::send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
               WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, first, tiles, slice);
    next::recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N,
                           BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                           TAIL, ZERO_COPY>(
        input_size_m, input_size_n, protocol_buffers, first, tiles, slice);
    next::recv<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
               WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, first, tiles, slice);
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
