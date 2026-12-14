#pragma once

// THE STAGE: a fused op's sums on chip. A fused leaf's last step (recv, the
// two-shot's; recv_reduce, the one-shot's) stores a range's sums into the
// block's stage in shared memory, and the op reads its rows there: the sums
// make no trip through memory. The stage is the launch's dynamic shared
// memory, sized by the host from the same functions the leaves cut ranges
// with (this file's), so the two agree.

#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::stage {

using namespace types;
using namespace constants;

// A PROTOCOL'S STEP, in elements: what a leaf's round of communication moves.
// Simple one-shot: chunk_size_m tile rows where a row is more than the
// block's registers hold (CHUNKED), else the row; Simple two-shot: a part a
// peer a chunk row; LL: a tile row (CHUNKED), else the row; Lamport: a wave's
// part (one-shot), a part a peer (two-shot).
__host__ __device__ constexpr int simple_step(bool two_shot, bool chunked,
                                              int world, int threads,
                                              int bytes_per_thread,
                                              int elem_bytes, int chunk_size_m,
                                              int size_n) {
  if (two_shot)
    return world * chunk_size_m *
           (threads / world * bytes_per_thread / elem_bytes);
  const int pack = kPackBytes / elem_bytes;
  const int tile =
      (threads * bytes_per_thread / elem_bytes + pack - 1) / pack * pack;
  return chunked ? chunk_size_m * tile : size_n;
}
__host__ __device__ constexpr int ll_step(bool chunked, int threads_a_row,
                                          int bytes_per_thread, int elem_bytes,
                                          int size_n) {
  const int pack =
      (kPackBytes < kLinePayloadBytes ? kPackBytes : kLinePayloadBytes) /
      elem_bytes;
  const int tile =
      (threads_a_row * bytes_per_thread / elem_bytes + pack - 1) / pack * pack;
  return chunked ? tile : size_n;
}
__host__ __device__ constexpr int lamport_step(bool two_shot, int world,
                                               int bytes_per_thread,
                                               int elem_bytes) {
  const int part = kWaveSize * bytes_per_thread / elem_bytes;
  return two_shot ? world * part : part;
}

// A RANGE: as many whole rows as a step holds, at least one (a row wider
// than a step is several steps into the one stage), and no more than the
// block's band. The stage holds a range: stage_rows(...) * size_n elements.
__host__ __device__ constexpr int stage_rows(int step, int size_n,
                                             int rows_a_block) {
  const int rows = step / size_n > 1 ? step / size_n : 1;
  return rows < rows_a_block ? rows : (rows_a_block > 1 ? rows_a_block : 1);
}

// The stage's bytes, rounded to 16: what follows it in the dynamic shared
// memory (an op's own, as AttnRes's logits) starts aligned.
__host__ __device__ constexpr int stage_bytes(int rows, int size_n,
                                              int elem_bytes) {
  return (rows * size_n * elem_bytes + 15) / 16 * 16;
}

// THE STAGE'S STORE of a pack (16 bytes or less) at `at`: element e of the
// tensor (flattened, row-major) is at stage_ptr[e - stage_first], stage_first
// the range's first row's first element.
template <typename U>
DINLINE void stage_store(const U& unit, void* at) {
  using Raw = raw_t<sizeof(U)>;
  Raw raw;
  __builtin_memcpy(&raw, &unit, sizeof(U));
  *static_cast<Raw*>(at) = raw;
}

}  // namespace hip_custom_communicator::kernels::primitives::stage
