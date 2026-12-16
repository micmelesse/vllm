#pragma once

// ADD_RMS_NORM ON ROWS WHOSE SUMS ARE IN THE STAGE: the op of
// all_reduce_add_rms_norm after its all-reduce, on rows [row0, row1) of this
// block's. The op kernel calls it once a range, after the range's
// communication (its last step recv or recv_reduce) has put the rows' sums in
// the block's stage in shared memory, row r at shared_stage + (r - row0) *
// size_n. Nothing here knows a protocol or an inbox.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::add_rms_norm {

using namespace types;
using namespace constants;

// THIS FILE'S OWN (nothing here is shared with another file).

// The sum of a value over a wave's lanes, in every lane. Six rounds, each
// adding a lane's partner's partial sum to its own: its pair's, its four's,
// its eight's, its row of sixteen's, then the row before's, then the half
// before's. The wave's last lane then holds the whole sum, and every lane
// reads it.
DINLINE float wave_sum(float value) {
  float total = value;
  total = __builtin_bit_cast(
              float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                              0xb1, 0xf, 0xf, false)) +
          total;
  total = __builtin_bit_cast(
              float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                              0x4e, 0xf, 0xf, false)) +
          total;
  total = __builtin_bit_cast(
              float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                              0x141, 0xf, 0xf, false)) +
          total;
  total = __builtin_bit_cast(
              float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                              0x140, 0xf, 0xf, false)) +
          total;
  total = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                        0, __builtin_bit_cast(int, total),
                                        0x142, 0xa, 0xf, false)) +
          total;
  total = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                        0, __builtin_bit_cast(int, total),
                                        0x143, 0xc, 0xf, false)) +
          total;
  return __builtin_bit_cast(
      float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, total), 63));
}

// A row: the residual added and written, the row's norm, the output written.
// The norm needs the whole row's sum of squares before any element is scaled,
// so a row is two passes, a tile a trip (a tile: as many packs as the block's
// registers hold), with the block's sum between them. TILED_N: the row is
// more tiles than one, so the second pass reads each tile again; else what the
// first pass read is still held.
template <bool TILED_N, bool RESIDUAL, typename DTYPE, typename WEIGHT_DTYPE,
          int ELEMS_PER_BLOCK, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES>
DINLINE void add_rms_norm(int row0, int row1, const DTYPE* shared_stage,
                          DTYPE* output_ptr, int64_t output_stride_m,
                          int size_n, const DTYPE* residual_ptr,
                          int64_t residual_stride_m,
                          const WEIGHT_DTYPE* weight_ptr,
                          DTYPE* residual_output_ptr,
                          int64_t residual_output_stride_m, float eps) {
  // The block's threads counted flat, row after row of threads: a Simple
  // block is one row (BLOCK_Y 1), a Lamport block waves a peer, an LL block
  // a row a group.
  constexpr int kThreads = BLOCK_X * BLOCK_Y;
  int thread = static_cast<int>(threadIdx.x) +
               (BLOCK_Y == 1 ? 0 : static_cast<int>(threadIdx.y) * BLOCK_X);
  asm volatile("" : "+v"(thread));
  static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
  constexpr int P = traits<DTYPE, PACK_BYTES>::N;
  // The op's register tile (common.cuh): K packs a thread, the block's threads.
  constexpr int kElemsPerRegisterTile =
      common::elems_per_register_tile(ELEMS_PER_BLOCK, kThreads, P);
  constexpr int K = kElemsPerRegisterTile / (P * kThreads);
  constexpr int kSumWaves = (kThreads + WAVE_SIZE - 1) / WAVE_SIZE;
  __shared__ float shared_partial[kSumWaves];
  const int lane = thread;
  const int tiles_end = TILED_N ? size_n : 1;
  // The rows' sums were stored into the stage by the block's threads: every
  // thread sees them.
  __syncthreads();
  for (int row = row0; row < row1; ++row) {
    DTYPE x[1][K][P];
    [[maybe_unused]] DTYPE res[1][K][P];

    // PASS 1: the row's sum of squares, this thread's part of it.
    float total = 0.0f;
    for (int c = 0; c < tiles_end; c += kElemsPerRegisterTile) {
      // This thread's packs of the tile, from the stage...
      {
        using Pack = vec<DTYPE, P>;
        const Pack* const from = reinterpret_cast<const Pack*>(shared_stage) +
                                 (row - row0) * (size_n / P);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int n = c / P + lane + k * kThreads;
          const Pack v = from[n < size_n / P ? n : size_n / P - 1];
          __builtin_memcpy(x[0][k], &v, sizeof(v));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (RESIDUAL) {
        // ...and of the residual.
        {
          using Pack = vec<DTYPE, P>;
          const Pack* const from = reinterpret_cast<const Pack*>(residual_ptr);
#pragma unroll
          for (int k = 0; k < K; ++k) {
            const int n = c / P + lane + k * kThreads;
            const int pack = n < size_n / P ? n : size_n / P - 1;
            int64_t at = int64_t{row} * (residual_stride_m / P) + pack;
            asm volatile("" : "+v"(at));
            Pack v;
            if constexpr (sizeof(Pack) == 16) {
              const u32x4 raw = *(const global_u32x4*)(from + at);
              __builtin_memcpy(&v, &raw, 16);
            } else {
              v = from[at];
            }
            __builtin_memcpy(res[0][k], &v, sizeof(v));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
#pragma unroll
      for (int k = 0; k < K; ++k) {
        float squares = 0.0f;
#pragma unroll
        for (int j = 0; j < P; ++j) {
          float v = static_cast<float>(x[0][k][j]);
          if constexpr (RESIDUAL) v += static_cast<float>(res[0][k][j]);
          squares = fmaf(v, v, squares);
        }
        // A pack past the row is selected out of the sum.
        const int pack = c / P + lane + k * kThreads;
        total += pack < size_n / P ? squares : 0.0f;
      }
    }

    // THE BLOCK'S SUM: within each wave (lane to lane, then the wave's last
    // lane holds it), then across the waves through the block's shared
    // memory.
    total = wave_sum(total);
    if (thread % WAVE_SIZE == 0) shared_partial[thread / WAVE_SIZE] = total;
    __syncthreads();
    total = shared_partial[0];
#pragma unroll
    for (int wave = 1; wave < kSumWaves; ++wave)
      total = total + shared_partial[wave];
    __syncthreads();

    // PASS 2: the row scaled by its inverse RMS, rounded to the weight's type
    // as the model's own norm rounds it, times the weight; the residual sum
    // and the output written.
    const float scale =
        rsqrtf(total * (1.0f / static_cast<float>(size_n)) + eps);
    for (int c = 0; c < tiles_end; c += kElemsPerRegisterTile) {
      if constexpr (TILED_N) {
        // This thread's packs of the tile again, from the stage...
        {
          using Pack = vec<DTYPE, P>;
          const Pack* const from = reinterpret_cast<const Pack*>(shared_stage) +
                                   (row - row0) * (size_n / P);
#pragma unroll
          for (int k = 0; k < K; ++k) {
            const int n = c / P + lane + k * kThreads;
            const Pack v = from[n < size_n / P ? n : size_n / P - 1];
            __builtin_memcpy(x[0][k], &v, sizeof(v));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr (RESIDUAL) {
          // ...and of the residual.
          {
            using Pack = vec<DTYPE, P>;
            const Pack* const from =
                reinterpret_cast<const Pack*>(residual_ptr);
#pragma unroll
            for (int k = 0; k < K; ++k) {
              const int n = c / P + lane + k * kThreads;
              const int pack = n < size_n / P ? n : size_n / P - 1;
              int64_t at = int64_t{row} * (residual_stride_m / P) + pack;
              asm volatile("" : "+v"(at));
              Pack v;
              if constexpr (sizeof(Pack) == 16) {
                const u32x4 raw = *(const global_u32x4*)(from + at);
                __builtin_memcpy(&v, &raw, 16);
              } else {
                v = from[at];
              }
              __builtin_memcpy(res[0][k], &v, sizeof(v));
            }
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
          }
        }
      }
      // The weight's packs of the tile.
      WEIGHT_DTYPE weight[1][K][P];
      {
        using Pack = vec<WEIGHT_DTYPE, P>;
        const Pack* const from = reinterpret_cast<const Pack*>(weight_ptr);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int n = c / P + lane + k * kThreads;
          const int pack = n < size_n / P ? n : size_n / P - 1;
          int64_t at = pack;
          asm volatile("" : "+v"(at));
          Pack v;
          if constexpr (sizeof(Pack) == 16) {
            const u32x4 raw = *(const global_u32x4*)(from + at);
            __builtin_memcpy(&v, &raw, 16);
          } else {
            v = from[at];
          }
          __builtin_memcpy(weight[0][k], &v, sizeof(v));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      }
      [[maybe_unused]] DTYPE added[1][K][P];
      DTYPE normed[1][K][P];
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j) {
          float v = static_cast<float>(x[0][k][j]);
          if constexpr (RESIDUAL) {
            v += static_cast<float>(res[0][k][j]);
            added[0][k][j] = static_cast<DTYPE>(v);
          }
          float y = static_cast<float>(static_cast<WEIGHT_DTYPE>(v * scale));
          y *= static_cast<float>(weight[0][k][j]);
          normed[0][k][j] = static_cast<DTYPE>(static_cast<WEIGHT_DTYPE>(y));
        }
      if constexpr (RESIDUAL) {
        // The residual sum written; a pack past the row is not.
        {
          using Pack = vec<DTYPE, P>;
          Pack* const to_row = reinterpret_cast<Pack*>(residual_output_ptr) +
                               int64_t{row} * (residual_output_stride_m / P);
#pragma unroll
          for (int k = 0; k < K; ++k) {
            const int n = c / P + lane + k * kThreads;
            if (n >= size_n / P) continue;
            uint32_t byte = static_cast<uint32_t>(n) * uint32_t{sizeof(Pack)};
            asm volatile("" : "+v"(byte));
            Pack* const to =
                reinterpret_cast<Pack*>(reinterpret_cast<char*>(to_row) + byte);
            Pack v;
            __builtin_memcpy(&v, added[0][k], sizeof(v));
            if constexpr (sizeof(Pack) == 16) {
              u32x4 raw;
              __builtin_memcpy(&raw, &v, 16);
              *(global_u32x4*)(to) = raw;
            } else {
              *to = v;
            }
          }
        }
      }
      // The output written; a pack past the row is not.
      {
        using Pack = vec<DTYPE, P>;
        Pack* const to_row = reinterpret_cast<Pack*>(output_ptr) +
                             int64_t{row} * (output_stride_m / P);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int n = c / P + lane + k * kThreads;
          if (n >= size_n / P) continue;
          uint32_t byte = static_cast<uint32_t>(n) * uint32_t{sizeof(Pack)};
          asm volatile("" : "+v"(byte));
          Pack* const to =
              reinterpret_cast<Pack*>(reinterpret_cast<char*>(to_row) + byte);
          Pack v;
          __builtin_memcpy(&v, normed[0][k], sizeof(v));
          if constexpr (sizeof(Pack) == 16) {
            u32x4 raw;
            __builtin_memcpy(&raw, &v, 16);
            *(global_u32x4*)(to) = raw;
          } else {
            *to = v;
          }
        }
      }
    }
  }
  // Every thread's reads of the stage done: the next range may store into it.
  __syncthreads();
}

}  // namespace hip_custom_communicator::kernels::primitives::add_rms_norm
