#pragma once

// ADD_RMS_NORM ON ROWS WHOSE SUMS ARE IN THE OUTPUT: the op of
// all_reduce_add_rms_norm after its all-reduce, on rows [row0, row1) of this
// block's. The op kernel calls it once a chunk, after the chunk's
// communication (send, recv_reduce_send, recv_copy) has put the rows' sums in
// the output. Nothing here knows a protocol or an inbox.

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
// so a row is two passes, a span a trip (a span: as many packs as the block's
// registers hold), with the block's sum between them. CHUNKED: the row is
// more spans than one, so the second pass reads each span again; else what the
// first pass read is still held.
template <bool CHUNKED, bool RESIDUAL, typename DTYPE, typename WEIGHT_DTYPE,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void add_rms_norm(int row0, int row1, DTYPE* output_ptr,
                          int64_t output_stride_m, int size_n,
                          const DTYPE* residual_ptr, int64_t residual_stride_m,
                          const WEIGHT_DTYPE* weight_ptr,
                          DTYPE* residual_output_ptr,
                          int64_t residual_output_stride_m, float eps) {
  // The block's threads counted flat, row after row of threads: a Simple
  // block is one row (BLOCK_Y 1), a Lamport block a wave a peer, an LL block
  // rows_per_block rows.
  constexpr int kThreads = BLOCK_X * BLOCK_Y;
  const int thread =
      static_cast<int>(threadIdx.x) +
      (BLOCK_Y == 1 ? 0 : static_cast<int>(threadIdx.y) * BLOCK_X);
  static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
  constexpr int P = traits<DTYPE, PACK_BYTES>::N;
  constexpr int K = (TILE_N + P * kThreads - 1) / (P * kThreads);
  constexpr int kSpan = K * P * kThreads;
  constexpr int kSumWaves = (kThreads + WAVE_SIZE - 1) / WAVE_SIZE;
  __shared__ float partial[kSumWaves];
  const int lane = thread;
  const int spans_end = CHUNKED ? size_n : 1;
  // The rows' sums were stored by the block's threads: the stores have
  // landed, and every thread sees them.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  for (int row = row0; row < row1; ++row) {
    DTYPE x[1][K][P];
    [[maybe_unused]] DTYPE res[1][K][P];

    // PASS 1: the row's sum of squares, this thread's part of it.
    float total = 0.0f;
    for (int c = 0; c < spans_end; c += kSpan) {
      // This thread's packs of the span, from the output...
      {
        using Pack = vec<DTYPE, P>;
        const Pack* const from = reinterpret_cast<const Pack*>(output_ptr);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int n = c / P + lane + k * kThreads;
          const int pack = n < size_n / P ? n : size_n / P - 1;
          int64_t at = int64_t{row} * (output_stride_m / P) + pack;
          asm volatile("" : "+v"(at));
          Pack v;
          if constexpr (sizeof(Pack) == 16) {
            const u32x4 raw = *(const global_u32x4*)(from + at);
            __builtin_memcpy(&v, &raw, 16);
          } else {
            v = from[at];
          }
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
    if (thread % WAVE_SIZE == 0) partial[thread / WAVE_SIZE] = total;
    __syncthreads();
    total = partial[0];
#pragma unroll
    for (int wave = 1; wave < kSumWaves; ++wave) total = total + partial[wave];
    __syncthreads();

    // PASS 2: the row scaled by its inverse RMS, rounded to the weight's type
    // as the model's own norm rounds it, times the weight; the residual sum
    // and the output written.
    const float scale =
        rsqrtf(total * (1.0f / static_cast<float>(size_n)) + eps);
    for (int c = 0; c < spans_end; c += kSpan) {
      if constexpr (CHUNKED) {
        // This thread's packs of the span again, from the output...
        {
          using Pack = vec<DTYPE, P>;
          const Pack* const from = reinterpret_cast<const Pack*>(output_ptr);
#pragma unroll
          for (int k = 0; k < K; ++k) {
            const int n = c / P + lane + k * kThreads;
            const int pack = n < size_n / P ? n : size_n / P - 1;
            int64_t at = int64_t{row} * (output_stride_m / P) + pack;
            asm volatile("" : "+v"(at));
            Pack v;
            if constexpr (sizeof(Pack) == 16) {
              const u32x4 raw = *(const global_u32x4*)(from + at);
              __builtin_memcpy(&v, &raw, 16);
            } else {
              v = from[at];
            }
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
      // The weight's packs of the span.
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
}

// THE OP ON HELD SUMS: add_rms_norm of the range's rows (whole rows, at most
// HOLD_ROWS) where the sums are in the threads' registers (a recv's held, not
// the output): held[t][u] is a thread's tile t, unit u, as WORDS words, and
// decode(held[t][u], p, values) its pack p, which is element base + t *
// TILE_STRIDE + u * UNIT_STRIDE + p * P of the range, a sum where it ends at or
// before `end`. Each pass decodes again: the words are what stays held. A unit
// (UNIT_PACKS packs) lies in one row: the row is a whole number of units. Each
// row's sum of squares is the block's through shared memory, a wave's lanes of
// a row summed first; then each held pack is scaled and written, once. The
// output is not read.
template <bool RESIDUAL, typename DTYPE, typename WEIGHT_DTYPE, int HOLD_TILES,
          int UNITS, int WORDS, int UNIT_PACKS, int P, int TILE_STRIDE,
          int UNIT_STRIDE, int HOLD_ROWS, int THREADS, int WAVE_SIZE,
          typename DECODE>
DINLINE void add_rms_norm_held(
    uint32_t (&held)[HOLD_TILES][UNITS][WORDS], const DECODE& decode, int base,
    int end, int offset, int count, DTYPE* output_ptr, int64_t output_stride_m,
    int size_n, const DTYPE* residual_ptr, int64_t residual_stride_m,
    const WEIGHT_DTYPE* weight_ptr, DTYPE* residual_output_ptr,
    int64_t residual_output_stride_m, float eps) {
  static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
  static_assert(THREADS % WAVE_SIZE == 0, "a block is whole waves");
  using Pack = vec<DTYPE, P>;
  __shared__ float row_squares[HOLD_ROWS];
  // What follows from the thread is computed here, not hoisted out of the
  // caller's loop into the steps before (as recv's).
  int thread = static_cast<int>(threadIdx.x);
  asm volatile("" : "+v"(thread));
  const int lane = thread % WAVE_SIZE;
  const int first_row = offset / size_n;
  const int rows = count / size_n;
  // A unit's row (of the range's) and its first column; whether pack p of it
  // is a sum.
  auto place = [&](int t, int u, int& row, int& col) {
    const int rel = base + t * TILE_STRIDE + u * UNIT_STRIDE;
    const uint32_t e = static_cast<uint32_t>(offset + rel);
    const int r = static_cast<int>(e / static_cast<uint32_t>(size_n));
    col = static_cast<int>(e) - r * size_n;
    row = r - first_row;
    return rel;
  };
  auto load_pack = [](const DTYPE* at, DTYPE(&to)[P]) {
    Pack v;
    if constexpr (sizeof(Pack) == 16) {
      const u32x4 raw = *(const global_u32x4*)(at);
      __builtin_memcpy(&v, &raw, 16);
    } else {
      v = *reinterpret_cast<const Pack*>(at);
    }
    __builtin_memcpy(to, &v, sizeof(v));
  };
  auto store_pack = [](DTYPE* at, const DTYPE(&from)[P]) {
    if constexpr (sizeof(Pack) == 16) {
      u32x4 raw;
      __builtin_memcpy(&raw, from, 16);
      *(global_u32x4*)(at) = raw;
    } else {
      Pack v;
      __builtin_memcpy(&v, from, sizeof(v));
      *reinterpret_cast<Pack*>(at) = v;
    }
  };

  // The rows' sums of squares zeroed, after the last range's reads of them.
  __syncthreads();
  for (int r = thread; r < rows; r += THREADS) row_squares[r] = 0.0f;
  __syncthreads();

  // PASS 1: each held unit's squares, a wave's lanes of a row summed, the
  // first of them adding the sum to its row's.
  constexpr int kResWords = P * static_cast<int>(sizeof(DTYPE)) / 4;
  [[maybe_unused]] uint32_t res[RESIDUAL ? HOLD_TILES : 1][UNITS][UNIT_PACKS]
                               [kResWords];
#pragma unroll
  for (int t = 0; t < HOLD_TILES; ++t)
#pragma unroll
    for (int u = 0; u < UNITS; ++u) {
      int row, col;
      const int rel = place(t, u, row, col);
      float squares = 0.0f;
#pragma unroll
      for (int p = 0; p < UNIT_PACKS; ++p) {
        const bool valid = rel + (p + 1) * P <= end;
        DTYPE x[P];
        decode(held[t][u], p, x);
        [[maybe_unused]] DTYPE r_values[P];
        if constexpr (RESIDUAL) {
          if (valid)
            load_pack(residual_ptr +
                          int64_t{first_row + row} * residual_stride_m + col +
                          p * P,
                      r_values);
          __builtin_memcpy(res[t][u][p], r_values, sizeof(r_values));
        }
        float pack_squares = 0.0f;
#pragma unroll
        for (int j = 0; j < P; ++j) {
          float v = static_cast<float>(x[j]);
          if constexpr (RESIDUAL) v += static_cast<float>(r_values[j]);
          pack_squares = fmaf(v, v, pack_squares);
        }
        squares += valid ? pack_squares : 0.0f;
      }
      bool pending = rel + P <= end;
      for (uint64_t left = __builtin_amdgcn_ballot_w64(pending); left != 0;
           left = __builtin_amdgcn_ballot_w64(pending)) {
        const int leader = __builtin_ctzll(left);
        const int pick = __builtin_amdgcn_readlane(row, leader);
        const bool mine = pending && row == pick;
        const float sum = wave_sum(mine ? squares : 0.0f);
        if (lane == leader) atomicAdd(&row_squares[pick], sum);
        pending = pending && !mine;
      }
    }
  __syncthreads();
  // The held words are opaque here, so pass 2 decodes them again instead of
  // keeping pass 1's values (a register a value) across the wait.
#pragma unroll
  for (int t = 0; t < HOLD_TILES; ++t)
#pragma unroll
    for (int u = 0; u < UNITS; ++u)
#pragma unroll
      for (int w = 0; w < WORDS; ++w) asm volatile("" : "+v"(held[t][u][w]));

  // PASS 2: each held pack scaled by its row's inverse RMS, rounded to the
  // weight's type as the model's own norm rounds it, times the weight; the
  // residual sum and the output written.
  const float inv_n = 1.0f / static_cast<float>(size_n);
#pragma unroll
  for (int t = 0; t < HOLD_TILES; ++t)
#pragma unroll
    for (int u = 0; u < UNITS; ++u) {
      int row, col;
      const int rel = place(t, u, row, col);
      if (rel + P > end) continue;
      const float scale = rsqrtf(row_squares[row] * inv_n + eps);
      DTYPE* const out_row =
          output_ptr + int64_t{first_row + row} * output_stride_m;
      [[maybe_unused]] DTYPE* const res_row =
          residual_output_ptr +
          int64_t{first_row + row} * residual_output_stride_m;
#pragma unroll
      for (int p = 0; p < UNIT_PACKS; ++p) {
        if (rel + (p + 1) * P > end) continue;
        const int c = col + p * P;
        WEIGHT_DTYPE weight[P];
        {
          using WPack = vec<WEIGHT_DTYPE, P>;
          WPack v;
          if constexpr (sizeof(WPack) == 16) {
            const u32x4 raw = *(const global_u32x4*)(weight_ptr + c);
            __builtin_memcpy(&v, &raw, 16);
          } else {
            v = *reinterpret_cast<const WPack*>(weight_ptr + c);
          }
          __builtin_memcpy(weight, &v, sizeof(v));
        }
        DTYPE x[P];
        decode(held[t][u], p, x);
        [[maybe_unused]] DTYPE r_values[P];
        if constexpr (RESIDUAL)
          __builtin_memcpy(r_values, res[t][u][p], sizeof(r_values));
        [[maybe_unused]] DTYPE added[P];
        DTYPE normed[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
          float v = static_cast<float>(x[j]);
          if constexpr (RESIDUAL) {
            v += static_cast<float>(r_values[j]);
            added[j] = static_cast<DTYPE>(v);
          }
          float y = static_cast<float>(static_cast<WEIGHT_DTYPE>(v * scale));
          y *= static_cast<float>(weight[j]);
          normed[j] = static_cast<DTYPE>(static_cast<WEIGHT_DTYPE>(y));
        }
        if constexpr (RESIDUAL) store_pack(res_row + c, added);
        store_pack(out_row + c, normed);
      }
    }
}

}  // namespace hip_custom_communicator::kernels::primitives::add_rms_norm
