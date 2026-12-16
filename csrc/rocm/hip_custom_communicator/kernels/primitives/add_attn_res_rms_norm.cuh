#pragma once

// ADD_ATTN_RES_RMS_NORM ON ROWS WHOSE SUMS ARE IN THE STAGE: the op of
// all_reduce_add_attn_res_rms_norm after its all-reduce, on rows [row0, row1)
// of this block's. The op kernel calls it once a range, after the range's
// communication (its last step recv or recv_reduce) has put the rows' sums in
// the block's stage in shared memory, row r at shared_stage + (r - row0) *
// size_n. Nothing here knows a protocol or an inbox.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#include <type_traits>

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::add_attn_res_rms_norm {

using namespace types;
using namespace constants;

// THIS FILE'S OWN (nothing here is shared with another file): a row of a
// tensor of this rank's to and from a thread's registers, and a block's sum.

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

// Calls f with the integral_constant that equals value, of those below COUNT:
// a run-time number picks the code built for it.
template <int COUNT, typename F, int AT = 0>
DINLINE void one_below(int value, F&& f) {
  if constexpr (AT < COUNT) {
    if (value == AT)
      f(std::integral_constant<int, AT>{});
    else
      one_below<COUNT, F, AT + 1>(value, static_cast<F&&>(f));
  }
}

// A SHARED ROW: a row of `parts` blocks, a part each, taken in step. Columns
// [first, last) are this block's; the row's sums are every part's, added in the
// parts' order, so the blocks of a row (and every rank) hold the same bits.
// A part's sums go to the row's other blocks through `mailbox`, this rank's own
// slot of its own Lamport inbox, which no exchange uses: a row a block, armed
// with the sentinel, a column a sender, kSlots messages of kWords each.
struct RowPart {
  static constexpr int kMaxParts = 4, kSlots = 8, kWords = 32;
  int first, last;
  int part, parts, first_block;
  char* mailbox;
  int64_t row_bytes;
  int sums;
};

// The row's sum of each of these values: the block's (wave by wave, then the
// waves' through shared memory), then the parts'. A thread of the first wave a
// value. A message is freed by its reader, and a sender is at most one message
// ahead of it, so kSlots are never all in use.
template <int WAVE_SIZE, int THREADS, int VALUES>
DINLINE void shared_row_sum(float (&values)[VALUES], RowPart& row, int thread) {
  static_assert(VALUES <= RowPart::kWords && VALUES <= WAVE_SIZE,
                "a message holds the values, a thread each");
  constexpr int kSumWaves = (THREADS + WAVE_SIZE - 1) / WAVE_SIZE;
  constexpr uint32_t kEmpty = 0xffffffffu;
  __shared__ float shared_partial[VALUES][kSumWaves];
  __shared__ float shared_total[VALUES];
#pragma unroll
  for (int value = 0; value < VALUES; ++value)
    values[value] = wave_sum(values[value]);
  if (thread % WAVE_SIZE == 0) {
#pragma unroll
    for (int value = 0; value < VALUES; ++value)
      shared_partial[value][thread / WAVE_SIZE] = values[value];
  }
  __syncthreads();
  if (thread < VALUES) {
    float own = shared_partial[thread][0];
#pragma unroll
    for (int wave = 1; wave < kSumWaves; ++wave)
      own = own + shared_partial[thread][wave];
    uint32_t bits = __builtin_bit_cast(uint32_t, own);
    if (bits == kEmpty) bits = 0x7fc00000u;  // a NaN still
    const auto word = [&](int block, int sender) {
      return reinterpret_cast<uint32_t*>(row.mailbox +
                                         int64_t{row.first_block + block} *
                                             row.row_bytes) +
             (sender * RowPart::kSlots + row.sums % RowPart::kSlots) *
                 RowPart::kWords +
             thread;
    };
    for (int other = 0; other < row.parts; ++other)
      if (other != row.part)
        __builtin_nontemporal_store(bits, word(other, row.part));
    float total = 0.0f;
    for (int other = 0; other < row.parts; ++other) {
      uint32_t got = bits;
      if (other != row.part) {
        uint32_t* const from = word(row.part, other);
        do {
          asm volatile("" ::: "memory");
          got = __builtin_nontemporal_load(from);
        } while (got == kEmpty);
        __builtin_nontemporal_store(kEmpty, from);
      }
      const float theirs = __builtin_bit_cast(float, got);
      total = other == 0 ? theirs : total + theirs;
    }
    shared_total[thread] = total;
  }
  __syncthreads();
#pragma unroll
  for (int value = 0; value < VALUES; ++value)
    values[value] = shared_total[value];
  ++row.sums;
}

// THE OP'S STEP on a row in registers (every thread holds its packs of the
// whole row): the prefix added and stored, the softmax over the earlier
// blocks and the new prefix, the output's norm, the output stored.
template <int TILE_K, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, bool SHARED_ROW,
          typename DTYPE, int K, int P>
DINLINE void row_in_registers(
    const DTYPE (&sum)[1][K][P], const DTYPE* prefix_ptr,
    int64_t prefix_stride_m, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, const DTYPE* norm_weight_ptr,
    const DTYPE* qk_weight_ptr, const DTYPE* output_norm_weight_ptr,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m, DTYPE* output_ptr,
    int64_t output_stride_m, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int input_size_m, int input_size_n,
    int offs_m, int num_blocks, float eps, float output_eps, RowPart& row) {
  // The block's threads counted flat, row after row of threads: a Simple
  // block is one row (BLOCK_Y 1), a Lamport block waves a peer, an LL block
  // a row a group.
  constexpr int kThreads = BLOCK_X * BLOCK_Y;
  const int thread =
      static_cast<int>(threadIdx.x) +
      (BLOCK_Y == 1 ? 0 : static_cast<int>(threadIdx.y) * BLOCK_X);
  constexpr int ROWS = 1;
  // The row's columns that are this block's: all of them, or its part's.
  const int offs_n = SHARED_ROW ? row.first : 0;
  const int end_n = SHARED_ROW ? row.last : input_size_n;
  const float inv_hidden = 1.0f / static_cast<float>(input_size_n);
  (void)input_size_m;
  const int lane = thread;
  DTYPE new_prefix[ROWS][K][P];
  if (prefix_ptr != nullptr) {
    DTYPE old_prefix[ROWS][K][P];
    {
      // This thread's packs of the row's span, into registers (a pack past the
      // row reads the row's last).
      using Pack = vec<DTYPE, P>;
      const Pack* const row_from = reinterpret_cast<const Pack*>(prefix_ptr);
#pragma unroll
      for (int q = 0; q < K; ++q) {
        const int column = (offs_n) / P + lane + q * kThreads;
        const int at_pack = column < (end_n) / P ? column : (end_n) / P - 1;
        int64_t at_elem = int64_t{offs_m} * ((prefix_stride_m) / P) + at_pack;
        asm volatile("" : "+v"(at_elem));
        Pack loaded;
        if constexpr (sizeof(Pack) == 16) {
          const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
          __builtin_memcpy(&loaded, &raw, 16);
        } else {
          loaded = row_from[at_elem];
        }
        __builtin_memcpy((old_prefix)[0][q], &loaded, sizeof(loaded));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j)
          new_prefix[i][k][j] =
              static_cast<DTYPE>(static_cast<float>(old_prefix[i][k][j]) +
                                 static_cast<float>(sum[i][k][j]));
  } else {
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j) new_prefix[i][k][j] = sum[i][k][j];
  }
  {
    // This thread's packs of the row's span, from registers (a pack past the
    // row is not written).
    using Pack = vec<DTYPE, P>;
    Pack* const row_to = reinterpret_cast<Pack*>(prefix_output_ptr) +
                         int64_t{offs_m} * ((prefix_output_stride_m) / P);
#pragma unroll
    for (int q = 0; q < K; ++q) {
      const int column = (offs_n) / P + lane + q * kThreads;
      if (column >= (end_n) / P) continue;
      uint32_t at_byte = static_cast<uint32_t>(column) * uint32_t{sizeof(Pack)};
      asm volatile("" : "+v"(at_byte));
      Pack* const to =
          reinterpret_cast<Pack*>(reinterpret_cast<char*>(row_to) + at_byte);
      Pack stored;
      __builtin_memcpy(&stored, (new_prefix)[0][q], sizeof(stored));
      if constexpr (sizeof(Pack) == 16) {
        u32x4 raw;
        __builtin_memcpy(&raw, &stored, 16);
        *(global_u32x4*)(to) = raw;
      } else {
        *to = stored;
      }
    }
  }
  if (block_output_ptr != nullptr) {
    // This thread's packs of the row's span, from registers (a pack past the
    // row is not written).
    using Pack = vec<DTYPE, P>;
    Pack* const row_to = reinterpret_cast<Pack*>(block_output_ptr) +
                         int64_t{offs_m} * ((block_output_stride_m) / P);
#pragma unroll
    for (int q = 0; q < K; ++q) {
      const int column = (offs_n) / P + lane + q * kThreads;
      if (column >= (end_n) / P) continue;
      uint32_t at_byte = static_cast<uint32_t>(column) * uint32_t{sizeof(Pack)};
      asm volatile("" : "+v"(at_byte));
      Pack* const to =
          reinterpret_cast<Pack*>(reinterpret_cast<char*>(row_to) + at_byte);
      Pack stored;
      __builtin_memcpy(&stored, (new_prefix)[0][q], sizeof(stored));
      if constexpr (sizeof(Pack) == 16) {
        u32x4 raw;
        __builtin_memcpy(&raw, &stored, 16);
        *(global_u32x4*)(to) = raw;
      } else {
        *to = stored;
      }
    }
  }

  float acc[ROWS][K][P];
#pragma unroll
  for (int i = 0; i < ROWS; ++i)
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        acc[i][k][j] = static_cast<float>(new_prefix[i][k][j]);
  if (num_blocks != 0) {
    DTYPE norm_weight[1][K][P], qk_weight[1][K][P];
    {
      // This thread's packs of the row's span, into registers (a pack past the
      // row reads the row's last).
      using Pack = vec<DTYPE, P>;
      const Pack* const row_from =
          reinterpret_cast<const Pack*>(norm_weight_ptr);
#pragma unroll
      for (int q = 0; q < K; ++q) {
        const int column = (offs_n) / P + lane + q * kThreads;
        const int at_pack = column < (end_n) / P ? column : (end_n) / P - 1;
        int64_t at_elem = int64_t{0} * ((0) / P) + at_pack;
        asm volatile("" : "+v"(at_elem));
        Pack loaded;
        if constexpr (sizeof(Pack) == 16) {
          const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
          __builtin_memcpy(&loaded, &raw, 16);
        } else {
          loaded = row_from[at_elem];
        }
        __builtin_memcpy((norm_weight)[0][q], &loaded, sizeof(loaded));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    {
      // This thread's packs of the row's span, into registers (a pack past the
      // row reads the row's last).
      using Pack = vec<DTYPE, P>;
      const Pack* const row_from = reinterpret_cast<const Pack*>(qk_weight_ptr);
#pragma unroll
      for (int q = 0; q < K; ++q) {
        const int column = (offs_n) / P + lane + q * kThreads;
        const int at_pack = column < (end_n) / P ? column : (end_n) / P - 1;
        int64_t at_elem = int64_t{0} * ((0) / P) + at_pack;
        asm volatile("" : "+v"(at_elem));
        Pack loaded;
        if constexpr (sizeof(Pack) == 16) {
          const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
          __builtin_memcpy(&loaded, &raw, 16);
        } else {
          loaded = row_from[at_elem];
        }
        __builtin_memcpy((qk_weight)[0][q], &loaded, sizeof(loaded));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    float w[1][K][P];
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        w[0][k][j] = static_cast<float>(norm_weight[0][k][j]) *
                     static_cast<float>(qk_weight[0][k][j]);

#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j) acc[i][k][j] = float(0);

    float softmax_max[ROWS], softmax_denominator[ROWS];
#pragma unroll
    for (int m = 0; m < ROWS; ++m) {
      softmax_max[m] = -INFINITY;
      softmax_denominator[m] = 0.0f;
    }

    // A tile is BLOCKS earlier blocks, and after them the new prefix where
    // PREFIX: the sources of one softmax step. Every load of the tile is issued
    // before any of it is used, the prefix comes from the registers that hold
    // it and not from the memory it was just stored to, and a tile holds no
    // padding: the last one is built for the blocks that are left.
    const auto softmax_step = [&](int src0, auto blocks, auto prefix) {
      constexpr int BLOCKS = decltype(blocks)::value;
      constexpr int N = BLOCKS + (decltype(prefix)::value ? 1 : 0);
      DTYPE v[N][ROWS][K][P];
#pragma unroll
      for (int s = 0; s < BLOCKS; ++s) {
        // This thread's packs of the row's span, into registers (a pack past
        // the row reads the row's last).
        using Pack = vec<DTYPE, P>;
        const Pack* const row_from = reinterpret_cast<const Pack*>(
            blocks_ptr + int64_t{src0 + s} * (blocks_stride_r));
#pragma unroll
        for (int q = 0; q < K; ++q) {
          const int column = (offs_n) / P + lane + q * kThreads;
          const int at_pack = column < (end_n) / P ? column : (end_n) / P - 1;
          int64_t at_elem = int64_t{offs_m} * ((blocks_stride_m) / P) + at_pack;
          asm volatile("" : "+v"(at_elem));
          Pack loaded;
          if constexpr (sizeof(Pack) == 16) {
            const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
            __builtin_memcpy(&loaded, &raw, 16);
          } else {
            loaded = row_from[at_elem];
          }
          __builtin_memcpy((v[s])[0][q], &loaded, sizeof(loaded));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (decltype(prefix)::value) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              v[BLOCKS][i][k][j] = new_prefix[i][k][j];
      }
      float sums[1][ROWS * 2 * N];
#pragma unroll
      for (int s = 0; s < N; ++s) {
        float ss[ROWS], dw[ROWS];
#pragma unroll
        for (int m = 0; m < ROWS; ++m) {
          ss[m] = 0.0f;
          dw[m] = 0.0f;
#pragma unroll
          for (int k = 0; k < K; ++k) {
            float ss_k = 0.0f, dw_k = 0.0f;
#pragma unroll
            for (int j = 0; j < P; ++j) {
              const float x = static_cast<float>(v[s][m][k][j]);
              ss_k = fmaf(x, x, ss_k);
              dw_k = fmaf(x, w[0][k][j], dw_k);
            }
            // Packs past the row are loaded clamped and may hold data another
            // thread has not stored yet. Select, never multiply, so it cannot
            // reach the sums.
            const bool in_row = offs_n / P + lane + k * kThreads < end_n / P;
            ss[m] += in_row ? ss_k : 0.0f;
            dw[m] += in_row ? dw_k : 0.0f;
          }
        }
#pragma unroll
        for (int m = 0; m < ROWS; ++m) {
          sums[0][(m * N + s) * 2] = ss[m];
          sums[0][(m * N + s) * 2 + 1] = dw[m];
        }
      }
      if constexpr (SHARED_ROW) {
        shared_row_sum<WAVE_SIZE, kThreads>(sums[0], row, thread);
      } else {
        // THE BLOCK'S SUM of each of these values: within each wave (lane to
        // lane, then the wave's last lane holds it), then across the waves
        // through the block's shared memory.
        constexpr int kValues = sizeof((sums)[0]) / sizeof(float);
        constexpr int kSumWaves = (kThreads + WAVE_SIZE - 1) / WAVE_SIZE;
        __shared__ float shared_partial[kValues][kSumWaves];
#pragma unroll
        for (int value = 0; value < kValues; ++value) {
          float total = (sums)[0][value];
          total = wave_sum(total);
          (sums)[0][value] = total;
        }
        if (thread % WAVE_SIZE == 0) {
#pragma unroll
          for (int value = 0; value < kValues; ++value)
            shared_partial[value][thread / WAVE_SIZE] = (sums)[0][value];
        }
        __syncthreads();
#pragma unroll
        for (int value = 0; value < kValues; ++value) {
          float total = shared_partial[value][0];
#pragma unroll
          for (int wave = 1; wave < kSumWaves; ++wave)
            total = total + shared_partial[value][wave];
          (sums)[0][value] = total;
        }
        __syncthreads();
      }
#pragma unroll
      for (int m = 0; m < ROWS; ++m) {
        float logit[N];
        float new_max = softmax_max[m];
#pragma unroll
        for (int s = 0; s < N; ++s) {
          logit[s] = sums[0][(m * N + s) * 2 + 1] *
                     rsqrtf(sums[0][(m * N + s) * 2] * inv_hidden + eps);
          new_max = fmaxf(new_max, logit[s]);
        }
        const float old_scale = __expf(softmax_max[m] - new_max);
        softmax_denominator[m] *= old_scale;
        softmax_max[m] = new_max;
#pragma unroll
        for (int k = 0; k < K; ++k)
#pragma unroll
          for (int j = 0; j < P; ++j) acc[m][k][j] *= old_scale;
#pragma unroll
        for (int s = 0; s < N; ++s) {
          const float scale = __expf(logit[s] - new_max);
          softmax_denominator[m] += scale;
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              acc[m][k][j] =
                  fmaf(static_cast<float>(v[s][m][k][j]), scale, acc[m][k][j]);
        }
      }
    };
    // A shared row's last step holds up to TILE_K blocks beside the prefix, so
    // a multiple of TILE_K blocks takes no step more for the prefix alone.
    constexpr int kLast = SHARED_ROW ? TILE_K + 1 : TILE_K;
    const int full =
        (SHARED_ROW ? num_blocks - 1 : num_blocks) / TILE_K * TILE_K;
    for (int src0 = 0; src0 < full; src0 += TILE_K)
      softmax_step(src0, std::integral_constant<int, TILE_K>{},
                   std::false_type{});
    // The blocks left over go with the prefix.
    one_below<kLast>(num_blocks - full, [&](auto left) {
      softmax_step(full, left, std::true_type{});
    });
    float inv_den[ROWS];
#pragma unroll
    for (int m = 0; m < ROWS; ++m) inv_den[m] = 1.0f / softmax_denominator[m];
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j) acc[i][k][j] *= inv_den[i];
  }

  DTYPE result[ROWS][K][P];
  if (output_norm_weight_ptr != nullptr) {
    DTYPE output_norm_weight[1][K][P];
    {
      // This thread's packs of the row's span, into registers (a pack past the
      // row reads the row's last).
      using Pack = vec<DTYPE, P>;
      const Pack* const row_from =
          reinterpret_cast<const Pack*>(output_norm_weight_ptr);
#pragma unroll
      for (int q = 0; q < K; ++q) {
        const int column = (offs_n) / P + lane + q * kThreads;
        const int at_pack = column < (end_n) / P ? column : (end_n) / P - 1;
        int64_t at_elem = int64_t{0} * ((0) / P) + at_pack;
        asm volatile("" : "+v"(at_elem));
        Pack loaded;
        if constexpr (sizeof(Pack) == 16) {
          const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
          __builtin_memcpy(&loaded, &raw, 16);
        } else {
          loaded = row_from[at_elem];
        }
        __builtin_memcpy((output_norm_weight)[0][q], &loaded, sizeof(loaded));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    // The output's norm: the row's sum of squares (a pack past the row is
    // selected out), every thread's summed, then the row scaled by its
    // inverse RMS times the weight.
    float ss[1][1] = {{0.0f}};
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float ss_k = 0.0f;
#pragma unroll
      for (int j = 0; j < P; ++j) ss_k = fmaf(acc[0][k][j], acc[0][k][j], ss_k);
      ss[0][0] += offs_n / P + lane + k * kThreads < end_n / P ? ss_k : 0.0f;
    }
    if constexpr (SHARED_ROW) {
      shared_row_sum<WAVE_SIZE, kThreads>(ss[0], row, thread);
    } else {
      // THE BLOCK'S SUM of each of these values: within each wave (lane to
      // lane, then the wave's last lane holds it), then across the waves
      // through the block's shared memory.
      constexpr int kValues = sizeof((ss)[0]) / sizeof(float);
      constexpr int kSumWaves = (kThreads + WAVE_SIZE - 1) / WAVE_SIZE;
      __shared__ float shared_partial[kValues][kSumWaves];
#pragma unroll
      for (int value = 0; value < kValues; ++value) {
        float total = (ss)[0][value];
        total = wave_sum(total);
        (ss)[0][value] = total;
      }
      if (thread % WAVE_SIZE == 0) {
#pragma unroll
        for (int value = 0; value < kValues; ++value)
          shared_partial[value][thread / WAVE_SIZE] = (ss)[0][value];
      }
      __syncthreads();
#pragma unroll
      for (int value = 0; value < kValues; ++value) {
        float total = shared_partial[value][0];
#pragma unroll
        for (int wave = 1; wave < kSumWaves; ++wave)
          total = total + shared_partial[value][wave];
        (ss)[0][value] = total;
      }
      __syncthreads();
    }
    const float scale = rsqrtf(ss[0][0] * inv_hidden + output_eps);
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        result[0][k][j] =
            static_cast<DTYPE>(acc[0][k][j] * scale *
                               static_cast<float>(output_norm_weight[0][k][j]));
  } else {
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j)
          result[i][k][j] = static_cast<DTYPE>(acc[i][k][j]);
  }
  {
    // This thread's packs of the row's span, from registers (a pack past the
    // row is not written).
    using Pack = vec<DTYPE, P>;
    Pack* const row_to = reinterpret_cast<Pack*>(output_ptr) +
                         int64_t{offs_m} * ((output_stride_m) / P);
#pragma unroll
    for (int q = 0; q < K; ++q) {
      const int column = (offs_n) / P + lane + q * kThreads;
      if (column >= (end_n) / P) continue;
      uint32_t at_byte = static_cast<uint32_t>(column) * uint32_t{sizeof(Pack)};
      asm volatile("" : "+v"(at_byte));
      Pack* const to =
          reinterpret_cast<Pack*>(reinterpret_cast<char*>(row_to) + at_byte);
      Pack stored;
      __builtin_memcpy(&stored, (result)[0][q], sizeof(stored));
      if constexpr (sizeof(Pack) == 16) {
        u32x4 raw;
        __builtin_memcpy(&raw, &stored, 16);
        *(global_u32x4*)(to) = raw;
      } else {
        *to = stored;
      }
    }
  }
}

// THE OP'S STEP on a row whose sums are in the stage, at shared_row
// (shared_logits: the block's shared memory for a wide row's logits, num_blocks
// + 1 floats, after the stage). A row the
// block's registers hold is read and taken there; a wider one a span a trip:
// the prefix, the softmax's logits over the spans (kept in the block's
// shared memory), the output's norm over the spans, the output.
template <int TILE_K, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int K, int P,
          bool CHUNKED, typename DTYPE>
DINLINE void row_staged(
    const DTYPE* shared_row, float* shared_logits, const DTYPE* prefix_ptr,
    int64_t prefix_stride_m, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, const DTYPE* norm_weight_ptr,
    const DTYPE* qk_weight_ptr, const DTYPE* output_norm_weight_ptr,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m, DTYPE* output_ptr,
    int64_t output_stride_m, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int input_size_m, int input_size_n,
    int offs_m, int num_blocks, float eps, float output_eps) {
  // The block's threads counted flat, row after row of threads: a Simple
  // block is one row (BLOCK_Y 1), a Lamport block waves a peer, an LL block
  // a row a group.
  constexpr int kThreads = BLOCK_X * BLOCK_Y;
  const int thread =
      static_cast<int>(threadIdx.x) +
      (BLOCK_Y == 1 ? 0 : static_cast<int>(threadIdx.y) * BLOCK_X);
  constexpr int ROWS = 1;
  const int lane = thread;
  constexpr int tile_n = K * P * kThreads;
  const float inv_hidden = 1.0f / static_cast<float>(input_size_n);
  if constexpr (CHUNKED) {
    const int n_all = input_size_n;
    for (int c = 0; c < n_all; c += tile_n) {
      DTYPE d[ROWS][K][P];
      {
        // This thread's packs of the row's span, into registers (a pack past
        // the row reads the row's last).
        using Pack = vec<DTYPE, P>;
        const Pack* const row_from = reinterpret_cast<const Pack*>(shared_row);
#pragma unroll
        for (int q = 0; q < K; ++q) {
          const int column = (c) / P + lane + q * kThreads;
          const int at_pack = column < (n_all) / P ? column : (n_all) / P - 1;
          const Pack loaded = row_from[at_pack];
          __builtin_memcpy((d)[0][q], &loaded, sizeof(loaded));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      }
      DTYPE new_prefix[ROWS][K][P];
      if (prefix_ptr != nullptr) {
        DTYPE old_prefix[ROWS][K][P];
        {
          // This thread's packs of the row's span, into registers (a pack past
          // the row reads the row's last).
          using Pack = vec<DTYPE, P>;
          const Pack* const row_from =
              reinterpret_cast<const Pack*>(prefix_ptr);
#pragma unroll
          for (int q = 0; q < K; ++q) {
            const int column = (c) / P + lane + q * kThreads;
            const int at_pack = column < (n_all) / P ? column : (n_all) / P - 1;
            int64_t at_elem =
                int64_t{offs_m} * ((prefix_stride_m) / P) + at_pack;
            asm volatile("" : "+v"(at_elem));
            Pack loaded;
            if constexpr (sizeof(Pack) == 16) {
              const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
              __builtin_memcpy(&loaded, &raw, 16);
            } else {
              loaded = row_from[at_elem];
            }
            __builtin_memcpy((old_prefix)[0][q], &loaded, sizeof(loaded));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              new_prefix[i][k][j] =
                  static_cast<DTYPE>(static_cast<float>(old_prefix[i][k][j]) +
                                     static_cast<float>(d[i][k][j]));
      } else {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j) new_prefix[i][k][j] = d[i][k][j];
      }
      {
        // This thread's packs of the row's span, from registers (a pack past
        // the row is not written).
        using Pack = vec<DTYPE, P>;
        Pack* const row_to = reinterpret_cast<Pack*>(prefix_output_ptr) +
                             int64_t{offs_m} * ((prefix_output_stride_m) / P);
#pragma unroll
        for (int q = 0; q < K; ++q) {
          const int column = (c) / P + lane + q * kThreads;
          if (column >= (n_all) / P) continue;
          uint32_t at_byte =
              static_cast<uint32_t>(column) * uint32_t{sizeof(Pack)};
          asm volatile("" : "+v"(at_byte));
          Pack* const to = reinterpret_cast<Pack*>(
              reinterpret_cast<char*>(row_to) + at_byte);
          Pack stored;
          __builtin_memcpy(&stored, (new_prefix)[0][q], sizeof(stored));
          if constexpr (sizeof(Pack) == 16) {
            u32x4 raw;
            __builtin_memcpy(&raw, &stored, 16);
            *(global_u32x4*)(to) = raw;
          } else {
            *to = stored;
          }
        }
      }
      if (block_output_ptr != nullptr) {
        // This thread's packs of the row's span, from registers (a pack past
        // the row is not written).
        using Pack = vec<DTYPE, P>;
        Pack* const row_to = reinterpret_cast<Pack*>(block_output_ptr) +
                             int64_t{offs_m} * ((block_output_stride_m) / P);
#pragma unroll
        for (int q = 0; q < K; ++q) {
          const int column = (c) / P + lane + q * kThreads;
          if (column >= (n_all) / P) continue;
          uint32_t at_byte =
              static_cast<uint32_t>(column) * uint32_t{sizeof(Pack)};
          asm volatile("" : "+v"(at_byte));
          Pack* const to = reinterpret_cast<Pack*>(
              reinterpret_cast<char*>(row_to) + at_byte);
          Pack stored;
          __builtin_memcpy(&stored, (new_prefix)[0][q], sizeof(stored));
          if constexpr (sizeof(Pack) == 16) {
            u32x4 raw;
            __builtin_memcpy(&raw, &stored, 16);
            *(global_u32x4*)(to) = raw;
          } else {
            *to = stored;
          }
        }
      }
    }

    const int sources = num_blocks + 1;
    float softmax_max[ROWS], softmax_denominator[ROWS];
#pragma unroll
    for (int m = 0; m < ROWS; ++m) {
      softmax_max[m] = -INFINITY;
      softmax_denominator[m] = 0.0f;
    }
    if (num_blocks != 0) {
      for (int src0 = 0; src0 < sources; src0 += TILE_K) {
        float sums[1][ROWS * 2 * TILE_K];
#pragma unroll
        for (int q = 0; q < ROWS * 2 * TILE_K; ++q) sums[0][q] = 0.0f;
        for (int c = 0; c < n_all; c += tile_n) {
          DTYPE norm_weight[1][K][P], qk_weight[1][K][P];
          {
            // This thread's packs of the row's span, into registers (a pack
            // past the row reads the row's last).
            using Pack = vec<DTYPE, P>;
            const Pack* const row_from =
                reinterpret_cast<const Pack*>(norm_weight_ptr);
#pragma unroll
            for (int q = 0; q < K; ++q) {
              const int column = (c) / P + lane + q * kThreads;
              const int at_pack =
                  column < (n_all) / P ? column : (n_all) / P - 1;
              int64_t at_elem = int64_t{0} * ((0) / P) + at_pack;
              asm volatile("" : "+v"(at_elem));
              Pack loaded;
              if constexpr (sizeof(Pack) == 16) {
                const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
                __builtin_memcpy(&loaded, &raw, 16);
              } else {
                loaded = row_from[at_elem];
              }
              __builtin_memcpy((norm_weight)[0][q], &loaded, sizeof(loaded));
            }
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
          }
          {
            // This thread's packs of the row's span, into registers (a pack
            // past the row reads the row's last).
            using Pack = vec<DTYPE, P>;
            const Pack* const row_from =
                reinterpret_cast<const Pack*>(qk_weight_ptr);
#pragma unroll
            for (int q = 0; q < K; ++q) {
              const int column = (c) / P + lane + q * kThreads;
              const int at_pack =
                  column < (n_all) / P ? column : (n_all) / P - 1;
              int64_t at_elem = int64_t{0} * ((0) / P) + at_pack;
              asm volatile("" : "+v"(at_elem));
              Pack loaded;
              if constexpr (sizeof(Pack) == 16) {
                const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
                __builtin_memcpy(&loaded, &raw, 16);
              } else {
                loaded = row_from[at_elem];
              }
              __builtin_memcpy((qk_weight)[0][q], &loaded, sizeof(loaded));
            }
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
          }
          // The step's TILE_K sources' spans, every load issued before any
          // is used; a source past the last is neither loaded nor counted.
          DTYPE v[TILE_K][K][P];
#pragma unroll
          for (int s = 0; s < TILE_K; ++s) {
            const int src = src0 + s;
            if (src >= sources) continue;
            {
              // Source src of the mix: an earlier block's row, or (the last)
              // the new prefix, read back from the prefix output; this thread's
              // packs of the row's span (a pack past the row reads the row's
              // last).
              const bool is_block = src < num_blocks;
              using Pack = vec<DTYPE, P>;
              const Pack* const row_from = reinterpret_cast<const Pack*>(
                  is_block ? blocks_ptr + int64_t{src} * blocks_stride_r
                           : prefix_output_ptr);
              const int64_t source_stride_m =
                  is_block ? blocks_stride_m : prefix_output_stride_m;
#pragma unroll
              for (int q = 0; q < K; ++q) {
                const int column = (c) / P + lane + q * kThreads;
                const int at_pack =
                    column < (n_all) / P ? column : (n_all) / P - 1;
                int64_t at_elem =
                    int64_t{offs_m} * ((source_stride_m) / P) + at_pack;
                asm volatile("" : "+v"(at_elem));
                Pack loaded;
                if constexpr (sizeof(Pack) == 16) {
                  const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
                  __builtin_memcpy(&loaded, &raw, 16);
                } else {
                  loaded = row_from[at_elem];
                }
                __builtin_memcpy(v[s][q], &loaded, sizeof(loaded));
              }
            }
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (int s = 0; s < TILE_K; ++s) {
            if (src0 + s >= sources) continue;
#pragma unroll
            for (int m = 0; m < ROWS; ++m)
#pragma unroll
              for (int k = 0; k < K; ++k) {
                float ss_k = 0.0f, dw_k = 0.0f;
#pragma unroll
                for (int j = 0; j < P; ++j) {
                  const float x = static_cast<float>(v[s][k][j]);
                  ss_k = fmaf(x, x, ss_k);
                  dw_k = fmaf(x,
                              static_cast<float>(norm_weight[0][k][j]) *
                                  static_cast<float>(qk_weight[0][k][j]),
                              dw_k);
                }
                const bool in = ((c) / P + lane + k * kThreads) < n_all / P;
                sums[0][(m * TILE_K + s) * 2] += in ? ss_k : 0.0f;
                sums[0][(m * TILE_K + s) * 2 + 1] += in ? dw_k : 0.0f;
              }
          }
        }
        {
          // THE BLOCK'S SUM of each of these values: within each wave (lane to
          // lane, then the wave's last lane holds it), then across the waves
          // through the block's shared memory.
          constexpr int kValues = sizeof((sums)[0]) / sizeof(float);
          constexpr int kSumWaves = (kThreads + WAVE_SIZE - 1) / WAVE_SIZE;
          __shared__ float shared_partial[kValues][kSumWaves];
#pragma unroll
          for (int value = 0; value < kValues; ++value) {
            float total = (sums)[0][value];
            total = wave_sum(total);
            (sums)[0][value] = total;
          }
          if (thread % WAVE_SIZE == 0) {
#pragma unroll
            for (int value = 0; value < kValues; ++value)
              shared_partial[value][thread / WAVE_SIZE] = (sums)[0][value];
          }
          __syncthreads();
#pragma unroll
          for (int value = 0; value < kValues; ++value) {
            float total = shared_partial[value][0];
#pragma unroll
            for (int wave = 1; wave < kSumWaves; ++wave)
              total = total + shared_partial[value][wave];
            (sums)[0][value] = total;
          }
          __syncthreads();
        }
#pragma unroll
        for (int m = 0; m < ROWS; ++m)
#pragma unroll
          for (int s = 0; s < TILE_K; ++s) {
            if (src0 + s >= sources) continue;
            const float logit =
                sums[0][(m * TILE_K + s) * 2 + 1] *
                rsqrtf(sums[0][(m * TILE_K + s) * 2] * inv_hidden + eps);
            if (thread == 0) shared_logits[m * sources + src0 + s] = logit;
            const float new_max = fmaxf(softmax_max[m], logit);
            softmax_denominator[m] =
                softmax_denominator[m] * __expf(softmax_max[m] - new_max) +
                __expf(logit - new_max);
            softmax_max[m] = new_max;
          }
      }
      __syncthreads();
    }

    // The output's norm: the row's sum of squares over the spans (a pack past
    // the row is selected out), every thread's summed.
    float scale = 0.0f;
    if (output_norm_weight_ptr != nullptr) {
      float ss[1][1] = {{0.0f}};
      for (int c = 0; c < n_all; c += tile_n) {
        float acc[ROWS][K][P];
        {
          // THE MIX of the span at c: the sources weighted by their softmax
          // (their logits are in the block's shared memory); with no earlier
          // block, the new prefix.
          if (num_blocks == 0) {
            DTYPE v[ROWS][K][P];
            {
              // Source num_blocks of the mix: an earlier block's row, or (the
              // last) the new prefix, read back from the prefix output.
              const bool is_block = (num_blocks) < num_blocks;
              const DTYPE* const source_ptr =
                  is_block ? blocks_ptr + int64_t{num_blocks} * blocks_stride_r
                           : prefix_output_ptr;
              const int64_t source_stride_m =
                  is_block ? blocks_stride_m : prefix_output_stride_m;
              {
                // This thread's packs of the row's span, into registers (a pack
                // past the row reads the row's last).
                using Pack = vec<DTYPE, P>;
                const Pack* const row_from =
                    reinterpret_cast<const Pack*>(source_ptr);
#pragma unroll
                for (int q = 0; q < K; ++q) {
                  const int column = (c) / P + lane + q * kThreads;
                  const int at_pack =
                      column < (n_all) / P ? column : (n_all) / P - 1;
                  int64_t at_elem =
                      int64_t{offs_m} * ((source_stride_m) / P) + at_pack;
                  asm volatile("" : "+v"(at_elem));
                  Pack loaded;
                  if constexpr (sizeof(Pack) == 16) {
                    const u32x4 raw =
                        *(const global_u32x4*)(row_from + at_elem);
                    __builtin_memcpy(&loaded, &raw, 16);
                  } else {
                    loaded = row_from[at_elem];
                  }
                  __builtin_memcpy((v)[0][q], &loaded, sizeof(loaded));
                }
                asm volatile("" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
              }
            }
#pragma unroll
            for (int k = 0; k < K; ++k)
#pragma unroll
              for (int j = 0; j < P; ++j)
                acc[0][k][j] = static_cast<float>(v[0][k][j]);
          } else {
#pragma unroll
            for (int k = 0; k < K; ++k)
#pragma unroll
              for (int j = 0; j < P; ++j) acc[0][k][j] = 0.0f;
            for (int src0 = 0; src0 < sources; src0 += TILE_K) {
              // The trip's TILE_K sources' spans, every load issued before any
              // is used; then each weighted by its softmax and added, in order.
              DTYPE v[TILE_K][K][P];
#pragma unroll
              for (int s = 0; s < TILE_K; ++s) {
                const int src = src0 + s;
                if (src >= sources) continue;
                {
                  // Source src of the mix: an earlier block's row, or (the
                  // last) the new prefix, read back from the prefix output;
                  // this thread's packs of the row's span (a pack past the row
                  // reads the row's last).
                  const bool is_block = src < num_blocks;
                  using Pack = vec<DTYPE, P>;
                  const Pack* const row_from = reinterpret_cast<const Pack*>(
                      is_block ? blocks_ptr + int64_t{src} * blocks_stride_r
                               : prefix_output_ptr);
                  const int64_t source_stride_m =
                      is_block ? blocks_stride_m : prefix_output_stride_m;
#pragma unroll
                  for (int q = 0; q < K; ++q) {
                    const int column = (c) / P + lane + q * kThreads;
                    const int at_pack =
                        column < (n_all) / P ? column : (n_all) / P - 1;
                    int64_t at_elem =
                        int64_t{offs_m} * ((source_stride_m) / P) + at_pack;
                    asm volatile("" : "+v"(at_elem));
                    Pack loaded;
                    if constexpr (sizeof(Pack) == 16) {
                      const u32x4 raw =
                          *(const global_u32x4*)(row_from + at_elem);
                      __builtin_memcpy(&loaded, &raw, 16);
                    } else {
                      loaded = row_from[at_elem];
                    }
                    __builtin_memcpy(v[s][q], &loaded, sizeof(loaded));
                  }
                }
              }
              asm volatile("" ::: "memory");
              __builtin_amdgcn_sched_barrier(0);
#pragma unroll
              for (int s = 0; s < TILE_K; ++s) {
                const int src = src0 + s;
                if (src >= sources) continue;
                const float weight =
                    __expf(shared_logits[src] - softmax_max[0]) /
                    softmax_denominator[0];
#pragma unroll
                for (int k = 0; k < K; ++k)
#pragma unroll
                  for (int j = 0; j < P; ++j)
                    acc[0][k][j] = fmaf(static_cast<float>(v[s][k][j]), weight,
                                        acc[0][k][j]);
              }
            }
          }
        }
#pragma unroll
        for (int k = 0; k < K; ++k) {
          float ss_k = 0.0f;
#pragma unroll
          for (int j = 0; j < P; ++j)
            ss_k = fmaf(acc[0][k][j], acc[0][k][j], ss_k);
          ss[0][0] += ((c) / P + lane + k * kThreads) < n_all / P ? ss_k : 0.0f;
        }
      }
      {
        // THE BLOCK'S SUM of each of these values: within each wave (lane to
        // lane, then the wave's last lane holds it), then across the waves
        // through the block's shared memory.
        constexpr int kValues = sizeof((ss)[0]) / sizeof(float);
        constexpr int kSumWaves = (kThreads + WAVE_SIZE - 1) / WAVE_SIZE;
        __shared__ float shared_partial[kValues][kSumWaves];
#pragma unroll
        for (int value = 0; value < kValues; ++value) {
          float total = (ss)[0][value];
          total = wave_sum(total);
          (ss)[0][value] = total;
        }
        if (thread % WAVE_SIZE == 0) {
#pragma unroll
          for (int value = 0; value < kValues; ++value)
            shared_partial[value][thread / WAVE_SIZE] = (ss)[0][value];
        }
        __syncthreads();
#pragma unroll
        for (int value = 0; value < kValues; ++value) {
          float total = shared_partial[value][0];
#pragma unroll
          for (int wave = 1; wave < kSumWaves; ++wave)
            total = total + shared_partial[value][wave];
          (ss)[0][value] = total;
        }
        __syncthreads();
      }
      scale = rsqrtf(ss[0][0] * inv_hidden + output_eps);
    }
    for (int c = 0; c < n_all; c += tile_n) {
      float acc[ROWS][K][P];
      {
        // THE MIX of the span at c: the sources weighted by their softmax
        // (their logits are in the block's shared memory); with no earlier
        // block, the new prefix.
        if (num_blocks == 0) {
          DTYPE v[ROWS][K][P];
          {
            // Source num_blocks of the mix: an earlier block's row, or (the
            // last) the new prefix, read back from the prefix output.
            const bool is_block = (num_blocks) < num_blocks;
            const DTYPE* const source_ptr =
                is_block ? blocks_ptr + int64_t{num_blocks} * blocks_stride_r
                         : prefix_output_ptr;
            const int64_t source_stride_m =
                is_block ? blocks_stride_m : prefix_output_stride_m;
            {
              // This thread's packs of the row's span, into registers (a pack
              // past the row reads the row's last).
              using Pack = vec<DTYPE, P>;
              const Pack* const row_from =
                  reinterpret_cast<const Pack*>(source_ptr);
#pragma unroll
              for (int q = 0; q < K; ++q) {
                const int column = (c) / P + lane + q * kThreads;
                const int at_pack =
                    column < (n_all) / P ? column : (n_all) / P - 1;
                int64_t at_elem =
                    int64_t{offs_m} * ((source_stride_m) / P) + at_pack;
                asm volatile("" : "+v"(at_elem));
                Pack loaded;
                if constexpr (sizeof(Pack) == 16) {
                  const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
                  __builtin_memcpy(&loaded, &raw, 16);
                } else {
                  loaded = row_from[at_elem];
                }
                __builtin_memcpy((v)[0][q], &loaded, sizeof(loaded));
              }
              asm volatile("" ::: "memory");
              __builtin_amdgcn_sched_barrier(0);
            }
          }
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              acc[0][k][j] = static_cast<float>(v[0][k][j]);
        } else {
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j) acc[0][k][j] = 0.0f;
          for (int src0 = 0; src0 < sources; src0 += TILE_K) {
            // The trip's TILE_K sources' spans, every load issued before any
            // is used; then each weighted by its softmax and added, in order.
            DTYPE v[TILE_K][K][P];
#pragma unroll
            for (int s = 0; s < TILE_K; ++s) {
              const int src = src0 + s;
              if (src >= sources) continue;
              {
                // Source src of the mix: an earlier block's row, or (the last)
                // the new prefix, read back from the prefix output; this
                // thread's packs of the row's span (a pack past the row reads
                // the row's last).
                const bool is_block = src < num_blocks;
                using Pack = vec<DTYPE, P>;
                const Pack* const row_from = reinterpret_cast<const Pack*>(
                    is_block ? blocks_ptr + int64_t{src} * blocks_stride_r
                             : prefix_output_ptr);
                const int64_t source_stride_m =
                    is_block ? blocks_stride_m : prefix_output_stride_m;
#pragma unroll
                for (int q = 0; q < K; ++q) {
                  const int column = (c) / P + lane + q * kThreads;
                  const int at_pack =
                      column < (n_all) / P ? column : (n_all) / P - 1;
                  int64_t at_elem =
                      int64_t{offs_m} * ((source_stride_m) / P) + at_pack;
                  asm volatile("" : "+v"(at_elem));
                  Pack loaded;
                  if constexpr (sizeof(Pack) == 16) {
                    const u32x4 raw =
                        *(const global_u32x4*)(row_from + at_elem);
                    __builtin_memcpy(&loaded, &raw, 16);
                  } else {
                    loaded = row_from[at_elem];
                  }
                  __builtin_memcpy(v[s][q], &loaded, sizeof(loaded));
                }
              }
            }
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int s = 0; s < TILE_K; ++s) {
              const int src = src0 + s;
              if (src >= sources) continue;
              const float weight = __expf(shared_logits[src] - softmax_max[0]) /
                                   softmax_denominator[0];
#pragma unroll
              for (int k = 0; k < K; ++k)
#pragma unroll
                for (int j = 0; j < P; ++j)
                  acc[0][k][j] = fmaf(static_cast<float>(v[s][k][j]), weight,
                                      acc[0][k][j]);
            }
          }
        }
      }
      DTYPE result[ROWS][K][P];
      if (output_norm_weight_ptr != nullptr) {
        DTYPE output_norm_weight[1][K][P];
        {
          // This thread's packs of the row's span, into registers (a pack past
          // the row reads the row's last).
          using Pack = vec<DTYPE, P>;
          const Pack* const row_from =
              reinterpret_cast<const Pack*>(output_norm_weight_ptr);
#pragma unroll
          for (int q = 0; q < K; ++q) {
            const int column = (c) / P + lane + q * kThreads;
            const int at_pack = column < (n_all) / P ? column : (n_all) / P - 1;
            int64_t at_elem = int64_t{0} * ((0) / P) + at_pack;
            asm volatile("" : "+v"(at_elem));
            Pack loaded;
            if constexpr (sizeof(Pack) == 16) {
              const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
              __builtin_memcpy(&loaded, &raw, 16);
            } else {
              loaded = row_from[at_elem];
            }
            __builtin_memcpy((output_norm_weight)[0][q], &loaded,
                             sizeof(loaded));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int k = 0; k < K; ++k)
#pragma unroll
          for (int j = 0; j < P; ++j)
            result[0][k][j] = static_cast<DTYPE>(
                acc[0][k][j] * scale *
                static_cast<float>(output_norm_weight[0][k][j]));
      } else {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              result[i][k][j] = static_cast<DTYPE>(acc[i][k][j]);
      }
      {
        // This thread's packs of the row's span, from registers (a pack past
        // the row is not written).
        using Pack = vec<DTYPE, P>;
        Pack* const row_to = reinterpret_cast<Pack*>(output_ptr) +
                             int64_t{offs_m} * ((output_stride_m) / P);
#pragma unroll
        for (int q = 0; q < K; ++q) {
          const int column = (c) / P + lane + q * kThreads;
          if (column >= (n_all) / P) continue;
          uint32_t at_byte =
              static_cast<uint32_t>(column) * uint32_t{sizeof(Pack)};
          asm volatile("" : "+v"(at_byte));
          Pack* const to = reinterpret_cast<Pack*>(
              reinterpret_cast<char*>(row_to) + at_byte);
          Pack stored;
          __builtin_memcpy(&stored, (result)[0][q], sizeof(stored));
          if constexpr (sizeof(Pack) == 16) {
            u32x4 raw;
            __builtin_memcpy(&raw, &stored, 16);
            *(global_u32x4*)(to) = raw;
          } else {
            *to = stored;
          }
        }
      }
    }
    __syncthreads();

  } else {
    DTYPE sum[1][K][P];
    {
      // This thread's packs of the row's span, into registers (a pack past the
      // row reads the row's last).
      using Pack = vec<DTYPE, P>;
      const Pack* const row_from = reinterpret_cast<const Pack*>(shared_row);
#pragma unroll
      for (int q = 0; q < K; ++q) {
        const int column = (0) / P + lane + q * kThreads;
        const int at_pack =
            column < (input_size_n) / P ? column : (input_size_n) / P - 1;
        const Pack loaded = row_from[at_pack];
        __builtin_memcpy((sum)[0][q], &loaded, sizeof(loaded));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    RowPart whole{};
    row_in_registers<TILE_K, BLOCK_X, BLOCK_Y, WAVE_SIZE, false>(
        sum, prefix_ptr, prefix_stride_m, blocks_ptr, blocks_stride_m,
        blocks_stride_r, norm_weight_ptr, qk_weight_ptr, output_norm_weight_ptr,
        prefix_output_ptr, prefix_output_stride_m, output_ptr, output_stride_m,
        block_output_ptr, block_output_stride_m, input_size_m, input_size_n,
        offs_m, num_blocks, eps, output_eps, whole);
  }
}

template <int TILE_K, bool CHUNKED, typename DTYPE, int ELEMS_PER_BLOCK,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void add_attn_res_rms_norm(
    int row0, int row1, const DTYPE* shared_stage, float* shared_logits,
    const DTYPE* prefix_ptr, int64_t prefix_stride_m, const DTYPE* blocks_ptr,
    int64_t blocks_stride_m, int64_t blocks_stride_r,
    const DTYPE* norm_weight_ptr, const DTYPE* qk_weight_ptr,
    const DTYPE* output_norm_weight_ptr, DTYPE* prefix_output_ptr,
    int64_t prefix_output_stride_m, DTYPE* output_ptr, int64_t output_stride_m,
    DTYPE* block_output_ptr, int64_t block_output_stride_m, int size_m,
    int size_n, int num_blocks, float eps, float output_eps) {
  // The block's threads: a Simple block is one row (BLOCK_Y 1), a Lamport
  // block waves a peer, an LL block a row a group.
  constexpr int kThreads = BLOCK_X * BLOCK_Y;
  constexpr int P = traits<DTYPE, PACK_BYTES>::N;
  // The op's span (common.cuh): K packs a thread, the block's threads.
  constexpr int kElemsPerSpan =
      common::elems_per_span(ELEMS_PER_BLOCK, kThreads, P);
  constexpr int K = kElemsPerSpan / (P * kThreads);
  // The rows' sums were stored into the stage by the block's threads: every
  // thread sees them.
  __syncthreads();
  for (int row = row0; row < row1; ++row)
    row_staged<TILE_K, BLOCK_X, BLOCK_Y, WAVE_SIZE, K, P, CHUNKED, DTYPE>(
        shared_stage + (row - row0) * size_n, shared_logits, prefix_ptr,
        prefix_stride_m, blocks_ptr, blocks_stride_m, blocks_stride_r,
        norm_weight_ptr, qk_weight_ptr, output_norm_weight_ptr,
        prefix_output_ptr, prefix_output_stride_m, output_ptr, output_stride_m,
        block_output_ptr, block_output_stride_m, size_m, size_n, row,
        num_blocks, eps, output_eps);
  // Every thread's reads of the stage done: the next range may store into it.
  __syncthreads();
}

// A shared row of 1 to this many earlier blocks is FEW_BLOCKS: a kernel of its
// own, which the host picks. In one kernel, each way costs the other registers.
inline constexpr int kFewBlocks = 8;

// The op on this block's part of a shared row with BLOCKS earlier blocks, few:
// all in registers, one softmax step. The row's message holds each source's sum
// of squares and its product with the weight. With kProducts it also holds the
// product of every two sources: the output is their weighted sum, so its sum of
// squares is theirs, weighted, and needs no second message. Of more blocks the
// products cost more than that message.
template <int BLOCKS, int THREADS, int WAVE_SIZE, typename DTYPE, int K, int P>
DINLINE void shared_row_of_few_blocks(
    const DTYPE (&sum)[K][P], int row_m, RowPart& row, int thread,
    const DTYPE* prefix_ptr, int64_t prefix_stride_m, const DTYPE* blocks_ptr,
    int64_t blocks_stride_m, int64_t blocks_stride_r,
    const DTYPE* norm_weight_ptr, const DTYPE* qk_weight_ptr,
    const DTYPE* output_norm_weight_ptr, DTYPE* prefix_output_ptr,
    int64_t prefix_output_stride_m, DTYPE* output_ptr, int64_t output_stride_m,
    DTYPE* block_output_ptr, int64_t block_output_stride_m, int size_n,
    float eps, float output_eps) {
  using Pack = vec<DTYPE, P>;
  constexpr int N = BLOCKS + 1;  // the sources: the blocks, then the prefix
  constexpr bool kProducts = BLOCKS <= 4;
  const int packs = (row.last - row.first) / P;
  // This thread's packs of a row; one past the part reads the part's last, and
  // is neither summed nor stored.
  const auto load = [&](DTYPE(&to)[K][P], const DTYPE* from) {
#pragma unroll
    for (int q = 0; q < K; ++q) {
      const int column = thread + q * THREADS;
      int64_t at = row.first / P + (column < packs ? column : packs - 1);
      asm volatile("" : "+v"(at));
      const Pack* const pack = reinterpret_cast<const Pack*>(from) + at;
      Pack loaded;
      if constexpr (sizeof(Pack) == 16) {
        const u32x4 raw = *(const global_u32x4*)(pack);
        __builtin_memcpy(&loaded, &raw, 16);
      } else {
        loaded = *pack;
      }
      __builtin_memcpy(to[q], &loaded, sizeof(loaded));
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
  };
  const auto store = [&](DTYPE* to, const DTYPE(&from)[K][P]) {
#pragma unroll
    for (int q = 0; q < K; ++q) {
      const int column = thread + q * THREADS;
      if (column >= packs) continue;
      Pack stored;
      __builtin_memcpy(&stored, from[q], sizeof(stored));
      reinterpret_cast<Pack*>(to + row.first)[column] = stored;
    }
  };

  DTYPE source[N][K][P];
  DTYPE(&prefix)[K][P] = source[BLOCKS];
  if (prefix_ptr != nullptr) {
    load(prefix, prefix_ptr + row_m * prefix_stride_m);
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        prefix[k][j] = static_cast<DTYPE>(static_cast<float>(prefix[k][j]) +
                                          static_cast<float>(sum[k][j]));
  } else {
    __builtin_memcpy(prefix, sum, sizeof(sum));
  }
  store(prefix_output_ptr + row_m * prefix_output_stride_m, prefix);
  if (block_output_ptr != nullptr)
    store(block_output_ptr + row_m * block_output_stride_m, prefix);
  DTYPE norm_weight[K][P], qk_weight[K][P];
  load(norm_weight, norm_weight_ptr);
  load(qk_weight, qk_weight_ptr);
#pragma unroll
  for (int s = 0; s < BLOCKS; ++s)
    load(source[s], blocks_ptr + s * blocks_stride_r + row_m * blocks_stride_m);

  // For each source, its squares, then its product with the weight; then the
  // product of each two.
  float sums[2 * N + (kProducts ? N * (N - 1) / 2 : 0)];
#pragma unroll
  for (float& value : sums) value = 0.0f;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const bool in_row = thread + k * THREADS < packs;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      const float weight = static_cast<float>(norm_weight[k][j]) *
                           static_cast<float>(qk_weight[k][j]);
      int pair = 2 * N;
#pragma unroll
      for (int s = 0; s < N; ++s) {
        // Selected, never multiplied: a pack past the row may not be finite.
        const float x = in_row ? static_cast<float>(source[s][k][j]) : 0.0f;
        sums[2 * s] = fmaf(x, x, sums[2 * s]);
        sums[2 * s + 1] = fmaf(x, in_row ? weight : 0.0f, sums[2 * s + 1]);
        if constexpr (kProducts)
#pragma unroll
          for (int t = 0; t < s; ++t, ++pair)
            sums[pair] =
                fmaf(x, in_row ? static_cast<float>(source[t][k][j]) : 0.0f,
                     sums[pair]);
      }
    }
  }
  shared_row_sum<WAVE_SIZE, THREADS>(sums, row, thread);

  // The softmax's share of each source.
  const float inv_hidden = 1.0f / static_cast<float>(size_n);
  float share[N], most = -INFINITY, shares = 0.0f;
#pragma unroll
  for (int s = 0; s < N; ++s) {
    share[s] = sums[2 * s + 1] * rsqrtf(sums[2 * s] * inv_hidden + eps);
    most = fmaxf(most, share[s]);
  }
#pragma unroll
  for (int s = 0; s < N; ++s) {
    share[s] = __expf(share[s] - most);
    shares += share[s];
  }
  const float inv_shares = 1.0f / shares;
#pragma unroll
  for (int s = 0; s < N; ++s) share[s] *= inv_shares;
  float mixed[K][P];
#pragma unroll
  for (int k = 0; k < K; ++k)
#pragma unroll
    for (int j = 0; j < P; ++j) {
      mixed[k][j] = 0.0f;
#pragma unroll
      for (int s = 0; s < N; ++s)
        mixed[k][j] =
            fmaf(static_cast<float>(source[s][k][j]), share[s], mixed[k][j]);
    }

  DTYPE output[K][P];
  if (output_norm_weight_ptr != nullptr) {
    DTYPE output_norm_weight[K][P];
    load(output_norm_weight, output_norm_weight_ptr);
    float squares[1] = {0.0f}, alone = 0.0f;
    if constexpr (kProducts) {
      int pair = 2 * N;
#pragma unroll
      for (int s = 0; s < N; ++s) {
        float with = share[s] * sums[2 * s];
        alone = fmaf(share[s], with, alone);
#pragma unroll
        for (int t = 0; t < s; ++t) with += 2.0f * share[t] * sums[pair++];
        squares[0] = fmaf(share[s], with, squares[0]);
      }
    }
    // Sources that cancel leave the rounding of what cancelled: their output is
    // summed itself. Every block of the row holds these same sums, so all of
    // them choose alike.
    if (!(squares[0] > alone * 0x1p-6f)) {
      squares[0] = 0.0f;
#pragma unroll
      for (int k = 0; k < K; ++k)
        if (thread + k * THREADS < packs)
#pragma unroll
          for (int j = 0; j < P; ++j)
            squares[0] = fmaf(mixed[k][j], mixed[k][j], squares[0]);
      shared_row_sum<WAVE_SIZE, THREADS>(squares, row, thread);
    }
    const float scale = rsqrtf(squares[0] * inv_hidden + output_eps);
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        output[k][j] = static_cast<DTYPE>(
            mixed[k][j] * scale * static_cast<float>(output_norm_weight[k][j]));
  } else {
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        output[k][j] = static_cast<DTYPE>(mixed[k][j]);
  }
  store(output_ptr + row_m * output_stride_m, output);
}

// The op on this block's part of row `row_m`, whose sums are in the stage from
// its start: the part is in the block's registers (the host checks it), and the
// row's sums are the row's blocks' (A SHARED ROW).
template <bool FEW_BLOCKS, int TILE_K, typename DTYPE, int ELEMS_PER_BLOCK,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void add_attn_res_rms_norm_shared_row(
    int row_m, RowPart& row, const DTYPE* shared_stage, const DTYPE* prefix_ptr,
    int64_t prefix_stride_m, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, const DTYPE* norm_weight_ptr,
    const DTYPE* qk_weight_ptr, const DTYPE* output_norm_weight_ptr,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m, DTYPE* output_ptr,
    int64_t output_stride_m, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int size_m, int size_n, int num_blocks,
    float eps, float output_eps) {
  constexpr int kThreads = BLOCK_X * BLOCK_Y;
  constexpr int P = traits<DTYPE, PACK_BYTES>::N;
  constexpr int K =
      common::elems_per_span(ELEMS_PER_BLOCK, kThreads, P) / (P * kThreads);
  const int thread =
      static_cast<int>(threadIdx.x) + static_cast<int>(threadIdx.y) * BLOCK_X;
  __syncthreads();
  DTYPE sum[1][K][P];
  const int packs = (row.last - row.first) / P;
#pragma unroll
  for (int q = 0; q < K; ++q) {
    const int column = thread + q * kThreads;
    const vec<DTYPE, P> loaded = reinterpret_cast<const vec<DTYPE, P>*>(
        shared_stage)[column < packs ? column : packs - 1];
    __builtin_memcpy(sum[0][q], &loaded, sizeof(loaded));
  }
  if constexpr (FEW_BLOCKS) {
    one_below<kFewBlocks>(num_blocks - 1, [&](auto below) {
      shared_row_of_few_blocks<decltype(below)::value + 1, kThreads, WAVE_SIZE>(
          sum[0], row_m, row, thread, prefix_ptr, prefix_stride_m, blocks_ptr,
          blocks_stride_m, blocks_stride_r, norm_weight_ptr, qk_weight_ptr,
          output_norm_weight_ptr, prefix_output_ptr, prefix_output_stride_m,
          output_ptr, output_stride_m, block_output_ptr, block_output_stride_m,
          size_n, eps, output_eps);
    });
  } else {
    row_in_registers<TILE_K, BLOCK_X, BLOCK_Y, WAVE_SIZE, true>(
        sum, prefix_ptr, prefix_stride_m, blocks_ptr, blocks_stride_m,
        blocks_stride_r, norm_weight_ptr, qk_weight_ptr, output_norm_weight_ptr,
        prefix_output_ptr, prefix_output_stride_m, output_ptr, output_stride_m,
        block_output_ptr, block_output_stride_m, size_m, size_n, row_m,
        num_blocks, eps, output_eps, row);
  }
  // Every thread's reads of the stage done: the next row may store into it.
  __syncthreads();
}

}  // namespace
   // hip_custom_communicator::kernels::primitives::add_attn_res_rms_norm
