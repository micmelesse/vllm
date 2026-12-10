#pragma once

// ADD_ATTN_RES_RMS_NORM ON ROWS WHOSE SUMS ARE IN THE OUTPUT: the op of
// all_reduce_add_attn_res_rms_norm after its all-reduce, on rows [row0, row1)
// of this block's. The op kernel calls it once a chunk, after the chunk's
// communication (send, recv_reduce_send, recv_copy) has put the rows' sums in
// the output. Nothing here knows a protocol or an inbox.

#include "primitives/constants.cuh"
#include "primitives/types.cuh"

#include <type_traits>

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator {

namespace internal::add_attn_res_rms_norm {

// THIS FILE'S OWN (nothing here is shared with another file): a row of a
// tensor of this rank's to and from a thread's registers, and a block's sum.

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

// THE OP'S STEP on a row in registers (every thread holds its packs of the
// whole row): the prefix added and stored, the softmax over the earlier
// blocks and the new prefix, the output's norm, the output stored.
template <int TILE_K, int BLOCK_X, int WAVE_SIZE, typename DTYPE, int K, int P>
DINLINE void row_in_registers(
    const DTYPE (&sum)[1][K][P], const DTYPE* prefix_ptr,
    int64_t prefix_stride_m, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, const DTYPE* norm_weight_ptr,
    const DTYPE* qk_weight_ptr, const DTYPE* output_norm_weight_ptr,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m, DTYPE* output_ptr,
    int64_t output_stride_m, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int input_size_m, int input_size_n,
    int offs_m, int num_blocks, float eps, float output_eps) {
  constexpr int ROWS = 1;
  constexpr int offs_n = 0;
  const float inv_hidden = 1.0f / static_cast<float>(input_size_n);
  (void)input_size_m;
  const int lane = static_cast<int>(threadIdx.x) % BLOCK_X;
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
        const int column = (offs_n) / P + lane + q * BLOCK_X;
        const int at_pack =
            column < (input_size_n) / P ? column : (input_size_n) / P - 1;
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
      const int column = (offs_n) / P + lane + q * BLOCK_X;
      if (column >= (input_size_n) / P) continue;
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
      const int column = (offs_n) / P + lane + q * BLOCK_X;
      if (column >= (input_size_n) / P) continue;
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
        const int column = (offs_n) / P + lane + q * BLOCK_X;
        const int at_pack =
            column < (input_size_n) / P ? column : (input_size_n) / P - 1;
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
        const int column = (offs_n) / P + lane + q * BLOCK_X;
        const int at_pack =
            column < (input_size_n) / P ? column : (input_size_n) / P - 1;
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
          const int column = (offs_n) / P + lane + q * BLOCK_X;
          const int at_pack =
              column < (input_size_n) / P ? column : (input_size_n) / P - 1;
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
            const bool in_row = (lane + k * BLOCK_X) < input_size_n / P;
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
      {
        // THE BLOCK'S SUM of each of these values: within each wave (lane to
        // lane, then the wave's last lane holds it), then across the waves
        // through the block's shared memory.
        constexpr int kValues = sizeof((sums)[0]) / sizeof(float);
        constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
        __shared__ float partial[kValues][kSumWaves];
#pragma unroll
        for (int value = 0; value < kValues; ++value) {
          float total = (sums)[0][value];
          total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                                __builtin_bit_cast(int, total),
                                                0xb1, 0xf, 0xf, false)) +
                  total;
          total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                                __builtin_bit_cast(int, total),
                                                0x4e, 0xf, 0xf, false)) +
                  total;
          total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                                __builtin_bit_cast(int, total),
                                                0x141, 0xf, 0xf, false)) +
                  total;
          total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                                __builtin_bit_cast(int, total),
                                                0x140, 0xf, 0xf, false)) +
                  total;
          total =
              __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                            0, __builtin_bit_cast(int, total),
                                            0x142, 0xa, 0xf, false)) +
              total;
          total =
              __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                            0, __builtin_bit_cast(int, total),
                                            0x143, 0xc, 0xf, false)) +
              total;
          total = __builtin_bit_cast(
              float,
              __builtin_amdgcn_readlane(__builtin_bit_cast(int, total), 63));
          (sums)[0][value] = total;
        }
        if (threadIdx.x % WAVE_SIZE == 0) {
#pragma unroll
          for (int value = 0; value < kValues; ++value)
            partial[value][threadIdx.x / WAVE_SIZE] = (sums)[0][value];
        }
        __syncthreads();
#pragma unroll
        for (int value = 0; value < kValues; ++value) {
          float total = partial[value][0];
#pragma unroll
          for (int wave = 1; wave < kSumWaves; ++wave)
            total = total + partial[value][wave];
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
    const int full = num_blocks / TILE_K * TILE_K;
    for (int src0 = 0; src0 < full; src0 += TILE_K)
      softmax_step(src0, std::integral_constant<int, TILE_K>{},
                   std::false_type{});
    // The blocks left over, fewer than TILE_K, go with the prefix.
    one_below<TILE_K>(num_blocks - full, [&](auto left) {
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
        const int column = (offs_n) / P + lane + q * BLOCK_X;
        const int at_pack =
            column < (input_size_n) / P ? column : (input_size_n) / P - 1;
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
      ss[0][0] += (lane + k * BLOCK_X) < input_size_n / P ? ss_k : 0.0f;
    }
    {
      // THE BLOCK'S SUM of each of these values: within each wave (lane to
      // lane, then the wave's last lane holds it), then across the waves
      // through the block's shared memory.
      constexpr int kValues = sizeof((ss)[0]) / sizeof(float);
      constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
      __shared__ float partial[kValues][kSumWaves];
#pragma unroll
      for (int value = 0; value < kValues; ++value) {
        float total = (ss)[0][value];
        total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                              __builtin_bit_cast(int, total),
                                              0xb1, 0xf, 0xf, false)) +
                total;
        total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                              __builtin_bit_cast(int, total),
                                              0x4e, 0xf, 0xf, false)) +
                total;
        total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                              __builtin_bit_cast(int, total),
                                              0x141, 0xf, 0xf, false)) +
                total;
        total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                              __builtin_bit_cast(int, total),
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
        total = __builtin_bit_cast(
            float,
            __builtin_amdgcn_readlane(__builtin_bit_cast(int, total), 63));
        (ss)[0][value] = total;
      }
      if (threadIdx.x % WAVE_SIZE == 0) {
#pragma unroll
        for (int value = 0; value < kValues; ++value)
          partial[value][threadIdx.x / WAVE_SIZE] = (ss)[0][value];
      }
      __syncthreads();
#pragma unroll
      for (int value = 0; value < kValues; ++value) {
        float total = partial[value][0];
#pragma unroll
        for (int wave = 1; wave < kSumWaves; ++wave)
          total = total + partial[value][wave];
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
      const int column = (offs_n) / P + lane + q * BLOCK_X;
      if (column >= (input_size_n) / P) continue;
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

// THE OP'S STEP on a row whose sums are stored in the output. A row the
// block's registers hold is read and taken there; a wider one a span a trip:
// the prefix, the softmax's logits over the spans (kept in the block's
// shared memory), the output's norm over the spans, the output.
template <int TILE_K, int BLOCK_X, int WAVE_SIZE, int K, int P, bool CHUNKED,
          typename DTYPE>
DINLINE void row_stored(
    const DTYPE* prefix_ptr, int64_t prefix_stride_m, const DTYPE* blocks_ptr,
    int64_t blocks_stride_m, int64_t blocks_stride_r,
    const DTYPE* norm_weight_ptr, const DTYPE* qk_weight_ptr,
    const DTYPE* output_norm_weight_ptr, DTYPE* prefix_output_ptr,
    int64_t prefix_output_stride_m, DTYPE* output_ptr, int64_t output_stride_m,
    DTYPE* block_output_ptr, int64_t block_output_stride_m, int input_size_m,
    int input_size_n, int offs_m, int num_blocks, float eps, float output_eps) {
  constexpr int ROWS = 1;
  const int lane = static_cast<int>(threadIdx.x) % BLOCK_X;
  constexpr int tile_n = K * P * BLOCK_X;
  const float inv_hidden = 1.0f / static_cast<float>(input_size_n);
  const DTYPE* const sum_ptr = output_ptr;
  const int64_t sum_stride_m = output_stride_m;
  if constexpr (CHUNKED) {
    const int n_all = input_size_n;
    for (int c = 0; c < n_all; c += tile_n) {
      DTYPE d[ROWS][K][P];
      {
        // This thread's packs of the row's span, into registers (a pack past
        // the row reads the row's last).
        using Pack = vec<DTYPE, P>;
        const Pack* const row_from = reinterpret_cast<const Pack*>(sum_ptr);
#pragma unroll
        for (int q = 0; q < K; ++q) {
          const int column = (c) / P + lane + q * BLOCK_X;
          const int at_pack = column < (n_all) / P ? column : (n_all) / P - 1;
          int64_t at_elem = int64_t{offs_m} * ((sum_stride_m) / P) + at_pack;
          asm volatile("" : "+v"(at_elem));
          Pack loaded;
          if constexpr (sizeof(Pack) == 16) {
            const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
            __builtin_memcpy(&loaded, &raw, 16);
          } else {
            loaded = row_from[at_elem];
          }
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
            const int column = (c) / P + lane + q * BLOCK_X;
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
          const int column = (c) / P + lane + q * BLOCK_X;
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
          const int column = (c) / P + lane + q * BLOCK_X;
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

    extern __shared__ float wide_logits[];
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
              const int column = (c) / P + lane + q * BLOCK_X;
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
              const int column = (c) / P + lane + q * BLOCK_X;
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
#pragma unroll
          for (int s = 0; s < TILE_K; ++s) {
            const int src = src0 + s < sources ? src0 + s : num_blocks;
            DTYPE v[ROWS][K][P];
            {
              // Source src of the mix: an earlier block's row, or (the last)
              // the new prefix, read back from the prefix output.
              const bool is_block = (src) < num_blocks;
              const DTYPE* const source_ptr =
                  is_block ? blocks_ptr + int64_t{src} * blocks_stride_r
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
                  const int column = (c) / P + lane + q * BLOCK_X;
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
            for (int m = 0; m < ROWS; ++m)
#pragma unroll
              for (int k = 0; k < K; ++k) {
                float ss_k = 0.0f, dw_k = 0.0f;
#pragma unroll
                for (int j = 0; j < P; ++j) {
                  const float x = static_cast<float>(v[m][k][j]);
                  ss_k = fmaf(x, x, ss_k);
                  dw_k = fmaf(x,
                              static_cast<float>(norm_weight[0][k][j]) *
                                  static_cast<float>(qk_weight[0][k][j]),
                              dw_k);
                }
                const bool in = ((c) / P + lane + k * BLOCK_X) < n_all / P;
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
          constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
          __shared__ float partial[kValues][kSumWaves];
#pragma unroll
          for (int value = 0; value < kValues; ++value) {
            float total = (sums)[0][value];
            total = __builtin_bit_cast(
                        float,
                        __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                                 0xb1, 0xf, 0xf, false)) +
                    total;
            total = __builtin_bit_cast(
                        float,
                        __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                                 0x4e, 0xf, 0xf, false)) +
                    total;
            total = __builtin_bit_cast(
                        float,
                        __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                                 0x141, 0xf, 0xf, false)) +
                    total;
            total = __builtin_bit_cast(
                        float,
                        __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                                 0x140, 0xf, 0xf, false)) +
                    total;
            total =
                __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                              0, __builtin_bit_cast(int, total),
                                              0x142, 0xa, 0xf, false)) +
                total;
            total =
                __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                              0, __builtin_bit_cast(int, total),
                                              0x143, 0xc, 0xf, false)) +
                total;
            total = __builtin_bit_cast(
                float,
                __builtin_amdgcn_readlane(__builtin_bit_cast(int, total), 63));
            (sums)[0][value] = total;
          }
          if (threadIdx.x % WAVE_SIZE == 0) {
#pragma unroll
            for (int value = 0; value < kValues; ++value)
              partial[value][threadIdx.x / WAVE_SIZE] = (sums)[0][value];
          }
          __syncthreads();
#pragma unroll
          for (int value = 0; value < kValues; ++value) {
            float total = partial[value][0];
#pragma unroll
            for (int wave = 1; wave < kSumWaves; ++wave)
              total = total + partial[value][wave];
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
            if (threadIdx.x == 0) wide_logits[m * sources + src0 + s] = logit;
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
                  const int column = (c) / P + lane + q * BLOCK_X;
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
            for (int src = 0; src < sources; ++src) {
              DTYPE v[ROWS][K][P];
              {
                // Source src of the mix: an earlier block's row, or (the last)
                // the new prefix, read back from the prefix output.
                const bool is_block = (src) < num_blocks;
                const DTYPE* const source_ptr =
                    is_block ? blocks_ptr + int64_t{src} * blocks_stride_r
                             : prefix_output_ptr;
                const int64_t source_stride_m =
                    is_block ? blocks_stride_m : prefix_output_stride_m;
                {
                  // This thread's packs of the row's span, into registers (a
                  // pack past the row reads the row's last).
                  using Pack = vec<DTYPE, P>;
                  const Pack* const row_from =
                      reinterpret_cast<const Pack*>(source_ptr);
#pragma unroll
                  for (int q = 0; q < K; ++q) {
                    const int column = (c) / P + lane + q * BLOCK_X;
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
              const float weight = __expf(wide_logits[src] - softmax_max[0]) /
                                   softmax_denominator[0];
#pragma unroll
              for (int k = 0; k < K; ++k)
#pragma unroll
                for (int j = 0; j < P; ++j)
                  acc[0][k][j] = fmaf(static_cast<float>(v[0][k][j]), weight,
                                      acc[0][k][j]);
            }
          }
        }
#pragma unroll
        for (int k = 0; k < K; ++k) {
          float ss_k = 0.0f;
#pragma unroll
          for (int j = 0; j < P; ++j)
            ss_k = fmaf(acc[0][k][j], acc[0][k][j], ss_k);
          ss[0][0] += ((c) / P + lane + k * BLOCK_X) < n_all / P ? ss_k : 0.0f;
        }
      }
      {
        // THE BLOCK'S SUM of each of these values: within each wave (lane to
        // lane, then the wave's last lane holds it), then across the waves
        // through the block's shared memory.
        constexpr int kValues = sizeof((ss)[0]) / sizeof(float);
        constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
        __shared__ float partial[kValues][kSumWaves];
#pragma unroll
        for (int value = 0; value < kValues; ++value) {
          float total = (ss)[0][value];
          total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                                __builtin_bit_cast(int, total),
                                                0xb1, 0xf, 0xf, false)) +
                  total;
          total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                                __builtin_bit_cast(int, total),
                                                0x4e, 0xf, 0xf, false)) +
                  total;
          total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                                __builtin_bit_cast(int, total),
                                                0x141, 0xf, 0xf, false)) +
                  total;
          total = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                                                __builtin_bit_cast(int, total),
                                                0x140, 0xf, 0xf, false)) +
                  total;
          total =
              __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                            0, __builtin_bit_cast(int, total),
                                            0x142, 0xa, 0xf, false)) +
              total;
          total =
              __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                            0, __builtin_bit_cast(int, total),
                                            0x143, 0xc, 0xf, false)) +
              total;
          total = __builtin_bit_cast(
              float,
              __builtin_amdgcn_readlane(__builtin_bit_cast(int, total), 63));
          (ss)[0][value] = total;
        }
        if (threadIdx.x % WAVE_SIZE == 0) {
#pragma unroll
          for (int value = 0; value < kValues; ++value)
            partial[value][threadIdx.x / WAVE_SIZE] = (ss)[0][value];
        }
        __syncthreads();
#pragma unroll
        for (int value = 0; value < kValues; ++value) {
          float total = partial[value][0];
#pragma unroll
          for (int wave = 1; wave < kSumWaves; ++wave)
            total = total + partial[value][wave];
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
                const int column = (c) / P + lane + q * BLOCK_X;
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
          for (int src = 0; src < sources; ++src) {
            DTYPE v[ROWS][K][P];
            {
              // Source src of the mix: an earlier block's row, or (the last)
              // the new prefix, read back from the prefix output.
              const bool is_block = (src) < num_blocks;
              const DTYPE* const source_ptr =
                  is_block ? blocks_ptr + int64_t{src} * blocks_stride_r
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
                  const int column = (c) / P + lane + q * BLOCK_X;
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
            const float weight = __expf(wide_logits[src] - softmax_max[0]) /
                                 softmax_denominator[0];
#pragma unroll
            for (int k = 0; k < K; ++k)
#pragma unroll
              for (int j = 0; j < P; ++j)
                acc[0][k][j] =
                    fmaf(static_cast<float>(v[0][k][j]), weight, acc[0][k][j]);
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
            const int column = (c) / P + lane + q * BLOCK_X;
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
          const int column = (c) / P + lane + q * BLOCK_X;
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
      const Pack* const row_from = reinterpret_cast<const Pack*>(sum_ptr);
#pragma unroll
      for (int q = 0; q < K; ++q) {
        const int column = (0) / P + lane + q * BLOCK_X;
        const int at_pack =
            column < (input_size_n) / P ? column : (input_size_n) / P - 1;
        int64_t at_elem = int64_t{offs_m} * ((sum_stride_m) / P) + at_pack;
        asm volatile("" : "+v"(at_elem));
        Pack loaded;
        if constexpr (sizeof(Pack) == 16) {
          const u32x4 raw = *(const global_u32x4*)(row_from + at_elem);
          __builtin_memcpy(&loaded, &raw, 16);
        } else {
          loaded = row_from[at_elem];
        }
        __builtin_memcpy((sum)[0][q], &loaded, sizeof(loaded));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    row_in_registers<TILE_K, BLOCK_X, WAVE_SIZE>(
        sum, prefix_ptr, prefix_stride_m, blocks_ptr, blocks_stride_m,
        blocks_stride_r, norm_weight_ptr, qk_weight_ptr, output_norm_weight_ptr,
        prefix_output_ptr, prefix_output_stride_m, output_ptr, output_stride_m,
        block_output_ptr, block_output_stride_m, input_size_m, input_size_n,
        offs_m, num_blocks, eps, output_eps);
  }
}

}  // namespace internal::add_attn_res_rms_norm

template <int TILE_K, bool CHUNKED, typename DTYPE, int TILE_N, int BLOCK_X,
          int WAVE_SIZE, int PACK_BYTES>
DINLINE void add_attn_res_rms_norm(
    int row0, int row1, const DTYPE* prefix_ptr, int64_t prefix_stride_m,
    const DTYPE* blocks_ptr, int64_t blocks_stride_m, int64_t blocks_stride_r,
    const DTYPE* norm_weight_ptr, const DTYPE* qk_weight_ptr,
    const DTYPE* output_norm_weight_ptr, DTYPE* prefix_output_ptr,
    int64_t prefix_output_stride_m, DTYPE* output_ptr, int64_t output_stride_m,
    DTYPE* block_output_ptr, int64_t block_output_stride_m, int size_m,
    int size_n, int num_blocks, float eps, float output_eps) {
  constexpr int P = traits<DTYPE, PACK_BYTES>::N;
  constexpr int K = (TILE_N + P * BLOCK_X - 1) / (P * BLOCK_X);
  // The rows' sums were stored by the block's threads: the stores have
  // landed, and every thread sees them.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  for (int row = row0; row < row1; ++row)
    internal::add_attn_res_rms_norm::row_stored<TILE_K, BLOCK_X, WAVE_SIZE, K,
                                                P, CHUNKED, DTYPE>(
        prefix_ptr, prefix_stride_m, blocks_ptr, blocks_stride_m,
        blocks_stride_r, norm_weight_ptr, qk_weight_ptr, output_norm_weight_ptr,
        prefix_output_ptr, prefix_output_stride_m, output_ptr, output_stride_m,
        block_output_ptr, block_output_stride_m, size_m, size_n, row,
        num_blocks, eps, output_eps);
}

}  // namespace hip_custom_communicator
