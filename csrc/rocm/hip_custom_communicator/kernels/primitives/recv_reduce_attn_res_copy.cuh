#pragma once

// AttnRes's last step where a whole row is one range: every peer's copy of the
// row in, summed, the block attention residual and its norms taken from the
// registers, the outputs written. A communication primitive with the op's
// step between its receive and its write: nothing is stored and read back.
// One function a protocol (namespace internal); the public function only picks
// the protocol's.

#include <type_traits>
#include "../common/common.cuh"
#include "../common/types.cuh"

namespace hip_custom_communicator {

namespace internal {

// This file's own: the code built for a run-time number below COUNT.
// Calls f with the integral_constant that equals value, of those below COUNT:
// a run-time number picks the code built for it.
template <int COUNT, typename F, int AT = 0>
DINLINE void recv_reduce_attn_res_copy_one_below(int value, F&& f) {
  if constexpr (AT < COUNT) {
    if (value == AT)
      f(std::integral_constant<int, AT>{});
    else
      recv_reduce_attn_res_copy_one_below<COUNT, F, AT + 1>(
          value, static_cast<F&&>(f));
  }
}

// A simple_push one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in this rank's inbox at the writer's
// slot, at the row of the block's k-th tile of the phase, in the step's bank;
// summed in float, in rank order, rounded once, and stored into the output.
// Nothing is posted (the next phase's send_all posts).
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int TILE_K, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_attn_res_copy_simple_push(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* prefix_ptr, int64_t prefix_stride_m,
    int64_t prefix_stride_n, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    int num_blocks, float eps, float output_eps,
    ProtocolBuffers& protocol_buffers, int offset, int count) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_push tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
  static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems =
      kTilePackElems<Protocol::simple_push, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    internal::check_failed();

  // The phase's wait: every peer's post of the phase before (its tail from
  // this block's peer, in this rank's counters, COUNTERS), then the step
  // advanced to it. The step is read from the wave's slot if this is the
  // launch's first Simple call (0), and the block's next is written to every
  // slot of the block (STEPS), wave 0 a lane a slot, while the posts travel:
  // the slots are read at the next launch's start. A peer that has passed
  // this wait may already have posted the next phase (it cannot pass that
  // without this block's post), so either is here.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE && kStepWaves <= WAVE_SIZE,
                "a peer and a step slot a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  const uint32_t last =
      protocol_buffers.step != 0
          ? protocol_buffers.step
          : __scoped_atomic_load_n(
                block_steps +
                    int64_t{wave} * protocol_buffers.steps_stride_wave,
                __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const uint32_t next = last + 1u;
  if (tid < kStepWaves)
    __scoped_atomic_store_n(
        block_steps + int64_t{tid} * protocol_buffers.steps_stride_wave, next,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         tid >= protocol_buffers.counters_size_peer))
      internal::check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        ptr_array_at(protocol_buffers.counters_ptr_array,
                     protocol_buffers.counters_ptr_array_size, self) +
        static_cast<int64_t>(Counter::tail) *
            protocol_buffers.counters_stride_kind +
        int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
        int64_t{tid} * protocol_buffers.counters_stride_peer;
    const uint32_t after = next + 1u;
    uint32_t* const status_ptr = protocol_buffers.status_ptr;
    const int64_t status_stride_field = protocol_buffers.status_stride_field;
    const uint64_t t0 = wall_clock64();
    for (uint32_t n = 1;; ++n) {
      const uint32_t seen =
          __scoped_atomic_load_n(mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      const bool here = seen == next || seen == after;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && seen != last && !here)
        internal::check_failed();
      if (__builtin_amdgcn_ballot_w64(!here) == 0) break;
      if ((n & 255u) != 0) continue;
      const uint64_t waited = wall_clock64() - t0;
      const bool aborted =
          __scoped_atomic_load_n(
              status_ptr + static_cast<int64_t>(StatusField::abort) *
                               status_stride_field,
              __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0;
      if (__builtin_amdgcn_ballot_w64(aborted) == 0 &&
          waited <= protocol_buffers.timeout_ticks)
        continue;
      if (!aborted && !here)
        give_up(status_ptr, status_stride_field,
                protocol_buffers.status_size_field, Where::peer_barrier, self,
                static_cast<uint32_t>(tid), seen, next, waited);
      __builtin_amdgcn_endpgm();
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;

  // The tiles' rows, the block's own region (REGIONS) in the step's bank
  // (the wait's).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  // This rank's own inbox: its address is scalar; writer c's copy at slot c.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    const int cols = min(kTileN, count - tile * kTileN);
    DTYPE copies[WORLD][1][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < WORLD; ++c) {
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        // A pack past the tile reads the tile's last: it goes nowhere.
        const int n = tid % kThreadsN + p * kThreadsN;
        const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
        uint32_t at = static_cast<uint32_t>(c) * slot_bytes +
                      static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        const W w = *(const __attribute__((address_space(1))) W*)(inbox + at);
        __builtin_memcpy(copies[c][0][p], &w, sizeof(V));
      }
    }
    DTYPE sum[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float acc = static_cast<float>(copies[0][0][p][j]);
#pragma unroll
        for (int r = 1; r < WORLD; ++r)
          acc += static_cast<float>(copies[r][0][p][j]);
        sum[0][p][j] = static_cast<DTYPE>(acc);
      }
    // The range is one whole row, one piece: every thread holds its packs of
    // it.
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (tiles != 1 || count != size_n || offset % size_n != 0))
      internal::check_failed();
    {
      // THE OP'S STEP, this leaf's own, on the row in registers: the prefix
      // added and stored, the softmax over the earlier blocks and the new
      // prefix (TILE_K sources a step, every load of a step issued before any
      // is used), the output's norm, the output stored.
      static_assert(BLOCK_Y == 1, "one row of threads");
      constexpr int ROWS = 1;
      constexpr int K = kPacks;
      constexpr int P = kPackElems;
      const int input_size_m = size_m, input_size_n = size_n;
      const int offs_m = offset / size_n;
      constexpr int offs_n = 0;
      const float inv_hidden = 1.0f / static_cast<float>(size_n);
      // The pack of the row that this thread's k-th is.
      const auto pack_at = [&](int k) {
        return static_cast<int>(threadIdx.x) % BLOCK_X + k * BLOCK_X;
      };
      // This thread's packs of a row of a tensor of ours (a slot of several
      // where it has them), into registers; a pack past the row reads its last.
      const auto load_row =
          [&](const DTYPE* input, int input_slot, int64_t input_stride_slot,
              int64_t input_stride_m, int64_t, int, int, int, int clip_m,
              int clip_n, DTYPE(&output)[1][K][P], int row_m, int, int)
              __attribute__((always_inline)) {
                using Pack = vec<DTYPE, P>;
                const int row = row_m < clip_m ? row_m : clip_m - 1;
                const Pack* const from = reinterpret_cast<const Pack*>(
                    input + input_slot * input_stride_slot);
#pragma unroll
                for (int k = 0; k < K; ++k) {
                  const int pack =
                      pack_at(k) < clip_n / P ? pack_at(k) : clip_n / P - 1;
                  int64_t at = int64_t{row} * (input_stride_m / P) + pack;
                  asm volatile("" : "+v"(at));
                  Pack v;
                  if constexpr (sizeof(Pack) == 16) {
                    const u32x4 raw = *(const global_u32x4*)(from + at);
                    __builtin_memcpy(&v, &raw, 16);
                  } else {
                    v = from[at];
                  }
                  __builtin_memcpy(output[0][k], &v, sizeof(v));
                }
                asm volatile("" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
              };
      // This thread's packs of a row, from registers to a tensor of ours; a
      // pack past the row is not written.
      const auto store_row =
          [&](const DTYPE(&input)[1][K][P], DTYPE* output, int, int64_t,
              int64_t output_stride_m, int64_t, int, int, int, int clip_m,
              int clip_n, int row_m, int, int) __attribute__((always_inline)) {
            using Pack = vec<DTYPE, P>;
            if (row_m >= clip_m) return;
            Pack* const row = reinterpret_cast<Pack*>(output) +
                              int64_t{row_m} * (output_stride_m / P);
#pragma unroll
            for (int k = 0; k < K; ++k) {
              if (pack_at(k) >= clip_n / P) continue;
              uint32_t byte =
                  static_cast<uint32_t>(pack_at(k)) * uint32_t{sizeof(Pack)};
              asm volatile("" : "+v"(byte));
              Pack* const to =
                  reinterpret_cast<Pack*>(reinterpret_cast<char*>(row) + byte);
              Pack v;
              __builtin_memcpy(&v, input[0][k], sizeof(v));
              if constexpr (sizeof(Pack) == 16) {
                u32x4 raw;
                __builtin_memcpy(&raw, &v, 16);
                *(global_u32x4*)(to) = raw;
              } else {
                *to = v;
              }
            }
          };
      // Each of a thread's values summed over the block's threads: within each
      // wave, then across the waves through the block's shared memory.
      const auto block_sum = [&](auto& values) __attribute__((always_inline)) {
        static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
        constexpr int kValues =
            std::extent_v<std::remove_reference_t<decltype(values)>, 1>;
        constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
        __shared__ float partial[kValues][kSumWaves];
        const auto bits = [](float f) { return __builtin_bit_cast(int, f); };
        const auto real = [](int i) { return __builtin_bit_cast(float, i); };
#pragma unroll
        for (int n = 0; n < kValues; ++n) {
          float x = values[0][n];
          x = real(__builtin_amdgcn_mov_dpp(bits(x), 0xb1, 0xf, 0xf, false)) +
              x;
          x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x4e, 0xf, 0xf, false)) +
              x;
          x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x141, 0xf, 0xf, false)) +
              x;
          x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x140, 0xf, 0xf, false)) +
              x;
          x = real(__builtin_amdgcn_update_dpp(0, bits(x), 0x142, 0xa, 0xf,
                                               false)) +
              x;
          x = real(__builtin_amdgcn_update_dpp(0, bits(x), 0x143, 0xc, 0xf,
                                               false)) +
              x;
          x = real(__builtin_amdgcn_readlane(bits(x), 63));
          values[0][n] = x;
        }
        if (threadIdx.x % WAVE_SIZE == 0) {
#pragma unroll
          for (int n = 0; n < kValues; ++n)
            partial[n][threadIdx.x / WAVE_SIZE] = values[0][n];
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < kValues; ++n) {
          float x = partial[n][0];
#pragma unroll
          for (int wave = 1; wave < kSumWaves; ++wave) x = x + partial[n][wave];
          values[0][n] = x;
        }
        __syncthreads();
      };

      DTYPE new_prefix[ROWS][K][P];
      if (prefix_ptr != nullptr) {
        DTYPE old_prefix[ROWS][K][P];
        load_row(prefix_ptr, 0, 0, prefix_stride_m, prefix_stride_n, 1,
                 input_size_m, input_size_n, input_size_m, input_size_n,
                 old_prefix, offs_m, offs_n, 1);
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
      store_row(new_prefix, prefix_output_ptr, 0, 0, prefix_output_stride_m,
                prefix_output_stride_n, 1, input_size_m, input_size_n,
                input_size_m, input_size_n, offs_m, offs_n, 1);
      if (block_output_ptr != nullptr)
        store_row(new_prefix, block_output_ptr, 0, 0, block_output_stride_m,
                  block_output_stride_n, 1, input_size_m, input_size_n,
                  input_size_m, input_size_n, offs_m, offs_n, 1);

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
        load_row(norm_weight_ptr, 0, 0, 0, norm_weight_stride_n, 1, 1,
                 input_size_n, 1, input_size_n, norm_weight, 0, offs_n, 1);
        load_row(qk_weight_ptr, 0, 0, 0, qk_weight_stride_n, 1, 1, input_size_n,
                 1, input_size_n, qk_weight, 0, offs_n, 1);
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
        // PREFIX: the sources of one softmax step. Every load of the tile is
        // issued before any of it is used, the prefix comes from the registers
        // that hold it and not from the memory it was just stored to, and a
        // tile holds no padding: the last one is built for the blocks that are
        // left.
        const auto softmax_step = [&](int src0, auto blocks, auto prefix) {
          constexpr int BLOCKS = decltype(blocks)::value;
          constexpr int N = BLOCKS + (decltype(prefix)::value ? 1 : 0);
          DTYPE v[N][ROWS][K][P];
#pragma unroll
          for (int s = 0; s < BLOCKS; ++s)
            load_row(blocks_ptr, src0 + s, blocks_stride_r, blocks_stride_m,
                     blocks_stride_n, num_blocks, input_size_m, input_size_n,
                     input_size_m, input_size_n, v[s], offs_m, offs_n, 1);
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
                // Packs past the row are loaded clamped and may hold data
                // another thread has not stored yet. Select, never multiply, so
                // it cannot reach the sums.
                const bool in_row = pack_at(k) < input_size_n / P;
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
          block_sum(sums);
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
                  acc[m][k][j] = fmaf(static_cast<float>(v[s][m][k][j]), scale,
                                      acc[m][k][j]);
            }
          }
        };
        const int full = num_blocks / TILE_K * TILE_K;
        for (int src0 = 0; src0 < full; src0 += TILE_K)
          softmax_step(src0, std::integral_constant<int, TILE_K>{},
                       std::false_type{});
        // The blocks left over, fewer than TILE_K, go with the prefix.
        internal::recv_reduce_attn_res_copy_one_below<TILE_K>(
            num_blocks - full,
            [&](auto left) { softmax_step(full, left, std::true_type{}); });
        float inv_den[ROWS];
#pragma unroll
        for (int m = 0; m < ROWS; ++m)
          inv_den[m] = 1.0f / softmax_denominator[m];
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
        load_row(output_norm_weight_ptr, 0, 0, 0, output_norm_weight_stride_n,
                 1, 1, input_size_n, 1, input_size_n, output_norm_weight, 0,
                 offs_n, 1);
        // The output's norm: the row's sum of squares (a pack past the row is
        // selected out), every thread's summed, then the row scaled by its
        // inverse RMS times the weight.
        float ss[1][1] = {{0.0f}};
#pragma unroll
        for (int k = 0; k < K; ++k) {
          float ss_k = 0.0f;
#pragma unroll
          for (int j = 0; j < P; ++j)
            ss_k = fmaf(acc[0][k][j], acc[0][k][j], ss_k);
          ss[0][0] += pack_at(k) < input_size_n / P ? ss_k : 0.0f;
        }
        block_sum(ss);
        const float scale = rsqrtf(ss[0][0] * inv_hidden + output_eps);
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
      store_row(result, output_ptr, 0, 0, output_stride_m, output_stride_n, 1,
                input_size_m, input_size_n, input_size_m, input_size_n, offs_m,
                offs_n, 1);
    }
  }
}

// A simple_pull one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in its writer's own inbox at this
// rank's slot, at the row of the block's k-th tile of the phase, in the step's
// bank; summed in float, in rank order, rounded once, and stored into the
// output. Nothing is posted (the next phase's send_all posts).
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int TILE_K, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_attn_res_copy_simple_pull(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* prefix_ptr, int64_t prefix_stride_m,
    int64_t prefix_stride_n, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    int num_blocks, float eps, float output_eps,
    ProtocolBuffers& protocol_buffers, int offset, int count) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_pull tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
  static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems =
      kTilePackElems<Protocol::simple_pull, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    internal::check_failed();

  // The phase's wait: every peer's post of the phase before (its tail from
  // this block's peer, in this rank's counters, COUNTERS), then the step
  // advanced to it. The step is read from the wave's slot if this is the
  // launch's first Simple call (0), and the block's next is written to every
  // slot of the block (STEPS), wave 0 a lane a slot, while the posts travel:
  // the slots are read at the next launch's start. A peer that has passed
  // this wait may already have posted the next phase (it cannot pass that
  // without this block's post), so either is here.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE && kStepWaves <= WAVE_SIZE,
                "a peer and a step slot a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  const uint32_t last =
      protocol_buffers.step != 0
          ? protocol_buffers.step
          : __scoped_atomic_load_n(
                block_steps +
                    int64_t{wave} * protocol_buffers.steps_stride_wave,
                __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const uint32_t next = last + 1u;
  if (tid < kStepWaves)
    __scoped_atomic_store_n(
        block_steps + int64_t{tid} * protocol_buffers.steps_stride_wave, next,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         tid >= protocol_buffers.counters_size_peer))
      internal::check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        ptr_array_at(protocol_buffers.counters_ptr_array,
                     protocol_buffers.counters_ptr_array_size, self) +
        static_cast<int64_t>(Counter::tail) *
            protocol_buffers.counters_stride_kind +
        int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
        int64_t{tid} * protocol_buffers.counters_stride_peer;
    const uint32_t after = next + 1u;
    uint32_t* const status_ptr = protocol_buffers.status_ptr;
    const int64_t status_stride_field = protocol_buffers.status_stride_field;
    const uint64_t t0 = wall_clock64();
    for (uint32_t n = 1;; ++n) {
      const uint32_t seen =
          __scoped_atomic_load_n(mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      const bool here = seen == next || seen == after;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && seen != last && !here)
        internal::check_failed();
      if (__builtin_amdgcn_ballot_w64(!here) == 0) break;
      if ((n & 255u) != 0) continue;
      const uint64_t waited = wall_clock64() - t0;
      const bool aborted =
          __scoped_atomic_load_n(
              status_ptr + static_cast<int64_t>(StatusField::abort) *
                               status_stride_field,
              __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0;
      if (__builtin_amdgcn_ballot_w64(aborted) == 0 &&
          waited <= protocol_buffers.timeout_ticks)
        continue;
      if (!aborted && !here)
        give_up(status_ptr, status_stride_field,
                protocol_buffers.status_size_field, Where::peer_barrier, self,
                static_cast<uint32_t>(tid), seen, next, waited);
      __builtin_amdgcn_endpgm();
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;

  // The tiles' rows, the block's own region (REGIONS) in the step's bank
  // (the wait's).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    const int cols = min(kTileN, count - tile * kTileN);
    DTYPE copies[WORLD][1][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < WORLD; ++c) {
      // Writer c's copy, in its own inbox, at this rank's slot.
      const char* const from =
          ptr_array_at(protocol_buffers.inbox_ptr_array,
                       protocol_buffers.inbox_ptr_array_size, c) +
          region + static_cast<int64_t>(self) * slot_bytes;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        // A pack past the tile reads the tile's last: it goes nowhere.
        const int n = tid % kThreadsN + p * kThreadsN;
        const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        const W w = *(const __attribute__((address_space(1))) W*)(from + at);
        __builtin_memcpy(copies[c][0][p], &w, sizeof(V));
      }
    }
    DTYPE sum[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float acc = static_cast<float>(copies[0][0][p][j]);
#pragma unroll
        for (int r = 1; r < WORLD; ++r)
          acc += static_cast<float>(copies[r][0][p][j]);
        sum[0][p][j] = static_cast<DTYPE>(acc);
      }
    // The range is one whole row, one piece: every thread holds its packs of
    // it.
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (tiles != 1 || count != size_n || offset % size_n != 0))
      internal::check_failed();
    {
      // THE OP'S STEP, this leaf's own, on the row in registers: the prefix
      // added and stored, the softmax over the earlier blocks and the new
      // prefix (TILE_K sources a step, every load of a step issued before any
      // is used), the output's norm, the output stored.
      static_assert(BLOCK_Y == 1, "one row of threads");
      constexpr int ROWS = 1;
      constexpr int K = kPacks;
      constexpr int P = kPackElems;
      const int input_size_m = size_m, input_size_n = size_n;
      const int offs_m = offset / size_n;
      constexpr int offs_n = 0;
      const float inv_hidden = 1.0f / static_cast<float>(size_n);
      // The pack of the row that this thread's k-th is.
      const auto pack_at = [&](int k) {
        return static_cast<int>(threadIdx.x) % BLOCK_X + k * BLOCK_X;
      };
      // This thread's packs of a row of a tensor of ours (a slot of several
      // where it has them), into registers; a pack past the row reads its last.
      const auto load_row =
          [&](const DTYPE* input, int input_slot, int64_t input_stride_slot,
              int64_t input_stride_m, int64_t, int, int, int, int clip_m,
              int clip_n, DTYPE(&output)[1][K][P], int row_m, int, int)
              __attribute__((always_inline)) {
                using Pack = vec<DTYPE, P>;
                const int row = row_m < clip_m ? row_m : clip_m - 1;
                const Pack* const from = reinterpret_cast<const Pack*>(
                    input + input_slot * input_stride_slot);
#pragma unroll
                for (int k = 0; k < K; ++k) {
                  const int pack =
                      pack_at(k) < clip_n / P ? pack_at(k) : clip_n / P - 1;
                  int64_t at = int64_t{row} * (input_stride_m / P) + pack;
                  asm volatile("" : "+v"(at));
                  Pack v;
                  if constexpr (sizeof(Pack) == 16) {
                    const u32x4 raw = *(const global_u32x4*)(from + at);
                    __builtin_memcpy(&v, &raw, 16);
                  } else {
                    v = from[at];
                  }
                  __builtin_memcpy(output[0][k], &v, sizeof(v));
                }
                asm volatile("" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
              };
      // This thread's packs of a row, from registers to a tensor of ours; a
      // pack past the row is not written.
      const auto store_row =
          [&](const DTYPE(&input)[1][K][P], DTYPE* output, int, int64_t,
              int64_t output_stride_m, int64_t, int, int, int, int clip_m,
              int clip_n, int row_m, int, int) __attribute__((always_inline)) {
            using Pack = vec<DTYPE, P>;
            if (row_m >= clip_m) return;
            Pack* const row = reinterpret_cast<Pack*>(output) +
                              int64_t{row_m} * (output_stride_m / P);
#pragma unroll
            for (int k = 0; k < K; ++k) {
              if (pack_at(k) >= clip_n / P) continue;
              uint32_t byte =
                  static_cast<uint32_t>(pack_at(k)) * uint32_t{sizeof(Pack)};
              asm volatile("" : "+v"(byte));
              Pack* const to =
                  reinterpret_cast<Pack*>(reinterpret_cast<char*>(row) + byte);
              Pack v;
              __builtin_memcpy(&v, input[0][k], sizeof(v));
              if constexpr (sizeof(Pack) == 16) {
                u32x4 raw;
                __builtin_memcpy(&raw, &v, 16);
                *(global_u32x4*)(to) = raw;
              } else {
                *to = v;
              }
            }
          };
      // Each of a thread's values summed over the block's threads: within each
      // wave, then across the waves through the block's shared memory.
      const auto block_sum = [&](auto& values) __attribute__((always_inline)) {
        static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
        constexpr int kValues =
            std::extent_v<std::remove_reference_t<decltype(values)>, 1>;
        constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
        __shared__ float partial[kValues][kSumWaves];
        const auto bits = [](float f) { return __builtin_bit_cast(int, f); };
        const auto real = [](int i) { return __builtin_bit_cast(float, i); };
#pragma unroll
        for (int n = 0; n < kValues; ++n) {
          float x = values[0][n];
          x = real(__builtin_amdgcn_mov_dpp(bits(x), 0xb1, 0xf, 0xf, false)) +
              x;
          x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x4e, 0xf, 0xf, false)) +
              x;
          x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x141, 0xf, 0xf, false)) +
              x;
          x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x140, 0xf, 0xf, false)) +
              x;
          x = real(__builtin_amdgcn_update_dpp(0, bits(x), 0x142, 0xa, 0xf,
                                               false)) +
              x;
          x = real(__builtin_amdgcn_update_dpp(0, bits(x), 0x143, 0xc, 0xf,
                                               false)) +
              x;
          x = real(__builtin_amdgcn_readlane(bits(x), 63));
          values[0][n] = x;
        }
        if (threadIdx.x % WAVE_SIZE == 0) {
#pragma unroll
          for (int n = 0; n < kValues; ++n)
            partial[n][threadIdx.x / WAVE_SIZE] = values[0][n];
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < kValues; ++n) {
          float x = partial[n][0];
#pragma unroll
          for (int wave = 1; wave < kSumWaves; ++wave) x = x + partial[n][wave];
          values[0][n] = x;
        }
        __syncthreads();
      };

      DTYPE new_prefix[ROWS][K][P];
      if (prefix_ptr != nullptr) {
        DTYPE old_prefix[ROWS][K][P];
        load_row(prefix_ptr, 0, 0, prefix_stride_m, prefix_stride_n, 1,
                 input_size_m, input_size_n, input_size_m, input_size_n,
                 old_prefix, offs_m, offs_n, 1);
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
      store_row(new_prefix, prefix_output_ptr, 0, 0, prefix_output_stride_m,
                prefix_output_stride_n, 1, input_size_m, input_size_n,
                input_size_m, input_size_n, offs_m, offs_n, 1);
      if (block_output_ptr != nullptr)
        store_row(new_prefix, block_output_ptr, 0, 0, block_output_stride_m,
                  block_output_stride_n, 1, input_size_m, input_size_n,
                  input_size_m, input_size_n, offs_m, offs_n, 1);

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
        load_row(norm_weight_ptr, 0, 0, 0, norm_weight_stride_n, 1, 1,
                 input_size_n, 1, input_size_n, norm_weight, 0, offs_n, 1);
        load_row(qk_weight_ptr, 0, 0, 0, qk_weight_stride_n, 1, 1, input_size_n,
                 1, input_size_n, qk_weight, 0, offs_n, 1);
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
        // PREFIX: the sources of one softmax step. Every load of the tile is
        // issued before any of it is used, the prefix comes from the registers
        // that hold it and not from the memory it was just stored to, and a
        // tile holds no padding: the last one is built for the blocks that are
        // left.
        const auto softmax_step = [&](int src0, auto blocks, auto prefix) {
          constexpr int BLOCKS = decltype(blocks)::value;
          constexpr int N = BLOCKS + (decltype(prefix)::value ? 1 : 0);
          DTYPE v[N][ROWS][K][P];
#pragma unroll
          for (int s = 0; s < BLOCKS; ++s)
            load_row(blocks_ptr, src0 + s, blocks_stride_r, blocks_stride_m,
                     blocks_stride_n, num_blocks, input_size_m, input_size_n,
                     input_size_m, input_size_n, v[s], offs_m, offs_n, 1);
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
                // Packs past the row are loaded clamped and may hold data
                // another thread has not stored yet. Select, never multiply, so
                // it cannot reach the sums.
                const bool in_row = pack_at(k) < input_size_n / P;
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
          block_sum(sums);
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
                  acc[m][k][j] = fmaf(static_cast<float>(v[s][m][k][j]), scale,
                                      acc[m][k][j]);
            }
          }
        };
        const int full = num_blocks / TILE_K * TILE_K;
        for (int src0 = 0; src0 < full; src0 += TILE_K)
          softmax_step(src0, std::integral_constant<int, TILE_K>{},
                       std::false_type{});
        // The blocks left over, fewer than TILE_K, go with the prefix.
        internal::recv_reduce_attn_res_copy_one_below<TILE_K>(
            num_blocks - full,
            [&](auto left) { softmax_step(full, left, std::true_type{}); });
        float inv_den[ROWS];
#pragma unroll
        for (int m = 0; m < ROWS; ++m)
          inv_den[m] = 1.0f / softmax_denominator[m];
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
        load_row(output_norm_weight_ptr, 0, 0, 0, output_norm_weight_stride_n,
                 1, 1, input_size_n, 1, input_size_n, output_norm_weight, 0,
                 offs_n, 1);
        // The output's norm: the row's sum of squares (a pack past the row is
        // selected out), every thread's summed, then the row scaled by its
        // inverse RMS times the weight.
        float ss[1][1] = {{0.0f}};
#pragma unroll
        for (int k = 0; k < K; ++k) {
          float ss_k = 0.0f;
#pragma unroll
          for (int j = 0; j < P; ++j)
            ss_k = fmaf(acc[0][k][j], acc[0][k][j], ss_k);
          ss[0][0] += pack_at(k) < input_size_n / P ? ss_k : 0.0f;
        }
        block_sum(ss);
        const float scale = rsqrtf(ss[0][0] * inv_hidden + output_eps);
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
      store_row(result, output_ptr, 0, 0, output_stride_m, output_stride_n, 1,
                input_size_m, input_size_n, input_size_m, input_size_n, offs_m,
                offs_n, 1);
    }
  }
}

}  // namespace internal

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int TILE_K, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_attn_res_copy(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* prefix_ptr, int64_t prefix_stride_m,
    int64_t prefix_stride_n, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    int num_blocks, float eps, float output_eps,
    ProtocolBuffers& protocol_buffers, int offset, int count) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the fused AttnRes is simple_push's or simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_reduce_attn_res_copy_simple_push<
        QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, TILE_K, BLOCK_X, BLOCK_Y,
        WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
        blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
        norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
        output_norm_weight_ptr, output_norm_weight_stride_n, prefix_output_ptr,
        prefix_output_stride_m, prefix_output_stride_n, block_output_ptr,
        block_output_stride_m, block_output_stride_n, num_blocks, eps,
        output_eps, protocol_buffers, offset, count);
  else
    internal::recv_reduce_attn_res_copy_simple_pull<
        QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, TILE_K, BLOCK_X, BLOCK_Y,
        WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
        blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
        norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
        output_norm_weight_ptr, output_norm_weight_stride_n, prefix_output_ptr,
        prefix_output_stride_m, prefix_output_stride_n, block_output_ptr,
        block_output_stride_m, block_output_stride_n, num_blocks, eps,
        output_eps, protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
