#pragma once

// add_rms_norm's last step where a whole row is one range: every peer's copy of
// the row in, summed, the residual added, the row's norm taken in registers,
// the output written. A communication primitive with the op's step between
// its receive and its write: nothing is stored and read back.
// One function a protocol (namespace internal); the public function only picks
// the protocol's.

#include "../common/common.cuh"
#include "../common/types.cuh"

namespace hip_custom_communicator {

namespace internal {

// A simple_push one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in this rank's inbox at the writer's
// slot, at the row of the block's k-th tile of the phase, in the step's bank;
// summed in float, in rank order, rounded once, and stored into the output.
// Nothing is posted (the next phase's send_all posts).
template <bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_add_rms_norm_copy_simple_push(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, float eps,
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
    // THE OP'S STEP, on the row in registers: the residual added (and written),
    // the row's norm, the output written. The range is one whole row, one
    // piece: every thread holds its packs of it.
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (tiles != 1 || count != size_n || offset % size_n != 0))
      internal::check_failed();
    [[maybe_unused]] DTYPE res[1][kPacks][kPackElems];
    if constexpr (RESIDUAL) {
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
        const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
        const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
        const DTYPE* at = residual_ptr + e * residual_stride_n;
        if (residual_stride_m != int64_t{size_n} * residual_stride_n) {
          const int64_t row = e / size_n;
          at = residual_ptr + row * residual_stride_m +
               (e - row * size_n) * residual_stride_n;
        }
        const W raw = *(const __attribute__((address_space(1))) W*)(at);
        __builtin_memcpy(res[0][p], &raw, sizeof(raw));
      }
    }
    // The norm's weight, this thread's packs of it (the shared load).
    WEIGHT_DTYPE weight[1][kPacks][kPackElems];
    {
      // The norm's weight, this thread's packs of it: one row, contiguous. A
      // pack past the row reads the row's last.
      (void)weight_stride_n;
      using WeightPack = vec<WEIGHT_DTYPE, kPackElems>;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
        int64_t pack = n < size_n / kPackElems ? n : size_n / kPackElems - 1;
        asm volatile("" : "+v"(pack));
        const WeightPack* const from =
            reinterpret_cast<const WeightPack*>(weight_ptr) + pack;
        WeightPack v;
        if constexpr (sizeof(WeightPack) == 16) {
          const u32x4 raw = *(const global_u32x4*)(from);
          __builtin_memcpy(&v, &raw, 16);
        } else {
          v = *from;
        }
        __builtin_memcpy(weight[0][p], &v, sizeof(v));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    float s[1][kPacks][kPackElems];
    [[maybe_unused]] DTYPE added[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        s[0][p][j] = static_cast<float>(sum[0][p][j]);
        if constexpr (RESIDUAL) {
          s[0][p][j] += static_cast<float>(res[0][p][j]);
          added[0][p][j] = static_cast<DTYPE>(s[0][p][j]);
        }
      }
    if constexpr (RESIDUAL) {
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
        if (n >= count / kPackElems) continue;
        const int pack = n;
        const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
        DTYPE* at = residual_output_ptr + e * residual_output_stride_n;
        if (residual_output_stride_m !=
            int64_t{size_n} * residual_output_stride_n) {
          const int64_t row = e / size_n;
          at = residual_output_ptr + row * residual_output_stride_m +
               (e - row * size_n) * residual_output_stride_n;
        }
        W raw;
        __builtin_memcpy(&raw, added[0][p], sizeof(raw));
        *(__attribute__((address_space(1))) W*)(at) = raw;
      }
    }
    // The row's sum of squares: this thread's packs of it (a pack past the
    // row is selected out), then every thread's, summed within each wave and
    // across the waves through the block's shared memory.
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      float ss_p = 0.0f;
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        ss_p = fmaf(s[0][p][j], s[0][p][j], ss_p);
      const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      ss += n < size_n / kPackElems ? ss_p : 0.0f;
    }
    {
      static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
      constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
      __shared__ float partial[kSumWaves];
      const auto bits = [](float f) { return __builtin_bit_cast(int, f); };
      const auto real = [](int i) { return __builtin_bit_cast(float, i); };
      float x = ss;
      x = real(__builtin_amdgcn_mov_dpp(bits(x), 0xb1, 0xf, 0xf, false)) + x;
      x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x4e, 0xf, 0xf, false)) + x;
      x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x141, 0xf, 0xf, false)) + x;
      x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x140, 0xf, 0xf, false)) + x;
      x = real(
              __builtin_amdgcn_update_dpp(0, bits(x), 0x142, 0xa, 0xf, false)) +
          x;
      x = real(
              __builtin_amdgcn_update_dpp(0, bits(x), 0x143, 0xc, 0xf, false)) +
          x;
      x = real(__builtin_amdgcn_readlane(bits(x), 63));
      if (threadIdx.x % WAVE_SIZE == 0) partial[threadIdx.x / WAVE_SIZE] = x;
      __syncthreads();
      x = partial[0];
#pragma unroll
      for (int wave = 1; wave < kSumWaves; ++wave) x = x + partial[wave];
      ss = x;
      __syncthreads();
    }
    // The norm: the row scaled by its inverse RMS, rounded to the weight's
    // type as the model's own norm rounds it, times the weight.
    const float scale = rsqrtf(ss * (1.0f / static_cast<float>(size_n)) + eps);
    DTYPE normed[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float y =
            static_cast<float>(static_cast<WEIGHT_DTYPE>(s[0][p][j] * scale));
        y *= static_cast<float>(weight[0][p][j]);
        normed[0][p][j] = static_cast<DTYPE>(static_cast<WEIGHT_DTYPE>(y));
      }
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      if (n >= count / kPackElems) continue;
      const int pack = n;
      const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
      DTYPE* at = output_ptr + e * output_stride_n;
      if (output_stride_m != int64_t{size_n} * output_stride_n) {
        const int64_t row = e / size_n;
        at = output_ptr + row * output_stride_m +
             (e - row * size_n) * output_stride_n;
      }
      W raw;
      __builtin_memcpy(&raw, normed[0][p], sizeof(raw));
      *(__attribute__((address_space(1))) W*)(at) = raw;
    }
  }
}

// A simple_pull one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in its writer's own inbox at this
// rank's slot, at the row of the block's k-th tile of the phase, in the step's
// bank; summed in float, in rank order, rounded once, and stored into the
// output. Nothing is posted (the next phase's send_all posts).
template <bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_add_rms_norm_copy_simple_pull(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, float eps,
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
    // THE OP'S STEP, on the row in registers: the residual added (and written),
    // the row's norm, the output written. The range is one whole row, one
    // piece: every thread holds its packs of it.
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (tiles != 1 || count != size_n || offset % size_n != 0))
      internal::check_failed();
    [[maybe_unused]] DTYPE res[1][kPacks][kPackElems];
    if constexpr (RESIDUAL) {
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
        const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
        const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
        const DTYPE* at = residual_ptr + e * residual_stride_n;
        if (residual_stride_m != int64_t{size_n} * residual_stride_n) {
          const int64_t row = e / size_n;
          at = residual_ptr + row * residual_stride_m +
               (e - row * size_n) * residual_stride_n;
        }
        const W raw = *(const __attribute__((address_space(1))) W*)(at);
        __builtin_memcpy(res[0][p], &raw, sizeof(raw));
      }
    }
    // The norm's weight, this thread's packs of it (the shared load).
    WEIGHT_DTYPE weight[1][kPacks][kPackElems];
    {
      // The norm's weight, this thread's packs of it: one row, contiguous. A
      // pack past the row reads the row's last.
      (void)weight_stride_n;
      using WeightPack = vec<WEIGHT_DTYPE, kPackElems>;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
        int64_t pack = n < size_n / kPackElems ? n : size_n / kPackElems - 1;
        asm volatile("" : "+v"(pack));
        const WeightPack* const from =
            reinterpret_cast<const WeightPack*>(weight_ptr) + pack;
        WeightPack v;
        if constexpr (sizeof(WeightPack) == 16) {
          const u32x4 raw = *(const global_u32x4*)(from);
          __builtin_memcpy(&v, &raw, 16);
        } else {
          v = *from;
        }
        __builtin_memcpy(weight[0][p], &v, sizeof(v));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    float s[1][kPacks][kPackElems];
    [[maybe_unused]] DTYPE added[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        s[0][p][j] = static_cast<float>(sum[0][p][j]);
        if constexpr (RESIDUAL) {
          s[0][p][j] += static_cast<float>(res[0][p][j]);
          added[0][p][j] = static_cast<DTYPE>(s[0][p][j]);
        }
      }
    if constexpr (RESIDUAL) {
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
        if (n >= count / kPackElems) continue;
        const int pack = n;
        const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
        DTYPE* at = residual_output_ptr + e * residual_output_stride_n;
        if (residual_output_stride_m !=
            int64_t{size_n} * residual_output_stride_n) {
          const int64_t row = e / size_n;
          at = residual_output_ptr + row * residual_output_stride_m +
               (e - row * size_n) * residual_output_stride_n;
        }
        W raw;
        __builtin_memcpy(&raw, added[0][p], sizeof(raw));
        *(__attribute__((address_space(1))) W*)(at) = raw;
      }
    }
    // The row's sum of squares: this thread's packs of it (a pack past the
    // row is selected out), then every thread's, summed within each wave and
    // across the waves through the block's shared memory.
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      float ss_p = 0.0f;
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        ss_p = fmaf(s[0][p][j], s[0][p][j], ss_p);
      const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      ss += n < size_n / kPackElems ? ss_p : 0.0f;
    }
    {
      static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
      constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
      __shared__ float partial[kSumWaves];
      const auto bits = [](float f) { return __builtin_bit_cast(int, f); };
      const auto real = [](int i) { return __builtin_bit_cast(float, i); };
      float x = ss;
      x = real(__builtin_amdgcn_mov_dpp(bits(x), 0xb1, 0xf, 0xf, false)) + x;
      x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x4e, 0xf, 0xf, false)) + x;
      x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x141, 0xf, 0xf, false)) + x;
      x = real(__builtin_amdgcn_mov_dpp(bits(x), 0x140, 0xf, 0xf, false)) + x;
      x = real(
              __builtin_amdgcn_update_dpp(0, bits(x), 0x142, 0xa, 0xf, false)) +
          x;
      x = real(
              __builtin_amdgcn_update_dpp(0, bits(x), 0x143, 0xc, 0xf, false)) +
          x;
      x = real(__builtin_amdgcn_readlane(bits(x), 63));
      if (threadIdx.x % WAVE_SIZE == 0) partial[threadIdx.x / WAVE_SIZE] = x;
      __syncthreads();
      x = partial[0];
#pragma unroll
      for (int wave = 1; wave < kSumWaves; ++wave) x = x + partial[wave];
      ss = x;
      __syncthreads();
    }
    // The norm: the row scaled by its inverse RMS, rounded to the weight's
    // type as the model's own norm rounds it, times the weight.
    const float scale = rsqrtf(ss * (1.0f / static_cast<float>(size_n)) + eps);
    DTYPE normed[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float y =
            static_cast<float>(static_cast<WEIGHT_DTYPE>(s[0][p][j] * scale));
        y *= static_cast<float>(weight[0][p][j]);
        normed[0][p][j] = static_cast<DTYPE>(static_cast<WEIGHT_DTYPE>(y));
      }
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      if (n >= count / kPackElems) continue;
      const int pack = n;
      const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
      DTYPE* at = output_ptr + e * output_stride_n;
      if (output_stride_m != int64_t{size_n} * output_stride_n) {
        const int64_t row = e / size_n;
        at = output_ptr + row * output_stride_m +
             (e - row * size_n) * output_stride_n;
      }
      W raw;
      __builtin_memcpy(&raw, normed[0][p], sizeof(raw));
      *(__attribute__((address_space(1))) W*)(at) = raw;
    }
  }
}

}  // namespace internal

template <Protocol PROTOCOL, bool RESIDUAL, bool QUANTIZE_INT4, typename DTYPE,
          typename WEIGHT_DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_add_rms_norm_copy(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, float eps,
    ProtocolBuffers& protocol_buffers, int offset, int count) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the fused add_rms_norm is simple_push's or simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_reduce_add_rms_norm_copy_simple_push<
        RESIDUAL, QUANTIZE_INT4, DTYPE, WEIGHT_DTYPE, WORLD, TILE_M, TILE_N,
        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, residual_output_ptr, residual_output_stride_m,
        residual_output_stride_n, eps, protocol_buffers, offset, count);
  else
    internal::recv_reduce_add_rms_norm_copy_simple_pull<
        RESIDUAL, QUANTIZE_INT4, DTYPE, WEIGHT_DTYPE, WORLD, TILE_M, TILE_N,
        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, residual_output_ptr, residual_output_stride_m,
        residual_output_stride_n, eps, protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
