#pragma once

// A two-shot's second step: the peers' parts of the block's chunk in, their sum
// out to every peer. One function a protocol (namespace internal), each all of
// its protocol: the wait, where the chunk's pieces are, the pieces moved, the
// post. The public function only picks the protocol's.

#include "../common/common.cuh"
#include "../common/types.cuh"

namespace hip_custom_communicator {

namespace internal {

// A simple_push two-shot recv_reduce_send: the phase's wait, then each of the
// phase's tiles of this rank's slice, every writer's part of it read from
// this rank's inbox at the writer's slot (a lane group a writer, w), in the
// step's bank, summed across the lane groups (reduce), and the sum sent to
// every rank (BROADCAST: each lane group's to its w), into w's inbox at this
// rank's slot, in the next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool ZERO_COPY, bool QUANTIZE_INT4>
DINLINE void recv_reduce_send_simple_push(int size_m, int size_n,
                                          ProtocolBuffers& protocol_buffers,
                                          int offset, int count) {
  // THE RANGE'S PARTS: WORLD equal parts of whole units (a pack; an INT4
  // group), the last cut at the range's end. Part w is peer w's, `slice` long.
  constexpr int kRangeUnit =
      QUANTIZE_INT4 ? kInt4Group : traits<DTYPE, PACK_BYTES>::N;
  const int range_units =
      TAIL ? (count + kRangeUnit - 1) / kRangeUnit : count / kRangeUnit;
  [[maybe_unused]] const int slice =
      (range_units + WORLD - 1) / WORLD * kRangeUnit;
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  // INT4 decode, this leaf's own: a word of 8 values and its group's fp16
  // scale to a pack.
  [[maybe_unused]] const auto dequantize_pack =
      [](const uint32_t (&encoded)[2],
         auto& output) __attribute__((always_inline)) {
        constexpr int P = kPackElems;
        constexpr int LOWEST = kInt4Lowest;
        using U =
            std::remove_extent_t<std::remove_reference_t<decltype(output)>>;
        const uint32_t word = encoded[0];
        const float scale = static_cast<float>(
            __builtin_bit_cast(__fp16, static_cast<uint16_t>(encoded[1])));
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
            ((encoded[1] >> 16) != 0 || !__builtin_isfinite(scale)))
          internal::check_failed();
        static_assert(P == 8, "a word is 8 values");
        static_assert(std::is_same_v<U, float> || sizeof(U) == 2,
                      "fp32 terms or a 16-bit dtype");
        const float scale16 = scale * 0.0625f;

        const float bias = scale * -(1024.0f - LOWEST);
        const float bias16 = scale * -(64.0f - LOWEST);
        float term[P];
        uint32_t p0, p1, p2, p3;
        // 0x6400 is 1024 in fp16. OR-ing a nibble into it gives 1024 + q
        // exactly.
        asm volatile(
            "v_and_or_b32 %[p0], %[w], %[m0], %[magic]\n\t"
            "v_and_or_b32 %[p1], %[w], %[m1], %[magic]\n\t"
            "v_lshrrev_b32 %[p2], 8, %[w]\n\t"
            "v_and_or_b32 %[p3], %[p2], %[m1], %[magic]\n\t"
            "v_and_or_b32 %[p2], %[p2], %[m0], %[magic]\n\t"
            "v_fma_mix_f32 %[t0], %[p0], %[s], %[b] op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t1], %[p0], %[s], %[b] op_sel:[1,0,0] "
            "op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t2], %[p1], %[s16], %[b16] op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t3], %[p1], %[s16], %[b16] op_sel:[1,0,0] "
            "op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t4], %[p2], %[s], %[b] op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t5], %[p2], %[s], %[b] op_sel:[1,0,0] "
            "op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t6], %[p3], %[s16], %[b16] op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t7], %[p3], %[s16], %[b16] op_sel:[1,0,0] "
            "op_sel_hi:[1,0,0]"
            : [p0] "=&v"(p0), [p1] "=&v"(p1), [p2] "=&v"(p2), [p3] "=&v"(p3),
              [t0] "=&v"(term[0]), [t1] "=&v"(term[1]), [t2] "=&v"(term[2]),
              [t3] "=&v"(term[3]), [t4] "=&v"(term[4]), [t5] "=&v"(term[5]),
              [t6] "=&v"(term[6]), [t7] "=&v"(term[7])
            : [w] "v"(word), [m0] "s"(0x000F000Fu), [m1] "s"(0x00F000F0u),
              [magic] "v"(0x64006400u), [s] "v"(scale), [b] "v"(bias),
              [s16] "v"(scale16), [b16] "v"(bias16));
        if constexpr (std::is_same_v<U, float>) {
#pragma unroll
          for (int j = 0; j < P; ++j) output[j] = term[j];
        } else {
          u32x4 packed;
#pragma unroll
          for (int w = 0; w < P / 2; ++w) {
            const float a = term[2 * w], b = term[2 * w + 1];
            if constexpr (kBf16<U>)
              packed[w] = __builtin_bit_cast(
                  uint32_t, __builtin_convertvector(f32x2{a, b}, bf16x2));
            else
              packed[w] = static_cast<uint32_t>(
                              __builtin_bit_cast(uint16_t, static_cast<U>(a))) |
                          static_cast<uint32_t>(
                              __builtin_bit_cast(uint16_t, static_cast<U>(b)))
                              << 16;
          }
          __builtin_memcpy(output, &packed, sizeof(packed));
        }
      };
  // Every writer's group decoded and summed in float, this leaf's own.
  [[maybe_unused]] const auto dequantize_sum =
      [&](const uint32_t (&encoded)[WORLD][1][kInt4GroupPacks][2],
          float (&sum)[1][kInt4GroupPacks][kPackElems])
          __attribute__((always_inline)) {
            constexpr int SLOTS = WORLD;
            constexpr int K = kInt4GroupPacks;
            constexpr int P = kPackElems;
            const auto& words = encoded;

            const auto scale_of = [&](int w, int k) {
              if constexpr (K == kInt4GroupPacks)
                return words[w][0][0][1];
              else
                return words[w][0][k / kInt4GroupPacks * kInt4GroupPacks][1];
            };
#pragma unroll
            for (int k = 0; k < K; ++k) {
#pragma unroll
              for (int j = 0; j < P; ++j) sum[0][k][j] = 0.0f;
              int w = 0;
              if constexpr (kBf16<DTYPE>) {
                const bf16x2 ones = __builtin_bit_cast(bf16x2, 0x3f803f80u);
#pragma unroll
                for (; w + 1 < SLOTS; w += 2) {
                  float a[P], b[P];
                  const uint32_t pack_a[2] = {words[w][0][k][0],
                                              scale_of(w, k)};
                  dequantize_pack(pack_a, a);
                  const uint32_t pack_b[2] = {words[w + 1][0][k][0],
                                              scale_of(w + 1, k)};
                  dequantize_pack(pack_b, b);
#pragma unroll
                  for (int j = 0; j < P; ++j)
                    sum[0][k][j] = __builtin_amdgcn_fdot2_f32_bf16(
                        __builtin_convertvector(f32x2{a[j], b[j]}, bf16x2),
                        ones, sum[0][k][j], false);

#pragma unroll
                  for (int j = 0; j < P; ++j)
                    asm volatile("" ::"v"(sum[0][k][j]));
                }
              }
#pragma unroll
              for (; w < SLOTS; ++w) {
                float a[P];
                const uint32_t pack_a[2] = {words[w][0][k][0], scale_of(w, k)};
                dequantize_pack(pack_a, a);
#pragma unroll
                for (int j = 0; j < P; ++j)
                  sum[0][k][j] += static_cast<float>(static_cast<DTYPE>(a[j]));
#pragma unroll
                for (int j = 0; j < P; ++j)
                  asm volatile("" ::"v"(sum[0][k][j]));
              }
            }
          };
  // INT4 encode, this leaf's own (a group a thread): each pack to a word of 8
  // values and the group's fp16 scale.
  [[maybe_unused]] const auto quantize_group =
      [](const auto& input, uint32_t (&encoded)[kInt4GroupPacks][2])
          __attribute__((always_inline)) {
            constexpr int PACKS = kInt4GroupPacks;
            constexpr int THREAD_PACKS = PACKS;
            constexpr int P = kPackElems;
            constexpr int LOWEST = kInt4Lowest;
            constexpr int HIGHEST = kInt4Highest;
            uint32_t words[PACKS];
            float scale;
            static_assert(P * 4 == 32, "a pack is one word of 8 values");
            static_assert(
                THREAD_PACKS == 1 || THREAD_PACKS == kInt4GroupPacks,
                "a pack a thread (its quad's group) or a group a thread");

            float x[THREAD_PACKS][P];
            uint32_t key = 0;
#pragma unroll
            for (int k = 0; k < THREAD_PACKS; ++k)
#pragma unroll
              for (int j = 0; j < P; ++j) {
                x[k][j] = static_cast<float>(input[k][j]);
                const uint32_t bits = __builtin_bit_cast(uint32_t, x[k][j]);
                key = max(key, (bits << 1) | (bits >> 31));
              }
            if constexpr (THREAD_PACKS == 1) {
              key =
                  max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                               static_cast<int>(key), 0xb1, 0xf, 0xf, false)));
              key =
                  max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                               static_cast<int>(key), 0x4e, 0xf, 0xf, false)));
            }
            const float extreme =
                __builtin_bit_cast(float, (key >> 1) | (key << 31));

            // The group's signed extreme lands on the lowest level, so it is
            // never clipped.
            scale = static_cast<float>(static_cast<__fp16>(
                fminf(fmaxf(extreme * (1.0f / LOWEST), -65504.0f), 65504.0f)));
            const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;

            const auto word = [&](const float (&v)[P], float inverse) {
              constexpr float kLowest = 12582912.0f;
              constexpr float kBias = -LOWEST;
              constexpr float kLevels = HIGHEST - LOWEST;
              uint32_t q[P];
#pragma unroll
              for (int p = 0; p < P / 2; ++p) {
#pragma clang fp contract(off)
                const f32x2 y =
                    f32x2{v[2 * p], v[2 * p + 1]} * f32x2{inverse, inverse} +
                    f32x2{kLowest + kBias, kLowest + kBias};
#pragma unroll
                for (int e = 0; e < 2; ++e)
                  q[2 * p + e] = __builtin_bit_cast(
                      uint32_t, __builtin_amdgcn_fmed3f(y[e], kLowest,
                                                        kLowest + kLevels));
              }

              const auto nibbles = [](uint32_t high, uint32_t low) {
                uint32_t byte;

                asm("v_lshl_or_b32 %0, %1, 4, %2"
                    : "=v"(byte)
                    : "v"(high), "v"(low));
                return byte;
              };
              const uint32_t even_low = nibbles(q[2], q[0]),
                             even_high = nibbles(q[6], q[4]);
              const uint32_t odd_low = nibbles(q[3], q[1]),
                             odd_high = nibbles(q[7], q[5]);
              return __builtin_amdgcn_perm(
                  __builtin_amdgcn_perm(odd_high, odd_low, 0x0c0c0400u),
                  __builtin_amdgcn_perm(even_high, even_low, 0x0c0c0400u),
                  0x05040100u);
            };
#pragma unroll
            for (int k = 0; k < THREAD_PACKS; ++k) words[k] = word(x[k], inv);

            const uint32_t bits =
                __builtin_bit_cast(uint16_t, static_cast<__fp16>(scale));
#pragma unroll
            for (int k = 0; k < PACKS; ++k) {
              encoded[k][0] = words[k];
              encoded[k][1] = bits;
            }
          };
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  // INT4: a group a lane, the shares whole groups.
  constexpr int kTileN =
      QUANTIZE_INT4 ? kLanes * kInt4Group
                    : (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = count;
  const int share_me = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{self} * slice)));
  const int per_phase = protocol_buffers.inbox_size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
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

  // The block's own regions (a chunk a slot): the read tiles', in the step's
  // bank (the wait's); the sent ones', in the next step's.
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block;
  const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;

  // This rank's own inbox: its address is scalar.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
      from_region;

  // Receiver w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);
  char* const output =
      static_cast<char*>(
          __builtin_amdgcn_ballot_w64(w != first_rank) == 0
              ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, first_rank)
              : lane_ptr_array_at<void, WORLD>(
                    protocol_buffers.inbox_ptr_array,
                    protocol_buffers.inbox_ptr_array_size, w)) +
      to_region;
  // ZERO_COPY: writer w's part is read from its registered input, where it
  // is, a writer a lane group.
  [[maybe_unused]] const DTYPE* source = nullptr;
  if constexpr (ZERO_COPY) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (protocol_buffers.inputs_ptr_array == nullptr ||
         protocol_buffers.inputs_ptr_array_size != WORLD ||
         protocol_buffers.inputs_stride_n != 1 ||
         protocol_buffers.inputs_size_n % kPackElems != 0 ||
         (CONTIGUOUS && protocol_buffers.inputs_stride_m !=
                            int64_t{protocol_buffers.inputs_size_n} *
                                protocol_buffers.inputs_stride_n)))
      internal::check_failed();
    // Writer w's input, a writer a lane group.
    source = lane_ptr_array_at<const DTYPE, WORLD>(
        protocol_buffers.inputs_ptr_array,
        protocol_buffers.inputs_ptr_array_size, w);
  }
  // Read at writer w's slot; sent at this rank's.
  const int64_t from_slot = int64_t{w} * stride_slot;
  const int64_t to_slot = int64_t{self} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4
          ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                   protocol_buffers.inbox_size_m,
                               protocol_buffers.inbox_size_n)
          : 0;
  // The phase's tiles.
  if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
    // Each tile summed by one lane group, every rank's part of it in each
    // thread (a group a thread), summed in registers, quantized once and sent
    // to every rank: lane group q takes the phase's tiles q, q + WORLD, ..., so
    // no shared memory is needed and a sum is quantized once.
    const int q = tid / kLanes;
    const int in_phase = tiles;
    for (int k0 = 0; k0 < in_phase; k0 += WORLD) {
      const int k = k0 + q, tile = k;
      if (k >= in_phase) continue;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_me = min(share_me, lo + kTileN);
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      const int read_me = max(end_me - lo, kInt4Group);
      uint32_t got[WORLD][1][kInt4GroupPacks][2];
#pragma unroll
      for (int i = 0; i < WORLD; ++i)
        int4_get<TAIL>(
            inbox,
            int64_t{(self + i) % WORLD} * stride_slot + int64_t{k} * stride_m,
            scales_offset, tid % kLanes, read_me, got[i][0]);
      float sum[1][kInt4GroupPacks][kPackElems];
      dequantize_sum(got, sum);
      uint32_t payload[1][kInt4GroupPacks][2];
      quantize_group(sum[0], payload[0]);
#pragma unroll
      for (int i = 0; i < WORLD; ++i)
        int4_put<TAIL>(ptr_array_at(protocol_buffers.inbox_ptr_array,
                                    protocol_buffers.inbox_ptr_array_size,
                                    (self + i) % WORLD) +
                           to_region,
                       to_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_me - lo, 0), payload[0]);
    }
  } else {
    for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_me = min(share_me, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        // Writer w's part, every lane group's summed (reduce), quantized again.
        // A recv reads at least a group, past the end when the share is empty
        // here: those values go nowhere.
        uint32_t got[kInt4GroupPacks][2];
        int4_get<TAIL>(inbox, from_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_me - lo, kInt4Group), got);
        DTYPE parts[kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int p = 0; p < kInt4GroupPacks; ++p)
          dequantize_pack(got[p], parts[p]);
        float sum[1][kInt4GroupPacks][kPackElems];
        {
          // The writers' parts summed across the lane groups, through the
          // block's shared memory: every thread gets its lane's sum.
          __shared__ V across[WORLD][kInt4GroupPacks][kLanes];
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p)
            __builtin_memcpy(&across[tid / kLanes][p][tid % kLanes], parts[p],
                             sizeof(V));
          __syncthreads();
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p) {
            float x[kPackElems];
            V v = across[0][p][tid % kLanes];
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r) {
              v = across[r][p][tid % kLanes];
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                x[j] = x[j] + static_cast<float>(
                                  reinterpret_cast<const DTYPE*>(&v)[j]);
            }
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              sum[0][p][j] = static_cast<float>(x[j]);
          }
          __syncthreads();
        }
        uint32_t payload[1][kInt4GroupPacks][2];
        quantize_group(sum[0], payload[0]);
        int4_put<TAIL>(output, to_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_me - lo, 0), payload[0]);
      } else {
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        DTYPE got[1][kPacks][kPackElems];
        if constexpr (ZERO_COPY) {
          // A pack past the tile or the input reads the last pack of both,
          // which is the input's: those values go nowhere. Counted from `place`
          // (the tile's packs are few), so a pack's clamp is one 32-bit min.
          const int64_t place = int64_t{offset} + int64_t{self} * slice + lo;
          const int64_t left = int64_t{protocol_buffers.inputs_size_m} *
                                   protocol_buffers.inputs_size_n -
                               place;
          const int last =
              static_cast<int>((read_me < left ? int64_t{read_me} : left) /
                               kPackElems) -
              1;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = tid % kLanes + p * kLanes;
            const int64_t e = place + int64_t{n < last ? n : last} * kPackElems;
            const DTYPE* at;
            if constexpr (CONTIGUOUS) {
              at = source + e;
            } else {
              const int64_t row =
                  e < (int64_t{1} << 31)
                      ? int64_t{static_cast<uint32_t>(e) /
                                static_cast<uint32_t>(
                                    protocol_buffers.inputs_size_n)}
                      : e / protocol_buffers.inputs_size_n;
              at = source + row * protocol_buffers.inputs_stride_m +
                   (e - row * protocol_buffers.inputs_size_n) *
                       protocol_buffers.inputs_stride_n;
            }
            const W raw = *(const __attribute__((address_space(1))) W*)(at);
            __builtin_memcpy(got[0][p], &raw, sizeof(V));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        } else {
          // A pack past the tile reads the tile's last: it goes nowhere.
          const DTYPE* const from =
              reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = tid % kLanes + p * kLanes;
            const int col =
                n < read_me / kPackElems ? n : read_me / kPackElems - 1;
            uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            const W raw = *(
                const __attribute__((address_space(1)))
                W*)(reinterpret_cast<const char*>(from + from_slot * stride_n) +
                    offset);
            __builtin_memcpy(got[0][p], &raw, sizeof(V));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
        DTYPE sum[1][kPacks][kPackElems];
        {
          // The writers' parts summed across the lane groups, through the
          // block's shared memory: every thread gets its lane's sum.
          __shared__ V across[WORLD][kPacks][kLanes];
#pragma unroll
          for (int p = 0; p < kPacks; ++p)
            __builtin_memcpy(&across[tid / kLanes][p][tid % kLanes], got[0][p],
                             sizeof(V));
          __syncthreads();
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            float x[kPackElems];
            V v = across[0][p][tid % kLanes];
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r) {
              v = across[r][p][tid % kLanes];
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                x[j] = x[j] + static_cast<float>(
                                  reinterpret_cast<const DTYPE*>(&v)[j]);
            }
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              sum[0][p][j] = static_cast<DTYPE>(x[j]);
          }
          __syncthreads();
        }
        // The same sum from every lane group.
        const int cols = max(end_me - lo, 0);
        DTYPE* const to =
            reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = tid % kLanes + p * kLanes;
          if (c >= cols / kPackElems) continue;
          uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(offset));
          W raw;
          __builtin_memcpy(&raw, sum[0][p], sizeof(V));
          *(__attribute__((address_space(1)))
            W*)(reinterpret_cast<char*>(to + to_slot * stride_n) + offset) =
              raw;
        }
      }
    }
  }

  // The phase posted: the block's stores and loads landed (the inboxes are
  // uncached, so a store that landed is in memory: the post needs no release;
  // a load that landed is a read the next phase's writer may overwrite), then
  // one more to each peer's tail, a lane a peer. The next wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         self >= protocol_buffers.counters_size_peer))
      internal::check_failed();
    uint32_t* const theirs = lane_ptr_array_at<uint32_t, WORLD>(
        protocol_buffers.counters_ptr_array,
        protocol_buffers.counters_ptr_array_size, tid);
    (void)__scoped_atomic_fetch_add(
        theirs +
            static_cast<int64_t>(Counter::tail) *
                protocol_buffers.counters_stride_kind +
            int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
            int64_t{self} * protocol_buffers.counters_stride_peer,
        1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// A simple_pull two-shot recv_reduce_send: the phase's wait, then each of the
// phase's tiles of this rank's slice, every writer's part of it read from the
// writer's own inbox at this rank's slot (a lane group a writer, w), in the
// step's bank, or with ZERO_COPY from the writer's registered input
// (ProtocolBuffers' inputs: its send wrote nothing) in the input's layout;
// summed across the lane groups (reduce), and the sum stored once, into this
// rank's own inbox at its own slot (BROADCAST: every rank reads it there, from
// the lanes whose w is this rank; the others' share is that store), in the
// next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool ZERO_COPY, bool QUANTIZE_INT4>
DINLINE void recv_reduce_send_simple_pull(int size_m, int size_n,
                                          ProtocolBuffers& protocol_buffers,
                                          int offset, int count) {
  // THE RANGE'S PARTS: WORLD equal parts of whole units (a pack; an INT4
  // group), the last cut at the range's end. Part w is peer w's, `slice` long.
  constexpr int kRangeUnit =
      QUANTIZE_INT4 ? kInt4Group : traits<DTYPE, PACK_BYTES>::N;
  const int range_units =
      TAIL ? (count + kRangeUnit - 1) / kRangeUnit : count / kRangeUnit;
  [[maybe_unused]] const int slice =
      (range_units + WORLD - 1) / WORLD * kRangeUnit;
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  // INT4 decode, this leaf's own: a word of 8 values and its group's fp16
  // scale to a pack.
  [[maybe_unused]] const auto dequantize_pack =
      [](const uint32_t (&encoded)[2],
         auto& output) __attribute__((always_inline)) {
        constexpr int P = kPackElems;
        constexpr int LOWEST = kInt4Lowest;
        using U =
            std::remove_extent_t<std::remove_reference_t<decltype(output)>>;
        const uint32_t word = encoded[0];
        const float scale = static_cast<float>(
            __builtin_bit_cast(__fp16, static_cast<uint16_t>(encoded[1])));
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
            ((encoded[1] >> 16) != 0 || !__builtin_isfinite(scale)))
          internal::check_failed();
        static_assert(P == 8, "a word is 8 values");
        static_assert(std::is_same_v<U, float> || sizeof(U) == 2,
                      "fp32 terms or a 16-bit dtype");
        const float scale16 = scale * 0.0625f;

        const float bias = scale * -(1024.0f - LOWEST);
        const float bias16 = scale * -(64.0f - LOWEST);
        float term[P];
        uint32_t p0, p1, p2, p3;
        // 0x6400 is 1024 in fp16. OR-ing a nibble into it gives 1024 + q
        // exactly.
        asm volatile(
            "v_and_or_b32 %[p0], %[w], %[m0], %[magic]\n\t"
            "v_and_or_b32 %[p1], %[w], %[m1], %[magic]\n\t"
            "v_lshrrev_b32 %[p2], 8, %[w]\n\t"
            "v_and_or_b32 %[p3], %[p2], %[m1], %[magic]\n\t"
            "v_and_or_b32 %[p2], %[p2], %[m0], %[magic]\n\t"
            "v_fma_mix_f32 %[t0], %[p0], %[s], %[b] op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t1], %[p0], %[s], %[b] op_sel:[1,0,0] "
            "op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t2], %[p1], %[s16], %[b16] op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t3], %[p1], %[s16], %[b16] op_sel:[1,0,0] "
            "op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t4], %[p2], %[s], %[b] op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t5], %[p2], %[s], %[b] op_sel:[1,0,0] "
            "op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t6], %[p3], %[s16], %[b16] op_sel_hi:[1,0,0]\n\t"
            "v_fma_mix_f32 %[t7], %[p3], %[s16], %[b16] op_sel:[1,0,0] "
            "op_sel_hi:[1,0,0]"
            : [p0] "=&v"(p0), [p1] "=&v"(p1), [p2] "=&v"(p2), [p3] "=&v"(p3),
              [t0] "=&v"(term[0]), [t1] "=&v"(term[1]), [t2] "=&v"(term[2]),
              [t3] "=&v"(term[3]), [t4] "=&v"(term[4]), [t5] "=&v"(term[5]),
              [t6] "=&v"(term[6]), [t7] "=&v"(term[7])
            : [w] "v"(word), [m0] "s"(0x000F000Fu), [m1] "s"(0x00F000F0u),
              [magic] "v"(0x64006400u), [s] "v"(scale), [b] "v"(bias),
              [s16] "v"(scale16), [b16] "v"(bias16));
        if constexpr (std::is_same_v<U, float>) {
#pragma unroll
          for (int j = 0; j < P; ++j) output[j] = term[j];
        } else {
          u32x4 packed;
#pragma unroll
          for (int w = 0; w < P / 2; ++w) {
            const float a = term[2 * w], b = term[2 * w + 1];
            if constexpr (kBf16<U>)
              packed[w] = __builtin_bit_cast(
                  uint32_t, __builtin_convertvector(f32x2{a, b}, bf16x2));
            else
              packed[w] = static_cast<uint32_t>(
                              __builtin_bit_cast(uint16_t, static_cast<U>(a))) |
                          static_cast<uint32_t>(
                              __builtin_bit_cast(uint16_t, static_cast<U>(b)))
                              << 16;
          }
          __builtin_memcpy(output, &packed, sizeof(packed));
        }
      };
  // Every writer's group decoded and summed in float, this leaf's own.
  [[maybe_unused]] const auto dequantize_sum =
      [&](const uint32_t (&encoded)[WORLD][1][kInt4GroupPacks][2],
          float (&sum)[1][kInt4GroupPacks][kPackElems])
          __attribute__((always_inline)) {
            constexpr int SLOTS = WORLD;
            constexpr int K = kInt4GroupPacks;
            constexpr int P = kPackElems;
            const auto& words = encoded;

            const auto scale_of = [&](int w, int k) {
              if constexpr (K == kInt4GroupPacks)
                return words[w][0][0][1];
              else
                return words[w][0][k / kInt4GroupPacks * kInt4GroupPacks][1];
            };
#pragma unroll
            for (int k = 0; k < K; ++k) {
#pragma unroll
              for (int j = 0; j < P; ++j) sum[0][k][j] = 0.0f;
              int w = 0;
              if constexpr (kBf16<DTYPE>) {
                const bf16x2 ones = __builtin_bit_cast(bf16x2, 0x3f803f80u);
#pragma unroll
                for (; w + 1 < SLOTS; w += 2) {
                  float a[P], b[P];
                  const uint32_t pack_a[2] = {words[w][0][k][0],
                                              scale_of(w, k)};
                  dequantize_pack(pack_a, a);
                  const uint32_t pack_b[2] = {words[w + 1][0][k][0],
                                              scale_of(w + 1, k)};
                  dequantize_pack(pack_b, b);
#pragma unroll
                  for (int j = 0; j < P; ++j)
                    sum[0][k][j] = __builtin_amdgcn_fdot2_f32_bf16(
                        __builtin_convertvector(f32x2{a[j], b[j]}, bf16x2),
                        ones, sum[0][k][j], false);

#pragma unroll
                  for (int j = 0; j < P; ++j)
                    asm volatile("" ::"v"(sum[0][k][j]));
                }
              }
#pragma unroll
              for (; w < SLOTS; ++w) {
                float a[P];
                const uint32_t pack_a[2] = {words[w][0][k][0], scale_of(w, k)};
                dequantize_pack(pack_a, a);
#pragma unroll
                for (int j = 0; j < P; ++j)
                  sum[0][k][j] += static_cast<float>(static_cast<DTYPE>(a[j]));
#pragma unroll
                for (int j = 0; j < P; ++j)
                  asm volatile("" ::"v"(sum[0][k][j]));
              }
            }
          };
  // INT4 encode, this leaf's own (a group a thread): each pack to a word of 8
  // values and the group's fp16 scale.
  [[maybe_unused]] const auto quantize_group =
      [](const auto& input, uint32_t (&encoded)[kInt4GroupPacks][2])
          __attribute__((always_inline)) {
            constexpr int PACKS = kInt4GroupPacks;
            constexpr int THREAD_PACKS = PACKS;
            constexpr int P = kPackElems;
            constexpr int LOWEST = kInt4Lowest;
            constexpr int HIGHEST = kInt4Highest;
            uint32_t words[PACKS];
            float scale;
            static_assert(P * 4 == 32, "a pack is one word of 8 values");
            static_assert(
                THREAD_PACKS == 1 || THREAD_PACKS == kInt4GroupPacks,
                "a pack a thread (its quad's group) or a group a thread");

            float x[THREAD_PACKS][P];
            uint32_t key = 0;
#pragma unroll
            for (int k = 0; k < THREAD_PACKS; ++k)
#pragma unroll
              for (int j = 0; j < P; ++j) {
                x[k][j] = static_cast<float>(input[k][j]);
                const uint32_t bits = __builtin_bit_cast(uint32_t, x[k][j]);
                key = max(key, (bits << 1) | (bits >> 31));
              }
            if constexpr (THREAD_PACKS == 1) {
              key =
                  max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                               static_cast<int>(key), 0xb1, 0xf, 0xf, false)));
              key =
                  max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                               static_cast<int>(key), 0x4e, 0xf, 0xf, false)));
            }
            const float extreme =
                __builtin_bit_cast(float, (key >> 1) | (key << 31));

            // The group's signed extreme lands on the lowest level, so it is
            // never clipped.
            scale = static_cast<float>(static_cast<__fp16>(
                fminf(fmaxf(extreme * (1.0f / LOWEST), -65504.0f), 65504.0f)));
            const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;

            const auto word = [&](const float (&v)[P], float inverse) {
              constexpr float kLowest = 12582912.0f;
              constexpr float kBias = -LOWEST;
              constexpr float kLevels = HIGHEST - LOWEST;
              uint32_t q[P];
#pragma unroll
              for (int p = 0; p < P / 2; ++p) {
#pragma clang fp contract(off)
                const f32x2 y =
                    f32x2{v[2 * p], v[2 * p + 1]} * f32x2{inverse, inverse} +
                    f32x2{kLowest + kBias, kLowest + kBias};
#pragma unroll
                for (int e = 0; e < 2; ++e)
                  q[2 * p + e] = __builtin_bit_cast(
                      uint32_t, __builtin_amdgcn_fmed3f(y[e], kLowest,
                                                        kLowest + kLevels));
              }

              const auto nibbles = [](uint32_t high, uint32_t low) {
                uint32_t byte;

                asm("v_lshl_or_b32 %0, %1, 4, %2"
                    : "=v"(byte)
                    : "v"(high), "v"(low));
                return byte;
              };
              const uint32_t even_low = nibbles(q[2], q[0]),
                             even_high = nibbles(q[6], q[4]);
              const uint32_t odd_low = nibbles(q[3], q[1]),
                             odd_high = nibbles(q[7], q[5]);
              return __builtin_amdgcn_perm(
                  __builtin_amdgcn_perm(odd_high, odd_low, 0x0c0c0400u),
                  __builtin_amdgcn_perm(even_high, even_low, 0x0c0c0400u),
                  0x05040100u);
            };
#pragma unroll
            for (int k = 0; k < THREAD_PACKS; ++k) words[k] = word(x[k], inv);

            const uint32_t bits =
                __builtin_bit_cast(uint16_t, static_cast<__fp16>(scale));
#pragma unroll
            for (int k = 0; k < PACKS; ++k) {
              encoded[k][0] = words[k];
              encoded[k][1] = bits;
            }
          };
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  // INT4: a group a lane, the shares whole groups.
  constexpr int kTileN =
      QUANTIZE_INT4 ? kLanes * kInt4Group
                    : (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = count;
  const int share_me = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{self} * slice)));
  const int per_phase = protocol_buffers.inbox_size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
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
    // ZERO_COPY: the reads that follow are of data written before the
    // launch, so no acquire is needed.
    if constexpr (!ZERO_COPY) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;

  // The block's own regions (a chunk a slot): the read tiles', in the step's
  // bank (the wait's); the sent ones', in the next step's.
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block;
  const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;

  // This rank's own inbox, where the sum is stored: its address is scalar.
  char* const output =
      ptr_array_at(protocol_buffers.inbox_ptr_array,
                   protocol_buffers.inbox_ptr_array_size, self) +
      to_region;
  // Read at this rank's slot; the sum stored at its own too.
  const int64_t from_slot = int64_t{self} * stride_slot;
  const int64_t to_slot = int64_t{self} * stride_slot;
  [[maybe_unused]] const void* inbox = nullptr;
  [[maybe_unused]] const DTYPE* source = nullptr;
  if constexpr (ZERO_COPY) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (protocol_buffers.inputs_ptr_array == nullptr ||
         protocol_buffers.inputs_ptr_array_size != WORLD ||
         protocol_buffers.inputs_stride_n != 1 ||
         protocol_buffers.inputs_size_n % kPackElems != 0 ||
         (CONTIGUOUS && protocol_buffers.inputs_stride_m !=
                            int64_t{protocol_buffers.inputs_size_n} *
                                protocol_buffers.inputs_stride_n)))
      internal::check_failed();
    // Writer w's input, a writer a lane group.
    source = lane_ptr_array_at<const DTYPE, WORLD>(
        protocol_buffers.inputs_ptr_array,
        protocol_buffers.inputs_ptr_array_size, w);
  } else {
    // Writer w's inbox: one for the wave, its address scalar, or one a lane.
    const int first_rank = __builtin_amdgcn_readfirstlane(w);
    inbox = static_cast<const char*>(
                __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                        protocol_buffers.inbox_ptr_array_size == 1
                    ? protocol_buffers.inbox_ptr_array[0]
                : __builtin_amdgcn_ballot_w64(w != first_rank) == 0
                    ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                                   protocol_buffers.inbox_ptr_array_size,
                                   first_rank)
                    : lane_ptr_array_at<void, WORLD>(
                          protocol_buffers.inbox_ptr_array,
                          protocol_buffers.inbox_ptr_array_size, w)) +
            from_region;
  }

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4
          ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                   protocol_buffers.inbox_size_m,
                               protocol_buffers.inbox_size_n)
          : 0;
  // The phase's tiles.
  if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
    // Each tile summed by one lane group, every rank's part of it in each
    // thread (a group a thread), summed in registers, quantized once and sent
    // to every rank: lane group q takes the phase's tiles q, q + WORLD, ..., so
    // no shared memory is needed and a sum is quantized once.
    const int q = tid / kLanes;
    const int in_phase = tiles;
    for (int k0 = 0; k0 < in_phase; k0 += WORLD) {
      const int k = k0 + q, tile = k;
      if (k >= in_phase) continue;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_me = min(share_me, lo + kTileN);
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      const int read_me = max(end_me - lo, kInt4Group);
      uint32_t got[WORLD][1][kInt4GroupPacks][2];
#pragma unroll
      for (int i = 0; i < WORLD; ++i)
        int4_get<TAIL>(ptr_array_at(protocol_buffers.inbox_ptr_array,
                                    protocol_buffers.inbox_ptr_array_size,
                                    (self + i) % WORLD) +
                           from_region,
                       from_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, read_me, got[i][0]);
      float sum[1][kInt4GroupPacks][kPackElems];
      dequantize_sum(got, sum);
      uint32_t payload[1][kInt4GroupPacks][2];
      quantize_group(sum[0], payload[0]);
      // Stored once, at this rank's own slot (BROADCAST): every rank reads it
      // there.
      int4_put<TAIL>(output, to_slot + int64_t{k} * stride_m, scales_offset,
                     tid % kLanes, max(end_me - lo, 0), payload[0]);
    }
  } else {
    for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_me = min(share_me, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        // Writer w's part, every lane group's summed (reduce), quantized again.
        // A recv reads at least a group, past the end when the share is empty
        // here: those values go nowhere.
        uint32_t got[kInt4GroupPacks][2];
        int4_get<TAIL>(static_cast<const char*>(inbox),
                       from_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_me - lo, kInt4Group), got);
        DTYPE parts[kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int p = 0; p < kInt4GroupPacks; ++p)
          dequantize_pack(got[p], parts[p]);
        float sum[1][kInt4GroupPacks][kPackElems];
        {
          // The writers' parts summed across the lane groups, through the
          // block's shared memory: every thread gets its lane's sum.
          __shared__ V across[WORLD][kInt4GroupPacks][kLanes];
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p)
            __builtin_memcpy(&across[tid / kLanes][p][tid % kLanes], parts[p],
                             sizeof(V));
          __syncthreads();
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p) {
            float x[kPackElems];
            V v = across[0][p][tid % kLanes];
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r) {
              v = across[r][p][tid % kLanes];
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                x[j] = x[j] + static_cast<float>(
                                  reinterpret_cast<const DTYPE*>(&v)[j]);
            }
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              sum[0][p][j] = static_cast<float>(x[j]);
          }
          __syncthreads();
        }
        uint32_t payload[1][kInt4GroupPacks][2];
        quantize_group(sum[0], payload[0]);
        // Stored once, by the lanes whose w is this rank (BROADCAST).
        int4_put<TAIL>(output, to_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, w == self ? max(end_me - lo, 0) : 0,
                       payload[0]);
      } else {
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        DTYPE got[1][kPacks][kPackElems];
        if constexpr (ZERO_COPY) {
          // A pack past the tile or the input reads the last pack of both,
          // which is the input's: those values go nowhere. Counted from `place`
          // (the tile's packs are few), so a pack's clamp is one 32-bit min.
          const int64_t place = int64_t{offset} + int64_t{self} * slice + lo;
          const int64_t left = int64_t{protocol_buffers.inputs_size_m} *
                                   protocol_buffers.inputs_size_n -
                               place;
          const int last =
              static_cast<int>((read_me < left ? int64_t{read_me} : left) /
                               kPackElems) -
              1;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = tid % kLanes + p * kLanes;
            const int64_t e = place + int64_t{n < last ? n : last} * kPackElems;
            const DTYPE* at;
            if constexpr (CONTIGUOUS) {
              at = source + e;
            } else {
              const int64_t row =
                  e < (int64_t{1} << 31)
                      ? int64_t{static_cast<uint32_t>(e) /
                                static_cast<uint32_t>(
                                    protocol_buffers.inputs_size_n)}
                      : e / protocol_buffers.inputs_size_n;
              at = source + row * protocol_buffers.inputs_stride_m +
                   (e - row * protocol_buffers.inputs_size_n) *
                       protocol_buffers.inputs_stride_n;
            }
            const W raw = *(const __attribute__((address_space(1))) W*)(at);
            __builtin_memcpy(got[0][p], &raw, sizeof(V));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        } else {
          // A pack past the tile reads the tile's last: it goes nowhere.
          const DTYPE* const from =
              reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = tid % kLanes + p * kLanes;
            const int col =
                n < read_me / kPackElems ? n : read_me / kPackElems - 1;
            uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            const W raw = *(
                const __attribute__((address_space(1)))
                W*)(reinterpret_cast<const char*>(from + from_slot * stride_n) +
                    offset);
            __builtin_memcpy(got[0][p], &raw, sizeof(V));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
        DTYPE sum[1][kPacks][kPackElems];
        {
          // The writers' parts summed across the lane groups, through the
          // block's shared memory: every thread gets its lane's sum.
          __shared__ V across[WORLD][kPacks][kLanes];
#pragma unroll
          for (int p = 0; p < kPacks; ++p)
            __builtin_memcpy(&across[tid / kLanes][p][tid % kLanes], got[0][p],
                             sizeof(V));
          __syncthreads();
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            float x[kPackElems];
            V v = across[0][p][tid % kLanes];
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r) {
              v = across[r][p][tid % kLanes];
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                x[j] = x[j] + static_cast<float>(
                                  reinterpret_cast<const DTYPE*>(&v)[j]);
            }
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              sum[0][p][j] = static_cast<DTYPE>(x[j]);
          }
          __syncthreads();
        }
        // The same sum from every lane group.
        const int cols = max(end_me - lo, 0);
        DTYPE* const to =
            reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = tid % kLanes + p * kLanes;
          if (w != self || c >= cols / kPackElems) continue;
          uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(offset));
          W raw;
          __builtin_memcpy(&raw, sum[0][p], sizeof(V));
          *(__attribute__((address_space(1)))
            W*)(reinterpret_cast<char*>(to + to_slot * stride_n) + offset) =
              raw;
        }
      }
    }
  }

  // The phase posted: the block's stores and loads landed (the inboxes are
  // uncached, so a store that landed is in memory: the post needs no release;
  // a load that landed is a read the next phase's writer may overwrite), then
  // one more to each peer's tail, a lane a peer. The next wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         self >= protocol_buffers.counters_size_peer))
      internal::check_failed();
    uint32_t* const theirs = lane_ptr_array_at<uint32_t, WORLD>(
        protocol_buffers.counters_ptr_array,
        protocol_buffers.counters_ptr_array_size, tid);
    (void)__scoped_atomic_fetch_add(
        theirs +
            static_cast<int64_t>(Counter::tail) *
                protocol_buffers.counters_stride_kind +
            int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
            int64_t{self} * protocol_buffers.counters_stride_peer,
        1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

}  // namespace internal

// A two-shot's recv_reduce_send, a phase of it: the phase's wait, then the
// block's tiles first, first + grid, ... of this rank's slice (tiles of
// them, a slice `slice` elements of the size_m x size_n input), every rank's
// part of each read, summed and the sum sent to every rank, by PROTOCOL's
// leaf, then the phase posted once. The wait advances the step.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
DINLINE void recv_reduce_send(int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int offset,
                              int count) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "a two-shot phase is simple_push's or simple_pull's (ll's and lamport's "
      "come with the one-shot's)");
  static_assert(!ZERO_COPY || PROTOCOL == Protocol::simple_push ||
                    PROTOCOL == Protocol::simple_pull,
                "ZERO_COPY is a Simple protocol's");
  static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                "a ZERO_COPY tile is read as written: exact");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_reduce_send_simple_push<
        DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
        CONTIGUOUS, TAIL, ZERO_COPY, QUANTIZE_INT4>(
        size_m, size_n, protocol_buffers, offset, count);
  else
    internal::recv_reduce_send_simple_pull<
        DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
        CONTIGUOUS, TAIL, ZERO_COPY, QUANTIZE_INT4>(
        size_m, size_n, protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
