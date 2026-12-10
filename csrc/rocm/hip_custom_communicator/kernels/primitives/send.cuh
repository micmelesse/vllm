#pragma once

// A two-shot's first step: each peer its share of the block's chunk.
// One function a protocol (namespace internal), each all of its protocol: the
// wait, where the chunk's pieces are, the pieces moved, the post. The public
// function only picks the protocol's.

#include "../common/common.cuh"
#include "../common/types.cuh"

namespace hip_custom_communicator {

namespace internal {

// A simple_push two-shot send (the reduce-scatter's): each of the phase's
// tiles, loaded from the input at slice w's place, into receiver w's inbox at
// this rank's slot, at the rows of the block's k-th tile of the phase, in the
// next step's bank; then the phase posted, one added to every peer's counters
// (their tail from this rank, COUNTERS), once, however many tiles the block
// had. A lane group a receiver, w.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool ZERO_COPY, bool QUANTIZE_INT4>
DINLINE void send_simple_push(const DTYPE* input_ptr, int64_t input_stride_m,
                              int64_t input_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int offset,
                              int count) {
  // THE RANGE'S PARTS: WORLD equal parts of whole units (a pack; an INT4
  // group), the last cut at the range's end. Part w is peer w's, `slice` long.
  constexpr int kRangeUnit =
      QUANTIZE_INT4 ? kInt4Group : traits<DTYPE, PACK_BYTES>::N;
  const int range_units =
      TAIL ? (count + kRangeUnit - 1) / kRangeUnit : count / kRangeUnit;
  [[maybe_unused]] const int slice =
      (range_units + WORLD - 1) / WORLD * kRangeUnit;
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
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
  // Rank w's share of the slices is slice long, the last one cut at the end.
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int per_phase = protocol_buffers.inbox_size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    internal::check_failed();

  // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
  // the wave's slot once a launch, then the waits'.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE, "a peer a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  if (protocol_buffers.step == 0)
    protocol_buffers.step = __scoped_atomic_load_n(
        protocol_buffers.steps_ptr +
            int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
            int64_t{wave} * protocol_buffers.steps_stride_wave,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  // The tiles' rows, in the next step's bank; the Simple step wraps plainly.
  const uint32_t next = protocol_buffers.step + 1u;
  // The block's own region (REGIONS) in it.
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(next % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;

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
      region;
  const int64_t slot = int64_t{self} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4
          ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                   protocol_buffers.inbox_size_m,
                               protocol_buffers.inbox_size_n)
          : 0;
  // ZERO_COPY: nothing is copied; the receivers read this rank's registered
  // input where it is, after the post below.
  if constexpr (ZERO_COPY) {
    (void)output;
    (void)slot;
    (void)rows_a_chunk;
    (void)stride_m;
    (void)stride_n;
    (void)share_w;
    (void)input_ptr;
  } else {
    // The phase's tiles.
    for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_w = min(share_w, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        DTYPE part[1][kInt4GroupPacks][kPackElems] = {};
        if (end_w > lo) {
          // This thread's group of the piece (kInt4GroupPacks packs), read
          // where part w lies in the tensor, row-major. A group past the part's
          // end reads the part's last; TAIL: a pack past the end reads the last
          // pack and is zero.
          static_assert(sizeof(V) == sizeof(u32x4),
                        "a pack is one 16-byte load");
          const int64_t first = int64_t{offset} + int64_t{w} * slice;
          const int g = lo / kInt4Group + tid % kLanes;
          const int groups =
              TAIL ? static_cast<int>(int4_groups(end_w)) : end_w / kInt4Group;
          const int at_group = min(g, groups - 1);
          const int last =
              TAIL ? end_w / kPackElems - 1 - at_group * kInt4GroupPacks
                   : kInt4GroupPacks - 1;
          [[maybe_unused]] uint32_t byte =
              static_cast<uint32_t>(at_group) * (kInt4Group * sizeof(DTYPE));
          asm volatile("" : "+v"(byte));
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p) {
            const int pp = p < last ? p : last;
            const DTYPE* at;
            if constexpr (CONTIGUOUS) {
              at = reinterpret_cast<const DTYPE*>(
                       reinterpret_cast<const char*>(input_ptr +
                                                     first * input_stride_n) +
                       byte) +
                   pp * kPackElems;
            } else {
              const int64_t e = first + int64_t{at_group} * kInt4Group +
                                int64_t{pp} * kPackElems;
              at = input_ptr + e * input_stride_n;
              if (input_stride_m != int64_t{size_n} * input_stride_n) {
                const int64_t r = e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
                at = input_ptr + r * input_stride_m +
                     (e - r * size_n) * input_stride_n;
              }
            }
            const u32x4 raw = *(const global_u32x4*)(at);
            __builtin_memcpy(part[0][p], &raw, sizeof(raw));
          }
          if constexpr (TAIL) {
#pragma unroll
            for (int p = 0; p < kInt4GroupPacks; ++p)
              if (p > last)
#pragma unroll
                for (int j = 0; j < kPackElems; ++j)
                  part[0][p][j] = static_cast<DTYPE>(0.0f);
          }
        }
        // Every lane quantizes (its scale's max crosses lanes), then stores its
        // group if the tile has it.
        uint32_t encoded[1][kInt4GroupPacks][2];
        quantize_group(part[0], encoded[0]);
        int4_put<TAIL>(output, slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_w - lo, 0), encoded[0]);
      } else {
        DTYPE part[1][kPacks][kPackElems] = {};
        if (end_w > lo) {
          // This thread's packs of the piece, read where part w lies in the
          // tensor, row-major. A pack past the part's end reads the part's
          // last: it goes nowhere.
          const int64_t first = int64_t{offset} + int64_t{w} * slice;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = lo / kPackElems + tid % kLanes + p * kLanes;
            const int col = n < end_w / kPackElems ? n : end_w / kPackElems - 1;
            const DTYPE* at;
            if constexpr (CONTIGUOUS) {
              uint32_t byte = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
              asm volatile("" : "+v"(byte));
              at = reinterpret_cast<const DTYPE*>(
                  reinterpret_cast<const char*>(input_ptr +
                                                first * input_stride_n) +
                  byte);
            } else {
              const int64_t e = first + int64_t{col} * kPackElems;
              at = input_ptr + e * input_stride_n;
              if (input_stride_m != int64_t{size_n} * input_stride_n) {
                const int64_t r = e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
                at = input_ptr + r * input_stride_m +
                     (e - r * size_n) * input_stride_n;
              }
            }
            const W raw = *(const __attribute__((address_space(1))) W*)(at);
            __builtin_memcpy(part[0][p], &raw, sizeof(V));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
        const int cols = max(end_w - lo, 0);
        DTYPE* const to =
            reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = tid % kLanes + p * kLanes;
          if (c >= cols / kPackElems) continue;
          uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(offset));
          W raw;
          __builtin_memcpy(&raw, part[0][p], sizeof(V));
          *(__attribute__((address_space(1)))
            W*)(reinterpret_cast<char*>(to + slot * stride_n) + offset) = raw;
        }
      }
    }
  }

  // The phase posted: the block's stores landed (the inboxes are uncached, so
  // a store that landed is in memory: the post needs no release), then one
  // more to each peer's tail, a lane a peer. The receivers' wait advances the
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

// A simple_pull two-shot send (the reduce-scatter's): each of the phase's
// tiles, loaded from the input at slice w's place, into this rank's own inbox
// at receiver w's slot, at the rows of the block's k-th tile of the phase, in
// the next step's bank; then the phase posted, once. A ZERO_COPY tile is
// already where its receiver reads it, this rank's registered input
// (recv_reduce_send), so the send loads and stores nothing and only posts: the
// input was written before the launch, so no store of the block's need land.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool ZERO_COPY, bool QUANTIZE_INT4>
DINLINE void send_simple_pull(const DTYPE* input_ptr, int64_t input_stride_m,
                              int64_t input_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int offset,
                              int count) {
  // THE RANGE'S PARTS: WORLD equal parts of whole units (a pack; an INT4
  // group), the last cut at the range's end. Part w is peer w's, `slice` long.
  constexpr int kRangeUnit =
      QUANTIZE_INT4 ? kInt4Group : traits<DTYPE, PACK_BYTES>::N;
  const int range_units =
      TAIL ? (count + kRangeUnit - 1) / kRangeUnit : count / kRangeUnit;
  [[maybe_unused]] const int slice =
      (range_units + WORLD - 1) / WORLD * kRangeUnit;
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE, "a peer a lane of the first wave");
  const int self = protocol_buffers.rank;
  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (!ZERO_COPY) {
    constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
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
                key = max(key,
                          static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                              static_cast<int>(key), 0xb1, 0xf, 0xf, false)));
                key = max(key,
                          static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                              static_cast<int>(key), 0x4e, 0xf, 0xf, false)));
              }
              const float extreme =
                  __builtin_bit_cast(float, (key >> 1) | (key << 31));

              // The group's signed extreme lands on the lowest level, so it is
              // never clipped.
              scale = static_cast<float>(static_cast<__fp16>(fminf(
                  fmaxf(extreme * (1.0f / LOWEST), -65504.0f), 65504.0f)));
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
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (self < 0 || self >= protocol_buffers.inbox_size_slot))
      internal::check_failed();
    const int w = (self + tid / kLanes) % WORLD;
    // Rank w's share of the slices is slice long, the last one cut at the end.
    const int64_t total = count;
    const int share_w = static_cast<int>(
        max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
    const int per_phase = protocol_buffers.inbox_size_m;
    // The part's pieces: kTileN elements a trip, each an inbox row.
    const int tiles = (slice + kTileN - 1) / kTileN;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
      internal::check_failed();

    // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
    // the wave's slot once a launch, then the waits'.
    const int wave = __builtin_amdgcn_readfirstlane(
        static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
         protocol_buffers.steps_size_wave != kStepWaves))
      internal::check_failed();
    if (protocol_buffers.step == 0)
      protocol_buffers.step = __scoped_atomic_load_n(
          protocol_buffers.steps_ptr +
              int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
              int64_t{wave} * protocol_buffers.steps_stride_wave,
          __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    // The tiles' rows, in the next step's bank; the Simple step wraps plainly.
    const uint32_t next = protocol_buffers.step + 1u;
    // The block's own region (REGIONS) in it.
    const int64_t region =
        int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
        static_cast<int64_t>(next % kSimpleBanks) *
            protocol_buffers.inbox_stride_bank;
    const int rows_a_chunk = protocol_buffers.inbox_size_m;
    const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                  stride_m = protocol_buffers.inbox_stride_m,
                  stride_n = protocol_buffers.inbox_stride_n;

    // This rank's own inbox: its address is scalar; at receiver w's slot.
    char* const output = static_cast<char*>(ptr_array_at(
                             protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
                         region;
    const int64_t slot = int64_t{w} * stride_slot;

    [[maybe_unused]] const int64_t scales_offset =
        QUANTIZE_INT4
            ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                     protocol_buffers.inbox_size_m,
                                 protocol_buffers.inbox_size_n)
            : 0;
    // The phase's tiles.
    for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_w = min(share_w, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        DTYPE part[1][kInt4GroupPacks][kPackElems] = {};
        if (end_w > lo) {
          // This thread's group of the piece (kInt4GroupPacks packs), read
          // where part w lies in the tensor, row-major. A group past the part's
          // end reads the part's last; TAIL: a pack past the end reads the last
          // pack and is zero.
          static_assert(sizeof(V) == sizeof(u32x4),
                        "a pack is one 16-byte load");
          const int64_t first = int64_t{offset} + int64_t{w} * slice;
          const int g = lo / kInt4Group + tid % kLanes;
          const int groups =
              TAIL ? static_cast<int>(int4_groups(end_w)) : end_w / kInt4Group;
          const int at_group = min(g, groups - 1);
          const int last =
              TAIL ? end_w / kPackElems - 1 - at_group * kInt4GroupPacks
                   : kInt4GroupPacks - 1;
          [[maybe_unused]] uint32_t byte =
              static_cast<uint32_t>(at_group) * (kInt4Group * sizeof(DTYPE));
          asm volatile("" : "+v"(byte));
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p) {
            const int pp = p < last ? p : last;
            const DTYPE* at;
            if constexpr (CONTIGUOUS) {
              at = reinterpret_cast<const DTYPE*>(
                       reinterpret_cast<const char*>(input_ptr +
                                                     first * input_stride_n) +
                       byte) +
                   pp * kPackElems;
            } else {
              const int64_t e = first + int64_t{at_group} * kInt4Group +
                                int64_t{pp} * kPackElems;
              at = input_ptr + e * input_stride_n;
              if (input_stride_m != int64_t{size_n} * input_stride_n) {
                const int64_t r = e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
                at = input_ptr + r * input_stride_m +
                     (e - r * size_n) * input_stride_n;
              }
            }
            const u32x4 raw = *(const global_u32x4*)(at);
            __builtin_memcpy(part[0][p], &raw, sizeof(raw));
          }
          if constexpr (TAIL) {
#pragma unroll
            for (int p = 0; p < kInt4GroupPacks; ++p)
              if (p > last)
#pragma unroll
                for (int j = 0; j < kPackElems; ++j)
                  part[0][p][j] = static_cast<DTYPE>(0.0f);
          }
        }
        // Every lane quantizes (its scale's max crosses lanes), then stores its
        // group if the tile has it.
        uint32_t encoded[1][kInt4GroupPacks][2];
        quantize_group(part[0], encoded[0]);
        int4_put<TAIL>(output, slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_w - lo, 0), encoded[0]);
      } else {
        DTYPE part[1][kPacks][kPackElems] = {};
        if (end_w > lo) {
          // This thread's packs of the piece, read where part w lies in the
          // tensor, row-major. A pack past the part's end reads the part's
          // last: it goes nowhere.
          const int64_t first = int64_t{offset} + int64_t{w} * slice;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = lo / kPackElems + tid % kLanes + p * kLanes;
            const int col = n < end_w / kPackElems ? n : end_w / kPackElems - 1;
            const DTYPE* at;
            if constexpr (CONTIGUOUS) {
              uint32_t byte = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
              asm volatile("" : "+v"(byte));
              at = reinterpret_cast<const DTYPE*>(
                  reinterpret_cast<const char*>(input_ptr +
                                                first * input_stride_n) +
                  byte);
            } else {
              const int64_t e = first + int64_t{col} * kPackElems;
              at = input_ptr + e * input_stride_n;
              if (input_stride_m != int64_t{size_n} * input_stride_n) {
                const int64_t r = e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
                at = input_ptr + r * input_stride_m +
                     (e - r * size_n) * input_stride_n;
              }
            }
            const W raw = *(const __attribute__((address_space(1))) W*)(at);
            __builtin_memcpy(part[0][p], &raw, sizeof(V));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
        const int cols = max(end_w - lo, 0);
        DTYPE* const to =
            reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = tid % kLanes + p * kLanes;
          if (c >= cols / kPackElems) continue;
          uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(offset));
          W raw;
          __builtin_memcpy(&raw, part[0][p], sizeof(V));
          *(__attribute__((address_space(1)))
            W*)(reinterpret_cast<char*>(to + slot * stride_n) + offset) = raw;
        }
      }
    }
  } else {
    (void)input_ptr, (void)input_stride_m, (void)input_stride_n, (void)size_m,
        (void)size_n, (void)offset;
  }

  // The phase posted: the block's stores landed (none to land with ZERO_COPY),
  // then one more to each peer's tail, a lane a peer. The readers' wait
  // advances the step.
  if constexpr (!ZERO_COPY) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         self < 0 || self >= protocol_buffers.counters_size_peer))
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

// A two-shot's send (the reduce-scatter's), a phase of it: the block's tiles
// first, first + grid, ... of the input's slices (tiles of them, a slice
// `slice` elements of the size_m x size_n input), each to its lane group's
// receiver, by PROTOCOL's leaf, then the phase posted once. The step is
// advanced by the readers' wait (recv_reduce_send's), not here.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
DINLINE void send(const DTYPE* input_ptr, int64_t input_stride_m,
                  int64_t input_stride_n, int size_m, int size_n,
                  ProtocolBuffers& protocol_buffers, int offset, int count) {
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
    internal::send_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                               WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                               ZERO_COPY, QUANTIZE_INT4>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
  else
    internal::send_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                               WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                               ZERO_COPY, QUANTIZE_INT4>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
