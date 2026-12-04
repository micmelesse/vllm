#pragma once

// send: registers into a peer's memory, by its protocol. send() picks the
// protocol's leaf (send_ll, send_lamport, send_simple_push, send_simple_pull);
// each leaf does all its protocol does (its step, where its tile goes, its
// flags, its stores), its stores in lambdas of its own.

#include "quantize.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// An LL send: the tile to each receiver, at this rank's slot of its inbox,
// at the block's own rows (a tile's TILE_M from the block's first, a flat
// walk's one; a tile a block a phase, k 0), in the bank of the tile's step: the
// next after the one the block's last tile left, read from the wave's slot
// (STEPS). Of the rows, `rows` exist, of `cols` columns.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename INPUT>
DINLINE void send_ll(const INPUT& input, ProtocolBuffers& protocol_buffers,
                     int output_rank, int output_rank_count, int rows, int cols,
                     int64_t place, int k) {
  // To one receiver: half of each line the data, half its row's step.
  const auto to = [](const INPUT& input, char* const* output_ptr_array,
                     int output_ptr_array_size, int output_rank,
                     int output_slot, int64_t output_stride_slot,
                     int64_t output_stride_m, int64_t output_stride_n,
                     int output_size_slot, int output_size_m, int output_size_n,
                     int clip_m, int clip_n, int offs_m, int offs_n,
                     int row_step,
                     Connection& connection) __attribute__((always_inline)) {
    static_assert(!ZERO_COPY,
                  "LL's data carries its flag: it is sent, never read from the "
                  "source (ZERO_COPY is simple_pull's)");
    // A block of BLOCK_Y rows of threads sends to output_rank from the row that
    // receives its copy (recv's rows): row output_rank / (WORLD / BLOCK_Y).
    if constexpr (BLOCK_Y > 1)
      if (output_rank / (WORLD / BLOCK_Y) !=
          __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)))
        return;
    // One peer for the wave: its memory's address is scalar.
    const auto* const entries =
        (decltype(+output_ptr_array[0]) const*)output_ptr_array;
    const int owner = __builtin_amdgcn_readfirstlane(output_rank);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        __builtin_amdgcn_ballot_w64(output_rank != owner) != 0)
      internal::check_failed();
    void* const output = ptr_array_at(entries, output_ptr_array_size, owner);
#if defined(__AMDGCN_WAVEFRONT_SIZE)
    static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                  "the compiler's wave is not the one handed");
#endif
    constexpr int kRows = std::extent_v<INPUT, 0>;
    constexpr int kPacks = std::extent_v<INPUT, 1>;
    constexpr int kPackElems = std::extent_v<INPUT, 2>;
    using U = std::remove_all_extents_t<INPUT>;
    constexpr bool kRaw = std::is_same_v<U, uint32_t>;
    static_assert(!kRaw || (QUANTIZE_INT4 && kPackElems == 2),
                  "uint32_t registers are an INT4 payload's words and scales");
    constexpr int kThreadsM = TILE_M / kRows;
    constexpr int kThreadsN = BLOCK_X / kThreadsM;
    static_assert(kThreadsM * kRows == TILE_M, "a tile is whole rows a thread");
    static_assert(kThreadsM * kThreadsN == BLOCK_X, "the layout is the block");
    using V = vec<U, kPackElems>;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (output_slot < 0 || output_slot >= output_size_slot))
      internal::check_failed();
    const int tid = static_cast<int>(threadIdx.x);
    const auto row_at = [&](int i) {
      return offs_m +
             (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM) * row_step;
    };
    const auto col_at = [&](int k) {
      return offs_n / kPackElems + tid % kThreadsN + k * kThreadsN;
    };
    // The tile's step (CONNECTION, types.cuh): the next after the one the
    // block's last tile left.
    static_assert(TILE_M == 1, "a connection's step is one inbox row's");
    uint32_t flags[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      uint32_t last = static_cast<uint32_t>(connection[0][0][0]);
      // Left in a vector register: a readfirstlane is convergent, so a send to
      // each rank would keep its own, the sends' stores could not share a
      // branch, and each rank's address load would wait in its own.
      flags[i] =
          row_at(i) < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
    }
    {
      static_assert(LAYOUT == Layout::tile, "LL lines sit in a tile");
      constexpr int kLines = QUANTIZE_INT4 || sizeof(V) <= kLinePayloadBytes
                                 ? 1
                                 : sizeof(V) / kLinePayloadBytes;
      static_assert(
          (QUANTIZE_INT4 ? kRaw || kPackElems == kInt4Group / kInt4GroupPacks
                         : sizeof(V) <= kLinePayloadBytes ||
                               sizeof(V) % kLinePayloadBytes == 0) &&
              kLines >= 1 && kLines <= 2 && sizeof(u32x4) == kLineBytes,
          "a pack is one or two lines, an INT4 pack a word of 8 values");
      constexpr int kLineScale = kLineBytes / kLinePayloadBytes;

      [[maybe_unused]] uint32_t payload[kRows][kPacks][2];
      if constexpr (QUANTIZE_INT4) {
#pragma unroll
        for (int i = 0; i < kRows; ++i)
#pragma unroll
          for (int k = 0; k < kPacks; ++k) {
            if constexpr (kRaw) {
              payload[i][k][0] = input[i][k][0];
              payload[i][k][1] = input[i][k][1];
            } else {
              quantize(reinterpret_cast<const U(&)[1][kPackElems]>(input[i][k]),
                       reinterpret_cast<uint32_t (&)[1][2]>(payload[i][k]));
            }
          }
      }
      const int bank_rows = output_size_m / kLlBanks;

      constexpr int64_t kElemBytes = kRaw ? 2 : int64_t{sizeof(U)};
      char* const slot =
          reinterpret_cast<char*>(output) +
          int64_t{output_slot} * output_stride_slot * kElemBytes * kLineScale;
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        if (!(kRows == 1 && kThreadsM == 1) && row_at(i) >= clip_m) continue;

        const int row =
            row_at(i) + static_cast<int>(flags[i] % kLlBanks) * bank_rows;
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
            (row >= output_size_m || flags[i] == 0))
          internal::check_failed();
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          constexpr int kElems =
              kRaw ? kInt4Group / kInt4GroupPacks : kPackElems;

          // A lane past the tile stores nothing: recv waits on the tile's lanes
          // alone, and a lane clamped onto the last pack wrote that line with
          // its own wave's flag, so a wave a step behind tore a later step's
          // line (block 256 at tile 512: a whole wave past the tile;
          // 2026-12-03).
          if (col_at(k) >= clip_n / kElems) continue;
          const int col = col_at(k);
          uint32_t words[2 * kLines] = {};
          if constexpr (QUANTIZE_INT4) {
            words[0] = payload[i][k][0];
            words[1] = payload[i][k][1];
          } else {
            __builtin_memcpy(words, input[i][k], sizeof(V));
          }

          const uint32_t half =
              static_cast<uint32_t>(output_stride_m * kElemBytes);
          uint32_t at = static_cast<uint32_t>(row) * half * kLineScale +
                        static_cast<uint32_t>(col) * uint32_t{kLineBytes};
          asm volatile("" : "+v"(at));
#pragma unroll
          for (int h = 0; h < kLines; ++h)
            __builtin_nontemporal_store(
                // The flag is in both 8-byte halves, so a reader that sees both
                // has the whole line.
                u32x4{words[2 * h], flags[i], words[2 * h + 1], flags[i]},
                (global_u32x4*)(slot + at + h * half));
        }
      }
    }
  };
  static_assert(!BROADCAST, "a broadcast is a Simple protocol's");
  const int output_slot = protocol_buffers.rank;
  int offs_m =
      static_cast<int>(blockIdx.x) * (LAYOUT == Layout::tile ? TILE_M : 1);
  char* const* const output_ptr_array = protocol_buffers.inbox_ptr_array;
  const int output_ptr_array_size = protocol_buffers.inbox_ptr_array_size;
  const int64_t output_stride_slot = protocol_buffers.inbox_stride_slot,
                output_stride_m = protocol_buffers.inbox_stride_m,
                output_stride_n = protocol_buffers.inbox_stride_n;
  // An INT4 group walk's rows are every slot's: its scales follow them all.
  constexpr bool kGroups =
      LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
  const int output_size_slot = protocol_buffers.inbox_size_slot,
            output_size_m = kGroups ? protocol_buffers.inbox_size_slot *
                                          protocol_buffers.inbox_size_m
                                    : protocol_buffers.inbox_size_m,
            output_size_n = protocol_buffers.inbox_size_n;
  // This wave's step (STEPS).
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave;
  Connection step{};
  step[0][0][0] = static_cast<int32_t>(
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM));
  Connection* const connection = &step;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k != 0) internal::check_failed();
  (void)place;
  const int clip_m = offs_m + rows, clip_n = cols, offs_n = 0, row_step = 1;
  // The ranks output_rank on, output_rank_count of them, one receiver a call.
#pragma unroll
  for (int j = 0; j < output_rank_count; ++j) {
    const int r = j == 0 ? output_rank : (output_rank + j) % WORLD;
    to(input, output_ptr_array, output_ptr_array_size, r, output_slot,
       output_stride_slot, output_stride_m, output_stride_n, output_size_slot,
       output_size_m, output_size_n, clip_m, clip_n, offs_m, offs_n, row_step,
       *connection);
  }
}

// A Lamport send: the tile to each receiver, at this rank's slot of its inbox,
// at the block's own rows (a tile's TILE_M from the block's first, a flat
// walk's one; a tile a block a phase, k 0), in the bank of the tile's step: the
// next after the one the block's last tile left, read from the wave's slot
// (STEPS). Of the rows, `rows` exist, of `cols` columns.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename INPUT>
DINLINE void send_lamport(const INPUT& input, ProtocolBuffers& protocol_buffers,
                          int output_rank, int output_rank_count, int rows,
                          int cols, int64_t place, int k) {
  // To one receiver: each pack whole, a sentinel element made 0x7fff.
  const auto to = [](const INPUT& input, char* const* output_ptr_array,
                     int output_ptr_array_size, int output_rank,
                     int output_slot, int64_t output_stride_slot,
                     int64_t output_stride_m, int64_t output_stride_n,
                     int output_size_slot, int output_size_m, int output_size_n,
                     int clip_m, int clip_n, int offs_m, int offs_n,
                     int row_step,
                     Connection& connection) __attribute__((always_inline)) {
    static_assert(
        !ZERO_COPY,
        "Lamport's data is its signal: it is sent, never read from the "
        "source (ZERO_COPY is simple_pull's)");
    // A block of BLOCK_Y rows of threads sends to output_rank from the row that
    // receives its copy (recv's rows): row output_rank / (WORLD / BLOCK_Y).
    if constexpr (BLOCK_Y > 1)
      if (output_rank / (WORLD / BLOCK_Y) !=
          __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)))
        return;
    // One peer for the wave: its memory's address is scalar.
    const auto* const entries =
        (decltype(+output_ptr_array[0]) const*)output_ptr_array;
    const int owner = __builtin_amdgcn_readfirstlane(output_rank);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        __builtin_amdgcn_ballot_w64(output_rank != owner) != 0)
      internal::check_failed();
    void* const output = ptr_array_at(entries, output_ptr_array_size, owner);
#if defined(__AMDGCN_WAVEFRONT_SIZE)
    static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                  "the compiler's wave is not the one handed");
#endif
    constexpr int kRows = std::extent_v<INPUT, 0>;
    constexpr int kPacks = std::extent_v<INPUT, 1>;
    constexpr int kPackElems = std::extent_v<INPUT, 2>;
    using U = std::remove_all_extents_t<INPUT>;
    constexpr bool kRaw = std::is_same_v<U, uint32_t>;
    static_assert(!kRaw || (QUANTIZE_INT4 && kPackElems == 2),
                  "uint32_t registers are an INT4 payload's words and scales");
    constexpr int kThreadsM = TILE_M / kRows;
    constexpr int kThreadsN = BLOCK_X / kThreadsM;
    static_assert(kThreadsM * kRows == TILE_M, "a tile is whole rows a thread");
    static_assert(kThreadsM * kThreadsN == BLOCK_X, "the layout is the block");
    using V = vec<U, kPackElems>;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (output_slot < 0 || output_slot >= output_size_slot))
      internal::check_failed();
    const int tid = static_cast<int>(threadIdx.x);
    const auto row_at = [&](int i) {
      return offs_m +
             (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM) * row_step;
    };
    const auto col_at = [&](int k) {
      return offs_n / kPackElems + tid % kThreadsN + k * kThreadsN;
    };
    // The tile's step (CONNECTION, types.cuh): the next after the one the
    // block's last tile left.
    static_assert(TILE_M == 1, "a connection's step is one inbox row's");
    uint32_t flags[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      uint32_t last = static_cast<uint32_t>(connection[0][0][0]);
      // Left in a vector register: a readfirstlane is convergent, so a send to
      // each rank would keep its own, the sends' stores could not share a
      // branch, and each rank's address load would wait in its own.
      flags[i] =
          row_at(i) < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
    }
    {
      static_assert(LAYOUT == Layout::tile, "Lamport lines sit in a tile");
      static_assert(!QUANTIZE_INT4 && sizeof(U) == 2,
                    "the sentinel is a 2-byte NaN");
      using W = raw_t<sizeof(V)>;
      constexpr int kHalves = sizeof(V) / 2;
      const int bank_rows = output_size_m / kLamportBanks;
      char* const slot =
          reinterpret_cast<char*>(output) +
          int64_t{output_slot} * output_stride_slot * int64_t{sizeof(U)};
      const uint32_t row_bytes =
          static_cast<uint32_t>(output_stride_m * int64_t{sizeof(U)});
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        if (!(kRows == 1 && kThreadsM == 1) && row_at(i) >= clip_m) continue;
        const int row =
            row_at(i) + static_cast<int>(flags[i] % kLamportBanks) * bank_rows;
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
            (row >= output_size_m || flags[i] == 0))
          internal::check_failed();
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          if (col_at(k) >= clip_n / kPackElems) continue;
          uint16_t h[kHalves];
          __builtin_memcpy(h, input[i][k], sizeof(h));
#pragma unroll
          for (int j = 0; j < kHalves; ++j)
            if (h[j] == kLamportEmpty) h[j] = 0x7fff;
          W w;
          __builtin_memcpy(&w, h, sizeof(w));
          uint32_t at = static_cast<uint32_t>(row) * row_bytes +
                        static_cast<uint32_t>(col_at(k)) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(at));
          __builtin_nontemporal_store(
              w, (__attribute__((address_space(1))) W*)(slot + at));
        }
      }
    }
  };
  static_assert(!BROADCAST, "a broadcast is a Simple protocol's");
  const int output_slot = protocol_buffers.rank;
  int offs_m =
      static_cast<int>(blockIdx.x) * (LAYOUT == Layout::tile ? TILE_M : 1);
  char* const* const output_ptr_array = protocol_buffers.inbox_ptr_array;
  const int output_ptr_array_size = protocol_buffers.inbox_ptr_array_size;
  const int64_t output_stride_slot = protocol_buffers.inbox_stride_slot,
                output_stride_m = protocol_buffers.inbox_stride_m,
                output_stride_n = protocol_buffers.inbox_stride_n;
  // An INT4 group walk's rows are every slot's: its scales follow them all.
  constexpr bool kGroups =
      LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
  const int output_size_slot = protocol_buffers.inbox_size_slot,
            output_size_m = kGroups ? protocol_buffers.inbox_size_slot *
                                          protocol_buffers.inbox_size_m
                                    : protocol_buffers.inbox_size_m,
            output_size_n = protocol_buffers.inbox_size_n;
  // This wave's step (STEPS).
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave;
  Connection step{};
  step[0][0][0] = static_cast<int32_t>(
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM));
  Connection* const connection = &step;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k != 0) internal::check_failed();
  (void)place;
  const int clip_m = offs_m + rows, clip_n = cols, offs_n = 0, row_step = 1;
  // The ranks output_rank on, output_rank_count of them, one receiver a call.
#pragma unroll
  for (int j = 0; j < output_rank_count; ++j) {
    const int r = j == 0 ? output_rank : (output_rank + j) % WORLD;
    to(input, output_ptr_array, output_ptr_array_size, r, output_slot,
       output_stride_slot, output_stride_m, output_stride_n, output_size_slot,
       output_size_m, output_size_n, clip_m, clip_n, offs_m, offs_n, row_step,
       *connection);
  }
}

// A simple_push send: the tile to each receiver, at this rank's slot of its
// inbox, at the rows of the block's k-th tile of the phase, in the next step's
// bank (sync). Of them, `rows` exist, of `cols` columns. BROADCAST: every lane
// group sends the same tile, to one rank each, and together to every rank:
// each lane's as any send.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename INPUT>
DINLINE void send_simple_push(const INPUT& input,
                              ProtocolBuffers& protocol_buffers,
                              int output_rank, int output_rank_count, int rows,
                              int cols, int64_t place, int k) {
  // The data's write, in a flat walk's layout: of the input whole (write), or
  // of a thread's several INT4 groups a group at a time (split).
  const auto write = []<typename PART>(
                         const PART& input, char* const* output_ptr_array,
                         int output_ptr_array_size, int output_rank,
                         int output_slot, int64_t output_stride_slot,
                         int64_t output_stride_m, int64_t output_stride_n,
                         int output_size_slot, int output_size_m,
                         int output_size_n, int clip_m, int clip_n, int offs_m,
                         int offs_n,
                         int row_step) __attribute__((always_inline)) {
    // One row of threads (BLOCK_Y = 1): a row split of Simple is not written
    // yet.
    static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
    const auto* const entries =
        (decltype(+output_ptr_array[0]) const*)output_ptr_array;
    const int first = __builtin_amdgcn_readfirstlane(output_rank);
    if (__builtin_amdgcn_ballot_w64(output_rank != first) == 0) {
      // One peer for the wave: its memory's address is scalar.
      void* const output = ptr_array_at(entries, output_ptr_array_size, first);
#if defined(__AMDGCN_WAVEFRONT_SIZE)
      static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                    "the compiler's wave is not the one handed");
#endif
      constexpr int kRows = std::extent_v<PART, 0>;
      constexpr int kPacks = std::extent_v<PART, 1>;
      constexpr int kPackElems = std::extent_v<PART, 2>;
      using U = std::remove_all_extents_t<PART>;
      constexpr bool kRaw = std::is_same_v<U, uint32_t>;
      static_assert(
          !kRaw || (QUANTIZE_INT4 && kPackElems == 2),
          "uint32_t registers are an INT4 payload's words and scales");
      constexpr int kThreadsM = TILE_M / kRows;
      constexpr int kThreadsN = BLOCK_X / kThreadsM;
      static_assert(kThreadsM * kRows == TILE_M,
                    "a tile is whole rows a thread");
      static_assert(kThreadsM * kThreadsN == BLOCK_X,
                    "the layout is the block");
      using V = vec<U, kPackElems>;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_slot < 0 || output_slot >= output_size_slot))
        internal::check_failed();
      const int tid = static_cast<int>(threadIdx.x);
      [[maybe_unused]] const auto element_at = [](auto* ptr, int64_t stride_m,
                                                  int64_t stride_n, int64_t e,
                                                  int n) {
        if (stride_m == int64_t{n} * stride_n) return ptr + e * stride_n;
        const int64_t row =
            e < (int64_t{1} << 31)
                ? int64_t{static_cast<uint32_t>(e) / static_cast<uint32_t>(n)}
                : e / n;
        return ptr + row * stride_m + (e - row * n) * stride_n;
      };
      constexpr bool kGroup =
          LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
      constexpr bool kRun =
          LAYOUT == Layout::run || LAYOUT == Layout::group_run;
      if constexpr (LAYOUT != Layout::tile && !kGroup) {
        static_assert(!QUANTIZE_INT4 && kRows == 1,
                      "the flat walk writes one exact copy a row of threads");

        constexpr int kLanes = BLOCK_X / WORLD;
        static_assert(kLanes * WORLD == BLOCK_X,
                      "a block is a group of threads a rank");
        U* const to =
            reinterpret_cast<U*>(output) + int64_t{offs_m} * output_stride_m;
        const int64_t first = int64_t{output_slot} * output_stride_slot;
        U* const run = to + first * output_stride_n;
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          const int c = offs_n / kPackElems + tid % kLanes + k * kLanes;
          if (c >= clip_n / kPackElems) continue;
          V* p;
          if constexpr (kRun) {
            uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            p = reinterpret_cast<V*>(reinterpret_cast<char*>(run) + offset);
          } else {
            p = reinterpret_cast<V*>(
                element_at(to, output_stride_m, output_stride_n,
                           first + int64_t{c} * kPackElems, output_size_n));
          }
          V v;
          __builtin_memcpy(&v, input[0][k], sizeof(v));
          {
            using W = std::conditional_t<
                sizeof(V) == 16, u32x4,
                std::conditional_t<
                    sizeof(V) == 8, u32x2,
                    std::conditional_t<sizeof(V) == 4, uint32_t, uint16_t>>>;
            W raw;
            __builtin_memcpy(&raw, &v, sizeof(V));
            *(__attribute__((address_space(1))) W*)(p) = raw;
          }
        }
      } else if constexpr (kGroup) {
        static_assert(
            kRows == 1 && kPacks == kInt4GroupPacks,
            "a group a thread here: several are load's, recv's, store's "
            "and send's loop");
        const int g = offs_n / kInt4Group + tid % kThreadsN;
        if constexpr (!QUANTIZE_INT4) {
          if constexpr (TAIL) {
            if (g >= int4_groups(clip_n)) return;
            U* const to = reinterpret_cast<U*>(output) +
                          int64_t{offs_m} * output_stride_m;
            const int64_t first = int64_t{output_slot} * output_stride_slot;

            [[maybe_unused]] V* group = nullptr;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * output_stride_n) +
                  offset);
            }
            const auto pack_at = [&](int k) -> V* {
              if constexpr (kRun)
                return group + k;
              else
                return reinterpret_cast<V*>(element_at(
                    to, output_stride_m, output_stride_n,
                    first + int64_t{g} * kInt4Group + int64_t{k} * kPackElems,
                    output_size_n));
            };
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              if (g * kInt4GroupPacks + k >= clip_n / kPackElems) continue;
              u32x4 raw;
              __builtin_memcpy(&raw, input[0][k], sizeof(raw));
              *(global_u32x4*)(pack_at(k)) = raw;
            }
          } else {
            if (g >= clip_n / kInt4Group) return;
            U* const to = reinterpret_cast<U*>(output) +
                          int64_t{offs_m} * output_stride_m;
            const int64_t first = int64_t{output_slot} * output_stride_slot;
            V* group;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * output_stride_n) +
                  offset);
            } else
              group = reinterpret_cast<V*>(
                  element_at(to, output_stride_m, output_stride_n,
                             first + int64_t{g} * kInt4Group, output_size_n));
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              u32x4 raw;
              __builtin_memcpy(&raw, input[0][k], sizeof(raw));
              *(global_u32x4*)(group + k) = raw;
            }
          }
        } else {
          static_assert(kRun, "an INT4 payload is dense");
          uint32_t encoded[kInt4GroupPacks][2];
          if constexpr (kRaw) {
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              encoded[k][0] = input[0][k][0];
              encoded[k][1] = input[0][k][1];
            }
          } else {
            quantize(input[0], encoded);
          }
          if (g < (TAIL ? static_cast<int>(int4_groups(clip_n))
                        : clip_n / kInt4Group)) {
            const int64_t slot = int64_t{output_slot} * output_stride_slot +
                                 int64_t{offs_m} * output_stride_m;
            uint8_t* const values =
                reinterpret_cast<uint8_t*>(output) + slot / 2;
            __fp16* const scales =
                reinterpret_cast<__fp16*>(
                    reinterpret_cast<uint8_t*>(output) +
                    int4_scales_offset(output_size_m, output_size_n)) +
                slot / kInt4Group;
            uint32_t value_at = static_cast<uint32_t>(g) * 16;
            uint32_t scale_at = static_cast<uint32_t>(g) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));

            const int words_in =
                clip_n / (kInt4Group / kInt4GroupPacks) - g * kInt4GroupPacks;
            if (!TAIL || words_in >= kInt4GroupPacks) {
              *(global_u32x4*)(values + value_at) = u32x4{
                  encoded[0][0], encoded[1][0], encoded[2][0], encoded[3][0]};
            } else {
#pragma unroll
              for (int k = 0; k < kInt4GroupPacks; ++k)
                if (k < words_in)
                  *(global_u32*)(values + value_at + k * kInt4WordBytes) =
                      encoded[k][0];
            }
            *(global_f16*)(reinterpret_cast<char*>(scales) + scale_at) =
                __builtin_bit_cast(__fp16,
                                   static_cast<uint16_t>(encoded[0][1]));
          }
        }
      }
    } else {
      // A peer a lane.
      void* const output = lane_ptr_array_at<void, WORLD>(
          entries, output_ptr_array_size, output_rank);
#if defined(__AMDGCN_WAVEFRONT_SIZE)
      static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                    "the compiler's wave is not the one handed");
#endif
      constexpr int kRows = std::extent_v<PART, 0>;
      constexpr int kPacks = std::extent_v<PART, 1>;
      constexpr int kPackElems = std::extent_v<PART, 2>;
      using U = std::remove_all_extents_t<PART>;
      constexpr bool kRaw = std::is_same_v<U, uint32_t>;
      static_assert(
          !kRaw || (QUANTIZE_INT4 && kPackElems == 2),
          "uint32_t registers are an INT4 payload's words and scales");
      constexpr int kThreadsM = TILE_M / kRows;
      constexpr int kThreadsN = BLOCK_X / kThreadsM;
      static_assert(kThreadsM * kRows == TILE_M,
                    "a tile is whole rows a thread");
      static_assert(kThreadsM * kThreadsN == BLOCK_X,
                    "the layout is the block");
      using V = vec<U, kPackElems>;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_slot < 0 || output_slot >= output_size_slot))
        internal::check_failed();
      const int tid = static_cast<int>(threadIdx.x);
      [[maybe_unused]] const auto element_at = [](auto* ptr, int64_t stride_m,
                                                  int64_t stride_n, int64_t e,
                                                  int n) {
        if (stride_m == int64_t{n} * stride_n) return ptr + e * stride_n;
        const int64_t row =
            e < (int64_t{1} << 31)
                ? int64_t{static_cast<uint32_t>(e) / static_cast<uint32_t>(n)}
                : e / n;
        return ptr + row * stride_m + (e - row * n) * stride_n;
      };
      constexpr bool kGroup =
          LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
      constexpr bool kRun =
          LAYOUT == Layout::run || LAYOUT == Layout::group_run;
      if constexpr (LAYOUT != Layout::tile && !kGroup) {
        static_assert(!QUANTIZE_INT4 && kRows == 1,
                      "the flat walk writes one exact copy a row of threads");

        constexpr int kLanes = BLOCK_X / WORLD;
        static_assert(kLanes * WORLD == BLOCK_X,
                      "a block is a group of threads a rank");
        U* const to =
            reinterpret_cast<U*>(output) + int64_t{offs_m} * output_stride_m;
        const int64_t first = int64_t{output_slot} * output_stride_slot;
        U* const run = to + first * output_stride_n;
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          const int c = offs_n / kPackElems + tid % kLanes + k * kLanes;
          if (c >= clip_n / kPackElems) continue;
          V* p;
          if constexpr (kRun) {
            uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            p = reinterpret_cast<V*>(reinterpret_cast<char*>(run) + offset);
          } else {
            p = reinterpret_cast<V*>(
                element_at(to, output_stride_m, output_stride_n,
                           first + int64_t{c} * kPackElems, output_size_n));
          }
          V v;
          __builtin_memcpy(&v, input[0][k], sizeof(v));
          {
            using W = std::conditional_t<
                sizeof(V) == 16, u32x4,
                std::conditional_t<
                    sizeof(V) == 8, u32x2,
                    std::conditional_t<sizeof(V) == 4, uint32_t, uint16_t>>>;
            W raw;
            __builtin_memcpy(&raw, &v, sizeof(V));
            *(__attribute__((address_space(1))) W*)(p) = raw;
          }
        }
      } else if constexpr (kGroup) {
        static_assert(
            kRows == 1 && kPacks == kInt4GroupPacks,
            "a group a thread here: several are load's, recv's, store's "
            "and send's loop");
        const int g = offs_n / kInt4Group + tid % kThreadsN;
        if constexpr (!QUANTIZE_INT4) {
          if constexpr (TAIL) {
            if (g >= int4_groups(clip_n)) return;
            U* const to = reinterpret_cast<U*>(output) +
                          int64_t{offs_m} * output_stride_m;
            const int64_t first = int64_t{output_slot} * output_stride_slot;

            [[maybe_unused]] V* group = nullptr;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * output_stride_n) +
                  offset);
            }
            const auto pack_at = [&](int k) -> V* {
              if constexpr (kRun)
                return group + k;
              else
                return reinterpret_cast<V*>(element_at(
                    to, output_stride_m, output_stride_n,
                    first + int64_t{g} * kInt4Group + int64_t{k} * kPackElems,
                    output_size_n));
            };
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              if (g * kInt4GroupPacks + k >= clip_n / kPackElems) continue;
              u32x4 raw;
              __builtin_memcpy(&raw, input[0][k], sizeof(raw));
              *(global_u32x4*)(pack_at(k)) = raw;
            }
          } else {
            if (g >= clip_n / kInt4Group) return;
            U* const to = reinterpret_cast<U*>(output) +
                          int64_t{offs_m} * output_stride_m;
            const int64_t first = int64_t{output_slot} * output_stride_slot;
            V* group;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * output_stride_n) +
                  offset);
            } else
              group = reinterpret_cast<V*>(
                  element_at(to, output_stride_m, output_stride_n,
                             first + int64_t{g} * kInt4Group, output_size_n));
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              u32x4 raw;
              __builtin_memcpy(&raw, input[0][k], sizeof(raw));
              *(global_u32x4*)(group + k) = raw;
            }
          }
        } else {
          static_assert(kRun, "an INT4 payload is dense");
          uint32_t encoded[kInt4GroupPacks][2];
          if constexpr (kRaw) {
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              encoded[k][0] = input[0][k][0];
              encoded[k][1] = input[0][k][1];
            }
          } else {
            quantize(input[0], encoded);
          }
          if (g < (TAIL ? static_cast<int>(int4_groups(clip_n))
                        : clip_n / kInt4Group)) {
            const int64_t slot = int64_t{output_slot} * output_stride_slot +
                                 int64_t{offs_m} * output_stride_m;
            uint8_t* const values =
                reinterpret_cast<uint8_t*>(output) + slot / 2;
            __fp16* const scales =
                reinterpret_cast<__fp16*>(
                    reinterpret_cast<uint8_t*>(output) +
                    int4_scales_offset(output_size_m, output_size_n)) +
                slot / kInt4Group;
            uint32_t value_at = static_cast<uint32_t>(g) * 16;
            uint32_t scale_at = static_cast<uint32_t>(g) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));

            const int words_in =
                clip_n / (kInt4Group / kInt4GroupPacks) - g * kInt4GroupPacks;
            if (!TAIL || words_in >= kInt4GroupPacks) {
              *(global_u32x4*)(values + value_at) = u32x4{
                  encoded[0][0], encoded[1][0], encoded[2][0], encoded[3][0]};
            } else {
#pragma unroll
              for (int k = 0; k < kInt4GroupPacks; ++k)
                if (k < words_in)
                  *(global_u32*)(values + value_at + k * kInt4WordBytes) =
                      encoded[k][0];
            }
            *(global_f16*)(reinterpret_cast<char*>(scales) + scale_at) =
                __builtin_bit_cast(__fp16,
                                   static_cast<uint16_t>(encoded[0][1]));
          }
        }
      }
    }
  };
  const auto split = []<typename PART>(
                         const PART& input, char* const* output_ptr_array,
                         int output_ptr_array_size, int output_rank,
                         int output_slot, int64_t output_stride_slot,
                         int64_t output_stride_m, int64_t output_stride_n,
                         int output_size_slot, int output_size_m,
                         int output_size_n, int clip_m, int clip_n, int offs_m,
                         int offs_n,
                         int row_step) __attribute__((always_inline)) {
    // One row of threads (BLOCK_Y = 1): a row split of Simple is not written
    // yet.
    static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
    constexpr int kPacks = std::extent_v<PART, 1>;
    static_assert(std::extent_v<PART, 0> == 1 && kPacks % kInt4GroupPacks == 0,
                  "a thread holds whole groups");
    constexpr int kPackElems = std::extent_v<PART, 2>;
    using U = std::remove_all_extents_t<PART>;
#pragma unroll
    for (int jg = 0; jg < kPacks / kInt4GroupPacks; ++jg) {
      U group[1][kInt4GroupPacks][kPackElems];
#pragma unroll
      for (int k = 0; k < kInt4GroupPacks; ++k)
#pragma unroll
        for (int j = 0; j < kPackElems; ++j)
          group[0][k][j] = input[0][jg * kInt4GroupPacks + k][j];
      decltype(write)()(
          group, output_ptr_array, output_ptr_array_size, output_rank,
          output_slot, output_stride_slot, output_stride_m, output_stride_n,
          output_size_slot, output_size_m, output_size_n, clip_m, clip_n,
          offs_m, offs_n + jg * (BLOCK_X / TILE_M) * kInt4Group, row_step);
    }
  };
  constexpr bool kSplit =
      (LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat) &&
      std::extent_v<INPUT, 1> != kInt4GroupPacks;
  using Write = std::conditional_t<kSplit, decltype(split), decltype(write)>;
  // To one receiver: the data into its inbox, at this rank's slot; sync then
  // posts the round (its tail, COUNTERS).
  const auto to = [](const INPUT& input, char* const* output_ptr_array,
                     int output_ptr_array_size, int output_rank,
                     int output_slot, int64_t output_stride_slot,
                     int64_t output_stride_m, int64_t output_stride_n,
                     int output_size_slot, int output_size_m, int output_size_n,
                     int clip_m, int clip_n, int offs_m, int offs_n,
                     int row_step) __attribute__((always_inline)) {
    static_assert(
        !ZERO_COPY,
        "simple_push stores into the receiver's memory: the source "
        "is not where its receiver reads (ZERO_COPY is simple_pull's)");
    if constexpr (LAYOUT != Layout::tile) {
      // A flat walk: a peer a lane group, this lane's output_rank its group's
      // receiver; this rank is output_slot.
      static_assert(LAYOUT == Layout::run || LAYOUT == Layout::flat ||
                        LAYOUT == Layout::group_run ||
                        LAYOUT == Layout::group_flat,
                    "a flat walk: run or flat, or their INT4 groups");
      static_assert(BLOCK_Y == 1, "a flat walk is one row of threads");
      constexpr int kLanes = BLOCK_X / WORLD;
      static_assert(kLanes * WORLD == BLOCK_X,
                    "a block is a group of threads a rank");
      // The data into the receiver's inbox, at this rank's slot.
      Write()(input, output_ptr_array, output_ptr_array_size, output_rank,
              output_slot, output_stride_slot, output_stride_m, output_stride_n,
              output_size_slot, output_size_m, output_size_n, clip_m, clip_n,
              offs_m, offs_n, row_step);
    } else {
      static_assert(LAYOUT == Layout::tile && !QUANTIZE_INT4 && TILE_M == 1 &&
                        BLOCK_Y == 1,
                    "a simple_push send is an exact tile of one row, from one "
                    "row of threads");
      static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
      const auto* const entries =
          (decltype(+output_ptr_array[0]) const*)output_ptr_array;
      const int owner = __builtin_amdgcn_readfirstlane(output_rank);
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          __builtin_amdgcn_ballot_w64(output_rank != owner) != 0)
        internal::check_failed();
      void* const output = ptr_array_at(entries, output_ptr_array_size, owner);
#if defined(__AMDGCN_WAVEFRONT_SIZE)
      static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                    "the compiler's wave is not the one handed");
#endif
      constexpr int kRows = std::extent_v<INPUT, 0>;
      constexpr int kPacks = std::extent_v<INPUT, 1>;
      constexpr int kPackElems = std::extent_v<INPUT, 2>;
      using U = std::remove_all_extents_t<INPUT>;
      constexpr int kThreadsM = TILE_M / kRows;
      constexpr int kThreadsN = BLOCK_X / kThreadsM;
      static_assert(kThreadsM * kRows == TILE_M,
                    "a tile is whole rows a thread");
      static_assert(kThreadsM * kThreadsN == BLOCK_X,
                    "the layout is the block");
      using V = vec<U, kPackElems>;
      using W = raw_t<sizeof(V)>;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_slot < 0 || output_slot >= output_size_slot))
        internal::check_failed();
      const int tid = static_cast<int>(threadIdx.x);
      const auto row_at = [&](int i) {
        return offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM) *
                            row_step;
      };
      const auto col_at = [&](int k) {
        return offs_n / kPackElems + tid % kThreadsN + k * kThreadsN;
      };
      char* const slot =
          reinterpret_cast<char*>(output) +
          int64_t{output_slot} * output_stride_slot * int64_t{sizeof(U)};
      const uint32_t row_bytes =
          static_cast<uint32_t>(output_stride_m * int64_t{sizeof(U)});
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        if (!(kRows == 1 && kThreadsM == 1) && row_at(i) >= clip_m) continue;
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG && row_at(i) >= output_size_m)
          internal::check_failed();
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          if (col_at(k) >= clip_n / kPackElems) continue;
          W w;
          __builtin_memcpy(&w, input[i][k], sizeof(w));
          uint32_t at = static_cast<uint32_t>(row_at(i)) * row_bytes +
                        static_cast<uint32_t>(col_at(k)) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(at));
          *(__attribute__((address_space(1))) W*)(slot + at) = w;
        }
      }
    }
  };
  const int output_slot = protocol_buffers.rank;
  int offs_m =
      static_cast<int>(blockIdx.x) * (LAYOUT == Layout::tile ? TILE_M : 1);
  char* const* const output_ptr_array = protocol_buffers.inbox_ptr_array;
  const int output_ptr_array_size = protocol_buffers.inbox_ptr_array_size;
  const int64_t output_stride_slot = protocol_buffers.inbox_stride_slot,
                output_stride_m = protocol_buffers.inbox_stride_m,
                output_stride_n = protocol_buffers.inbox_stride_n;
  // An INT4 group walk's rows are every slot's: its scales follow them all.
  constexpr bool kGroups =
      LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
  const int output_size_slot = protocol_buffers.inbox_size_slot,
            output_size_m = kGroups ? protocol_buffers.inbox_size_slot *
                                          protocol_buffers.inbox_size_m
                                    : protocol_buffers.inbox_size_m,
            output_size_n = protocol_buffers.inbox_size_n;
  // This wave's step (STEPS).
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave;
  Connection step{};
  // The phase's step (ProtocolBuffers' step): read from the wave's slot once
  // a launch, then sync's.
  if (protocol_buffers.step == 0)
    protocol_buffers.step = __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED,
                                                   __MEMORY_SCOPE_SYSTEM);
  step[0][0][0] = static_cast<int32_t>(protocol_buffers.step);
  {
    // The tile's rows, in the next step's bank (sync); the Simple step wraps
    // plainly (sync, post-add).
    const uint32_t last = static_cast<uint32_t>(step[0][0][0]);
    const uint32_t next = last + 1u;
    const int bank_rows = protocol_buffers.inbox_size_m / kSimpleBanks;
    const int tile_rows = LAYOUT == Layout::tile ? TILE_M : 1;
    const int rows_a_block = protocol_buffers.rows_a_block;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        ((k + 1) * tile_rows > rows_a_block ||
         rows_a_block * static_cast<int>(gridDim.x) > bank_rows))
      internal::check_failed();
    offs_m = static_cast<int>(next % kSimpleBanks) * bank_rows +
             static_cast<int>(blockIdx.x) * rows_a_block + k * tile_rows;
  }
  (void)place;
  const int clip_m = offs_m + rows, clip_n = cols, offs_n = 0, row_step = 1;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && BROADCAST && output_rank_count != 1)
    internal::check_failed();
  // The ranks output_rank on, output_rank_count of them, one receiver a call.
#pragma unroll
  for (int j = 0; j < output_rank_count; ++j) {
    const int r = j == 0 ? output_rank : (output_rank + j) % WORLD;
    to(input, output_ptr_array, output_ptr_array_size, r, output_slot,
       output_stride_slot, output_stride_m, output_stride_n, output_size_slot,
       output_size_m, output_size_n, clip_m, clip_n, offs_m, offs_n, row_step);
  }
}

// A simple_pull send: the tile into this rank's own inbox, at each receiver's
// slot, at the rows of the block's k-th tile of the phase, in the next step's
// bank (sync). Of them, `rows` exist, of `cols` columns. A ZERO_COPY send
// writes nothing, so no slot or step names it: `place` is where its receivers
// read it (recv). simple_pull waits on and posts to every receiver at once, so
// its helper takes the set. BROADCAST: every lane group sends the same tile, to
// one rank each, and together to every rank; simple_pull stores it once, from
// the lanes whose receiver is this rank, at this rank's own slot, where every
// reader's BROADCAST recv reads it; the other lanes' share is that store.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename INPUT>
DINLINE void send_simple_pull(const INPUT& input,
                              ProtocolBuffers& protocol_buffers,
                              int output_rank, int output_rank_count, int rows,
                              int cols, int64_t place, int k) {
  // The data's write, in a flat walk's layout: of the input whole (write), or
  // of a thread's several INT4 groups a group at a time (split).
  const auto write = []<typename PART>(
                         const PART& input, char* const* output_ptr_array,
                         int output_ptr_array_size, int output_rank,
                         int output_slot, int64_t output_stride_slot,
                         int64_t output_stride_m, int64_t output_stride_n,
                         int output_size_slot, int output_size_m,
                         int output_size_n, int clip_m, int clip_n, int offs_m,
                         int offs_n,
                         int row_step) __attribute__((always_inline)) {
    // One row of threads (BLOCK_Y = 1): a row split of Simple is not written
    // yet.
    static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
    const auto* const entries =
        (decltype(+output_ptr_array[0]) const*)output_ptr_array;
    const int first = __builtin_amdgcn_readfirstlane(output_rank);
    if (__builtin_amdgcn_ballot_w64(output_rank != first) == 0) {
      // One peer for the wave: its memory's address is scalar.
      void* const output = ptr_array_at(entries, output_ptr_array_size, first);
#if defined(__AMDGCN_WAVEFRONT_SIZE)
      static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                    "the compiler's wave is not the one handed");
#endif
      constexpr int kRows = std::extent_v<PART, 0>;
      constexpr int kPacks = std::extent_v<PART, 1>;
      constexpr int kPackElems = std::extent_v<PART, 2>;
      using U = std::remove_all_extents_t<PART>;
      constexpr bool kRaw = std::is_same_v<U, uint32_t>;
      static_assert(
          !kRaw || (QUANTIZE_INT4 && kPackElems == 2),
          "uint32_t registers are an INT4 payload's words and scales");
      constexpr int kThreadsM = TILE_M / kRows;
      constexpr int kThreadsN = BLOCK_X / kThreadsM;
      static_assert(kThreadsM * kRows == TILE_M,
                    "a tile is whole rows a thread");
      static_assert(kThreadsM * kThreadsN == BLOCK_X,
                    "the layout is the block");
      using V = vec<U, kPackElems>;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_slot < 0 || output_slot >= output_size_slot))
        internal::check_failed();
      const int tid = static_cast<int>(threadIdx.x);
      [[maybe_unused]] const auto element_at = [](auto* ptr, int64_t stride_m,
                                                  int64_t stride_n, int64_t e,
                                                  int n) {
        if (stride_m == int64_t{n} * stride_n) return ptr + e * stride_n;
        const int64_t row =
            e < (int64_t{1} << 31)
                ? int64_t{static_cast<uint32_t>(e) / static_cast<uint32_t>(n)}
                : e / n;
        return ptr + row * stride_m + (e - row * n) * stride_n;
      };
      constexpr bool kGroup =
          LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
      constexpr bool kRun =
          LAYOUT == Layout::run || LAYOUT == Layout::group_run;
      if constexpr (LAYOUT != Layout::tile && !kGroup) {
        static_assert(!QUANTIZE_INT4 && kRows == 1,
                      "the flat walk writes one exact copy a row of threads");

        constexpr int kLanes = BLOCK_X / WORLD;
        static_assert(kLanes * WORLD == BLOCK_X,
                      "a block is a group of threads a rank");
        U* const to =
            reinterpret_cast<U*>(output) + int64_t{offs_m} * output_stride_m;
        const int64_t first = int64_t{output_slot} * output_stride_slot;
        U* const run = to + first * output_stride_n;
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          const int c = offs_n / kPackElems + tid % kLanes + k * kLanes;
          if (c >= clip_n / kPackElems) continue;
          V* p;
          if constexpr (kRun) {
            uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            p = reinterpret_cast<V*>(reinterpret_cast<char*>(run) + offset);
          } else {
            p = reinterpret_cast<V*>(
                element_at(to, output_stride_m, output_stride_n,
                           first + int64_t{c} * kPackElems, output_size_n));
          }
          V v;
          __builtin_memcpy(&v, input[0][k], sizeof(v));
          {
            using W = std::conditional_t<
                sizeof(V) == 16, u32x4,
                std::conditional_t<
                    sizeof(V) == 8, u32x2,
                    std::conditional_t<sizeof(V) == 4, uint32_t, uint16_t>>>;
            W raw;
            __builtin_memcpy(&raw, &v, sizeof(V));
            *(__attribute__((address_space(1))) W*)(p) = raw;
          }
        }
      } else if constexpr (kGroup) {
        static_assert(
            kRows == 1 && kPacks == kInt4GroupPacks,
            "a group a thread here: several are load's, recv's, store's "
            "and send's loop");
        const int g = offs_n / kInt4Group + tid % kThreadsN;
        if constexpr (!QUANTIZE_INT4) {
          if constexpr (TAIL) {
            if (g >= int4_groups(clip_n)) return;
            U* const to = reinterpret_cast<U*>(output) +
                          int64_t{offs_m} * output_stride_m;
            const int64_t first = int64_t{output_slot} * output_stride_slot;

            [[maybe_unused]] V* group = nullptr;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * output_stride_n) +
                  offset);
            }
            const auto pack_at = [&](int k) -> V* {
              if constexpr (kRun)
                return group + k;
              else
                return reinterpret_cast<V*>(element_at(
                    to, output_stride_m, output_stride_n,
                    first + int64_t{g} * kInt4Group + int64_t{k} * kPackElems,
                    output_size_n));
            };
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              if (g * kInt4GroupPacks + k >= clip_n / kPackElems) continue;
              u32x4 raw;
              __builtin_memcpy(&raw, input[0][k], sizeof(raw));
              *(global_u32x4*)(pack_at(k)) = raw;
            }
          } else {
            if (g >= clip_n / kInt4Group) return;
            U* const to = reinterpret_cast<U*>(output) +
                          int64_t{offs_m} * output_stride_m;
            const int64_t first = int64_t{output_slot} * output_stride_slot;
            V* group;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * output_stride_n) +
                  offset);
            } else
              group = reinterpret_cast<V*>(
                  element_at(to, output_stride_m, output_stride_n,
                             first + int64_t{g} * kInt4Group, output_size_n));
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              u32x4 raw;
              __builtin_memcpy(&raw, input[0][k], sizeof(raw));
              *(global_u32x4*)(group + k) = raw;
            }
          }
        } else {
          static_assert(kRun, "an INT4 payload is dense");
          uint32_t encoded[kInt4GroupPacks][2];
          if constexpr (kRaw) {
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              encoded[k][0] = input[0][k][0];
              encoded[k][1] = input[0][k][1];
            }
          } else {
            quantize(input[0], encoded);
          }
          if (g < (TAIL ? static_cast<int>(int4_groups(clip_n))
                        : clip_n / kInt4Group)) {
            const int64_t slot = int64_t{output_slot} * output_stride_slot +
                                 int64_t{offs_m} * output_stride_m;
            uint8_t* const values =
                reinterpret_cast<uint8_t*>(output) + slot / 2;
            __fp16* const scales =
                reinterpret_cast<__fp16*>(
                    reinterpret_cast<uint8_t*>(output) +
                    int4_scales_offset(output_size_m, output_size_n)) +
                slot / kInt4Group;
            uint32_t value_at = static_cast<uint32_t>(g) * 16;
            uint32_t scale_at = static_cast<uint32_t>(g) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));

            const int words_in =
                clip_n / (kInt4Group / kInt4GroupPacks) - g * kInt4GroupPacks;
            if (!TAIL || words_in >= kInt4GroupPacks) {
              *(global_u32x4*)(values + value_at) = u32x4{
                  encoded[0][0], encoded[1][0], encoded[2][0], encoded[3][0]};
            } else {
#pragma unroll
              for (int k = 0; k < kInt4GroupPacks; ++k)
                if (k < words_in)
                  *(global_u32*)(values + value_at + k * kInt4WordBytes) =
                      encoded[k][0];
            }
            *(global_f16*)(reinterpret_cast<char*>(scales) + scale_at) =
                __builtin_bit_cast(__fp16,
                                   static_cast<uint16_t>(encoded[0][1]));
          }
        }
      }
    } else {
      // A peer a lane.
      void* const output = lane_ptr_array_at<void, WORLD>(
          entries, output_ptr_array_size, output_rank);
#if defined(__AMDGCN_WAVEFRONT_SIZE)
      static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                    "the compiler's wave is not the one handed");
#endif
      constexpr int kRows = std::extent_v<PART, 0>;
      constexpr int kPacks = std::extent_v<PART, 1>;
      constexpr int kPackElems = std::extent_v<PART, 2>;
      using U = std::remove_all_extents_t<PART>;
      constexpr bool kRaw = std::is_same_v<U, uint32_t>;
      static_assert(
          !kRaw || (QUANTIZE_INT4 && kPackElems == 2),
          "uint32_t registers are an INT4 payload's words and scales");
      constexpr int kThreadsM = TILE_M / kRows;
      constexpr int kThreadsN = BLOCK_X / kThreadsM;
      static_assert(kThreadsM * kRows == TILE_M,
                    "a tile is whole rows a thread");
      static_assert(kThreadsM * kThreadsN == BLOCK_X,
                    "the layout is the block");
      using V = vec<U, kPackElems>;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_slot < 0 || output_slot >= output_size_slot))
        internal::check_failed();
      const int tid = static_cast<int>(threadIdx.x);
      [[maybe_unused]] const auto element_at = [](auto* ptr, int64_t stride_m,
                                                  int64_t stride_n, int64_t e,
                                                  int n) {
        if (stride_m == int64_t{n} * stride_n) return ptr + e * stride_n;
        const int64_t row =
            e < (int64_t{1} << 31)
                ? int64_t{static_cast<uint32_t>(e) / static_cast<uint32_t>(n)}
                : e / n;
        return ptr + row * stride_m + (e - row * n) * stride_n;
      };
      constexpr bool kGroup =
          LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
      constexpr bool kRun =
          LAYOUT == Layout::run || LAYOUT == Layout::group_run;
      if constexpr (LAYOUT != Layout::tile && !kGroup) {
        static_assert(!QUANTIZE_INT4 && kRows == 1,
                      "the flat walk writes one exact copy a row of threads");

        constexpr int kLanes = BLOCK_X / WORLD;
        static_assert(kLanes * WORLD == BLOCK_X,
                      "a block is a group of threads a rank");
        U* const to =
            reinterpret_cast<U*>(output) + int64_t{offs_m} * output_stride_m;
        const int64_t first = int64_t{output_slot} * output_stride_slot;
        U* const run = to + first * output_stride_n;
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          const int c = offs_n / kPackElems + tid % kLanes + k * kLanes;
          if (c >= clip_n / kPackElems) continue;
          V* p;
          if constexpr (kRun) {
            uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            p = reinterpret_cast<V*>(reinterpret_cast<char*>(run) + offset);
          } else {
            p = reinterpret_cast<V*>(
                element_at(to, output_stride_m, output_stride_n,
                           first + int64_t{c} * kPackElems, output_size_n));
          }
          V v;
          __builtin_memcpy(&v, input[0][k], sizeof(v));
          {
            using W = std::conditional_t<
                sizeof(V) == 16, u32x4,
                std::conditional_t<
                    sizeof(V) == 8, u32x2,
                    std::conditional_t<sizeof(V) == 4, uint32_t, uint16_t>>>;
            W raw;
            __builtin_memcpy(&raw, &v, sizeof(V));
            *(__attribute__((address_space(1))) W*)(p) = raw;
          }
        }
      } else if constexpr (kGroup) {
        static_assert(
            kRows == 1 && kPacks == kInt4GroupPacks,
            "a group a thread here: several are load's, recv's, store's "
            "and send's loop");
        const int g = offs_n / kInt4Group + tid % kThreadsN;
        if constexpr (!QUANTIZE_INT4) {
          if constexpr (TAIL) {
            if (g >= int4_groups(clip_n)) return;
            U* const to = reinterpret_cast<U*>(output) +
                          int64_t{offs_m} * output_stride_m;
            const int64_t first = int64_t{output_slot} * output_stride_slot;

            [[maybe_unused]] V* group = nullptr;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * output_stride_n) +
                  offset);
            }
            const auto pack_at = [&](int k) -> V* {
              if constexpr (kRun)
                return group + k;
              else
                return reinterpret_cast<V*>(element_at(
                    to, output_stride_m, output_stride_n,
                    first + int64_t{g} * kInt4Group + int64_t{k} * kPackElems,
                    output_size_n));
            };
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              if (g * kInt4GroupPacks + k >= clip_n / kPackElems) continue;
              u32x4 raw;
              __builtin_memcpy(&raw, input[0][k], sizeof(raw));
              *(global_u32x4*)(pack_at(k)) = raw;
            }
          } else {
            if (g >= clip_n / kInt4Group) return;
            U* const to = reinterpret_cast<U*>(output) +
                          int64_t{offs_m} * output_stride_m;
            const int64_t first = int64_t{output_slot} * output_stride_slot;
            V* group;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * output_stride_n) +
                  offset);
            } else
              group = reinterpret_cast<V*>(
                  element_at(to, output_stride_m, output_stride_n,
                             first + int64_t{g} * kInt4Group, output_size_n));
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              u32x4 raw;
              __builtin_memcpy(&raw, input[0][k], sizeof(raw));
              *(global_u32x4*)(group + k) = raw;
            }
          }
        } else {
          static_assert(kRun, "an INT4 payload is dense");
          uint32_t encoded[kInt4GroupPacks][2];
          if constexpr (kRaw) {
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              encoded[k][0] = input[0][k][0];
              encoded[k][1] = input[0][k][1];
            }
          } else {
            quantize(input[0], encoded);
          }
          if (g < (TAIL ? static_cast<int>(int4_groups(clip_n))
                        : clip_n / kInt4Group)) {
            const int64_t slot = int64_t{output_slot} * output_stride_slot +
                                 int64_t{offs_m} * output_stride_m;
            uint8_t* const values =
                reinterpret_cast<uint8_t*>(output) + slot / 2;
            __fp16* const scales =
                reinterpret_cast<__fp16*>(
                    reinterpret_cast<uint8_t*>(output) +
                    int4_scales_offset(output_size_m, output_size_n)) +
                slot / kInt4Group;
            uint32_t value_at = static_cast<uint32_t>(g) * 16;
            uint32_t scale_at = static_cast<uint32_t>(g) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));

            const int words_in =
                clip_n / (kInt4Group / kInt4GroupPacks) - g * kInt4GroupPacks;
            if (!TAIL || words_in >= kInt4GroupPacks) {
              *(global_u32x4*)(values + value_at) = u32x4{
                  encoded[0][0], encoded[1][0], encoded[2][0], encoded[3][0]};
            } else {
#pragma unroll
              for (int k = 0; k < kInt4GroupPacks; ++k)
                if (k < words_in)
                  *(global_u32*)(values + value_at + k * kInt4WordBytes) =
                      encoded[k][0];
            }
            *(global_f16*)(reinterpret_cast<char*>(scales) + scale_at) =
                __builtin_bit_cast(__fp16,
                                   static_cast<uint16_t>(encoded[0][1]));
          }
        }
      }
    }
  };
  const auto split = []<typename PART>(
                         const PART& input, char* const* output_ptr_array,
                         int output_ptr_array_size, int output_rank,
                         int output_slot, int64_t output_stride_slot,
                         int64_t output_stride_m, int64_t output_stride_n,
                         int output_size_slot, int output_size_m,
                         int output_size_n, int clip_m, int clip_n, int offs_m,
                         int offs_n,
                         int row_step) __attribute__((always_inline)) {
    // One row of threads (BLOCK_Y = 1): a row split of Simple is not written
    // yet.
    static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
    constexpr int kPacks = std::extent_v<PART, 1>;
    static_assert(std::extent_v<PART, 0> == 1 && kPacks % kInt4GroupPacks == 0,
                  "a thread holds whole groups");
    constexpr int kPackElems = std::extent_v<PART, 2>;
    using U = std::remove_all_extents_t<PART>;
#pragma unroll
    for (int jg = 0; jg < kPacks / kInt4GroupPacks; ++jg) {
      U group[1][kInt4GroupPacks][kPackElems];
#pragma unroll
      for (int k = 0; k < kInt4GroupPacks; ++k)
#pragma unroll
        for (int j = 0; j < kPackElems; ++j)
          group[0][k][j] = input[0][jg * kInt4GroupPacks + k][j];
      decltype(write)()(
          group, output_ptr_array, output_ptr_array_size, output_rank,
          output_slot, output_stride_slot, output_stride_m, output_stride_n,
          output_size_slot, output_size_m, output_size_n, clip_m, clip_n,
          offs_m, offs_n + jg * (BLOCK_X / TILE_M) * kInt4Group, row_step);
    }
  };
  constexpr bool kSplit =
      (LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat) &&
      std::extent_v<INPUT, 1> != kInt4GroupPacks;
  using Write = std::conditional_t<kSplit, decltype(split), decltype(write)>;
  // To its receivers: the data into this rank's own inbox, at each receiver's
  // slot (sync posts it). A ZERO_COPY tile is already where its receivers read
  // it, this rank's registered input (recv_simple_pull), so its send writes
  // nothing.
  const auto to = [](const INPUT& input, char* const* output_ptr_array,
                     int output_ptr_array_size, int output_rank,
                     int output_rank_count, int output_slot,
                     int64_t output_stride_slot, int64_t output_stride_m,
                     int64_t output_stride_n, int output_size_slot,
                     int output_size_m, int output_size_n, int clip_m,
                     int clip_n, int offs_m, int offs_n,
                     int row_step) __attribute__((always_inline)) {
    if constexpr (ZERO_COPY) {
      static_assert(!QUANTIZE_INT4,
                    "an INT4 tile is quantized on the send, so it is not the "
                    "source: it keeps the copy");
      static_assert(LAYOUT == Layout::run || LAYOUT == Layout::flat,
                    "a zero-copy tile is the source's flat walk, run or flat");
    } else if constexpr (LAYOUT != Layout::tile) {
      // A flat walk: a peer a lane group, this lane's output_rank its group's
      // receiver; this rank is output_slot.
      static_assert(LAYOUT == Layout::run || LAYOUT == Layout::flat ||
                        LAYOUT == Layout::group_run ||
                        LAYOUT == Layout::group_flat,
                    "a flat walk: run or flat, or their INT4 groups");
      static_assert(BLOCK_Y == 1, "a flat walk is one row of threads");
      constexpr int kLanes = BLOCK_X / WORLD;
      static_assert(kLanes * WORLD == BLOCK_X,
                    "a block is a group of threads a rank");
      // The data into this rank's own inbox, at the receiver's slot.
      Write()(input, output_ptr_array, output_ptr_array_size, output_slot,
              output_rank, output_stride_slot, output_stride_m, output_stride_n,
              output_size_slot, output_size_m, output_size_n, clip_m, clip_n,
              offs_m, offs_n, row_step);
    } else {
      static_assert(LAYOUT == Layout::tile && !QUANTIZE_INT4 && TILE_M == 1 &&
                        BLOCK_Y == 1,
                    "a simple_pull send is an exact tile of one row, from one "
                    "row of threads");
      static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
      const auto* const entries =
          (decltype(+output_ptr_array[0]) const*)output_ptr_array;
      // This rank's own staging: output_slot is this rank.
      void* const output =
          ptr_array_at(entries, output_ptr_array_size, output_slot);
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_rank_count < 1 || output_rank_count > WORLD))
        internal::check_failed();
#if defined(__AMDGCN_WAVEFRONT_SIZE)
      static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                    "the compiler's wave is not the one handed");
#endif
      constexpr int kRows = std::extent_v<INPUT, 0>;
      constexpr int kPacks = std::extent_v<INPUT, 1>;
      constexpr int kPackElems = std::extent_v<INPUT, 2>;
      using U = std::remove_all_extents_t<INPUT>;
      constexpr int kThreadsM = TILE_M / kRows;
      constexpr int kThreadsN = BLOCK_X / kThreadsM;
      static_assert(kThreadsM * kRows == TILE_M,
                    "a tile is whole rows a thread");
      static_assert(kThreadsM * kThreadsN == BLOCK_X,
                    "the layout is the block");
      using V = vec<U, kPackElems>;
      using W = raw_t<sizeof(V)>;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_slot < 0 || output_slot >= output_size_slot))
        internal::check_failed();
      const int tid = static_cast<int>(threadIdx.x);
      const auto row_at = [&](int i) {
        return offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM) *
                            row_step;
      };
      const auto col_at = [&](int k) {
        return offs_n / kPackElems + tid % kThreadsN + k * kThreadsN;
      };
      // A region a receiver, in this rank's own inbox: the slot is the
      // receiver's (a connection a pair of ranks, NCCL's), so a send to several
      // stores a copy for each.
      const uint32_t row_bytes =
          static_cast<uint32_t>(output_stride_m * int64_t{sizeof(U)});
#pragma unroll
      for (int j = 0; j < WORLD; ++j) {
        if (j >= output_rank_count) break;
        const int reader = (output_rank + j) % WORLD;
        char* const slot =
            reinterpret_cast<char*>(output) +
            int64_t{reader} * output_stride_slot * int64_t{sizeof(U)};
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
          if (!(kRows == 1 && kThreadsM == 1) && row_at(i) >= clip_m) continue;
          if (HIP_CUSTOM_COMMUNICATOR_DEBUG && row_at(i) >= output_size_m)
            internal::check_failed();
#pragma unroll
          for (int k = 0; k < kPacks; ++k) {
            if (col_at(k) >= clip_n / kPackElems) continue;
            W w;
            __builtin_memcpy(&w, input[i][k], sizeof(w));
            uint32_t at =
                static_cast<uint32_t>(row_at(i)) * row_bytes +
                static_cast<uint32_t>(col_at(k)) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(at));
            *(__attribute__((address_space(1))) W*)(slot + at) = w;
          }
        }
      }
    }
  };
  const int output_slot = protocol_buffers.rank;
  int offs_m =
      static_cast<int>(blockIdx.x) * (LAYOUT == Layout::tile ? TILE_M : 1);
  char* const* const output_ptr_array = protocol_buffers.inbox_ptr_array;
  const int output_ptr_array_size = protocol_buffers.inbox_ptr_array_size;
  const int64_t output_stride_slot = protocol_buffers.inbox_stride_slot,
                output_stride_m = protocol_buffers.inbox_stride_m,
                output_stride_n = protocol_buffers.inbox_stride_n;
  // An INT4 group walk's rows are every slot's: its scales follow them all.
  constexpr bool kGroups =
      LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
  const int output_size_slot = protocol_buffers.inbox_size_slot,
            output_size_m = kGroups ? protocol_buffers.inbox_size_slot *
                                          protocol_buffers.inbox_size_m
                                    : protocol_buffers.inbox_size_m,
            output_size_n = protocol_buffers.inbox_size_n;
  // This wave's step (STEPS).
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave;
  Connection step{};
  if constexpr (!ZERO_COPY) {
    // The phase's step (ProtocolBuffers' step): read from the wave's slot once
    // a launch, then sync's.
    if (protocol_buffers.step == 0)
      protocol_buffers.step = __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED,
                                                     __MEMORY_SCOPE_SYSTEM);
    step[0][0][0] = static_cast<int32_t>(protocol_buffers.step);
    {
      // The tile's rows, in the next step's bank (sync); the Simple step wraps
      // plainly (sync, post-add).
      const uint32_t last = static_cast<uint32_t>(step[0][0][0]);
      const uint32_t next = last + 1u;
      const int bank_rows = protocol_buffers.inbox_size_m / kSimpleBanks;
      const int tile_rows = LAYOUT == Layout::tile ? TILE_M : 1;
      const int rows_a_block = protocol_buffers.rows_a_block;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          ((k + 1) * tile_rows > rows_a_block ||
           rows_a_block * static_cast<int>(gridDim.x) > bank_rows))
        internal::check_failed();
      offs_m = static_cast<int>(next % kSimpleBanks) * bank_rows +
               static_cast<int>(blockIdx.x) * rows_a_block + k * tile_rows;
    }
  }
  (void)place;
  const int clip_m = offs_m + rows, clip_n = cols, offs_n = 0, row_step = 1;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && BROADCAST && output_rank_count != 1)
    internal::check_failed();
  if constexpr (BROADCAST)
    if (output_rank != output_slot) return;
  to(input, output_ptr_array, output_ptr_array_size, output_rank,
     output_rank_count, output_slot, output_stride_slot, output_stride_m,
     output_stride_n, output_size_slot, output_size_m, output_size_n, clip_m,
     clip_n, offs_m, offs_n, row_step);
}

}  // namespace internal

// A send of `input`, a tile of `rows` rows of `cols` columns, to the ranks
// output_rank on, output_rank_count of them, by PROTOCOL's leaf. `k` is the
// tile's index among the block's tiles of the phase (the Simple protocols';
// ll and lamport have one, k 0); `place` is the tile's first element in the
// tensor it is of, flat over its sizes, where a ZERO_COPY tile is read (recv).
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Protocol PROTOCOL, Layout LAYOUT,
          bool TAIL = false, bool ZERO_COPY = false, bool BROADCAST = false,
          typename INPUT>
DINLINE void send(const INPUT& input, ProtocolBuffers& protocol_buffers,
                  int output_rank, int output_rank_count, int rows, int cols,
                  int64_t place, int k) {
  if constexpr (PROTOCOL == Protocol::ll)
    internal::send_ll<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, QUANTIZE_INT4,
                      LAYOUT, TAIL, ZERO_COPY, BROADCAST>(
        input, protocol_buffers, output_rank, output_rank_count, rows, cols,
        place, k);
  else if constexpr (PROTOCOL == Protocol::lamport)
    internal::send_lamport<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                           QUANTIZE_INT4, LAYOUT, TAIL, ZERO_COPY, BROADCAST>(
        input, protocol_buffers, output_rank, output_rank_count, rows, cols,
        place, k);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    internal::send_simple_push<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                               QUANTIZE_INT4, LAYOUT, TAIL, ZERO_COPY,
                               BROADCAST>(input, protocol_buffers, output_rank,
                                          output_rank_count, rows, cols, place,
                                          k);
  else
    internal::send_simple_pull<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                               QUANTIZE_INT4, LAYOUT, TAIL, ZERO_COPY,
                               BROADCAST>(input, protocol_buffers, output_rank,
                                          output_rank_count, rows, cols, place,
                                          k);
}

}  // namespace hip_custom_communicator
