#pragma once

// send: registers into a peer's memory, by its protocol. send() picks the
// protocol's leaf (send_ll, send_lamport, send_simple_push, send_simple_pull);
// each leaf does all its protocol does, top to bottom: its step, where its tile
// goes, its flags and its stores.
// next::send() is a two-shot's phase of it, and next::send_all() a one-shot's
// (the whole tile to every rank; ll, lamport, simple_push, simple_pull) (THE
// NEXT PRIMITIVES, the stages' to move to; the per-tile send() goes when the
// last has moved): their leaves, in internal::next, each the phase's whole,
// its loads, its stores and its post (Simple; LL's and Lamport's data is the
// signal).

#include "load.cuh"
#include "quantize.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// An LL send: the tile to each receiver, at this rank's slot of its inbox, at
// the block's own row (a tile a block a phase, k 0), in the bank of the tile's
// step: the next after the one the block's last tile left, read from the
// wave's slot (STEPS). Of the rows, `rows` exist, of `cols` columns. Half of
// each line is the data, half its row's step.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename INPUT>
DINLINE void send_ll(const INPUT& input, ProtocolBuffers& protocol_buffers,
                     int output_rank, int output_rank_count, int rows, int cols,
                     int64_t place, int k) {
  static_assert(!BROADCAST, "a broadcast is a Simple protocol's");
  static_assert(!ZERO_COPY,
                "LL's data carries its flag: it is sent, never read from the "
                "source (ZERO_COPY is simple_pull's)");
  static_assert(LAYOUT == Layout::tile, "LL lines sit in a tile");
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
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
  constexpr int kElems = kRaw ? kInt4Group / kInt4GroupPacks : kPackElems;
  constexpr int64_t kElemBytes = kRaw ? 2 : int64_t{sizeof(U)};
  (void)place;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k != 0) internal::check_failed();

  // This rank's slot in each receiver's inbox.
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int size_m = protocol_buffers.inbox_size_m;
  const int bank_rows = size_m / kLlBanks;
  const uint32_t half =
      static_cast<uint32_t>(protocol_buffers.inbox_stride_m * kElemBytes);
  const int64_t slot_bytes = int64_t{self} *
                             protocol_buffers.inbox_stride_slot * kElemBytes *
                             kLineScale;

  // This wave's step (STEPS), and the tile's: the next after the one the
  // block's last tile left (CONNECTION, types.cuh), of each row that exists.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const step_at =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
      int64_t{wave} * protocol_buffers.steps_stride_wave;
  const uint32_t last =
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const int tid = static_cast<int>(threadIdx.x);
  const int offs_m = static_cast<int>(blockIdx.x) * TILE_M;
  const int clip_m = offs_m + rows;
  uint32_t flags[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int row =
        offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
    // Left in a vector register: a readfirstlane is convergent, so a send to
    // each rank would keep its own, the sends' stores could not share a
    // branch, and each rank's address load would wait in its own.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }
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

  // The ranks output_rank on, output_rank_count of them.
#pragma unroll
  for (int j = 0; j < output_rank_count; ++j) {
    const int r = j == 0 ? output_rank : (output_rank + j) % WORLD;
    // A block of BLOCK_Y rows of threads sends to r from the row that receives
    // its copy (recv's rows): row r / (WORLD / BLOCK_Y).
    if constexpr (BLOCK_Y > 1)
      if (r / (WORLD / BLOCK_Y) !=
          __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)))
        continue;
    // One peer for the wave: its memory's address is scalar.
    const int owner = __builtin_amdgcn_readfirstlane(r);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        __builtin_amdgcn_ballot_w64(r != owner) != 0)
      internal::check_failed();
    char* const slot =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, owner) +
        slot_bytes;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      if (!(kRows == 1 && kThreadsM == 1) && row_in >= clip_m) continue;
      const int row =
          row_in + static_cast<int>(flags[i] % kLlBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (row >= size_m || flags[i] == 0))
        internal::check_failed();
#pragma unroll
      for (int k = 0; k < kPacks; ++k) {
        const int col = tid % kThreadsN + k * kThreadsN;
        // A lane past the tile stores nothing: recv waits on the tile's lanes
        // alone, and a lane clamped onto the last pack wrote that line with
        // its own wave's flag, so a wave a step behind tore a later step's
        // line (block 256 at tile 512: a whole wave past the tile;
        // 2026-12-03).
        if (col >= cols / kElems) continue;
        uint32_t words[2 * kLines] = {};
        if constexpr (QUANTIZE_INT4) {
          words[0] = payload[i][k][0];
          words[1] = payload[i][k][1];
        } else {
          __builtin_memcpy(words, input[i][k], sizeof(V));
        }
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
}

// A Lamport send: the tile to each receiver, at this rank's slot of its inbox,
// at the block's own row (a tile a block a phase, k 0), in the bank of the
// tile's step: the next after the one the block's last tile left, read from
// the wave's slot (STEPS). Of the rows, `rows` exist, of `cols` columns. Each
// pack goes whole, a sentinel element made 0x7fff.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename INPUT>
DINLINE void send_lamport(const INPUT& input, ProtocolBuffers& protocol_buffers,
                          int output_rank, int output_rank_count, int rows,
                          int cols, int64_t place, int k) {
  static_assert(!BROADCAST, "a broadcast is a Simple protocol's");
  static_assert(!ZERO_COPY,
                "Lamport's data is its signal: it is sent, never read from the "
                "source (ZERO_COPY is simple_pull's)");
  static_assert(LAYOUT == Layout::tile, "Lamport lines sit in a tile");
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRows = std::extent_v<INPUT, 0>;
  constexpr int kPacks = std::extent_v<INPUT, 1>;
  constexpr int kPackElems = std::extent_v<INPUT, 2>;
  using U = std::remove_all_extents_t<INPUT>;
  static_assert(!QUANTIZE_INT4 && sizeof(U) == 2,
                "the sentinel is a 2-byte NaN");
  constexpr int kThreadsM = TILE_M / kRows;
  constexpr int kThreadsN = BLOCK_X / kThreadsM;
  static_assert(kThreadsM * kRows == TILE_M, "a tile is whole rows a thread");
  static_assert(kThreadsM * kThreadsN == BLOCK_X, "the layout is the block");
  using V = vec<U, kPackElems>;
  using W = raw_t<sizeof(V)>;
  constexpr int kHalves = sizeof(V) / 2;
  (void)place;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k != 0) internal::check_failed();

  // This rank's slot in each receiver's inbox.
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int size_m = protocol_buffers.inbox_size_m;
  const int bank_rows = size_m / kLamportBanks;
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(U)});
  const int64_t slot_bytes =
      int64_t{self} * protocol_buffers.inbox_stride_slot * int64_t{sizeof(U)};

  // This wave's step (STEPS), and the tile's: the next after the one the
  // block's last tile left (CONNECTION, types.cuh), of each row that exists.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const step_at =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
      int64_t{wave} * protocol_buffers.steps_stride_wave;
  const uint32_t last =
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const int tid = static_cast<int>(threadIdx.x);
  const int offs_m = static_cast<int>(blockIdx.x) * TILE_M;
  const int clip_m = offs_m + rows;
  uint32_t flags[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int row =
        offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
    // Left in a vector register: a readfirstlane is convergent, so a send to
    // each rank would keep its own, the sends' stores could not share a
    // branch, and each rank's address load would wait in its own.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }

  // The ranks output_rank on, output_rank_count of them.
#pragma unroll
  for (int j = 0; j < output_rank_count; ++j) {
    const int r = j == 0 ? output_rank : (output_rank + j) % WORLD;
    // A block of BLOCK_Y rows of threads sends to r from the row that receives
    // its copy (recv's rows): row r / (WORLD / BLOCK_Y).
    if constexpr (BLOCK_Y > 1)
      if (r / (WORLD / BLOCK_Y) !=
          __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)))
        continue;
    // One peer for the wave: its memory's address is scalar.
    const int owner = __builtin_amdgcn_readfirstlane(r);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        __builtin_amdgcn_ballot_w64(r != owner) != 0)
      internal::check_failed();
    char* const slot =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, owner) +
        slot_bytes;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      if (!(kRows == 1 && kThreadsM == 1) && row_in >= clip_m) continue;
      const int row =
          row_in + static_cast<int>(flags[i] % kLamportBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (row >= size_m || flags[i] == 0))
        internal::check_failed();
#pragma unroll
      for (int k = 0; k < kPacks; ++k) {
        const int col = tid % kThreadsN + k * kThreadsN;
        if (col >= cols / kPackElems) continue;
        uint16_t h[kHalves];
        __builtin_memcpy(h, input[i][k], sizeof(h));
#pragma unroll
        for (int e = 0; e < kHalves; ++e)
          if (h[e] == kLamportEmpty) h[e] = 0x7fff;
        W w;
        __builtin_memcpy(&w, h, sizeof(w));
        uint32_t at = static_cast<uint32_t>(row) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        __builtin_nontemporal_store(
            w, (__attribute__((address_space(1))) W*)(slot + at));
      }
    }
  }
}

// A simple_push send: the tile to each receiver, into its inbox at this rank's
// slot, at the rows of the block's k-th tile of the phase, in the next step's
// bank (sync, which then posts the round: its tail, COUNTERS). Of the rows,
// `rows` exist, of `cols` columns. An exact tile goes to one receiver a wave;
// a flat walk to a receiver a lane group, output_rank its group's.
// BROADCAST: every lane group sends the same tile, to one rank each, and
// together to every rank: each lane's as any send.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename INPUT>
DINLINE void send_simple_push(const INPUT& input,
                              ProtocolBuffers& protocol_buffers,
                              int output_rank, int output_rank_count, int rows,
                              int cols, int64_t place, int k) {
  static_assert(!ZERO_COPY,
                "simple_push stores into the receiver's memory: the source "
                "is not where its receiver reads (ZERO_COPY is simple_pull's)");
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
  static_assert(
      LAYOUT == Layout::tile || LAYOUT == Layout::run ||
          LAYOUT == Layout::flat || LAYOUT == Layout::group_run ||
          LAYOUT == Layout::group_flat,
      "an exact tile, or a flat walk: run or flat, or their INT4 groups");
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
  using W = raw_t<sizeof(V)>;
  constexpr bool kGroup =
      LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
  constexpr bool kRun = LAYOUT == Layout::run || LAYOUT == Layout::group_run;
  (void)place;

  // The inbox: this rank's, or each receiver's. An INT4 group walk's rows are
  // every slot's: its scales follow them all.
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  const int size_m = kGroup ? protocol_buffers.inbox_size_slot *
                                  protocol_buffers.inbox_size_m
                            : protocol_buffers.inbox_size_m,
            size_n = protocol_buffers.inbox_size_n;

  // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
  // the wave's slot once a launch, then sync's.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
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
  // The tile's rows, in the next step's bank (sync); the Simple step wraps
  // plainly (sync, post-add).
  const uint32_t next = protocol_buffers.step + 1u;
  // The block's own region (REGIONS) in it.
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(next % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int tile_rows = LAYOUT == Layout::tile ? TILE_M : 1;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (k + 1) * tile_rows > protocol_buffers.inbox_size_m)
    internal::check_failed();
  const int offs_m = k * tile_rows;
  const int clip_m = offs_m + rows;
  const int tid = static_cast<int>(threadIdx.x);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && BROADCAST && output_rank_count != 1)
    internal::check_failed();

  // The ranks output_rank on, output_rank_count of them.
#pragma unroll
  for (int j = 0; j < output_rank_count; ++j) {
    const int r = j == 0 ? output_rank : (output_rank + j) % WORLD;
    if constexpr (LAYOUT == Layout::tile) {
      static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                    "a simple_push tile is an exact one of one row");
      static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
      // One receiver for the wave: its memory's address is scalar.
      const int owner = __builtin_amdgcn_readfirstlane(r);
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          __builtin_amdgcn_ballot_w64(r != owner) != 0)
        internal::check_failed();
      char* const slot =
          ptr_array_at(protocol_buffers.inbox_ptr_array,
                       protocol_buffers.inbox_ptr_array_size, owner) +
          region + int64_t{self} * stride_slot * int64_t{sizeof(U)};
      const uint32_t row_bytes =
          static_cast<uint32_t>(stride_m * int64_t{sizeof(U)});
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        const int row =
            offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
        if (!(kRows == 1 && kThreadsM == 1) && row >= clip_m) continue;
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG && row >= size_m)
          internal::check_failed();
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          const int col = tid % kThreadsN + k * kThreadsN;
          if (col >= cols / kPackElems) continue;
          W w;
          __builtin_memcpy(&w, input[i][k], sizeof(w));
          uint32_t at = static_cast<uint32_t>(row) * row_bytes +
                        static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(at));
          *(__attribute__((address_space(1))) W*)(slot + at) = w;
        }
      }
    } else {
      constexpr int kLanes = BLOCK_X / WORLD;
      static_assert(kLanes * WORLD == BLOCK_X,
                    "a block is a group of threads a rank");
      // The receiver's inbox: one for the wave, its address scalar, or one a
      // lane.
      const int first_rank = __builtin_amdgcn_readfirstlane(r);
      char* const output =
          static_cast<char*>(
              __builtin_amdgcn_ballot_w64(r != first_rank) == 0
                  ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                                 protocol_buffers.inbox_ptr_array_size,
                                 first_rank)
                  : lane_ptr_array_at<void, WORLD>(
                        protocol_buffers.inbox_ptr_array,
                        protocol_buffers.inbox_ptr_array_size, r)) +
          region;
      U* const to = reinterpret_cast<U*>(output) + int64_t{offs_m} * stride_m;
      const int64_t first = int64_t{self} * stride_slot;
      if constexpr (!kGroup) {
        static_assert(!QUANTIZE_INT4 && kRows == 1,
                      "the flat walk writes one exact copy a row of threads");
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          const int c = tid % kLanes + k * kLanes;
          if (c >= cols / kPackElems) continue;
          V* p;
          if constexpr (kRun) {
            uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            p = reinterpret_cast<V*>(
                reinterpret_cast<char*>(to + first * stride_n) + offset);
          } else {
            // The pack's element e of the slot, its rows of size_n.
            const int64_t e = first + int64_t{c} * kPackElems;
            const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                : e < (int64_t{1} << 31)
                                    ? int64_t{static_cast<uint32_t>(e) /
                                              static_cast<uint32_t>(size_n)}
                                    : e / size_n;
            p = reinterpret_cast<V*>(to + row * stride_m +
                                     (e - row * size_n) * stride_n);
          }
          W raw;
          __builtin_memcpy(&raw, input[0][k], sizeof(V));
          *(__attribute__((address_space(1))) W*)(p) = raw;
        }
      } else {
        // INT4 groups, a group at a time: kThreadsN lanes a group's turn.
        static_assert(kRows == 1 && kPacks % kInt4GroupPacks == 0,
                      "a thread holds whole groups");
#pragma unroll
        for (int jg = 0; jg < kPacks / kInt4GroupPacks; ++jg) {
          const auto& group =
              reinterpret_cast<const U(&)[kInt4GroupPacks][kPackElems]>(
                  input[0][jg * kInt4GroupPacks]);
          const int g = jg * kThreadsN + tid % kThreadsN;
          if constexpr (!QUANTIZE_INT4) {
            if (g >= (TAIL ? static_cast<int>(int4_groups(cols))
                           : cols / kInt4Group))
              continue;
            [[maybe_unused]] V* packs = nullptr;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              packs = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * stride_n) + offset);
            } else if constexpr (!TAIL) {
              const int64_t e = first + int64_t{g} * kInt4Group;
              const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                  : e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
              packs = reinterpret_cast<V*>(to + row * stride_m +
                                           (e - row * size_n) * stride_n);
            }
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              if (TAIL && g * kInt4GroupPacks + k >= cols / kPackElems)
                continue;
              V* p;
              if constexpr (kRun || !TAIL) {
                p = packs + k;
              } else {
                // A tail group's packs each where their elements are.
                const int64_t e =
                    first + int64_t{g} * kInt4Group + int64_t{k} * kPackElems;
                const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                    : e < (int64_t{1} << 31)
                                        ? int64_t{static_cast<uint32_t>(e) /
                                                  static_cast<uint32_t>(size_n)}
                                        : e / size_n;
                p = reinterpret_cast<V*>(to + row * stride_m +
                                         (e - row * size_n) * stride_n);
              }
              u32x4 raw;
              __builtin_memcpy(&raw, group[k], sizeof(raw));
              *(global_u32x4*)(p) = raw;
            }
          } else {
            static_assert(kRun, "an INT4 payload is dense");
            uint32_t encoded[kInt4GroupPacks][2];
            if constexpr (kRaw) {
#pragma unroll
              for (int k = 0; k < kInt4GroupPacks; ++k) {
                encoded[k][0] = group[k][0];
                encoded[k][1] = group[k][1];
              }
            } else {
              quantize(group, encoded);
            }
            if (g >= (TAIL ? static_cast<int>(int4_groups(cols))
                           : cols / kInt4Group))
              continue;
            const int64_t at = first + int64_t{offs_m} * stride_m;
            uint8_t* const values = reinterpret_cast<uint8_t*>(output) + at / 2;
            __fp16* const scales =
                reinterpret_cast<__fp16*>(reinterpret_cast<uint8_t*>(output) +
                                          int4_scales_offset(size_m, size_n)) +
                at / kInt4Group;
            uint32_t value_at = static_cast<uint32_t>(g) * 16;
            uint32_t scale_at = static_cast<uint32_t>(g) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int words_in =
                cols / (kInt4Group / kInt4GroupPacks) - g * kInt4GroupPacks;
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
  }
}

// A simple_pull send: the tile into this rank's own inbox, at each receiver's
// slot, at the rows of the block's k-th tile of the phase, in the next step's
// bank (sync, which then posts it). Of the rows, `rows` exist, of `cols`
// columns. An exact tile is stored once a receiver, output_rank on,
// output_rank_count of them; a flat walk once, at output_rank's slot, its lane
// group's receiver. A ZERO_COPY tile is already where its receivers read it,
// this rank's registered input at `place` (recv_simple_pull), so its send
// writes nothing and no step names it. BROADCAST: every lane group sends the
// same tile, to one rank each, and together to every rank; simple_pull stores
// it once, from the lanes whose receiver is this rank, at this rank's own
// slot, where every reader's BROADCAST recv reads it; the other lanes' share
// is that store.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename INPUT>
DINLINE void send_simple_pull(const INPUT& input,
                              ProtocolBuffers& protocol_buffers,
                              int output_rank, int output_rank_count, int rows,
                              int cols, int64_t place, int k) {
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
  static_assert(
      LAYOUT == Layout::tile || LAYOUT == Layout::run ||
          LAYOUT == Layout::flat || LAYOUT == Layout::group_run ||
          LAYOUT == Layout::group_flat,
      "an exact tile, or a flat walk: run or flat, or their INT4 groups");
  (void)place;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && BROADCAST && output_rank_count != 1)
    internal::check_failed();
  if constexpr (ZERO_COPY) {
    static_assert(!QUANTIZE_INT4,
                  "an INT4 tile is quantized on the send, so it is not the "
                  "source: it keeps the copy");
    static_assert(LAYOUT == Layout::run || LAYOUT == Layout::flat,
                  "a zero-copy tile is the source's flat walk, run or flat");
  } else {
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
    using W = raw_t<sizeof(V)>;
    constexpr bool kGroup =
        LAYOUT == Layout::group_run || LAYOUT == Layout::group_flat;
    constexpr bool kRun = LAYOUT == Layout::run || LAYOUT == Layout::group_run;

    // The inbox: this rank's, or each receiver's. An INT4 group walk's rows are
    // every slot's: its scales follow them all.
    const int self = protocol_buffers.rank;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (self < 0 || self >= protocol_buffers.inbox_size_slot))
      internal::check_failed();
    const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                  stride_m = protocol_buffers.inbox_stride_m,
                  stride_n = protocol_buffers.inbox_stride_n;
    const int size_m = kGroup ? protocol_buffers.inbox_size_slot *
                                    protocol_buffers.inbox_size_m
                              : protocol_buffers.inbox_size_m,
              size_n = protocol_buffers.inbox_size_n;

    // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
    // the wave's slot once a launch, then sync's.
    constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
    static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                  "a block's waves have their steps");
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
    // The tile's rows, in the next step's bank (sync); the Simple step wraps
    // plainly (sync, post-add).
    const uint32_t next = protocol_buffers.step + 1u;
    // The block's own region (REGIONS) in it.
    const int64_t region =
        int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
        static_cast<int64_t>(next % kSimpleBanks) *
            protocol_buffers.inbox_stride_bank;
    const int tile_rows = LAYOUT == Layout::tile ? TILE_M : 1;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (k + 1) * tile_rows > protocol_buffers.inbox_size_m)
      internal::check_failed();
    const int offs_m = k * tile_rows;
    const int clip_m = offs_m + rows;
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (BROADCAST)
      if (output_rank != self) return;
    // This rank's own inbox: its address is scalar.
    char* const output = static_cast<char*>(ptr_array_at(
                             protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
                         region;
    if constexpr (LAYOUT == Layout::tile) {
      static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                    "a simple_pull tile is an exact one of one row");
      static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_rank_count < 1 || output_rank_count > WORLD))
        internal::check_failed();
      // A region a receiver: the slot is the receiver's (a connection a pair of
      // ranks, NCCL's), so a send to several stores a copy for each.
      const uint32_t row_bytes =
          static_cast<uint32_t>(stride_m * int64_t{sizeof(U)});
#pragma unroll
      for (int j = 0; j < WORLD; ++j) {
        if (j >= output_rank_count) break;
        const int reader = (output_rank + j) % WORLD;
        char* const slot =
            output + int64_t{reader} * stride_slot * int64_t{sizeof(U)};
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
          const int row =
              offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
          if (!(kRows == 1 && kThreadsM == 1) && row >= clip_m) continue;
          if (HIP_CUSTOM_COMMUNICATOR_DEBUG && row >= size_m)
            internal::check_failed();
#pragma unroll
          for (int k = 0; k < kPacks; ++k) {
            const int col = tid % kThreadsN + k * kThreadsN;
            if (col >= cols / kPackElems) continue;
            W w;
            __builtin_memcpy(&w, input[i][k], sizeof(w));
            uint32_t at = static_cast<uint32_t>(row) * row_bytes +
                          static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(at));
            *(__attribute__((address_space(1))) W*)(slot + at) = w;
          }
        }
      }
    } else {
      constexpr int kLanes = BLOCK_X / WORLD;
      static_assert(kLanes * WORLD == BLOCK_X,
                    "a block is a group of threads a rank");
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (output_rank < 0 || output_rank >= protocol_buffers.inbox_size_slot))
        internal::check_failed();
      U* const to = reinterpret_cast<U*>(output) + int64_t{offs_m} * stride_m;
      const int64_t first = int64_t{output_rank} * stride_slot;
      if constexpr (!kGroup) {
        static_assert(!QUANTIZE_INT4 && kRows == 1,
                      "the flat walk writes one exact copy a row of threads");
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          const int c = tid % kLanes + k * kLanes;
          if (c >= cols / kPackElems) continue;
          V* p;
          if constexpr (kRun) {
            uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            p = reinterpret_cast<V*>(
                reinterpret_cast<char*>(to + first * stride_n) + offset);
          } else {
            // The pack's element e of the slot, its rows of size_n.
            const int64_t e = first + int64_t{c} * kPackElems;
            const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                : e < (int64_t{1} << 31)
                                    ? int64_t{static_cast<uint32_t>(e) /
                                              static_cast<uint32_t>(size_n)}
                                    : e / size_n;
            p = reinterpret_cast<V*>(to + row * stride_m +
                                     (e - row * size_n) * stride_n);
          }
          W raw;
          __builtin_memcpy(&raw, input[0][k], sizeof(V));
          *(__attribute__((address_space(1))) W*)(p) = raw;
        }
      } else {
        // INT4 groups, a group at a time: kThreadsN lanes a group's turn.
        static_assert(kRows == 1 && kPacks % kInt4GroupPacks == 0,
                      "a thread holds whole groups");
#pragma unroll
        for (int jg = 0; jg < kPacks / kInt4GroupPacks; ++jg) {
          const auto& group =
              reinterpret_cast<const U(&)[kInt4GroupPacks][kPackElems]>(
                  input[0][jg * kInt4GroupPacks]);
          const int g = jg * kThreadsN + tid % kThreadsN;
          if constexpr (!QUANTIZE_INT4) {
            if (g >= (TAIL ? static_cast<int>(int4_groups(cols))
                           : cols / kInt4Group))
              continue;
            [[maybe_unused]] V* packs = nullptr;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(g) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              packs = reinterpret_cast<V*>(
                  reinterpret_cast<char*>(to + first * stride_n) + offset);
            } else if constexpr (!TAIL) {
              const int64_t e = first + int64_t{g} * kInt4Group;
              const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                  : e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
              packs = reinterpret_cast<V*>(to + row * stride_m +
                                           (e - row * size_n) * stride_n);
            }
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              if (TAIL && g * kInt4GroupPacks + k >= cols / kPackElems)
                continue;
              V* p;
              if constexpr (kRun || !TAIL) {
                p = packs + k;
              } else {
                // A tail group's packs each where their elements are.
                const int64_t e =
                    first + int64_t{g} * kInt4Group + int64_t{k} * kPackElems;
                const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                    : e < (int64_t{1} << 31)
                                        ? int64_t{static_cast<uint32_t>(e) /
                                                  static_cast<uint32_t>(size_n)}
                                        : e / size_n;
                p = reinterpret_cast<V*>(to + row * stride_m +
                                         (e - row * size_n) * stride_n);
              }
              u32x4 raw;
              __builtin_memcpy(&raw, group[k], sizeof(raw));
              *(global_u32x4*)(p) = raw;
            }
          } else {
            static_assert(kRun, "an INT4 payload is dense");
            uint32_t encoded[kInt4GroupPacks][2];
            if constexpr (kRaw) {
#pragma unroll
              for (int k = 0; k < kInt4GroupPacks; ++k) {
                encoded[k][0] = group[k][0];
                encoded[k][1] = group[k][1];
              }
            } else {
              quantize(group, encoded);
            }
            if (g >= (TAIL ? static_cast<int>(int4_groups(cols))
                           : cols / kInt4Group))
              continue;
            const int64_t at = first + int64_t{offs_m} * stride_m;
            uint8_t* const values = reinterpret_cast<uint8_t*>(output) + at / 2;
            __fp16* const scales =
                reinterpret_cast<__fp16*>(reinterpret_cast<uint8_t*>(output) +
                                          int4_scales_offset(size_m, size_n)) +
                at / kInt4Group;
            uint32_t value_at = static_cast<uint32_t>(g) * 16;
            uint32_t scale_at = static_cast<uint32_t>(g) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int words_in =
                cols / (kInt4Group / kInt4GroupPacks) - g * kInt4GroupPacks;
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
  }
}

// THE NEXT PRIMITIVES (next::, the phase-level ones the stages move to; the
// per-tile leaves above go when the last stage has moved, and next:: with
// them). A phase is a block's tiles of it: the tiles first, first + grid, ...,
// a chunk's rows of them at most, k the tile's index among them.
namespace next {

// A simple_push two-shot send (the reduce-scatter's): each of the phase's
// tiles, loaded from the input at slice w's place, into receiver w's inbox at
// this rank's slot, at the rows of the block's k-th tile of the phase, in the
// next step's bank; then the phase posted, one added to every peer's counters
// (their tail from this rank, COUNTERS), once, however many tiles the block
// had. A lane group a receiver, w.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL, Walk WALK>
DINLINE void send_simple_push(const DTYPE* input_ptr, int64_t input_stride_m,
                              int64_t input_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int first,
                              int tiles, int slice) {
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kLanes = BLOCK_X / WORLD;
  static_assert(kLanes * WORLD == BLOCK_X,
                "a block is a group of threads a rank");
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  constexpr Layout kTensor = CONTIGUOUS ? Layout::run : Layout::flat;
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // Rank w's share of the slices is slice long, the last one cut at the end.
  const int64_t total =
      WALK == Walk::rows ? int64_t{size_n} : int64_t{size_m} * size_n;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;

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

  // The phase's tiles.
  for (int tile = first, k = 0; k < per_phase && tile < tiles;
       tile += grid, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    int row = 0, lo = tile * kTileN;
    if constexpr (WALK == Walk::rows) {
      const int2 at = rows_walk_at(tile, (slice + kTileN - 1) / kTileN);
      row = at.x, lo = at.y * kTileN;
    }
    const int end_w = min(share_w, lo + kTileN);
    DTYPE part[1][kPacks][kPackElems] = {};
    if (end_w > lo)
      load<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
          input_ptr, w, slice, input_stride_m, input_stride_n, WORLD, size_m,
          size_n, size_m, end_w, part, row, lo, 1);
    const int cols = max(end_w - lo, 0);
    DTYPE* const to = reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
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
          bool ZERO_COPY, Walk WALK>
DINLINE void send_simple_pull(const DTYPE* input_ptr, int64_t input_stride_m,
                              int64_t input_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int first,
                              int tiles, int slice) {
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
    constexpr int kLanes = BLOCK_X / WORLD;
    static_assert(kLanes * WORLD == BLOCK_X,
                  "a block is a group of threads a rank");
    constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
    constexpr int kPacks =
        (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
    constexpr Layout kTensor = CONTIGUOUS ? Layout::run : Layout::flat;
    using V = vec<DTYPE, kPackElems>;
    using W = raw_t<sizeof(V)>;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (self < 0 || self >= protocol_buffers.inbox_size_slot))
      internal::check_failed();
    const int w = (self + tid / kLanes) % WORLD;
    // Rank w's share of the slices is slice long, the last one cut at the end.
    const int64_t total =
        WALK == Walk::rows ? int64_t{size_n} : int64_t{size_m} * size_n;
    const int share_w = static_cast<int>(
        max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
    const int grid = static_cast<int>(gridDim.x);
    const int per_phase = protocol_buffers.inbox_size_m;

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

    // The phase's tiles.
    for (int tile = first, k = 0; k < per_phase && tile < tiles;
         tile += grid, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      int row = 0, lo = tile * kTileN;
      if constexpr (WALK == Walk::rows) {
        const int2 at = rows_walk_at(tile, (slice + kTileN - 1) / kTileN);
        row = at.x, lo = at.y * kTileN;
      }
      const int end_w = min(share_w, lo + kTileN);
      DTYPE part[1][kPacks][kPackElems] = {};
      if (end_w > lo)
        load<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
            input_ptr, w, slice, input_stride_m, input_stride_n, WORLD, size_m,
            size_n, size_m, end_w, part, row, lo, 1);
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
  } else {
    (void)input_ptr, (void)input_stride_m, (void)input_stride_n, (void)size_m,
        (void)size_n, (void)first, (void)tiles, (void)slice;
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

// An LL one-shot send_all: the phase's tile (a block's one, `first`), loaded
// from the input (INT4: quantized once), to every rank, at this rank's slot of
// its inbox, at the block's own row, in the bank of the tile's step: the next
// after the one the block's last tile left, read from the wave's slot (STEPS).
// Half of each line is the data, half its row's step: the data is the signal,
// so nothing is posted.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void send_all_ll(const DTYPE* input_ptr, int64_t input_stride_m,
                         int64_t input_stride_n, int size_m, int size_n,
                         ProtocolBuffers& protocol_buffers, int first,
                         int tiles) {
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRows = 1;
  constexpr int kThreadsM = 1;
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems =
      kTilePackElems<Protocol::ll, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  constexpr bool kWhole = kPacks * kPackElems * kThreadsN == kTileN;
  using V = vec<DTYPE, kPackElems>;
  constexpr int kLines = QUANTIZE_INT4 || sizeof(V) <= kLinePayloadBytes
                             ? 1
                             : sizeof(V) / kLinePayloadBytes;
  static_assert((QUANTIZE_INT4 ? kPackElems == kInt4Group / kInt4GroupPacks
                               : sizeof(V) <= kLinePayloadBytes ||
                                     sizeof(V) % kLinePayloadBytes == 0) &&
                    kLines >= 1 && kLines <= 2 && sizeof(u32x4) == kLineBytes,
                "a pack is one or two lines, an INT4 pack a word of 8 values");
  constexpr int kLineScale = kLineBytes / kLinePayloadBytes;
  constexpr int64_t kElemBytes = QUANTIZE_INT4 ? 2 : int64_t{sizeof(DTYPE)};
  (void)tiles;

  // The phase's tile, loaded (and quantized once, to every rank).
  const int tiles_n = (size_n + kTileN - 1) / kTileN;
  const int tile_m = first / tiles_n * TILE_M,
            tile_n = first % tiles_n * kTileN;
  const int rows = min(TILE_M, size_m - tile_m);
  const int clip_n = kWhole ? size_n : min(size_n, tile_n + kTileN);
  const int cols = min(kTileN, size_n - tile_n);
  DTYPE mine[kRows][kPacks][kPackElems];
  load<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
      input_ptr, 0, 0, input_stride_m, input_stride_n, 1, size_m, size_n,
      size_m, clip_n, mine, tile_m, tile_n, 1);
  [[maybe_unused]] uint32_t payload[kRows][kPacks][2];
  if constexpr (QUANTIZE_INT4) {
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int p = 0; p < kPacks; ++p)
        quantize(reinterpret_cast<const DTYPE(&)[1][kPackElems]>(mine[i][p]),
                 reinterpret_cast<uint32_t (&)[1][2]>(payload[i][p]));
  }

  // This rank's slot in each receiver's inbox.
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int inbox_m = protocol_buffers.inbox_size_m;
  const int bank_rows = inbox_m / kLlBanks;
  const uint32_t half =
      static_cast<uint32_t>(protocol_buffers.inbox_stride_m * kElemBytes);
  const int64_t slot_bytes = int64_t{self} *
                             protocol_buffers.inbox_stride_slot * kElemBytes *
                             kLineScale;

  // This wave's step (STEPS), and the tile's: the next after the one the
  // block's last tile left (CONNECTION, types.cuh), of each row that exists.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const step_at =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
      int64_t{wave} * protocol_buffers.steps_stride_wave;
  const uint32_t last =
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const int tid = static_cast<int>(threadIdx.x);
  const int offs_m = static_cast<int>(blockIdx.x) * TILE_M;
  const int clip_m = offs_m + rows;
  uint32_t flags[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int row =
        offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
    // Left in a vector register: a readfirstlane is convergent, so a send to
    // each rank would keep its own, the sends' stores could not share a
    // branch, and each rank's address load would wait in its own.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }

  // Every rank.
#pragma unroll
  for (int r = 0; r < WORLD; ++r) {
    // A block of BLOCK_Y rows of threads sends to r from the row that receives
    // its copy (recv_reduce_copy's rows): row r / (WORLD / BLOCK_Y).
    if constexpr (BLOCK_Y > 1)
      if (r / (WORLD / BLOCK_Y) !=
          __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)))
        continue;
    // One peer for the wave: its memory's address is scalar.
    const int owner = __builtin_amdgcn_readfirstlane(r);
    char* const slot =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, owner) +
        slot_bytes;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      if (!(kRows == 1 && kThreadsM == 1) && row_in >= clip_m) continue;
      const int row =
          row_in + static_cast<int>(flags[i] % kLlBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (row >= inbox_m || flags[i] == 0))
        internal::check_failed();
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        // A lane past the tile stores nothing: recv_reduce_copy waits on the
        // tile's lanes alone, and a lane clamped onto the last pack wrote that
        // line with its own wave's flag, so a wave a step behind tore a later
        // step's line (block 256 at tile 512: a whole wave past the tile;
        // 2026-12-03).
        if (col >= cols / kPackElems) continue;
        uint32_t words[2 * kLines] = {};
        if constexpr (QUANTIZE_INT4) {
          words[0] = payload[i][p][0];
          words[1] = payload[i][p][1];
        } else {
          __builtin_memcpy(words, mine[i][p], sizeof(V));
        }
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
}

// A Lamport one-shot send_all: the phase's tile (a block's one, `first`),
// loaded from the input, to every rank, at this rank's slot of its inbox, at
// the block's own row, in the bank of the tile's step: the next after the one
// the block's last tile left, read from the wave's slot (STEPS). Each pack
// goes whole, a sentinel element made 0x7fff: the data is the signal, so
// nothing is posted.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void send_all_lamport(const DTYPE* input_ptr, int64_t input_stride_m,
                              int64_t input_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int first,
                              int tiles) {
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
  static_assert(!QUANTIZE_INT4 && sizeof(DTYPE) == 2,
                "the sentinel is a 2-byte NaN");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRows = 1;
  constexpr int kThreadsM = 1;
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems =
      kTilePackElems<Protocol::lamport, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  constexpr bool kWhole = kPacks * kPackElems * kThreadsN == kTileN;
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  constexpr int kHalves = sizeof(V) / 2;
  (void)tiles;

  // The phase's tile, loaded.
  const int tiles_n = (size_n + kTileN - 1) / kTileN;
  const int tile_m = first / tiles_n * TILE_M,
            tile_n = first % tiles_n * kTileN;
  const int rows = min(TILE_M, size_m - tile_m);
  const int clip_n = kWhole ? size_n : min(size_n, tile_n + kTileN);
  const int cols = min(kTileN, size_n - tile_n);
  DTYPE mine[kRows][kPacks][kPackElems];
  load<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
      input_ptr, 0, 0, input_stride_m, input_stride_n, 1, size_m, size_n,
      size_m, clip_n, mine, tile_m, tile_n, 1);

  // This rank's slot in each receiver's inbox.
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int inbox_m = protocol_buffers.inbox_size_m;
  const int bank_rows = inbox_m / kLamportBanks;
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});
  const int64_t slot_bytes = int64_t{self} *
                             protocol_buffers.inbox_stride_slot *
                             int64_t{sizeof(DTYPE)};

  // This wave's step (STEPS), and the tile's: the next after the one the
  // block's last tile left (CONNECTION, types.cuh), of each row that exists.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    internal::check_failed();
  uint32_t* const step_at =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
      int64_t{wave} * protocol_buffers.steps_stride_wave;
  const uint32_t last =
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const int tid = static_cast<int>(threadIdx.x);
  const int offs_m = static_cast<int>(blockIdx.x) * TILE_M;
  const int clip_m = offs_m + rows;
  uint32_t flags[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int row =
        offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
    // Left in a vector register: a readfirstlane is convergent, so a send to
    // each rank would keep its own, the sends' stores could not share a
    // branch, and each rank's address load would wait in its own.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }

  // Every rank.
#pragma unroll
  for (int r = 0; r < WORLD; ++r) {
    // A block of BLOCK_Y rows of threads sends to r from the row that receives
    // its copy (recv_reduce_copy's rows): row r / (WORLD / BLOCK_Y).
    if constexpr (BLOCK_Y > 1)
      if (r / (WORLD / BLOCK_Y) !=
          __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)))
        continue;
    // One peer for the wave: its memory's address is scalar.
    const int owner = __builtin_amdgcn_readfirstlane(r);
    char* const slot =
        ptr_array_at(protocol_buffers.inbox_ptr_array,
                     protocol_buffers.inbox_ptr_array_size, owner) +
        slot_bytes;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      if (!(kRows == 1 && kThreadsM == 1) && row_in >= clip_m) continue;
      const int row =
          row_in + static_cast<int>(flags[i] % kLamportBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (row >= inbox_m || flags[i] == 0))
        internal::check_failed();
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        uint16_t h[kHalves];
        __builtin_memcpy(h, mine[i][p], sizeof(h));
#pragma unroll
        for (int e = 0; e < kHalves; ++e)
          if (h[e] == kLamportEmpty) h[e] = 0x7fff;
        W w;
        __builtin_memcpy(&w, h, sizeof(w));
        uint32_t at = static_cast<uint32_t>(row) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        __builtin_nontemporal_store(
            w, (__attribute__((address_space(1))) W*)(slot + at));
      }
    }
  }
}

// A simple_push one-shot send_all: each of the phase's tiles, loaded from the
// input, into every rank's inbox at this rank's slot, at the row of the
// block's k-th tile of the phase, in the next step's bank, one receiver a
// wave; then the phase posted, one added to every peer's counters (their tail
// from this rank, COUNTERS), once, however many tiles the block had.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, Walk WALK>
DINLINE void send_all_simple_push(const DTYPE* input_ptr,
                                  int64_t input_stride_m,
                                  int64_t input_stride_n, int size_m,
                                  int size_n, ProtocolBuffers& protocol_buffers,
                                  int first, int tiles) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_push tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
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
  constexpr bool kWhole = kPacks * kPackElems * kThreadsN == kTileN;
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int tiles_n = (size_n + kTileN - 1) / kTileN;
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;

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
  const int64_t slot_offset = region + int64_t{self} *
                                           protocol_buffers.inbox_stride_slot *
                                           int64_t{sizeof(DTYPE)};
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = first, k = 0; k < per_phase && tile < tiles;
       tile += grid, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    const int2 at = WALK == Walk::rows
                        ? rows_walk_at(tile, tiles_n)
                        : make_int2(tile / tiles_n, tile % tiles_n);
    const int tile_m = at.x * TILE_M, tile_n = at.y * kTileN;
    const int clip_n = kWhole ? size_n : min(size_n, tile_n + kTileN);
    const int cols = min(kTileN, size_n - tile_n);
    DTYPE mine[1][kPacks][kPackElems];
    load<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        input_ptr, 0, 0, input_stride_m, input_stride_n, 1, size_m, size_n,
        size_m, clip_n, mine, tile_m, tile_n, 1);
    // Every rank, one for the wave: its memory's address is scalar.
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      const int owner = __builtin_amdgcn_readfirstlane(r);
      char* const slot =
          ptr_array_at(protocol_buffers.inbox_ptr_array,
                       protocol_buffers.inbox_ptr_array_size, owner) +
          slot_offset;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        W w;
        __builtin_memcpy(&w, mine[0][p], sizeof(w));
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        *(__attribute__((address_space(1))) W*)(slot + at) = w;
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

// A simple_pull one-shot send_all: each of the phase's tiles, loaded from the
// input, into this rank's own inbox, a copy at every receiver's slot (a
// connection a pair of ranks, NCCL's), at the row of the block's k-th tile of
// the phase, in the next step's bank; then the phase posted, once.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, Walk WALK>
DINLINE void send_all_simple_pull(const DTYPE* input_ptr,
                                  int64_t input_stride_m,
                                  int64_t input_stride_n, int size_m,
                                  int size_n, ProtocolBuffers& protocol_buffers,
                                  int first, int tiles) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_pull tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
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
  constexpr bool kWhole = kPacks * kPackElems * kThreadsN == kTileN;
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int tiles_n = (size_n + kTileN - 1) / kTileN;
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;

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
  const int64_t slot_bytes =
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)};
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});
  // This rank's own inbox: its address is scalar.
  char* const output = static_cast<char*>(ptr_array_at(
                           protocol_buffers.inbox_ptr_array,
                           protocol_buffers.inbox_ptr_array_size, self)) +
                       region;

  // The phase's tiles.
  for (int tile = first, k = 0; k < per_phase && tile < tiles;
       tile += grid, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    const int2 at = WALK == Walk::rows
                        ? rows_walk_at(tile, tiles_n)
                        : make_int2(tile / tiles_n, tile % tiles_n);
    const int tile_m = at.x * TILE_M, tile_n = at.y * kTileN;
    const int clip_n = kWhole ? size_n : min(size_n, tile_n + kTileN);
    const int cols = min(kTileN, size_n - tile_n);
    DTYPE mine[1][kPacks][kPackElems];
    load<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        input_ptr, 0, 0, input_stride_m, input_stride_n, 1, size_m, size_n,
        size_m, clip_n, mine, tile_m, tile_n, 1);
    // A copy at every reader's slot.
#pragma unroll
    for (int reader = 0; reader < WORLD; ++reader) {
      char* const slot = output + int64_t{reader} * slot_bytes;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        W w;
        __builtin_memcpy(&w, mine[0][p], sizeof(w));
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        *(__attribute__((address_space(1))) W*)(slot + at) = w;
      }
    }
  }

  // The phase posted: the block's stores landed, then one more to each peer's
  // tail, a lane a peer. The readers' wait advances the step.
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

}  // namespace next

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

namespace next {

// A two-shot's send (the reduce-scatter's), a phase of it: the block's tiles
// first, first + grid, ... of the input's slices (tiles of them, a slice
// `slice` elements of the size_m x size_n input), each to its lane group's
// receiver, by PROTOCOL's leaf, then the phase posted once. The step is
// advanced by the readers' wait (recv_reduce_send's), not here.
template <Protocol PROTOCOL, typename DTYPE, int WORLD, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS,
          bool TAIL, bool ZERO_COPY, Walk WALK = Walk::interleaved>
DINLINE void send(const DTYPE* input_ptr, int64_t input_stride_m,
                  int64_t input_stride_n, int size_m, int size_n,
                  ProtocolBuffers& protocol_buffers, int first, int tiles,
                  int slice) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "a two-shot phase is simple_push's or simple_pull's (ll's and lamport's "
      "come with the one-shot's)");
  static_assert(!ZERO_COPY || PROTOCOL == Protocol::simple_pull,
                "ZERO_COPY is simple_pull's");
  static_assert(!ZERO_COPY || WALK == Walk::interleaved,
                "a ZERO_COPY tile is read where it lies, along the slice");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::next::send_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                     WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                                     WALK>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, first, tiles, slice);
  else
    internal::next::send_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                     WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                                     ZERO_COPY, WALK>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, first, tiles, slice);
}

// A one-shot's send_all, a phase of it: the block's tiles first, first +
// grid, ... (tiles of them, TILE_M x TILE_N of the size_m x size_n input, a
// Simple phase a chunk's rows of them, an LL or Lamport phase one), each
// loaded and sent whole to every rank, by PROTOCOL's leaf. A Simple phase is
// then posted once; LL's and Lamport's data is its own signal. The step is
// advanced by the readers' recv_reduce_copy, not here.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, Walk WALK = Walk::interleaved>
DINLINE void send_all(const DTYPE* input_ptr, int64_t input_stride_m,
                      int64_t input_stride_n, int size_m, int size_n,
                      ProtocolBuffers& protocol_buffers, int first, int tiles) {
  static_assert(WALK == Walk::interleaved ||
                    PROTOCOL == Protocol::simple_push ||
                    PROTOCOL == Protocol::simple_pull,
                "a rows walk is the Simple protocols'");
  if constexpr (PROTOCOL == Protocol::ll)
    internal::next::send_all_ll<QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                                BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, first, tiles);
  else if constexpr (PROTOCOL == Protocol::lamport)
    internal::next::send_all_lamport<QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
                                     TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                     PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, first, tiles);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    internal::next::send_all_simple_push<QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
                                         TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                         PACK_BYTES, WALK>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, first, tiles);
  else
    internal::next::send_all_simple_pull<QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
                                         TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                         PACK_BYTES, WALK>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, first, tiles);
}

}  // namespace next

}  // namespace hip_custom_communicator
