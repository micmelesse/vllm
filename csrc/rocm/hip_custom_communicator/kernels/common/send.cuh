#pragma once

// send: a phase's tiles into peers' memory, by its protocol. next::send() is a
// two-shot's phase of it (simple_push, simple_pull), next::send_all() a
// one-shot's (the whole tile to every rank; ll, lamport, simple_push,
// simple_pull). Their leaves, in internal::next, each do all the phase does
// for their protocol, top to bottom: its step, its loads, its stores and its
// post (Simple; LL's and Lamport's data is the signal).

#include "load.cuh"
#include "quantize.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// THE PRIMITIVES (next::, phase-level). A phase is a block's tiles of it: the
// tiles first, first + grid, ..., a chunk's rows of them at most, k the tile's
// index among them.
namespace next {

// A simple_push two-shot send (the reduce-scatter's): each of the phase's
// tiles, loaded from the input at slice w's place, into receiver w's inbox at
// this rank's slot, at the rows of the block's k-th tile of the phase, in the
// next step's bank; then the phase posted, one added to every peer's counters
// (their tail from this rank, COUNTERS), once, however many tiles the block
// had. A lane group a receiver, w.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool QUANTIZE_INT4, Walk WALK>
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
  // INT4: a group a lane, the shares whole groups.
  constexpr int kTileN =
      QUANTIZE_INT4 ? kLanes * kInt4Group
                    : (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr Layout kGroupTensor =
      CONTIGUOUS ? Layout::group_run : Layout::group_flat;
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

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4
          ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                   protocol_buffers.inbox_size_m,
                               protocol_buffers.inbox_size_n)
          : 0;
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
    if constexpr (QUANTIZE_INT4) {
      DTYPE part[1][kInt4GroupPacks][kPackElems] = {};
      if (end_w > lo)
        load<WORLD, WORLD, BLOCK_X, WAVE_SIZE, false, kGroupTensor, TAIL>(
            input_ptr, w, slice, input_stride_m, input_stride_n, WORLD, size_m,
            size_n, size_m, end_w, part, row, lo, 1);
      // Every lane quantizes (its scale's max crosses lanes), then stores its
      // group if the tile has it.
      uint32_t encoded[1][kInt4GroupPacks][2];
      quantize(part, encoded);
      int4_put<TAIL>(output, slot + int64_t{k} * stride_m, scales_offset,
                     tid % kLanes, max(end_w - lo, 0), encoded[0]);
    } else {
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
          bool ZERO_COPY, bool QUANTIZE_INT4, Walk WALK>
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
    // INT4: a group a lane, the shares whole groups.
    constexpr int kTileN =
        QUANTIZE_INT4 ? kLanes * kInt4Group
                      : (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
    constexpr Layout kGroupTensor =
        CONTIGUOUS ? Layout::group_run : Layout::group_flat;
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

    [[maybe_unused]] const int64_t scales_offset =
        QUANTIZE_INT4
            ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                     protocol_buffers.inbox_size_m,
                                 protocol_buffers.inbox_size_n)
            : 0;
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
      if constexpr (QUANTIZE_INT4) {
        DTYPE part[1][kInt4GroupPacks][kPackElems] = {};
        if (end_w > lo)
          load<WORLD, WORLD, BLOCK_X, WAVE_SIZE, false, kGroupTensor, TAIL>(
              input_ptr, w, slice, input_stride_m, input_stride_n, WORLD,
              size_m, size_n, size_m, end_w, part, row, lo, 1);
        // Every lane quantizes (its scale's max crosses lanes), then stores its
        // group if the tile has it.
        uint32_t encoded[1][kInt4GroupPacks][2];
        quantize(part, encoded);
        int4_put<TAIL>(output, slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_w - lo, 0), encoded[0]);
      } else {
        DTYPE part[1][kPacks][kPackElems] = {};
        if (end_w > lo)
          load<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
              input_ptr, w, slice, input_stride_m, input_stride_n, WORLD,
              size_m, size_n, size_m, end_w, part, row, lo, 1);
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

namespace next {

// A two-shot's send (the reduce-scatter's), a phase of it: the block's tiles
// first, first + grid, ... of the input's slices (tiles of them, a slice
// `slice` elements of the size_m x size_n input), each to its lane group's
// receiver, by PROTOCOL's leaf, then the phase posted once. The step is
// advanced by the readers' wait (recv_reduce_send's), not here.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY,
          Walk WALK = Walk::interleaved>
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
  static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                "a ZERO_COPY tile is read as written: exact");
  static_assert(!ZERO_COPY || WALK == Walk::interleaved,
                "a ZERO_COPY tile is read where it lies, along the slice");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::next::send_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                     WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                                     QUANTIZE_INT4, WALK>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, first, tiles, slice);
  else
    internal::next::send_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                     WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                                     ZERO_COPY, QUANTIZE_INT4, WALK>(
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
