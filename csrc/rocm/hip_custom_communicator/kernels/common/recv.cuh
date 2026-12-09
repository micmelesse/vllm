#pragma once

// recv: a peer's data into registers, by its protocol. recv() picks the
// protocol's leaf (recv_ll, recv_lamport, recv_simple_push, recv_simple_pull);
// each leaf does all its protocol does, top to bottom: its step, where its tile
// is, its flags and its loads.
// next::recv() is a two-shot's phase of it (THE NEXT PRIMITIVES, the
// stages' to move to; the per-tile recv() goes when the last has moved):
// its leaves, in internal::next, each the phase's whole, its wait, its loads
// and its stores.

#include "dequantize.cuh"
#include "store.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// An LL recv: the copies of the writers from input_rank on, in this rank's
// inbox, at the block's own row (a tile a block a phase, k 0), in the bank of
// the tile's step: the next after the one the block's last tile left, read
// from the wave's slot (STEPS), and written back once the tile is read. Of the
// rows, `rows` exist, of `cols` columns. Each line is polled until it carries
// its row's step. A block of BLOCK_Y rows of threads, each the same tile: row
// y reads the copies of writers input_rank + y * kRanks on, then the rows
// exchange them, and every row ends with every writer's copy.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename OUTPUT>
DINLINE void recv_ll(ProtocolBuffers& protocol_buffers, int input_rank,
                     int rows, int cols, int64_t place, int k, OUTPUT& output) {
  static_assert(!ZERO_COPY,
                "LL's reader polls the flag in the data it was sent: there is "
                "nothing to read at the source (ZERO_COPY is simple_pull's)");
  static_assert(LAYOUT == Layout::tile, "LL lines sit in a tile");
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
  static_assert(std::rank_v<OUTPUT> == 4 && std::extent_v<OUTPUT, 0> == WORLD &&
                    WORLD % BLOCK_Y == 0,
                "rows of threads read every writer's copy, whole rows each");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRanks = WORLD / BLOCK_Y;
  constexpr int kRows = std::extent_v<OUTPUT, 1>;
  constexpr int kPacks = std::extent_v<OUTPUT, 2>;
  constexpr int kPackElems = std::extent_v<OUTPUT, 3>;
  using U = std::remove_all_extents_t<OUTPUT>;
  using Got = U[kRanks][kRows][kPacks][kPackElems];
  constexpr bool kRaw = std::is_same_v<U, uint32_t>;
  static_assert(!kRaw || (QUANTIZE_INT4 && kPackElems == 2),
                "uint32_t registers are an INT4 payload's words and scales");
  constexpr int kThreadsM = TILE_M / kRows;
  constexpr int kThreadsN = BLOCK_X / kThreadsM;
  static_assert(kThreadsM * kRows == TILE_M, "a tile is whole rows a thread");
  static_assert(kThreadsM * kThreadsN == BLOCK_X, "the layout is the block");
  using V = vec<U, kPackElems>;
  constexpr int kElems = kRaw ? kInt4Group / kInt4GroupPacks : kPackElems;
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
  (void)place;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k != 0) internal::check_failed();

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
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave;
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
    // Left in a vector register, as send's: a readfirstlane here, after the
    // sends' lane-masked stores, would wait for those stores to complete.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }

  // This rank's inbox, its address scalar, at the slots of this row's writers.
  const int y =
      BLOCK_Y == 1
          ? 0
          : __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int writer = input_rank + y * kRanks;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (writer < 0 || writer + kRanks > protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int self = protocol_buffers.rank;
  const void* const inbox =
      __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
              protocol_buffers.inbox_ptr_array_size == 1
          ? protocol_buffers.inbox_ptr_array[0]
          : ptr_array_at(protocol_buffers.inbox_ptr_array,
                         protocol_buffers.inbox_ptr_array_size, self);
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot;
  const int size_m = protocol_buffers.inbox_size_m;
  const char* const first =
      reinterpret_cast<const char*>(inbox) +
      int64_t{writer} * stride_slot * int64_t{sizeof(U)} * kLineScale;
  const uint32_t slot_bytes =
      static_cast<uint32_t>(stride_slot * int64_t{sizeof(U)} * kLineScale);
  const uint32_t half = static_cast<uint32_t>(protocol_buffers.inbox_stride_m *
                                              int64_t{sizeof(U)});
  const int bank_rows = size_m / kLlBanks;

  // Each line's place, and whether it is the tile's (a lane past it reads the
  // last pack and waits on nothing).
  uint32_t line_at[kRows][kPacks];
  bool waits[kRows][kPacks];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
#pragma unroll
    for (int k = 0; k < kPacks; ++k) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      const int row =
          row_in + static_cast<int>(flags[i] % kLlBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (row < 0 || row >= size_m || flags[i] == 0))
        internal::check_failed();
      const int n = tid % kThreadsN + k * kThreadsN;
      const int pack = n < cols / kElems ? n : cols / kElems - 1;
      line_at[i][k] = static_cast<uint32_t>(row) * half * kLineScale +
                      static_cast<uint32_t>(pack) * uint32_t{kLineBytes};
      waits[i][k] = row_in < clip_m && n < cols / kElems;
    }

  // Polled until every line the tile has carries its row's step.
  uint32_t* const status_ptr = protocol_buffers.status_ptr;
  const int64_t status_stride_field = protocol_buffers.status_stride_field;
  u32x4 got[kRanks][kRows][kPacks][kLines];
  const uint64_t t0 = wall_clock64();
  for (uint32_t n = 1;; ++n) {
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int k = 0; k < kPacks; ++k)
#pragma unroll
          for (int h = 0; h < kLines; ++h) {
            uint32_t at = static_cast<uint32_t>(c) * slot_bytes +
                          line_at[i][k] + h * half;
            asm volatile("" : "+v"(at));
            got[c][i][k][h] =
                __builtin_nontemporal_load((const global_u32x4*)(first + at));
          }

    asm volatile("" ::: "memory");
    bool missing = false;
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int k = 0; k < kPacks; ++k)
#pragma unroll
          for (int h = 0; h < kLines; ++h)
            // & not &&: no branch, so each load is waited for here and not
            // again after the loop, behind the stores that follow it.
            missing |= waits[i][k] & (got[c][i][k][h][1] != flags[i] ||
                                      got[c][i][k][h][3] != flags[i]);

    if (__builtin_amdgcn_ballot_w64(missing) == 0) break;
    if ((n & 255u) != 0) continue;

    const uint64_t waited = wall_clock64() - t0;
    const bool aborted =
        __scoped_atomic_load_n(
            status_ptr +
                static_cast<int64_t>(StatusField::abort) * status_stride_field,
            __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0;
    if (__builtin_amdgcn_ballot_w64(aborted) == 0 &&
        waited <= protocol_buffers.timeout_ticks)
      continue;
    if (!aborted) {
      uint32_t peer = 0, seen = flags[0], want = flags[0];
#pragma unroll
      for (int c = 0; c < kRanks; ++c)
#pragma unroll
        for (int i = 0; i < kRows; ++i)
#pragma unroll
          for (int k = 0; k < kPacks; ++k)
#pragma unroll
            for (int h = 0; h < kLines; ++h)
              if (waits[i][k] && (got[c][i][k][h][1] != flags[i] ||
                                  got[c][i][k][h][3] != flags[i])) {
                peer = writer + c;
                seen = got[c][i][k][h][1];
                want = flags[i];
              }
      give_up(status_ptr, status_stride_field,
              protocol_buffers.status_size_field, Where::start, self, peer,
              seen, want, waited);
    }
    __builtin_amdgcn_endpgm();
  }

  // The data, out of the lines' halves: into the output (one row of threads),
  // or this row's copies (several, exchanged next).
  Got row_copies;
  Got& into = BLOCK_Y == 1 ? reinterpret_cast<Got&>(output) : row_copies;
#pragma unroll
  for (int c = 0; c < kRanks; ++c)
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int k = 0; k < kPacks; ++k) {
        if constexpr (QUANTIZE_INT4 && kRaw) {
          into[c][i][k][0] = got[c][i][k][0][0];
          into[c][i][k][1] = got[c][i][k][0][2];
        } else if constexpr (QUANTIZE_INT4) {
          // A line past the tile was not waited for and holds whatever the
          // inbox last held: it goes nowhere, so it is not decoded (a
          // checked build's dequantize rejects a scale no rank wrote).
          if (!waits[i][k]) {
#pragma unroll
            for (int j = 0; j < kPackElems; ++j) into[c][i][k][j] = {};
            continue;
          }
          uint32_t line[4];
          // Copy the payload out whole. Reading it as vector elements
          // decoded the wrong word.
          __builtin_memcpy(line, &got[c][i][k][0], sizeof(line));
          const uint32_t encoded[2] = {line[0], line[2]};
          dequantize(encoded, into[c][i][k]);
        } else {
          uint32_t words[2 * kLines];
#pragma unroll
          for (int h = 0; h < kLines; ++h) {
            words[2 * h] = got[c][i][k][h][0];
            words[2 * h + 1] = got[c][i][k][h][2];
          }
          __builtin_memcpy(into[c][i][k], words, sizeof(V));
        }
      }
  if constexpr (BLOCK_Y > 1) {
    __shared__ U exchanged[WORLD][BLOCK_X][kRows][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
      __builtin_memcpy(exchanged[y * kRanks + c][tid], into[c],
                       sizeof(into[c]));
    __syncthreads();
#pragma unroll
    for (int c = 0; c < WORLD; ++c)
      __builtin_memcpy(output[c], exchanged[c][tid], sizeof(output[c]));
    // Read before any row writes the next call's.
    __syncthreads();
  }

  // The step advanced a tile (CONNECTION: the block's next tile starts from
  // this one's): this wave's slot, and wave 0 the slots of the waves the block
  // does not have (a lane each: no wave reads them in this launch).
  const uint32_t advanced = flags[0];
  __scoped_atomic_store_n(step_at, advanced, __ATOMIC_RELAXED,
                          __MEMORY_SCOPE_SYSTEM);
  if constexpr (kWaves < kStepWaves) {
    const int lane = static_cast<int>(threadIdx.x) % WAVE_SIZE;
    if (wave == 0 && lane >= kWaves && lane < kStepWaves)
      __scoped_atomic_store_n(
          block_steps + int64_t{lane} * protocol_buffers.steps_stride_wave,
          advanced, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// A Lamport recv: the copies of the writers from input_rank on, in this rank's
// inbox, at the block's own row (a tile a block a phase, k 0), in the bank of
// the tile's step: the next after the one the block's last tile left, read
// from the wave's slot (STEPS), and written back once the tile is read. Of the
// rows, `rows` exist, of `cols` columns. Each pack is polled until no element
// is the sentinel, then re-armed. A block of BLOCK_Y rows of threads, each the
// same tile: row y reads the copies of writers input_rank + y * kRanks on,
// then the rows exchange them, and every row ends with every writer's copy.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename OUTPUT>
DINLINE void recv_lamport(ProtocolBuffers& protocol_buffers, int input_rank,
                          int rows, int cols, int64_t place, int k,
                          OUTPUT& output) {
  static_assert(!ZERO_COPY,
                "Lamport's reader polls the data it was sent: there is nothing "
                "to read at the source (ZERO_COPY is simple_pull's)");
  static_assert(LAYOUT == Layout::tile, "Lamport lines sit in a tile");
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
  static_assert(std::rank_v<OUTPUT> == 4 && std::extent_v<OUTPUT, 0> == WORLD &&
                    WORLD % BLOCK_Y == 0,
                "rows of threads read every writer's copy, whole rows each");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRanks = WORLD / BLOCK_Y;
  constexpr int kRows = std::extent_v<OUTPUT, 1>;
  constexpr int kPacks = std::extent_v<OUTPUT, 2>;
  constexpr int kPackElems = std::extent_v<OUTPUT, 3>;
  using U = std::remove_all_extents_t<OUTPUT>;
  using Got = U[kRanks][kRows][kPacks][kPackElems];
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
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave;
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
    // Left in a vector register, as send's: a readfirstlane here, after the
    // sends' lane-masked stores, would wait for those stores to complete.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }

  // This rank's inbox, its address scalar, at the slots of this row's writers.
  const int y =
      BLOCK_Y == 1
          ? 0
          : __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int writer = input_rank + y * kRanks;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (writer < 0 || writer + kRanks > protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int self = protocol_buffers.rank;
  const void* const inbox =
      __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
              protocol_buffers.inbox_ptr_array_size == 1
          ? protocol_buffers.inbox_ptr_array[0]
          : ptr_array_at(protocol_buffers.inbox_ptr_array,
                         protocol_buffers.inbox_ptr_array_size, self);
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot;
  const int size_m = protocol_buffers.inbox_size_m;
  char* const first = const_cast<char*>(reinterpret_cast<const char*>(inbox)) +
                      int64_t{writer} * stride_slot * int64_t{sizeof(U)};
  const uint32_t slot_bytes =
      static_cast<uint32_t>(stride_slot * int64_t{sizeof(U)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(U)});
  const int bank_rows = size_m / kLamportBanks;

  // Each pack's place, and whether it is the tile's (a lane past it reads the
  // last pack and waits on nothing).
  uint32_t at[kRows][kPacks];
  bool waits[kRows][kPacks];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
#pragma unroll
    for (int k = 0; k < kPacks; ++k) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      const int row =
          row_in + static_cast<int>(flags[i] % kLamportBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (row < 0 || row >= size_m || flags[i] == 0))
        internal::check_failed();
      const int n = tid % kThreadsN + k * kThreadsN;
      const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
      at[i][k] = static_cast<uint32_t>(row) * row_bytes +
                 static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
      waits[i][k] = row_in < clip_m && n < cols / kPackElems;
    }

  // Polled until no pack the tile has holds the sentinel.
  uint32_t* const status_ptr = protocol_buffers.status_ptr;
  const int64_t status_stride_field = protocol_buffers.status_stride_field;
  W got[kRanks][kRows][kPacks];
  bool empty[kRanks][kRows][kPacks];
  const uint64_t t0 = wall_clock64();
  for (uint32_t n = 1;; ++n) {
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          uint32_t a = static_cast<uint32_t>(c) * slot_bytes + at[i][k];
          asm volatile("" : "+v"(a));
          got[c][i][k] = __builtin_nontemporal_load(
              (const __attribute__((address_space(1))) W*)(first + a));
        }
    asm volatile("" ::: "memory");
    bool missing = false;
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          uint16_t h[kHalves];
          __builtin_memcpy(h, &got[c][i][k], sizeof(h));
          empty[c][i][k] = false;
#pragma unroll
          for (int e = 0; e < kHalves; ++e)
            empty[c][i][k] |= h[e] == kLamportEmpty;
          // & not &&, as LL's.
          missing |= waits[i][k] & empty[c][i][k];
        }

    if (__builtin_amdgcn_ballot_w64(missing) == 0) break;
    if ((n & 255u) != 0) continue;

    const uint64_t waited = wall_clock64() - t0;
    const bool aborted =
        __scoped_atomic_load_n(
            status_ptr +
                static_cast<int64_t>(StatusField::abort) * status_stride_field,
            __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0;
    if (__builtin_amdgcn_ballot_w64(aborted) == 0 &&
        waited <= protocol_buffers.timeout_ticks)
      continue;
    if (!aborted) {
      uint32_t peer = 0;
#pragma unroll
      for (int c = 0; c < kRanks; ++c)
#pragma unroll
        for (int i = 0; i < kRows; ++i)
#pragma unroll
          for (int k = 0; k < kPacks; ++k)
            if (waits[i][k] && empty[c][i][k]) peer = writer + c;
      give_up(status_ptr, status_stride_field,
              protocol_buffers.status_size_field, Where::start, self, peer,
              kLamportEmpty, flags[0], waited);
    }
    __builtin_amdgcn_endpgm();
  }

  // The data: into the output (one row of threads), or this row's copies
  // (several, exchanged next).
  Got row_copies;
  Got& into = BLOCK_Y == 1 ? reinterpret_cast<Got&>(output) : row_copies;
#pragma unroll
  for (int c = 0; c < kRanks; ++c)
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int k = 0; k < kPacks; ++k)
        __builtin_memcpy(into[c][i][k], &got[c][i][k], sizeof(V));

  // Re-arm what was read. A peer writes this bank again only after this
  // rank's sends two tiles on (three banks, CONNECTION), and those come
  // after this wave's next recv has polled: a wave's loads and stores
  // complete in the order it issues them, so a poll that returns has these
  // stores behind it.
  // No wait here or before the sends.
  W cleared;
  __builtin_memset(&cleared, 0xff, sizeof(cleared));
#pragma unroll
  for (int c = 0; c < kRanks; ++c)
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int k = 0; k < kPacks; ++k)
        if (waits[i][k])
          __builtin_nontemporal_store(
              cleared,
              (__attribute__((address_space(1)))
               W*)(first + static_cast<uint32_t>(c) * slot_bytes + at[i][k]));
  if constexpr (BLOCK_Y > 1) {
    __shared__ U exchanged[WORLD][BLOCK_X][kRows][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
      __builtin_memcpy(exchanged[y * kRanks + c][tid], into[c],
                       sizeof(into[c]));
    __syncthreads();
#pragma unroll
    for (int c = 0; c < WORLD; ++c)
      __builtin_memcpy(output[c], exchanged[c][tid], sizeof(output[c]));
    // Read before any row writes the next call's.
    __syncthreads();
  }

  // The step advanced a tile (CONNECTION: the block's next tile starts from
  // this one's): this wave's slot, and wave 0 the slots of the waves the block
  // does not have (a lane each: no wave reads them in this launch).
  const uint32_t advanced = flags[0];
  __scoped_atomic_store_n(step_at, advanced, __ATOMIC_RELAXED,
                          __MEMORY_SCOPE_SYSTEM);
  if constexpr (kWaves < kStepWaves) {
    const int lane = static_cast<int>(threadIdx.x) % WAVE_SIZE;
    if (wave == 0 && lane >= kWaves && lane < kStepWaves)
      __scoped_atomic_store_n(
          block_steps + int64_t{lane} * protocol_buffers.steps_stride_wave,
          advanced, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// A simple_push recv: the copies of the writers from input_rank on, in this
// rank's inbox, at each writer's slot, at the rows of the block's k-th tile of
// the phase, in the step's bank (sync, which waited for their rounds: their
// tails, COUNTERS). Of the rows, `rows` exist, of `cols` columns. An exact
// tile reads kCopies writers' copies; a flat walk one, input_rank its lane
// group's writer.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename OUTPUT>
DINLINE void recv_simple_push(ProtocolBuffers& protocol_buffers, int input_rank,
                              int rows, int cols, int64_t place, int k,
                              OUTPUT& output) {
  static_assert(!ZERO_COPY,
                "simple_push's writer stores into this rank's memory: the "
                "source is not here (ZERO_COPY is simple_pull's)");
  static_assert(BLOCK_Y == 1, "a Simple recv is one row of threads");
  static_assert(
      LAYOUT == Layout::tile || LAYOUT == Layout::run ||
          LAYOUT == Layout::flat || LAYOUT == Layout::group_run ||
          LAYOUT == Layout::group_flat,
      "an exact tile, or a flat walk: run or flat, or their INT4 groups");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  // Writers' copies ([copy][row][pack][element]), or one copy ([row][pack]
  // [element]).
  constexpr bool kSlots = std::rank_v<OUTPUT> == 4;
  constexpr int kCopies = kSlots ? std::extent_v<OUTPUT, 0> : 1;
  constexpr int kRows = std::extent_v < OUTPUT, kSlots ? 1 : 0 > ;
  constexpr int kPacks = std::extent_v < OUTPUT, kSlots ? 2 : 1 > ;
  constexpr int kPackElems = std::extent_v < OUTPUT, kSlots ? 3 : 2 > ;
  using U = std::remove_all_extents_t<OUTPUT>;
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

  // The inbox: this rank's, or each writer's. An INT4 group walk's rows are
  // every slot's: its scales follow them all.
  const int self = protocol_buffers.rank;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  const int size_m = kGroup ? protocol_buffers.inbox_size_slot *
                                  protocol_buffers.inbox_size_m
                            : protocol_buffers.inbox_size_m,
            size_n = protocol_buffers.inbox_size_n;

  // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
  // the wave's slot once a launch, then sync's, which also advances it.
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
  // The tile's rows, k's of the block's own region (REGIONS) in the step's
  // bank (sync).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  // This rank's inbox: its address is scalar.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
      region;
  const int tile_rows = LAYOUT == Layout::tile ? TILE_M : 1;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (k + 1) * tile_rows > protocol_buffers.inbox_size_m)
    internal::check_failed();
  const int offs_m = k * tile_rows;
  const int clip_m = offs_m + rows;
  const int tid = static_cast<int>(threadIdx.x);

  if constexpr (LAYOUT == Layout::tile) {
    static_assert(
        !QUANTIZE_INT4 && TILE_M == 1 && kSlots,
        "a simple_push tile is an exact one of one row, writers' copies");
    static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
    static_assert(kCopies <= WORLD, "a read is writers' copies");
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (input_rank < 0 ||
         input_rank + kCopies > protocol_buffers.inbox_size_slot))
      internal::check_failed();
    const uint32_t slot_bytes =
        static_cast<uint32_t>(stride_slot * int64_t{sizeof(U)});
    const uint32_t row_bytes =
        static_cast<uint32_t>(stride_m * int64_t{sizeof(U)});
    const char* const first =
        reinterpret_cast<const char*>(inbox) +
        int64_t{input_rank} * stride_slot * int64_t{sizeof(U)};
#pragma unroll
    for (int c = 0; c < kCopies; ++c) {
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        const int row_in =
            offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
        const int row = row_in < clip_m ? row_in : clip_m - 1;
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG && row >= size_m)
          internal::check_failed();
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          const int n = tid % kThreadsN + k * kThreadsN;
          const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
          uint32_t at = static_cast<uint32_t>(c) * slot_bytes +
                        static_cast<uint32_t>(row) * row_bytes +
                        static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(at));
          const W w = *(const __attribute__((address_space(1))) W*)(first + at);
          __builtin_memcpy(output[c][i][k], &w, sizeof(V));
        }
      }
    }
  } else {
    constexpr int kLanes = BLOCK_X / WORLD;
    static_assert(kLanes * WORLD == BLOCK_X,
                  "a block is a group of threads a rank");
    const U* const from =
        reinterpret_cast<const U*>(inbox) + int64_t{offs_m} * stride_m;
    const int64_t first = int64_t{input_rank} * stride_slot;
    if constexpr (!kGroup) {
      static_assert(!QUANTIZE_INT4 && !kSlots && kRows == 1,
                    "the flat walk reads one exact copy a row of threads");
#pragma unroll
      for (int k = 0; k < kPacks; ++k) {
        // A pack past the tile reads the tile's last: it goes nowhere.
        const int n = tid % kLanes + k * kLanes;
        const int col = n < cols / kPackElems ? n : cols / kPackElems - 1;
        const W* p;
        if constexpr (kRun) {
          uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(offset));
          p = reinterpret_cast<const W*>(
              reinterpret_cast<const char*>(from + first * stride_n) + offset);
        } else {
          // The pack's element e of the slot, its rows of size_n.
          const int64_t e = first + int64_t{col} * kPackElems;
          const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                              : e < (int64_t{1} << 31)
                                  ? int64_t{static_cast<uint32_t>(e) /
                                            static_cast<uint32_t>(size_n)}
                                  : e / size_n;
          p = reinterpret_cast<const W*>(from + row * stride_m +
                                         (e - row * size_n) * stride_n);
        }
        const W raw = *(const __attribute__((address_space(1))) W*)(p);
        __builtin_memcpy(output[0][k], &raw, sizeof(V));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    } else {
      // INT4 groups, a group at a time: kThreadsN lanes a group's turn. A group
      // past the tile reads the tile's last: it goes nowhere.
      static_assert(kRows == 1 && kPacks % kInt4GroupPacks == 0,
                    "a thread holds whole groups");
#pragma unroll
      for (int jg = 0; jg < kPacks / kInt4GroupPacks; ++jg) {
        const int p0 = jg * kInt4GroupPacks;
        const int g = jg * kThreadsN + tid % kThreadsN;
        const int at = TAIL ? min(g, static_cast<int>(int4_groups(cols)) - 1)
                            : min(g, cols / kInt4Group - 1);
        if constexpr (!QUANTIZE_INT4) {
          static_assert(!kSlots, "an exact group is one copy");
          static_assert(sizeof(V) % sizeof(u32x4) == 0,
                        "a pack is whole 16-byte loads");
          [[maybe_unused]] const V* group = nullptr;
          if constexpr (kRun) {
            uint32_t offset =
                static_cast<uint32_t>(at) * (kInt4Group * sizeof(U));
            asm volatile("" : "+v"(offset));
            group = reinterpret_cast<const V*>(
                reinterpret_cast<const char*>(from + first * stride_n) +
                offset);
          } else if constexpr (!TAIL) {
            const int64_t e = first + int64_t{at} * kInt4Group;
            const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                : e < (int64_t{1} << 31)
                                    ? int64_t{static_cast<uint32_t>(e) /
                                              static_cast<uint32_t>(size_n)}
                                    : e / size_n;
            group = reinterpret_cast<const V*>(from + row * stride_m +
                                               (e - row * size_n) * stride_n);
          }
          // A tail group's packs past the tile read its last, then are zeros.
          const int last = TAIL ? cols / kPackElems - 1 - at * kInt4GroupPacks
                                : kInt4GroupPacks;
#pragma unroll
          for (int k = 0; k < kInt4GroupPacks; ++k) {
            const int kk = TAIL && k >= last ? last : k;
            const V* pack;
            if constexpr (kRun || !TAIL) {
              pack = group + kk;
            } else {
              const int64_t e =
                  first + int64_t{at} * kInt4Group + int64_t{kk} * kPackElems;
              const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                  : e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
              pack = reinterpret_cast<const V*>(from + row * stride_m +
                                                (e - row * size_n) * stride_n);
            }
#pragma unroll
            for (int h = 0; h < static_cast<int>(sizeof(V) / sizeof(u32x4));
                 ++h) {
              const u32x4 raw =
                  *(const global_u32x4*)(reinterpret_cast<const char*>(pack) +
                                         h * sizeof(u32x4));
              __builtin_memcpy(reinterpret_cast<char*>(output[0][p0 + k]) +
                                   h * sizeof(u32x4),
                               &raw, sizeof(raw));
            }
          }
          if constexpr (TAIL) {
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k)
              if (k > last)
#pragma unroll
                for (int j = 0; j < kPackElems; ++j)
                  output[0][p0 + k][j] = static_cast<U>(0.0f);
          }
        } else {
          static_assert(kRaw && kRun,
                        "an INT4 group is read raw from a dense payload");
          // Each copy's payload, at its slot: of writers input_rank on.
          const int64_t scales_offset = int4_scales_offset(size_m, size_n);
          const uint8_t* values[kCopies];
          const __fp16* scales[kCopies];
#pragma unroll
          for (int c = 0; c < kCopies; ++c) {
            const int64_t slot =
                int64_t{kSlots ? (input_rank + c) % WORLD : input_rank} *
                    stride_slot +
                int64_t{offs_m} * stride_m;
            values[c] = reinterpret_cast<const uint8_t*>(inbox) + slot / 2;
            scales[c] =
                reinterpret_cast<const __fp16*>(
                    reinterpret_cast<const uint8_t*>(inbox) + scales_offset) +
                slot / kInt4Group;
          }
          uint32_t value_at = static_cast<uint32_t>(at) * 16;
          uint32_t scale_at = static_cast<uint32_t>(at) * kInt4ScaleBytes;
          asm volatile("" : "+v"(value_at));
          asm volatile("" : "+v"(scale_at));
          const int last =
              cols / (kInt4Group / kInt4GroupPacks) - 1 - at * kInt4GroupPacks;
#pragma unroll
          for (int c = 0; c < kCopies; ++c) {
            const u32x4 words = *(const global_u32x4*)(values[c] + value_at);
            const uint32_t scale = __builtin_bit_cast(
                uint16_t,
                *(const global_f16*)(reinterpret_cast<const char*>(scales[c]) +
                                     scale_at));
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              const uint32_t word = TAIL && k > last ? kInt4ZeroWord : words[k];
              if constexpr (kSlots) {
                output[c][0][p0 + k][0] = word;
                output[c][0][p0 + k][1] = scale;
              } else {
                output[0][p0 + k][0] = word;
                output[0][p0 + k][1] = scale;
              }
            }
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
  }
}

// A zero-copy recv: the writers' parts read where they are, each writer's
// registered input (ProtocolBuffers' inputs: no send wrote them anywhere), at
// `place`, the tile's first element in the tensor it is of, flat over its
// sizes, `cols` elements from there. No protocol's inbox, step or counter is
// read: the sync before it (a Simple protocol's) is what orders it. A flat
// walk (run or flat) reads one copy, input_rank its lane group's writer; a
// tile the copies of the writers from input_rank on, around the world, a
// thread its packs, the tile within one row of the input.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, typename OUTPUT>
DINLINE void recv_zero_copy(ProtocolBuffers& protocol_buffers, int input_rank,
                            int rows, int cols, int64_t place, int k,
                            OUTPUT& output) {
  static_assert(BLOCK_Y == 1, "a zero-copy recv is one row of threads");
  constexpr bool kSlots = std::rank_v<OUTPUT> == 4;
  constexpr int kCopies = kSlots ? std::extent_v<OUTPUT, 0> : 1;
  constexpr int kRows = std::extent_v < OUTPUT, kSlots ? 1 : 0 > ;
  constexpr int kPacks = std::extent_v < OUTPUT, kSlots ? 2 : 1 > ;
  constexpr int kPackElems = std::extent_v < OUTPUT, kSlots ? 3 : 2 > ;
  using U = std::remove_all_extents_t<OUTPUT>;
  using V = vec<U, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int tid = static_cast<int>(threadIdx.x);
  (void)rows;
  (void)k;
  if constexpr (LAYOUT == Layout::tile) {
    // A zero-copy tile: the copies of the writers from input_rank on (around
    // the world), each read from its writer's registered input, a thread its
    // packs of the tile. The tile is within one row of the input.
    static_assert(!QUANTIZE_INT4 && TILE_M == 1 && kSlots && kRows == 1 &&
                      kCopies <= WORLD,
                  "a zero-copy tile is an exact one of one row, writers' "
                  "copies");
    const int64_t inputs_stride_m = protocol_buffers.inputs_stride_m,
                  inputs_stride_n = protocol_buffers.inputs_stride_n;
    const int inputs_size_n = protocol_buffers.inputs_size_n;
    const int row = static_cast<int>(place / inputs_size_n);
    const int col = static_cast<int>(place - int64_t{row} * inputs_size_n);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (protocol_buffers.inputs_ptr_array == nullptr ||
         protocol_buffers.inputs_ptr_array_size != WORLD ||
         inputs_stride_n != 1 || inputs_size_n % kPackElems != 0 ||
         cols < kPackElems || place < 0 || input_rank < 0 ||
         input_rank >= WORLD || row >= protocol_buffers.inputs_size_m ||
         col + cols > inputs_size_n))
      internal::check_failed();
    // A pack past the tile reads the tile's last: it goes nowhere.
    const int last = cols / kPackElems - 1;
#pragma unroll
    for (int c = 0; c < kCopies; ++c) {
      // One writer for the block: its input's address is scalar.
      const U* const source =
          ptr_array_at<const U>(protocol_buffers.inputs_ptr_array,
                                protocol_buffers.inputs_ptr_array_size,
                                (input_rank + c) % WORLD) +
          int64_t{row} * inputs_stride_m + int64_t{col} * inputs_stride_n;
#pragma unroll
      for (int k = 0; k < kPacks; ++k) {
        const int n = tid + k * BLOCK_X;
        uint32_t offset =
            static_cast<uint32_t>(n < last ? n : last) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(offset));
        const W w = *(const __attribute__((address_space(1)))
                      W*)(reinterpret_cast<const char*>(source) + offset);
        __builtin_memcpy(output[c][0][k], &w, sizeof(V));
      }
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
  } else {
    constexpr int kLanes = BLOCK_X / WORLD;
    static_assert(kLanes * WORLD == BLOCK_X,
                  "a block is a group of threads a rank");
    static_assert(!QUANTIZE_INT4,
                  "an INT4 tile is quantized on the send, so it is not the "
                  "source: it keeps the copy");
    static_assert(LAYOUT == Layout::run || LAYOUT == Layout::flat,
                  "a zero-copy tile is the source's flat walk, run or flat");
    static_assert(!kSlots && kRows == 1,
                  "the flat walk reads one exact copy a row of threads");
    const int64_t inputs_stride_m = protocol_buffers.inputs_stride_m,
                  inputs_stride_n = protocol_buffers.inputs_stride_n;
    const int inputs_size_m = protocol_buffers.inputs_size_m,
              inputs_size_n = protocol_buffers.inputs_size_n;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (protocol_buffers.inputs_ptr_array == nullptr ||
         protocol_buffers.inputs_ptr_array_size != WORLD ||
         inputs_stride_n != 1 || inputs_size_n % kPackElems != 0 ||
         cols < kPackElems || place < 0 ||
         (LAYOUT == Layout::run &&
          inputs_stride_m != int64_t{inputs_size_n} * inputs_stride_n)))
      internal::check_failed();
    // The writer's input, a writer a lane group.
    const U* const source = lane_ptr_array_at<const U, WORLD>(
        protocol_buffers.inputs_ptr_array,
        protocol_buffers.inputs_ptr_array_size, input_rank);
    // A pack past the tile or the input reads the last pack of both, which is
    // the input's: those values go nowhere. Counted from `place` (the tile's
    // packs are few), so a pack's clamp is one 32-bit min.
    const int64_t total = int64_t{inputs_size_m} * inputs_size_n;
    const int64_t left = total - place;
    const int last =
        static_cast<int>((cols < left ? int64_t{cols} : left) / kPackElems) - 1;
#pragma unroll
    for (int k = 0; k < kPacks; ++k) {
      const int n = tid % kLanes + k * kLanes;
      const int64_t e = place + int64_t{n < last ? n : last} * kPackElems;
      const U* at;
      if constexpr (LAYOUT == Layout::run) {
        at = source + e;
      } else {
        const int64_t row = e < (int64_t{1} << 31)
                                ? int64_t{static_cast<uint32_t>(e) /
                                          static_cast<uint32_t>(inputs_size_n)}
                                : e / inputs_size_n;
        at = source + row * inputs_stride_m +
             (e - row * inputs_size_n) * inputs_stride_n;
      }
      const W w = *(const __attribute__((address_space(1))) W*)(at);
      __builtin_memcpy(output[0][k], &w, sizeof(V));
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
  }
}

// A simple_pull recv: the copies of the writers from input_rank on, each in
// its writer's own inbox at this rank's slot, at the rows of the block's k-th
// tile of the phase, in the step's bank (sync, which waited for them). Of the
// rows, `rows` exist, of `cols` columns. An exact tile reads kCopies writers'
// copies; a flat walk one, input_rank its lane group's writer, and a message
// sent to every rank (BROADCAST) at the writer's own slot, stored once. A
// ZERO_COPY tile is read from each writer's registered input instead
// (ProtocolBuffers' inputs: send wrote nothing), at `place`, the tile's first
// element in the tensor it is of, flat over its sizes, `cols` elements from
// there, in the input's layout (LAYOUT, run or flat); no step names it.
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Layout LAYOUT, bool TAIL, bool ZERO_COPY,
          bool BROADCAST, typename OUTPUT>
DINLINE void recv_simple_pull(ProtocolBuffers& protocol_buffers, int input_rank,
                              int rows, int cols, int64_t place, int k,
                              OUTPUT& output) {
  static_assert(BLOCK_Y == 1, "a Simple recv is one row of threads");
  static_assert(
      LAYOUT == Layout::tile || LAYOUT == Layout::run ||
          LAYOUT == Layout::flat || LAYOUT == Layout::group_run ||
          LAYOUT == Layout::group_flat,
      "an exact tile, or a flat walk: run or flat, or their INT4 groups");
  static_assert(!BROADCAST || (!ZERO_COPY && LAYOUT != Layout::tile),
                "a broadcast is read from the writer's own slot, by a flat "
                "walk of its inbox");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  // Writers' copies ([copy][row][pack][element]), or one copy ([row][pack]
  // [element]).
  constexpr bool kSlots = std::rank_v<OUTPUT> == 4;
  constexpr int kCopies = kSlots ? std::extent_v<OUTPUT, 0> : 1;
  constexpr int kRows = std::extent_v < OUTPUT, kSlots ? 1 : 0 > ;
  constexpr int kPacks = std::extent_v < OUTPUT, kSlots ? 2 : 1 > ;
  constexpr int kPackElems = std::extent_v < OUTPUT, kSlots ? 3 : 2 > ;
  using U = std::remove_all_extents_t<OUTPUT>;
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
  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (ZERO_COPY) {
    recv_zero_copy<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, QUANTIZE_INT4,
                   LAYOUT>(protocol_buffers, input_rank, rows, cols, place, k,
                           output);
  } else {
    // The inbox: this rank's, or each writer's. An INT4 group walk's rows are
    // every slot's: its scales follow them all.
    const int self = protocol_buffers.rank;
    const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                  stride_m = protocol_buffers.inbox_stride_m,
                  stride_n = protocol_buffers.inbox_stride_n;
    const int size_m = kGroup ? protocol_buffers.inbox_size_slot *
                                    protocol_buffers.inbox_size_m
                              : protocol_buffers.inbox_size_m,
              size_n = protocol_buffers.inbox_size_n;

    // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
    // the wave's slot once a launch, then sync's, which also advances it.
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
    // The tile's rows, k's of the block's own region (REGIONS) in the step's
    // bank (sync).
    const int64_t region =
        int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
        static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
            protocol_buffers.inbox_stride_bank;
    const int tile_rows = LAYOUT == Layout::tile ? TILE_M : 1;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (k + 1) * tile_rows > protocol_buffers.inbox_size_m)
      internal::check_failed();
    const int offs_m = k * tile_rows;
    const int clip_m = offs_m + rows;

    if constexpr (LAYOUT == Layout::tile) {
      static_assert(
          !QUANTIZE_INT4 && TILE_M == 1 && kSlots,
          "a simple_pull tile is an exact one of one row, writers' copies");
      static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
      static_assert(kCopies <= WORLD, "a read is writers' copies");
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (input_rank < 0 ||
           input_rank + kCopies > protocol_buffers.inbox_size_slot))
        internal::check_failed();
      const uint32_t slot_bytes =
          static_cast<uint32_t>(stride_slot * int64_t{sizeof(U)});
      const uint32_t row_bytes =
          static_cast<uint32_t>(stride_m * int64_t{sizeof(U)});
#pragma unroll
      for (int c = 0; c < kCopies; ++c) {
        // Writer input_rank + c's copy, in its own inbox, at this rank's slot.
        const char* const first =
            ptr_array_at(protocol_buffers.inbox_ptr_array,
                         protocol_buffers.inbox_ptr_array_size,
                         input_rank + c) +
            region + static_cast<int64_t>(self) * slot_bytes;
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
          const int row_in =
              offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
          const int row = row_in < clip_m ? row_in : clip_m - 1;
          if (HIP_CUSTOM_COMMUNICATOR_DEBUG && row >= size_m)
            internal::check_failed();
#pragma unroll
          for (int k = 0; k < kPacks; ++k) {
            const int n = tid % kThreadsN + k * kThreadsN;
            const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
            uint32_t at = static_cast<uint32_t>(row) * row_bytes +
                          static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(at));
            const W w =
                *(const __attribute__((address_space(1))) W*)(first + at);
            __builtin_memcpy(output[c][i][k], &w, sizeof(V));
          }
        }
      }
    } else {
      constexpr int kLanes = BLOCK_X / WORLD;
      static_assert(kLanes * WORLD == BLOCK_X,
                    "a block is a group of threads a rank");
      // The writer's inbox: one for the wave, its address scalar, or one a
      // lane.
      const int first_rank = __builtin_amdgcn_readfirstlane(input_rank);
      const char* const inbox =
          static_cast<const char*>(
              __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                      protocol_buffers.inbox_ptr_array_size == 1
                  ? protocol_buffers.inbox_ptr_array[0]
              : __builtin_amdgcn_ballot_w64(input_rank != first_rank) == 0
                  ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                                 protocol_buffers.inbox_ptr_array_size,
                                 first_rank)
                  : lane_ptr_array_at<void, WORLD>(
                        protocol_buffers.inbox_ptr_array,
                        protocol_buffers.inbox_ptr_array_size, input_rank)) +
          region;
      // This rank's slot; a broadcast's, the writer's own.
      const int slot_rank = BROADCAST ? input_rank : self;
      const U* const from =
          reinterpret_cast<const U*>(inbox) + int64_t{offs_m} * stride_m;
      const int64_t first = int64_t{slot_rank} * stride_slot;
      if constexpr (!kGroup) {
        static_assert(!QUANTIZE_INT4 && !kSlots && kRows == 1,
                      "the flat walk reads one exact copy a row of threads");
#pragma unroll
        for (int k = 0; k < kPacks; ++k) {
          // A pack past the tile reads the tile's last: it goes nowhere.
          const int n = tid % kLanes + k * kLanes;
          const int col = n < cols / kPackElems ? n : cols / kPackElems - 1;
          const W* p;
          if constexpr (kRun) {
            uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            p = reinterpret_cast<const W*>(
                reinterpret_cast<const char*>(from + first * stride_n) +
                offset);
          } else {
            // The pack's element e of the slot, its rows of size_n.
            const int64_t e = first + int64_t{col} * kPackElems;
            const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                : e < (int64_t{1} << 31)
                                    ? int64_t{static_cast<uint32_t>(e) /
                                              static_cast<uint32_t>(size_n)}
                                    : e / size_n;
            p = reinterpret_cast<const W*>(from + row * stride_m +
                                           (e - row * size_n) * stride_n);
          }
          const W raw = *(const __attribute__((address_space(1))) W*)(p);
          __builtin_memcpy(output[0][k], &raw, sizeof(V));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      } else {
        // INT4 groups, a group at a time: kThreadsN lanes a group's turn. A
        // group past the tile reads the tile's last: it goes nowhere.
        static_assert(kRows == 1 && kPacks % kInt4GroupPacks == 0,
                      "a thread holds whole groups");
#pragma unroll
        for (int jg = 0; jg < kPacks / kInt4GroupPacks; ++jg) {
          const int p0 = jg * kInt4GroupPacks;
          const int g = jg * kThreadsN + tid % kThreadsN;
          const int at = TAIL ? min(g, static_cast<int>(int4_groups(cols)) - 1)
                              : min(g, cols / kInt4Group - 1);
          if constexpr (!QUANTIZE_INT4) {
            static_assert(!kSlots, "an exact group is one copy");
            static_assert(sizeof(V) % sizeof(u32x4) == 0,
                          "a pack is whole 16-byte loads");
            [[maybe_unused]] const V* group = nullptr;
            if constexpr (kRun) {
              uint32_t offset =
                  static_cast<uint32_t>(at) * (kInt4Group * sizeof(U));
              asm volatile("" : "+v"(offset));
              group = reinterpret_cast<const V*>(
                  reinterpret_cast<const char*>(from + first * stride_n) +
                  offset);
            } else if constexpr (!TAIL) {
              const int64_t e = first + int64_t{at} * kInt4Group;
              const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                  : e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
              group = reinterpret_cast<const V*>(from + row * stride_m +
                                                 (e - row * size_n) * stride_n);
            }
            // A tail group's packs past the tile read its last, then are zeros.
            const int last = TAIL ? cols / kPackElems - 1 - at * kInt4GroupPacks
                                  : kInt4GroupPacks;
#pragma unroll
            for (int k = 0; k < kInt4GroupPacks; ++k) {
              const int kk = TAIL && k >= last ? last : k;
              const V* pack;
              if constexpr (kRun || !TAIL) {
                pack = group + kk;
              } else {
                const int64_t e =
                    first + int64_t{at} * kInt4Group + int64_t{kk} * kPackElems;
                const int64_t row = stride_m == int64_t{size_n} * stride_n ? 0
                                    : e < (int64_t{1} << 31)
                                        ? int64_t{static_cast<uint32_t>(e) /
                                                  static_cast<uint32_t>(size_n)}
                                        : e / size_n;
                pack = reinterpret_cast<const V*>(
                    from + row * stride_m + (e - row * size_n) * stride_n);
              }
#pragma unroll
              for (int h = 0; h < static_cast<int>(sizeof(V) / sizeof(u32x4));
                   ++h) {
                const u32x4 raw =
                    *(const global_u32x4*)(reinterpret_cast<const char*>(pack) +
                                           h * sizeof(u32x4));
                __builtin_memcpy(reinterpret_cast<char*>(output[0][p0 + k]) +
                                     h * sizeof(u32x4),
                                 &raw, sizeof(raw));
              }
            }
            if constexpr (TAIL) {
#pragma unroll
              for (int k = 0; k < kInt4GroupPacks; ++k)
                if (k > last)
#pragma unroll
                  for (int j = 0; j < kPackElems; ++j)
                    output[0][p0 + k][j] = static_cast<U>(0.0f);
            }
          } else {
            static_assert(kRaw && kRun,
                          "an INT4 group is read raw from a dense payload");
            // Each copy's payload, at its slot: of writers slot_rank on.
            const int64_t scales_offset = int4_scales_offset(size_m, size_n);
            const uint8_t* values[kCopies];
            const __fp16* scales[kCopies];
#pragma unroll
            for (int c = 0; c < kCopies; ++c) {
              const int64_t slot =
                  int64_t{kSlots ? (slot_rank + c) % WORLD : slot_rank} *
                      stride_slot +
                  int64_t{offs_m} * stride_m;
              values[c] = reinterpret_cast<const uint8_t*>(inbox) + slot / 2;
              scales[c] =
                  reinterpret_cast<const __fp16*>(
                      reinterpret_cast<const uint8_t*>(inbox) + scales_offset) +
                  slot / kInt4Group;
            }
            uint32_t value_at = static_cast<uint32_t>(at) * 16;
            uint32_t scale_at = static_cast<uint32_t>(at) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int last = cols / (kInt4Group / kInt4GroupPacks) - 1 -
                             at * kInt4GroupPacks;
#pragma unroll
            for (int c = 0; c < kCopies; ++c) {
              const u32x4 words = *(const global_u32x4*)(values[c] + value_at);
              const uint32_t scale = __builtin_bit_cast(
                  uint16_t, *(const global_f16*)(reinterpret_cast<const char*>(
                                                     scales[c]) +
                                                 scale_at));
#pragma unroll
              for (int k = 0; k < kInt4GroupPacks; ++k) {
                const uint32_t word =
                    TAIL && k > last ? kInt4ZeroWord : words[k];
                if constexpr (kSlots) {
                  output[c][0][p0 + k][0] = word;
                  output[c][0][p0 + k][1] = scale;
                } else {
                  output[0][p0 + k][0] = word;
                  output[0][p0 + k][1] = scale;
                }
              }
            }
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
          }
        }
      }
    }
  }
}

// THE NEXT PRIMITIVES (next::, send.cuh's).
namespace next {

// A simple_push two-shot recv (the all-gather's): the phase's wait, then
// each of the phase's tiles of slice w, read from this rank's inbox at writer
// w's slot, at the rows of the block's k-th tile of the phase, in the step's
// bank, and stored into the output at slice w's place. A lane group a writer,
// w.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL>
DINLINE void recv_simple_push(DTYPE* output_ptr, int64_t output_stride_m,
                              int64_t output_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int first,
                              int tiles, int slice) {
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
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
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = int64_t{size_m} * size_n;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;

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
  // This rank's own inbox: its address is scalar.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  const int64_t slot = int64_t{w} * stride_slot;

  // The phase's tiles.
  for (int tile = first, k = 0; k < per_phase && tile < tiles;
       tile += grid, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    const int lo = tile * kTileN;
    const int end_w = min(share_w, lo + kTileN);
    // A recv reads at least a pack, past the end when the share is empty
    // here: those values go nowhere.
    const int read_w = max(end_w - lo, kPackElems);
    DTYPE out[1][kPacks][kPackElems];
    // A pack past the tile reads the tile's last: it goes nowhere.
    const DTYPE* const from =
        reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid % kLanes + p * kLanes;
      const int col = n < read_w / kPackElems ? n : read_w / kPackElems - 1;
      uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1)))
            W*)(reinterpret_cast<const char*>(from + slot * stride_n) + offset);
      __builtin_memcpy(out[0][p], &raw, sizeof(V));
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    store<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
        out, output_ptr, w, slice, output_stride_m, output_stride_n, WORLD,
        size_m, size_n, 1, end_w, 0, lo, 1);
  }
}

// A simple_pull two-shot recv (the all-gather's): the phase's wait, then
// each of the phase's tiles of slice w, read from writer w's own inbox at its
// own slot (the sum it sent every rank, BROADCAST: stored once), at the rows
// of the block's k-th tile of the phase, in the step's bank, and stored into
// the output at slice w's place. A lane group a writer, w.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL>
DINLINE void recv_simple_pull(DTYPE* output_ptr, int64_t output_stride_m,
                              int64_t output_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int first,
                              int tiles, int slice) {
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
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
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = int64_t{size_m} * size_n;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int grid = static_cast<int>(gridDim.x);
  const int per_phase = protocol_buffers.inbox_size_m;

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

  // Writer w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);

  // The tiles' rows, the block's own region (REGIONS) in the step's bank
  // (the wait's).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
          : __builtin_amdgcn_ballot_w64(w != first_rank) == 0
              ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, first_rank)
              : lane_ptr_array_at<void, WORLD>(
                    protocol_buffers.inbox_ptr_array,
                    protocol_buffers.inbox_ptr_array_size, w)) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  const int64_t slot = int64_t{w} * stride_slot;

  // The phase's tiles.
  for (int tile = first, k = 0; k < per_phase && tile < tiles;
       tile += grid, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      internal::check_failed();
    const int lo = tile * kTileN;
    const int end_w = min(share_w, lo + kTileN);
    // A recv reads at least a pack, past the end when the share is empty
    // here: those values go nowhere.
    const int read_w = max(end_w - lo, kPackElems);
    DTYPE out[1][kPacks][kPackElems];
    // A pack past the tile reads the tile's last: it goes nowhere.
    const DTYPE* const from =
        reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int n = tid % kLanes + p * kLanes;
      const int col = n < read_w / kPackElems ? n : read_w / kPackElems - 1;
      uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
      asm volatile("" : "+v"(offset));
      const W raw =
          *(const __attribute__((address_space(1)))
            W*)(reinterpret_cast<const char*>(from + slot * stride_n) + offset);
      __builtin_memcpy(out[0][p], &raw, sizeof(V));
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    store<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
        out, output_ptr, w, slice, output_stride_m, output_stride_n, WORLD,
        size_m, size_n, 1, end_w, 0, lo, 1);
  }
}

}  // namespace next

}  // namespace internal

// A recv into `output` of the copies of the writers from input_rank on, a tile
// of `rows` rows of `cols` columns, by PROTOCOL's leaf. `k` is the tile's index
// among the block's tiles of the phase (the Simple protocols'; ll and lamport
// have one, k 0); `place` is the tile's first element in the tensor it is of,
// flat over its sizes, where a ZERO_COPY tile is read, from each writer's
// registered input (ProtocolBuffers' inputs).
template <int WORLD, int TILE_M, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool QUANTIZE_INT4, Protocol PROTOCOL, Layout LAYOUT,
          bool TAIL = false, bool ZERO_COPY = false, bool BROADCAST = false,
          typename OUTPUT>
DINLINE void recv(ProtocolBuffers& protocol_buffers, int input_rank, int rows,
                  int cols, int64_t place, int k, OUTPUT& output) {
  if constexpr (ZERO_COPY && PROTOCOL == Protocol::simple_push)
    // The zero-copy read is no protocol's own: simple_push's sync orders it
    // as simple_pull's does.
    internal::recv_zero_copy<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                             QUANTIZE_INT4, LAYOUT>(
        protocol_buffers, input_rank, rows, cols, place, k, output);
  else if constexpr (PROTOCOL == Protocol::ll)
    internal::recv_ll<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, QUANTIZE_INT4,
                      LAYOUT, TAIL, ZERO_COPY, BROADCAST>(
        protocol_buffers, input_rank, rows, cols, place, k, output);
  else if constexpr (PROTOCOL == Protocol::lamport)
    internal::recv_lamport<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                           QUANTIZE_INT4, LAYOUT, TAIL, ZERO_COPY, BROADCAST>(
        protocol_buffers, input_rank, rows, cols, place, k, output);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_simple_push<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                               QUANTIZE_INT4, LAYOUT, TAIL, ZERO_COPY,
                               BROADCAST>(protocol_buffers, input_rank, rows,
                                          cols, place, k, output);
  else
    internal::recv_simple_pull<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                               QUANTIZE_INT4, LAYOUT, TAIL, ZERO_COPY,
                               BROADCAST>(protocol_buffers, input_rank, rows,
                                          cols, place, k, output);
}

namespace next {

// A two-shot's recv (the all-gather's), a phase of it: the phase's wait, then
// the block's tiles first, first + grid, ... of every rank's slice (tiles of
// them, a slice `slice` elements of the size_m x size_n output), each from its
// lane group's writer, stored into the output, by PROTOCOL's leaf. The wait
// advances the step; nothing is posted (the next phase's send posts).
template <Protocol PROTOCOL, typename DTYPE, int WORLD, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS,
          bool TAIL>
DINLINE void recv(DTYPE* output_ptr, int64_t output_stride_m,
                  int64_t output_stride_n, int size_m, int size_n,
                  ProtocolBuffers& protocol_buffers, int first, int tiles,
                  int slice) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "a two-shot phase is simple_push's or simple_pull's (ll's and lamport's "
      "come with the one-shot's)");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::next::recv_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                     WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        protocol_buffers, first, tiles, slice);
  else
    internal::next::recv_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                     WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        protocol_buffers, first, tiles, slice);
}

}  // namespace next

}  // namespace hip_custom_communicator
