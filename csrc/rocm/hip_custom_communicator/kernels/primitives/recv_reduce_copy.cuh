#pragma once

// A one-shot's last step: every peer's copy of the block's step in, summed,
// written to the output. One function a protocol (recv_reduce_copy_<protocol>),
// each all of its protocol: the wait, where the step's pieces are, the pieces
// moved, the post. The public function only picks the protocol's.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::recv_reduce_copy {

using namespace types;
using namespace constants;

// THE INBOX'S UNIT here, held as 32-bit words: an exact pack (PACK_ELEMS
// values; an LL pack is a line's payload, 8 bytes or less) or an LL INT4
// pack (a word of 8 values, 4 bits each, and its group's scale: the group is
// 4 lanes' packs).
template <typename DTYPE, bool QUANTIZE_INT4, int PACK_ELEMS>
inline constexpr int kUnitWords =
    QUANTIZE_INT4 ? 2
    : PACK_ELEMS * static_cast<int>(sizeof(DTYPE)) / 4 < 2
        ? 2
        : PACK_ELEMS * static_cast<int>(sizeof(DTYPE)) / 4;

// A unit's values from its words: INT4 scaled back from 4 bits; exact as is.
template <typename DTYPE, bool QUANTIZE_INT4, int PACK_ELEMS>
DINLINE void decode(
    const uint32_t (&unit)[kUnitWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>],
    DTYPE (&values)[PACK_ELEMS]) {
  if constexpr (QUANTIZE_INT4) {
    common::dequantize(unit[0], unit[1], values);
  } else {
    __builtin_memcpy(values, unit, sizeof(values));
  }
}

// THE REDUCE: every writer's values, summed in float, in writer order, and
// rounded once to T (DTYPE, or float when the sum is encoded).
template <typename DTYPE, int WORLD, int UNITS, int PACKS, int ELEMS,
          typename T>
DINLINE void reduce(const DTYPE (&values)[WORLD][UNITS][PACKS][ELEMS],
                    T (&sum)[UNITS][PACKS][ELEMS]) {
#pragma unroll
  for (int u = 0; u < UNITS; ++u)
#pragma unroll
    for (int p = 0; p < PACKS; ++p)
#pragma unroll
      for (int j = 0; j < ELEMS; ++j) {
        float acc = static_cast<float>(values[0][u][p][j]);
#pragma unroll
        for (int w = 1; w < WORLD; ++w)
          acc += static_cast<float>(values[w][u][p][j]);
        sum[u][p][j] = static_cast<T>(acc);
      }
}

// A unit's words from its values (exact: the one-shot's own copy, sent as a
// peer's is): rounded to DTYPE, the words past it zero. Lamport's format
// reserves the 2-byte 0xffff (the sentinel): with SENTINEL, a half that is
// 0xffff goes as 0x7fff, both NaN.
template <typename DTYPE, bool QUANTIZE_INT4, int PACK_ELEMS,
          bool SENTINEL = false, typename T>
DINLINE void encode(
    const T (&values)[PACK_ELEMS],
    uint32_t (&unit)[kUnitWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>]) {
  static_assert(!QUANTIZE_INT4, "a one-shot's own copy is never quantized");
  DTYPE rounded[PACK_ELEMS];
#pragma unroll
  for (int e = 0; e < PACK_ELEMS; ++e)
    rounded[e] = static_cast<DTYPE>(values[e]);
#pragma unroll
  for (int w = 0; w < kUnitWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>; ++w)
    unit[w] = 0;
  __builtin_memcpy(unit, rounded, sizeof(rounded));
  {
    if constexpr (SENTINEL) {
      static_assert(sizeof(DTYPE) == 2, "the sentinel is a 2-byte NaN");
#pragma unroll
      for (int w = 0; w < kUnitWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>; ++w) {
        uint32_t m = 0;
        if ((unit[w] & 0xffffu) == 0xffffu) m |= 0x8000u;
        if ((unit[w] >> 16) == 0xffffu) m |= 0x80000000u;
        unit[w] ^= m;
      }
    }
  }
}

// THE LOAD of a unit from `at` (an inbox row's, or a tensor's): exact, its
// bytes, one load; INT4, its words there (TAIL: a word from `words_in` on is
// past the row's end, and zero) and its scale from `scale_at`.
template <bool QUANTIZE_INT4 = false, bool TAIL = false, typename U>
DINLINE void load(U& unit, const void* at, const void* scale_at = nullptr,
                  int words_in = kInt4GroupPacks) {
  if constexpr (QUANTIZE_INT4) {
    const u32x4 packed = *(const global_u32x4*)(at);
    const uint32_t scale_bits =
        __builtin_bit_cast(uint16_t, *(const global_f16*)(scale_at));
#pragma unroll
    for (int word = 0; word < kInt4GroupPacks; ++word)
      unit[word] = TAIL && word >= words_in ? kInt4ZeroWord : packed[word];
    unit[kInt4GroupPacks] = scale_bits;
  } else {
    using Raw = raw_t<sizeof(U)>;
    const Raw raw = *(const __attribute__((address_space(1))) Raw*)(at);
    __builtin_memcpy(&unit, &raw, sizeof(U));
  }
}

// THE STORE of a unit at `at` (an inbox row's, or a tensor's): exact, its
// bytes, one store; INT4, its words there (TAIL: the first `words_in` alone,
// the rest past the row's end) and its scale at `scale_at`.
template <bool QUANTIZE_INT4 = false, bool TAIL = false, typename U>
DINLINE void store(const U& unit, void* at, void* scale_at = nullptr,
                   int words_in = kInt4GroupPacks) {
  if constexpr (QUANTIZE_INT4) {
    if (!TAIL || words_in >= kInt4GroupPacks) {
      *(global_u32x4*)(at) = u32x4{unit[0], unit[1], unit[2], unit[3]};
    } else {
#pragma unroll
      for (int word = 0; word < kInt4GroupPacks; ++word)
        if (word < words_in)
          *(global_u32*)(static_cast<char*>(at) + word * kInt4WordBytes) =
              unit[word];
    }
    *(global_f16*)(scale_at) = __builtin_bit_cast(
        __fp16, static_cast<uint16_t>(unit[kInt4GroupPacks]));
  } else {
    using Raw = raw_t<sizeof(U)>;
    Raw raw;
    __builtin_memcpy(&raw, &unit, sizeof(U));
    *(__attribute__((address_space(1))) Raw*)(at) = raw;
  }
}

// THE POLLED LOAD, Lamport's load and its wait in one: this lane's packs at
// `from` (pack p at lane + p * 64, those of the `packs` there are), loaded
// again until no 2-byte half of any is the sentinel (0xffff): the data is the
// signal. No limit and no abort, as AITER's. POLLS false (the wave of this
// rank's own part) loads nothing.
template <int PACKS, typename WORDS>
DINLINE void polled_load(WORDS (&got)[PACKS], const WORDS* from, bool polls,
                         int packs, int lane) {
  constexpr int kWords = sizeof(WORDS) / sizeof(uint32_t);
  bool missing;
  do {
    asm volatile("" ::: "memory");
    missing = false;
    if (polls) {
#pragma unroll
      for (int p = 0; p < PACKS; ++p) {
        const int col = lane + p * kWaveSize;
        if (col < packs) {
          got[p] = __builtin_nontemporal_load(from + col);
#pragma unroll
          for (int j = 0; j < kWords; ++j) {
            const uint32_t w = got[p][j];
            missing |= (w & 0xffffu) == 0xffffu;
            missing |= (w >> 16) == 0xffffu;
          }
        }
      }
    }
  } while (missing);
}

// THE RE-ARM, after a polled load: what it read is the sentinel again, so the
// bank's next use waits for new data (Lamport's slot freed: no counters).
template <int PACKS, typename WORDS>
DINLINE void rearm(WORDS* from, bool polls, int packs, int lane) {
  constexpr int kWords = sizeof(WORDS) / sizeof(uint32_t);
  WORDS sentinel;
#pragma unroll
  for (int j = 0; j < kWords; ++j) sentinel[j] = 0xffffffffu;
  if (polls) {
#pragma unroll
    for (int p = 0; p < PACKS; ++p) {
      const int col = lane + p * kWaveSize;
      if (col < packs) __builtin_nontemporal_store(sentinel, from + col);
    }
  }
}

// THE UNALIGNED LOAD, of a pack from the user's tensor: Lamport reads it at
// 2-byte alignment.
template <typename U>
DINLINE void unaligned_load(U& unit, const void* at) {
  using Bytes = __attribute__((__vector_size__(sizeof(U)))) uint32_t;
  using Unaligned = Bytes __attribute__((aligned(2)));
  const Bytes raw = *reinterpret_cast<const Unaligned*>(at);
  __builtin_memcpy(&unit, &raw, sizeof(U));
}

// THE UNALIGNED STORE, of a pack to the user's tensor: Lamport writes it at
// 2-byte alignment.
template <typename U>
DINLINE void unaligned_store(const U& unit, void* at) {
  using Bytes = __attribute__((__vector_size__(sizeof(U)))) uint32_t;
  using Unaligned = Bytes __attribute__((aligned(2)));
  Bytes raw;
  __builtin_memcpy(&raw, &unit, sizeof(U));
  *reinterpret_cast<Unaligned*>(at) = raw;
}

// THE FLAGGED LOAD, LL's load and its wait in one: every line this thread
// reads, of each of its RANKS writers' slots (the next `slot_bytes` on, from
// `from`), loaded again until each line the tile has (`waits`) carries its
// row's step, `flags`, in both halves: the data is the signal. A wait past
// the timeout, or an abort, is given up: the first to give up says where in
// the status region, then the wave stops.
template <int RANKS, int ROWS, int PACKS, int LINES, typename BUFFERS>
DINLINE void flagged_load(u32x4 (&got)[RANKS][ROWS][PACKS][LINES],
                          const char* from, uint32_t slot_bytes,
                          const uint32_t (&line_at)[ROWS][PACKS], uint32_t half,
                          const bool (&waits)[ROWS][PACKS],
                          const uint32_t (&flags)[ROWS],
                          const BUFFERS& protocol_buffers, int writer,
                          int self) {
  uint32_t* const status_ptr = protocol_buffers.status.ptr;
  const int64_t status_stride_field = protocol_buffers.status.stride_field;
  const uint64_t t0 = wall_clock64();
  for (uint32_t n = 1;; ++n) {
#pragma unroll
    for (int c = 0; c < RANKS; ++c)
#pragma unroll
      for (int i = 0; i < ROWS; ++i)
#pragma unroll
        for (int p = 0; p < PACKS; ++p)
#pragma unroll
          for (int h = 0; h < LINES; ++h) {
            uint32_t at = static_cast<uint32_t>(c) * slot_bytes +
                          line_at[i][p] + h * half;
            asm volatile("" : "+v"(at));
            got[c][i][p][h] =
                __builtin_nontemporal_load((const global_u32x4*)(from + at));
          }

    asm volatile("" ::: "memory");
    bool missing = false;
#pragma unroll
    for (int c = 0; c < RANKS; ++c)
#pragma unroll
      for (int i = 0; i < ROWS; ++i)
#pragma unroll
        for (int p = 0; p < PACKS; ++p)
#pragma unroll
          for (int h = 0; h < LINES; ++h)
            // & not &&: no branch, so each load is waited for here and not
            // again after the loop, behind the stores that follow it.
            missing |= waits[i][p] & (got[c][i][p][h][1] != flags[i] ||
                                      got[c][i][p][h][3] != flags[i]);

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
      for (int c = 0; c < RANKS; ++c)
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int p = 0; p < PACKS; ++p)
#pragma unroll
            for (int h = 0; h < LINES; ++h)
              if (waits[i][p] && (got[c][i][p][h][1] != flags[i] ||
                                  got[c][i][p][h][3] != flags[i])) {
                peer = writer + c;
                seen = got[c][i][p][h][1];
                want = flags[i];
              }
      {
        // THE WAIT GIVEN UP: the first to give up says where in the status
        // region, then the wave stops.
        uint32_t none = static_cast<uint32_t>(FaultState::none);
        if (__scoped_atomic_compare_exchange_n(
                &status_ptr[static_cast<int64_t>(StatusField::state) *
                            status_stride_field],
                &none, static_cast<uint32_t>(FaultState::writing), false,
                __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)) {
          status_ptr[static_cast<int64_t>(StatusField::where) *
                     status_stride_field] = static_cast<uint32_t>(Where::start);
          status_ptr[static_cast<int64_t>(StatusField::rank) *
                     status_stride_field] = static_cast<uint32_t>(self);
          status_ptr[static_cast<int64_t>(StatusField::block) *
                     status_stride_field] = blockIdx.x;
          status_ptr[static_cast<int64_t>(StatusField::peer) *
                     status_stride_field] = peer;
          status_ptr[static_cast<int64_t>(StatusField::count) *
                     status_stride_field] = seen;
          status_ptr[static_cast<int64_t>(StatusField::want) *
                     status_stride_field] = want;
          status_ptr[static_cast<int64_t>(StatusField::elapsed_low) *
                     status_stride_field] = static_cast<uint32_t>(waited);
          status_ptr[static_cast<int64_t>(StatusField::elapsed_high) *
                     status_stride_field] = static_cast<uint32_t>(waited >> 32);
          __scoped_atomic_store_n(
              &status_ptr[static_cast<int64_t>(StatusField::state) *
                          status_stride_field],
              static_cast<uint32_t>(FaultState::written), __ATOMIC_RELEASE,
              __MEMORY_SCOPE_SYSTEM);
        }
        // A checked build says what it waited for, a line a wave, and its
        // launch finishes; a normal build stops.
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (threadIdx.x & 63) == 0)
          printf(
              "hip_custom_communicator give_up: where %u rank %d block %u "
              "thread "
              "(%u, %u) peer %u count %u want %u waited %llu ticks\n",
              static_cast<uint32_t>(Where::start), self, blockIdx.x,
              threadIdx.x, threadIdx.y, static_cast<uint32_t>(peer),
              static_cast<uint32_t>(seen), static_cast<uint32_t>(want),
              static_cast<unsigned long long>(waited));
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG) __builtin_amdgcn_endpgm();
        __builtin_trap();
      }
    }
    __builtin_amdgcn_endpgm();
  }
}

// The phase's wait: every peer's post of the phase before (its tail from
// this block's peer, in this rank's counters, COUNTERS), then the step
// advanced to it. The step is read from the wave's slot if this is the
// launch's first Simple call (0), and the block's next is written to every
// slot of the block (STEPS), wave 0 a lane a slot, while the posts travel:
// the slots are read at the next launch's start. A peer that has passed
// this wait may already have posted the next phase (it cannot pass that
// without this block's post), so either is here.
template <int WORLD, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, typename BUFFERS>
DINLINE void wait(BUFFERS& protocol_buffers) {
  const int self = protocol_buffers.rank;
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE && kStepWaves <= WAVE_SIZE,
                "a peer and a step slot a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps.size_block ||
       protocol_buffers.steps.size_wave != kStepWaves))
    common::report_error(__FILE__, __LINE__);
  uint32_t* const block_steps =
      protocol_buffers.steps.ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps.stride_block;
  const uint32_t last =
      protocol_buffers.step != 0
          ? protocol_buffers.step
          : __scoped_atomic_load_n(
                block_steps +
                    int64_t{wave} * protocol_buffers.steps.stride_wave,
                __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const uint32_t next = last + 1u;
  if (tid < kStepWaves)
    __scoped_atomic_store_n(
        block_steps + int64_t{tid} * protocol_buffers.steps.stride_wave, next,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters.size_block ||
         tid >= protocol_buffers.counters.size_peer))
      common::report_error(__FILE__, __LINE__);
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        ((CountersTable)protocol_buffers.counters
             .ptr_array)[__builtin_amdgcn_readfirstlane(self)] +
        static_cast<int64_t>(Counter::tail) *
            protocol_buffers.counters.stride_kind +
        int64_t{blockIdx.x} * protocol_buffers.counters.stride_block +
        int64_t{tid} * protocol_buffers.counters.stride_peer;
    const uint32_t after = next + 1u;
    uint32_t* const status_ptr = protocol_buffers.status.ptr;
    const int64_t status_stride_field = protocol_buffers.status.stride_field;
    const uint64_t t0 = wall_clock64();
    for (uint32_t n = 1;; ++n) {
      const uint32_t seen =
          __scoped_atomic_load_n(mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      const bool here = seen == next || seen == after;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && seen != last && !here)
        common::report_error(__FILE__, __LINE__);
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
      if (!aborted && !here) {
        // THE WAIT GIVEN UP: the first to give up says where in the status
        // region, then the wave stops.
        uint32_t none = static_cast<uint32_t>(FaultState::none);
        if (__scoped_atomic_compare_exchange_n(
                &status_ptr[static_cast<int64_t>(StatusField::state) *
                            status_stride_field],
                &none, static_cast<uint32_t>(FaultState::writing), false,
                __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)) {
          status_ptr[static_cast<int64_t>(StatusField::where) *
                     status_stride_field] =
              static_cast<uint32_t>(Where::peer_barrier);
          status_ptr[static_cast<int64_t>(StatusField::rank) *
                     status_stride_field] = static_cast<uint32_t>(self);
          status_ptr[static_cast<int64_t>(StatusField::block) *
                     status_stride_field] = blockIdx.x;
          status_ptr[static_cast<int64_t>(StatusField::peer) *
                     status_stride_field] = static_cast<uint32_t>(tid);
          status_ptr[static_cast<int64_t>(StatusField::count) *
                     status_stride_field] = seen;
          status_ptr[static_cast<int64_t>(StatusField::want) *
                     status_stride_field] = next;
          status_ptr[static_cast<int64_t>(StatusField::elapsed_low) *
                     status_stride_field] = static_cast<uint32_t>(waited);
          status_ptr[static_cast<int64_t>(StatusField::elapsed_high) *
                     status_stride_field] = static_cast<uint32_t>(waited >> 32);
          __scoped_atomic_store_n(
              &status_ptr[static_cast<int64_t>(StatusField::state) *
                          status_stride_field],
              static_cast<uint32_t>(FaultState::written), __ATOMIC_RELEASE,
              __MEMORY_SCOPE_SYSTEM);
        }
        // A checked build says what it waited for, a line a wave, and its
        // launch finishes; a normal build stops.
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (threadIdx.x & 63) == 0)
          printf(
              "hip_custom_communicator give_up: where %u rank %d block %u "
              "thread "
              "(%u, %u) peer %u count %u want %u waited %llu ticks\n",
              static_cast<uint32_t>(Where::peer_barrier), self, blockIdx.x,
              threadIdx.x, threadIdx.y,
              static_cast<uint32_t>(static_cast<uint32_t>(tid)),
              static_cast<uint32_t>(seen), static_cast<uint32_t>(next),
              static_cast<unsigned long long>(waited));
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG) __builtin_amdgcn_endpgm();
        __builtin_trap();
      }
      __builtin_amdgcn_endpgm();
    }
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;
}

// AN INT4 PAYLOAD IN AN INBOX REGION: a step's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// An LL one-shot recv_reduce_copy: the phase's tile (a block's one, `first`),
// every rank's copy of it in this rank's inbox, at the block's own row, in
// the bank of the tile's step: the next after the one the block's last tile
// left, read from the wave's slot (STEPS), and written back once the tile is
// read. Each line is polled until it carries its row's step (the data is the
// signal: there is no separate wait). A block of BLOCK_Y rows of threads, each
// the same tile: row y reads the copies of writers y * kRanks on, then the
// rows exchange them. The copies summed in float, in rank order, rounded once
// and stored into the output.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void ll(DTYPE* output_ptr, int64_t output_stride_m,
                int64_t output_stride_n, int size_m, int size_n,
                LlBuffers& protocol_buffers, int offset, int count) {
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
  static_assert(WORLD % BLOCK_Y == 0,
                "rows of threads read every writer's copy, whole rows each");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRanks = WORLD / BLOCK_Y;
  constexpr int kRows = 1;
  constexpr int kThreadsM = 1;
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems = kLlPackElems<QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using Got = DTYPE[kRanks][kRows][kPacks][kPackElems];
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
  (void)count;

  // The phase's tile.
  const int rows = TILE_M;
  const int cols = min(kTileN, count - 0);

  // This wave's step (STEPS), and the tile's: the next after the one the
  // block's last tile left (CONNECTION, types.cuh), of each row that exists.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps.size_block ||
       protocol_buffers.steps.size_wave != kStepWaves))
    common::report_error(__FILE__, __LINE__);
  uint32_t* const block_steps =
      protocol_buffers.steps.ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps.stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps.stride_wave;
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
    // Left in a vector register, as send_all's: a readfirstlane here, after
    // the sends' lane-masked stores, would wait for those stores to complete.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }

  // This rank's inbox, its address scalar, at the slots of this row's writers.
  const int y =
      BLOCK_Y == 1
          ? 0
          : __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int writer = y * kRanks;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      writer + kRanks > protocol_buffers.inbox.size_slot)
    common::report_error(__FILE__, __LINE__);
  const int self = protocol_buffers.rank;
  const void* const inbox =
      __builtin_constant_p(protocol_buffers.inbox.ptr_array_size) &&
              protocol_buffers.inbox.ptr_array_size == 1
          ? protocol_buffers.inbox.ptr_array[0]
          : ((InboxTable)protocol_buffers.inbox
                 .ptr_array)[__builtin_amdgcn_readfirstlane(self)];
  const int64_t stride_slot = protocol_buffers.inbox.stride_slot;
  const int inbox_m = protocol_buffers.inbox.size_m;
  const char* const from =
      reinterpret_cast<const char*>(inbox) +
      int64_t{writer} * stride_slot * int64_t{sizeof(DTYPE)} * kLineScale;
  const uint32_t slot_bytes =
      static_cast<uint32_t>(stride_slot * int64_t{sizeof(DTYPE)} * kLineScale);
  const uint32_t half = static_cast<uint32_t>(protocol_buffers.inbox.stride_m *
                                              int64_t{sizeof(DTYPE)});
  const int bank_rows = inbox_m / kLlBanks;

  // Each line's place, and whether it is the tile's (a lane past it reads the
  // last pack and waits on nothing).
  uint32_t line_at[kRows][kPacks];
  bool waits[kRows][kPacks];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      const int row =
          row_in + static_cast<int>(flags[i] % kLlBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (row < 0 || row >= inbox_m || flags[i] == 0))
        common::report_error(__FILE__, __LINE__);
      const int n = tid % kThreadsN + p * kThreadsN;
      const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
      line_at[i][p] = static_cast<uint32_t>(row) * half * kLineScale +
                      static_cast<uint32_t>(pack) * uint32_t{kLineBytes};
      waits[i][p] = row_in < clip_m && n < cols / kPackElems;
    }

  // Polled until every line the tile has carries its row's step.
  u32x4 got[kRanks][kRows][kPacks][kLines];
  flagged_load(got, from, slot_bytes, line_at, half, waits, flags,
               protocol_buffers, writer, self);
  // The data, out of the lines' halves: into every rank's copies (one row of
  // threads), or this row's (several, exchanged next).
  DTYPE copies[WORLD][kRows][kPacks][kPackElems];
  Got row_copies;
  Got& into = BLOCK_Y == 1 ? reinterpret_cast<Got&>(copies) : row_copies;
#pragma unroll
  for (int c = 0; c < kRanks; ++c)
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        if constexpr (QUANTIZE_INT4) {
          // A line past the tile was not waited for and holds whatever the
          // inbox last held: it goes nowhere, so it is not decoded (a
          // checked build's dequantize rejects a scale no rank wrote).
          if (!waits[i][p]) {
#pragma unroll
            for (int j = 0; j < kPackElems; ++j) into[c][i][p][j] = {};
            continue;
          }
          uint32_t line[4];
          // Copy the payload out whole. Reading it as vector elements
          // decoded the wrong word.
          __builtin_memcpy(line, &got[c][i][p][0], sizeof(line));
          const uint32_t unit[2] = {line[0], line[2]};
          decode<DTYPE, QUANTIZE_INT4, kPackElems>(unit, into[c][i][p]);
        } else {
          uint32_t words[2 * kLines];
#pragma unroll
          for (int h = 0; h < kLines; ++h) {
            words[2 * h] = got[c][i][p][h][0];
            words[2 * h + 1] = got[c][i][p][h][2];
          }
          static_assert(
              kUnitWords<DTYPE, QUANTIZE_INT4, kPackElems> == 2 * kLines,
              "a unit is a line's payload, or two");
          decode<DTYPE, QUANTIZE_INT4, kPackElems>(words, into[c][i][p]);
        }
      }
  if constexpr (BLOCK_Y > 1) {
    __shared__ DTYPE
        shared_exchanged[WORLD][BLOCK_X][kRows][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
      __builtin_memcpy(shared_exchanged[y * kRanks + c][tid], into[c],
                       sizeof(into[c]));
    __syncthreads();
#pragma unroll
    for (int c = 0; c < WORLD; ++c)
      __builtin_memcpy(copies[c], shared_exchanged[c][tid], sizeof(copies[c]));
    // Read before any row writes the next phase's.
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
          block_steps + int64_t{lane} * protocol_buffers.steps.stride_wave,
          advanced, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }

  // Summed in float, in rank order, rounded once, and stored.
  DTYPE sum[kRows][kPacks][kPackElems];
  reduce<DTYPE, WORLD>(copies, sum);
  // This thread's packs of the piece, written where the range lies in the
  // tensor, row-major; a pack past the range's end is not written.
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
    const int n =
        0 / kPackElems + static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
    if (n >= count / kPackElems) continue;
    const int64_t e = int64_t{offset} + int64_t{n} * kPackElems;
    DTYPE* at = output_ptr + e * output_stride_n;
    if (output_stride_m != int64_t{size_n} * output_stride_n) {
      const int64_t row = e / size_n;
      at = output_ptr + row * output_stride_m +
           (e - row * size_n) * output_stride_n;
    }
    store(sum[0][p], at);
  }
}

// A Lamport one-shot recv_reduce_copy. A wave a peer: wave w polls this rank's
// inbox for peer w's copy of the block's range, at the block's own row, in the
// bank of the range's step (the next after the one the block's last range
// left, STEPS, written back once the range is read), each pack until no
// element is the sentinel, then re-arms it; wave `rank` reads this rank's own
// copy from the input. The waves meet through shared memory, and the first
// sums the copies in float, in rank order, rounded once, into the output. The
// data is the signal: there is no separate wait.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD>
DINLINE void lamport(const DTYPE* input_ptr, int64_t input_stride_m,
                     int64_t input_stride_n, DTYPE* output_ptr,
                     int64_t output_stride_m, int64_t output_stride_n,
                     int size_m, int size_n,
                     const LamportBuffers& protocol_buffers,
                     uint32_t& last_step, int offset, int count) {
  static_assert(64 >= kStepWaves, "a wave writes the block's steps");
  static_assert(sizeof(DTYPE) == 2, "the sentinel is a 2-byte NaN");
  static_assert(BYTES_PER_THREAD % 16 == 0, "a thread moves whole packs");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == kWaveSize, "a wave is 64 threads");
#endif
  constexpr int kPacks = BYTES_PER_THREAD / 16;
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  constexpr int kWords = 4;
  using Words =
      __attribute__((__vector_size__(kWords * sizeof(uint32_t)))) uint32_t;
  (void)size_m;
  // The range is a wave's packs; a thread's pack p is the range's pack
  // lane + p * 64.
  const int packs = min(kWaveSize * kPacks, count / kPackElems);
  const int lane = static_cast<int>(threadIdx.x);
  const int peer =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int self = protocol_buffers.rank;
  // A debug build's checks: this rank's slot, and the block's row and step
  // slots, exist; the range is whole packs and fits what a wave moves.
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot ||
       static_cast<int>(blockIdx.x) >=
           protocol_buffers.inbox.size_m / kLamportBanks ||
       static_cast<int>(blockIdx.x) >= protocol_buffers.steps.size_block ||
       protocol_buffers.steps.size_wave != kStepWaves ||
       count > kWaveSize * kPacks * kPackElems || count % kPackElems != 0))
    common::report_error(__FILE__, __LINE__);

  // The block's step (STEPS), read once a launch by the block's first thread
  // and handed to the others through shared memory; the leaves after the
  // first have it from the op, in `last_step`. The buffers are only read: a
  // leaf that wrote them had them kept in memory (3.5 us a call).
  if (last_step == kStepNotRead) {
    __shared__ uint32_t shared_held;
    if (threadIdx.x == 0 && threadIdx.y == 0)
      shared_held =
          protocol_buffers.steps
              .ptr[int64_t{blockIdx.x} * protocol_buffers.steps.stride_block];
    __syncthreads();
    last_step = shared_held;
  }
  const uint32_t last = last_step;
  // This range's step, and its row of each writer's slot: the block's row in
  // the step's bank (CONNECTION, types.cuh).
  const uint32_t step = last == kLastStep ? 3u : last + 1u;
  const int64_t slot_bytes =
      protocol_buffers.inbox.stride_slot * int64_t{sizeof(DTYPE)};
  const int64_t row_bytes =
      protocol_buffers.inbox.stride_m * int64_t{sizeof(DTYPE)};
  const int bank_rows = protocol_buffers.inbox.size_m / kLamportBanks;
  const int64_t in_slot = (int64_t{blockIdx.x} +
                           int64_t{step % kLamportBanks} * int64_t{bank_rows}) *
                          row_bytes;

  // The peer's copy of the range: from this rank's inbox, or with the wave's
  // own rank, from the input.
  Words got[kPacks];
#pragma unroll
  for (int p = 0; p < kPacks; ++p)
#pragma unroll
    for (int j = 0; j < kWords; ++j) got[p][j] = 0;
  if (peer == self) {
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int col = lane + p * kWaveSize;
      if (col < packs) {
        const int64_t e = int64_t{offset} + int64_t{col} * kPackElems;
        const DTYPE* at = input_ptr + e * input_stride_n;
        if (input_stride_m != int64_t{size_n} * input_stride_n) {
          const int64_t row = e / size_n;
          at = input_ptr + row * input_stride_m +
               (e - row * size_n) * input_stride_n;
        }
        // This rank's own copy, encoded as a sent pack is (no sentinel), so
        // every rank sums the same bits.
        DTYPE own[1][kPackElems];
        unaligned_load(own, at);
        uint32_t unit[kUnitWords<DTYPE, false, kPackElems>];
        encode<DTYPE, false, kPackElems, true>(own[0], unit);
        __builtin_memcpy(&got[p], unit, sizeof(unit));
      }
    }
  }
  // Polled until none of the range's packs holds the sentinel: a thread's
  // loads stop once its packs have come. No limit and no abort, as AITER's.
  // The wave of this rank's own copy polls nothing. (The old leaves' shape,
  // three blocks each gated on the peer, as in the two-shot's
  // recv_reduce_send.)
  Words* const from = reinterpret_cast<Words*>(
      protocol_buffers.inbox.own + int64_t{peer} * slot_bytes + in_slot);
  polled_load(got, from, peer != self, packs, lane);
  rearm<kPacks>(from, peer != self, packs, lane);

  // Every copy in the first wave: through shared memory, a place a peer,
  // thread and pack.
  Words copies[WORLD][kPacks];
  {
    __shared__ Words shared_met[WORLD][kWaveSize][kPacks];
#pragma unroll
    for (int p = 0; p < kPacks; ++p) shared_met[peer][lane][p] = got[p];
    __syncthreads();
#pragma unroll
    for (int w = 0; w < WORLD; ++w)
#pragma unroll
      for (int p = 0; p < kPacks; ++p) copies[w][p] = shared_met[w][lane][p];
    // Read before any wave writes the next range's.
    __syncthreads();
  }

  // Summed in float, in rank order, rounded once, and written where the
  // range lies in the tensor: by the first wave.
  if (peer == 0) {
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      // Every copy decoded, then summed in float, in rank order, rounded once.
      DTYPE values[WORLD][1][1][kPackElems];
#pragma unroll
      for (int w = 0; w < WORLD; ++w) {
        uint32_t unit[kUnitWords<DTYPE, false, kPackElems>];
        __builtin_memcpy(unit, &copies[w][p], sizeof(unit));
        decode<DTYPE, false, kPackElems>(unit, values[w][0][0]);
      }
      DTYPE rounded[1][1][kPackElems];
      reduce<DTYPE, WORLD>(values, rounded);
      const int col = lane + p * kWaveSize;
      if (col < packs) {
        const int64_t e = int64_t{offset} + int64_t{col} * kPackElems;
        DTYPE* to = output_ptr + e * output_stride_n;
        if (output_stride_m != int64_t{size_n} * output_stride_n) {
          const int64_t row = e / size_n;
          to = output_ptr + row * output_stride_m +
               (e - row * size_n) * output_stride_n;
        }
        unaligned_store(rounded, to);
      }
    }
  }

  // The step the launch leaves the block, in every one of its slots (STEPS).
  last_step = step;
  if (threadIdx.y == 0 && threadIdx.x < static_cast<uint32_t>(kStepWaves))
    protocol_buffers.steps
        .ptr[int64_t{blockIdx.x} * protocol_buffers.steps.stride_block +
             int64_t{threadIdx.x} * protocol_buffers.steps.stride_wave] = step;
}

// A simple_push one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in this rank's inbox at the writer's
// slot, at the row of the block's k-th tile of the phase, in the step's bank;
// summed in float, in rank order, rounded once, and stored into the output.
// Nothing is posted (the next phase's send_all posts).
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void simple_push(DTYPE* output_ptr, int64_t output_stride_m,
                         int64_t output_stride_n, int size_m, int size_n,
                         SimplePushBuffers& protocol_buffers, int offset,
                         int count) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_push tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
  static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox.size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    common::report_error(__FILE__, __LINE__);

  wait<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // The tiles' rows, the block's own region (REGIONS) in the step's bank
  // (the wait's).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  // This rank's own inbox: its address is scalar; writer c's copy at slot c.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox.ptr_array_size) &&
                  protocol_buffers.inbox.ptr_array_size == 1
              ? protocol_buffers.inbox.ptr_array[0]
              : ((InboxTable)protocol_buffers.inbox
                     .ptr_array)[__builtin_amdgcn_readfirstlane(self)]) +
      region;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox.stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox.stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
      common::report_error(__FILE__, __LINE__);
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
        uint32_t unit[kUnitWords<DTYPE, false, kPackElems>];
        load(unit, inbox + at);
        decode<DTYPE, false, kPackElems>(unit, copies[c][0][p]);
      }
    }
    DTYPE sum[1][kPacks][kPackElems];
    reduce<DTYPE, WORLD>(copies, sum);
    // This thread's packs of the piece, written where the range lies in the
    // tensor, row-major; a pack past the piece's end is not written (a block
    // wider than the piece has threads with none: the next piece is not
    // theirs).
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
      const int col = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      if (col >= cols / kPackElems) continue;
      const int n = tile * kTileN / kPackElems + col;
      const int64_t e = int64_t{offset} + int64_t{n} * kPackElems;
      DTYPE* at = output_ptr + e * output_stride_n;
      if (output_stride_m != int64_t{size_n} * output_stride_n) {
        const int64_t row = e / size_n;
        at = output_ptr + row * output_stride_m +
             (e - row * size_n) * output_stride_n;
      }
      store(sum[0][p], at);
    }
  }
}

// A simple_pull one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in its writer's own inbox at this
// rank's slot, at the row of the block's k-th tile of the phase, in the step's
// bank; summed in float, in rank order, rounded once, and stored into the
// output. Nothing is posted (the next phase's send_all posts).
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void simple_pull(DTYPE* output_ptr, int64_t output_stride_m,
                         int64_t output_stride_n, int size_m, int size_n,
                         SimplePullBuffers& protocol_buffers, int offset,
                         int count) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_pull tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
  static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox.size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    common::report_error(__FILE__, __LINE__);

  wait<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // The tiles' rows, the block's own region (REGIONS) in the step's bank
  // (the wait's).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox.stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox.stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
      common::report_error(__FILE__, __LINE__);
    const int cols = min(kTileN, count - tile * kTileN);
    DTYPE copies[WORLD][1][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < WORLD; ++c) {
      // Writer c's copy, in its own inbox, at this rank's slot.
      const char* const from =
          ((InboxTable)protocol_buffers.inbox
               .ptr_array)[__builtin_amdgcn_readfirstlane(c)] +
          region + static_cast<int64_t>(self) * slot_bytes;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        // A pack past the tile reads the tile's last: it goes nowhere.
        const int n = tid % kThreadsN + p * kThreadsN;
        const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        uint32_t unit[kUnitWords<DTYPE, false, kPackElems>];
        load(unit, from + at);
        decode<DTYPE, false, kPackElems>(unit, copies[c][0][p]);
      }
    }
    DTYPE sum[1][kPacks][kPackElems];
    reduce<DTYPE, WORLD>(copies, sum);
    // This thread's packs of the piece, written where the range lies in the
    // tensor, row-major; a pack past the piece's end is not written (a block
    // wider than the piece has threads with none: the next piece is not
    // theirs).
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
      const int col = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      if (col >= cols / kPackElems) continue;
      const int n = tile * kTileN / kPackElems + col;
      const int64_t e = int64_t{offset} + int64_t{n} * kPackElems;
      DTYPE* at = output_ptr + e * output_stride_n;
      if (output_stride_m != int64_t{size_n} * output_stride_n) {
        const int64_t row = e / size_n;
        at = output_ptr + row * output_stride_m +
             (e - row * size_n) * output_stride_n;
      }
      store(sum[0][p], at);
    }
  }
}

}  // namespace hip_custom_communicator::kernels::primitives::recv_reduce_copy
