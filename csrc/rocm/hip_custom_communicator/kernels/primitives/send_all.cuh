#pragma once

// A one-shot's first step: every peer the block's whole step.
// One function a protocol (send_all_<protocol>), each all of its protocol: the
// wait, where the step's pieces are, the pieces moved, the post. The public
// function only picks the protocol's.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::send_all {

using namespace types;
using namespace constants;
// The phase posted: the block's waves meet, then one more to each peer's tail
// (COUNTERS), a lane a peer. The caller's stores have landed before the call.
template <int WORLD, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, typename BUFFERS>
DINLINE void post(BUFFERS& protocol_buffers) {
  const int self = protocol_buffers.rank;
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters.size_block ||
         self >= protocol_buffers.counters.size_peer))
      common::report_error(__FILE__, __LINE__);
    // Rank tid's entry of the table, each lane its own: every entry is read as
    // a scalar and a lane keeps its rank's.
    uint64_t counters_of_lane = 0;
#pragma unroll
    for (int entry = 0; entry < WORLD; ++entry) {
      const uint64_t address = reinterpret_cast<uint64_t>(
          ((CountersTable)protocol_buffers.counters.ptr_array)[entry]);
      const uint64_t scalar =
          (static_cast<uint64_t>(
               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
                   static_cast<uint32_t>(address >> 32))))
           << 32) |
          static_cast<uint32_t>(
              __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address)));
      counters_of_lane = entry == 0 || tid == entry ? scalar : counters_of_lane;
    }
    uint32_t* const theirs = reinterpret_cast<uint32_t*>(
        (char*)reinterpret_cast<__attribute__((address_space(1))) char*>(
            counters_of_lane));
    (void)__scoped_atomic_fetch_add(
        theirs +
            static_cast<int64_t>(Counter::tail) *
                protocol_buffers.counters.stride_kind +
            int64_t{blockIdx.x} * protocol_buffers.counters.stride_block +
            int64_t{self} * protocol_buffers.counters.stride_peer,
        1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// The max of a value over each group of four lanes (lanes 4g to 4g + 3), in
// each of them. Two rounds: each lane with the other of its pair (0 with 1, 2
// with 3), then each pair with the other pair (0 with 2, 1 with 3).
DINLINE uint32_t group_max(uint32_t value) {
  uint32_t most = value;
  most = max(most, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                       static_cast<int>(most), 0xb1, 0xf, 0xf, false)));
  most = max(most, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                       static_cast<int>(most), 0x4e, 0xf, 0xf, false)));
  return most;
}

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

// A unit's words from its values: INT4 scaled by its group's largest
// magnitude (the group's 4 lanes', so every lane of the group calls this) and
// rounded to 4 bits; exact rounded to DTYPE, the words past it zero.
// Lamport's format reserves the 2-byte 0xffff (the sentinel): with SENTINEL,
// a half that is 0xffff goes as 0x7fff, both NaN.
template <typename DTYPE, bool QUANTIZE_INT4, int PACK_ELEMS,
          bool SENTINEL = false, typename T>
DINLINE void encode(
    const T (&values)[PACK_ELEMS],
    uint32_t (&unit)[kUnitWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>]) {
  if constexpr (QUANTIZE_INT4) {
    const uint32_t scale_bits = common::quantization_scale(
        group_max(common::quantization_extreme(values)));
    unit[0] = common::quantize(values, scale_bits);
    unit[1] = scale_bits;
  } else {
    DTYPE rounded[PACK_ELEMS];
#pragma unroll
    for (int e = 0; e < PACK_ELEMS; ++e)
      rounded[e] = static_cast<DTYPE>(values[e]);
#pragma unroll
    for (int w = 0; w < kUnitWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>; ++w)
      unit[w] = 0;
    __builtin_memcpy(unit, rounded, sizeof(rounded));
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

// THE UNALIGNED LOAD, of a pack from the user's tensor: Lamport reads it at
// 2-byte alignment.
template <typename U>
DINLINE void unaligned_load(U& unit, const void* at) {
  using Bytes = __attribute__((__vector_size__(sizeof(U)))) uint32_t;
  using Unaligned = Bytes __attribute__((aligned(2)));
  const Bytes raw = *reinterpret_cast<const Unaligned*>(at);
  __builtin_memcpy(&unit, &raw, sizeof(U));
}

// THE FLAGGED STORE, LL's store and its post in one: each line of the unit
// (its next two words, the next line `half` on) with the row's step, `flag`,
// in both 8-byte halves beside them, stored non-temporally: a reader that
// sees the flag in both halves has the whole line.
template <int WORDS>
DINLINE void flagged_store(const uint32_t (&unit)[WORDS], uint32_t flag,
                           char* at, uint32_t half) {
#pragma unroll
  for (int h = 0; h < WORDS / 2; ++h)
    __builtin_nontemporal_store(u32x4{unit[2 * h], flag, unit[2 * h + 1], flag},
                                (global_u32x4*)(at + h * half));
}

// An LL one-shot send_all: the phase's tile (a block's one, `first`), loaded
// from the input (INT4: quantized once), to every rank, at this rank's slot of
// its inbox, at the block's own row, in the bank of the tile's step: the next
// after the one the block's last tile left, read from the wave's slot (STEPS).
// Half of each line is the data, half its row's step: the data is the signal,
// so nothing is posted.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int ELEMS_PER_GROUP,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void ll(const DTYPE* input_ptr, int64_t input_stride_m,
                int64_t input_stride_n, int size_m, int size_n,
                LlBuffers& protocol_buffers, int offset, int count) {
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRows = 1;
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems = kLlPackElems<QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kElemsPerGroup = (ELEMS_PER_GROUP + kUnit - 1) / kUnit * kUnit;
  constexpr int kPacks =
      (kElemsPerGroup + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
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
  (void)count;

  // The phase's tile, loaded (and quantized once, to every rank).
  const int cols = min(kElemsPerGroup, count);
  DTYPE mine[kRows][kPacks][kPackElems];
  // This thread's packs of the piece, read where the range lies in the tensor,
  // row-major (a pack past the range's end reads the range's last).
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
    const int n = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
    const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
    const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
    const DTYPE* at = input_ptr + e * input_stride_n;
    if (input_stride_m != int64_t{size_n} * input_stride_n) {
      const int64_t row = e / size_n;
      at = input_ptr + row * input_stride_m +
           (e - row * size_n) * input_stride_n;
    }
    load(mine[0][p], at);
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  // Every pack encoded once, for every rank; a lane past the tile too (an
  // INT4 group's scale crosses its 4 lanes).
  static_assert(kUnitWords<DTYPE, QUANTIZE_INT4, kPackElems> == 2 * kLines,
                "a unit is a line's payload, or two");
  uint32_t units[kRows][kPacks][2 * kLines];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
      encode<DTYPE, QUANTIZE_INT4, kPackElems>(mine[i][p], units[i][p]);

  // This rank's slot in each receiver's inbox.
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  const int inbox_m = protocol_buffers.inbox.size_m;
  const int bank_rows = inbox_m / kLlBanks;
  const uint32_t half =
      static_cast<uint32_t>(protocol_buffers.inbox.stride_m * kElemBytes);
  const int64_t slot_bytes = int64_t{self} *
                             protocol_buffers.inbox.stride_slot * kElemBytes *
                             kLineScale;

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
  uint32_t* const step_at =
      protocol_buffers.steps.ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps.stride_block +
      int64_t{wave} * protocol_buffers.steps.stride_wave;
  const uint32_t last =
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const int tid = static_cast<int>(threadIdx.x);
  uint32_t flags[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    // Left in a vector register: a readfirstlane is convergent, so a send to
    // each rank would keep its own, the sends' stores could not share a
    // branch, and each rank's address load would wait in its own.
    flags[i] = last == kLastStep ? 3u : last + 1u;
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
    char* const slot = ((InboxTable)protocol_buffers.inbox
                            .ptr_array)[__builtin_amdgcn_readfirstlane(owner)] +
                       slot_bytes;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int row_in = static_cast<int>(blockIdx.x) + i;
      const int row =
          row_in + static_cast<int>(flags[i] % kLlBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (row >= inbox_m || flags[i] == 0))
        common::report_error(__FILE__, __LINE__);
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        // A lane past the tile stores nothing: recv_reduce_copy waits on the
        // tile's lanes alone, and a lane clamped onto the last pack wrote that
        // line with its own wave's flag, so a wave a step behind tore a later
        // step's line (block 256 at tile 512: a whole wave past the tile;
        // 2026-12-03).
        if (col >= cols / kPackElems) continue;
        uint32_t at = static_cast<uint32_t>(row) * half * kLineScale +
                      static_cast<uint32_t>(col) * uint32_t{kLineBytes};
        asm volatile("" : "+v"(at));
        flagged_store(units[i][p], flags[i], slot + at, half);
      }
    }
  }
}

// A Lamport one-shot send_all. A wave a peer: wave w sends peer w the block's
// range, loaded from the input, to this rank's slot of peer w's inbox, at the
// block's own row, in the bank of the range's step: the next after the one
// the block's last range left, read from its slot (STEPS). A thread moves
// BYTES_PER_THREAD bytes of the range, whole packs, each a sentinel element
// made 0x7fff: the data is the signal, so nothing is posted. Wave `rank` sends
// nothing: recv_reduce_copy reads this rank's own copy from the input.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD>
DINLINE void lamport(const DTYPE* input_ptr, int64_t input_stride_m,
                     int64_t input_stride_n, int size_m, int size_n,
                     const LamportBuffers& protocol_buffers,
                     uint32_t& last_step, int offset, int count) {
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

  // This thread's packs of the range, read where they lie in the tensor:
  // before the step, so that the loads are on their way while the block's
  // first thread reads it.
  Words mine[kPacks];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
#pragma unroll
    for (int j = 0; j < kWords; ++j) mine[p][j] = 0;
    const int col = lane + p * kWaveSize;
    if (peer != self && col < packs) {
      const int64_t e = int64_t{offset} + int64_t{col} * kPackElems;
      const DTYPE* at = input_ptr + e * input_stride_n;
      if (input_stride_m != int64_t{size_n} * input_stride_n) {
        const int64_t row = e / size_n;
        at = input_ptr + row * input_stride_m +
             (e - row * size_n) * input_stride_n;
      }
      unaligned_load(mine[p], at);
    }
  }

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

  // The range to the peer, at this rank's slot of its inbox.
  if (peer == self) return;
  Words* const to = reinterpret_cast<Words*>(
      protocol_buffers.inbox.ptrs[peer] + int64_t{self} * slot_bytes + in_slot);
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int col = lane + p * kWaveSize;
    if (col < packs) {
      // Encoded (no sentinel), then a plain store, not a non-temporal one:
      // 0.35 to 0.5 us a call.
      DTYPE values[kPackElems];
      __builtin_memcpy(values, &mine[p], sizeof(values));
      uint32_t unit[kUnitWords<DTYPE, false, kPackElems>];
      encode<DTYPE, false, kPackElems, true>(values, unit);
      store(unit, to + col);
    }
  }
}

// The same in INT4: a thread a group (LAMPORT'S INT4 UNIT, common.cuh).
template <typename DTYPE>
DINLINE void lamport_int4(const DTYPE* input_ptr, int64_t input_stride_m,
                          int64_t input_stride_n, int size_m, int size_n,
                          const LamportBuffers& protocol_buffers,
                          uint32_t& last_step, int offset, int count) {
  static_assert(sizeof(DTYPE) == 2, "the sentinel is a 2-byte NaN");
  (void)size_m;
  const int lane = static_cast<int>(threadIdx.x);
  const int peer =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int self = protocol_buffers.rank;
  const bool sends = peer != self && lane * kInt4Group < count;
  DTYPE values[kInt4GroupPacks][8] = {};
  if (sends)
    common::lamport_int4_load(values, input_ptr, input_stride_m, input_stride_n,
                              size_n, offset, lane * kInt4GroupPacks,
                              count / 8);
  common::lamport_int4_read_step(protocol_buffers, last_step);
  if (!sends) return;
  common::LamportInt4Unit unit;
  common::lamport_int4_encode(values, unit);
  common::lamport_int4_store(
      unit,
      common::lamport_int4_row(protocol_buffers,
                               protocol_buffers.inbox.ptrs[peer], self,
                               common::lamport_int4_next_step(last_step)),
      lane);
}

// A simple_push one-shot send_all: each of the phase's tiles, loaded from the
// input, into every rank's inbox at this rank's slot, at the row of the
// block's k-th tile of the phase, in the next step's bank, one receiver a
// wave; then the phase posted, one added to every peer's counters (their tail
// from this rank, COUNTERS), once, however many tiles the block had.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int ELEMS_PER_BLOCK,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void simple_push(const DTYPE* input_ptr, int64_t input_stride_m,
                         int64_t input_stride_n, int size_m, int size_n,
                         SimplePushBuffers& protocol_buffers, int offset,
                         int count) {
  static_assert(!QUANTIZE_INT4,
                "a simple_push pass is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
  static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kElemsPerBlock =
      (ELEMS_PER_BLOCK + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kElemsPerBlock + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  // The step's passes: kElemsPerBlock elements each, an inbox row each.
  const int passes = (count + kElemsPerBlock - 1) / kElemsPerBlock;
  const int per_phase = protocol_buffers.inbox.size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && passes > per_phase)
    common::report_error(__FILE__, __LINE__);

  // This wave's step (STEPS): the phase's (its buffers' step), read from
  // the wave's slot once a launch, then the waits'.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE, "a peer a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps.size_block ||
       protocol_buffers.steps.size_wave != kStepWaves))
    common::report_error(__FILE__, __LINE__);
  if (protocol_buffers.step == 0)
    protocol_buffers.step = __scoped_atomic_load_n(
        protocol_buffers.steps.ptr +
            int64_t{blockIdx.x} * protocol_buffers.steps.stride_block +
            int64_t{wave} * protocol_buffers.steps.stride_wave,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  // The tiles' rows, in the next step's bank; the Simple step wraps plainly.
  const uint32_t next = protocol_buffers.step + 1u;
  // The block's own region (REGIONS) in it.
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
      static_cast<int64_t>(next % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const int64_t slot_offset = region + int64_t{self} *
                                           protocol_buffers.inbox.stride_slot *
                                           int64_t{sizeof(DTYPE)};
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox.stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int pass = 0, k = 0; pass < passes; ++pass, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
      common::report_error(__FILE__, __LINE__);
    const int cols = min(kElemsPerBlock, count - pass * kElemsPerBlock);
    DTYPE mine[1][kPacks][kPackElems];
    // This thread's packs of the piece, read where the range lies in the
    // tensor, row-major (a pack past the range's end reads the range's last).
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
      const int n = pass * kElemsPerBlock / kPackElems +
                    static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
      const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
      const DTYPE* at = input_ptr + e * input_stride_n;
      if (input_stride_m != int64_t{size_n} * input_stride_n) {
        const int64_t row = e / size_n;
        at = input_ptr + row * input_stride_m +
             (e - row * size_n) * input_stride_n;
      }
      load(mine[0][p], at);
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    // Every rank, one for the wave: its memory's address is scalar.
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      const int owner = __builtin_amdgcn_readfirstlane(r);
      char* const slot =
          ((InboxTable)protocol_buffers.inbox
               .ptr_array)[__builtin_amdgcn_readfirstlane(owner)] +
          slot_offset;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        uint32_t unit[kUnitWords<DTYPE, false, kPackElems>];
        encode<DTYPE, false, kPackElems>(mine[0][p], unit);
        static_assert(sizeof(unit) == sizeof(W), "a Simple pack is its unit");
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        store(unit, slot + at);
      }
    }
  }

  // The phase posted: the block's stores landed (the inboxes are uncached, so
  // a store that landed is in memory: the post needs no release), then one
  // more to each peer's tail, a lane a peer. The receivers' wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  post<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
}

// A simple_pull one-shot send_all: each of the phase's tiles, loaded from the
// input, into this rank's own inbox, a copy at every receiver's slot (a
// connection a pair of ranks, NCCL's), at the row of the block's k-th tile of
// the phase, in the next step's bank; then the phase posted, once.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int ELEMS_PER_BLOCK,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void simple_pull(const DTYPE* input_ptr, int64_t input_stride_m,
                         int64_t input_stride_n, int size_m, int size_n,
                         SimplePullBuffers& protocol_buffers, int offset,
                         int count) {
  static_assert(!QUANTIZE_INT4,
                "a simple_pull pass is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
  static_assert(BLOCK_X % WAVE_SIZE == 0, "a block is whole waves");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kElemsPerBlock =
      (ELEMS_PER_BLOCK + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kElemsPerBlock + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  // The step's passes: kElemsPerBlock elements each, an inbox row each.
  const int passes = (count + kElemsPerBlock - 1) / kElemsPerBlock;
  const int per_phase = protocol_buffers.inbox.size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && passes > per_phase)
    common::report_error(__FILE__, __LINE__);

  // This wave's step (STEPS): the phase's (its buffers' step), read from
  // the wave's slot once a launch, then the waits'.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE, "a peer a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps.size_block ||
       protocol_buffers.steps.size_wave != kStepWaves))
    common::report_error(__FILE__, __LINE__);
  if (protocol_buffers.step == 0)
    protocol_buffers.step = __scoped_atomic_load_n(
        protocol_buffers.steps.ptr +
            int64_t{blockIdx.x} * protocol_buffers.steps.stride_block +
            int64_t{wave} * protocol_buffers.steps.stride_wave,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  // The tiles' rows, in the next step's bank; the Simple step wraps plainly.
  const uint32_t next = protocol_buffers.step + 1u;
  // The block's own region (REGIONS) in it.
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
      static_cast<int64_t>(next % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const int64_t slot_bytes =
      protocol_buffers.inbox.stride_slot * int64_t{sizeof(DTYPE)};
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox.stride_m * int64_t{sizeof(DTYPE)});
  // This rank's own inbox: its address is scalar.
  char* const output =
      static_cast<char*>(
          ((InboxTable)protocol_buffers.inbox
               .ptr_array)[__builtin_amdgcn_readfirstlane(self)]) +
      region;

  // The phase's tiles.
  for (int pass = 0, k = 0; pass < passes; ++pass, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
      common::report_error(__FILE__, __LINE__);
    const int cols = min(kElemsPerBlock, count - pass * kElemsPerBlock);
    DTYPE mine[1][kPacks][kPackElems];
    // This thread's packs of the piece, read where the range lies in the
    // tensor, row-major (a pack past the range's end reads the range's last).
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
      const int n = pass * kElemsPerBlock / kPackElems +
                    static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
      const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
      const DTYPE* at = input_ptr + e * input_stride_n;
      if (input_stride_m != int64_t{size_n} * input_stride_n) {
        const int64_t row = e / size_n;
        at = input_ptr + row * input_stride_m +
             (e - row * size_n) * input_stride_n;
      }
      load(mine[0][p], at);
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    // A copy at every reader's slot.
#pragma unroll
    for (int reader = 0; reader < WORLD; ++reader) {
      char* const slot = output + int64_t{reader} * slot_bytes;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        uint32_t unit[kUnitWords<DTYPE, false, kPackElems>];
        encode<DTYPE, false, kPackElems>(mine[0][p], unit);
        static_assert(sizeof(unit) == sizeof(W), "a Simple pack is its unit");
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        store(unit, slot + at);
      }
    }
  }

  // The phase posted: the block's stores landed, then one more to each peer's
  // tail, a lane a peer. The readers' wait advances the step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  post<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
}

}  // namespace hip_custom_communicator::kernels::primitives::send_all
