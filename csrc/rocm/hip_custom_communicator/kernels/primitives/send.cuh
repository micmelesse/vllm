#pragma once

// A two-shot's first step: each peer its share of the block's step.
// One function a protocol (send_<protocol>), each all of its protocol: where
// the step's pieces go, the pieces moved, the post. The public function only
// picks the protocol's.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::send {

using namespace types;
using namespace constants;

// THE INBOX'S UNIT, the format the primitives move, held as 32-bit words: an
// INT4 group (kInt4GroupPacks words of a pack's values, 4 bits each, then the
// group's scale) or an exact pack (kPackBytes of values).
template <bool QUANTIZE_INT4>
inline constexpr int kUnitPacks = QUANTIZE_INT4 ? kInt4GroupPacks : 1;
template <bool QUANTIZE_INT4>
inline constexpr int kUnitWords =
    QUANTIZE_INT4 ? kInt4GroupPacks + 1 : kPackBytes / 4;

// A unit's words from its values (T: the input's DTYPE, or a sum in float):
// INT4 scaled by the group's largest magnitude and rounded to 4 bits; exact
// rounded to DTYPE.
// Lamport's format reserves the 2-byte 0xffff (the sentinel): with SENTINEL,
// a half that is 0xffff goes as 0x7fff, both NaN.
template <typename DTYPE, bool QUANTIZE_INT4, bool SENTINEL = false, typename T>
DINLINE void encode(
    const T (&values)[kUnitPacks<QUANTIZE_INT4>][traits<DTYPE, kPackBytes>::N],
    uint32_t (&unit)[kUnitWords<QUANTIZE_INT4>]) {
  if constexpr (QUANTIZE_INT4) {
    uint32_t extreme = 0;
#pragma unroll
    for (int g = 0; g < kInt4GroupPacks; ++g)
      extreme = max(extreme, common::quantization_extreme(values[g]));
    const uint32_t scale_bits = common::quantization_scale(extreme);
#pragma unroll
    for (int g = 0; g < kInt4GroupPacks; ++g)
      unit[g] = common::quantize(values[g], scale_bits);
    unit[kInt4GroupPacks] = scale_bits;
  } else {
    DTYPE rounded[traits<DTYPE, kPackBytes>::N];
#pragma unroll
    for (int e = 0; e < traits<DTYPE, kPackBytes>::N; ++e)
      rounded[e] = static_cast<DTYPE>(values[0][e]);
    __builtin_memcpy(unit, rounded, kPackBytes);
    if constexpr (SENTINEL) {
      static_assert(sizeof(DTYPE) == 2, "the sentinel is a 2-byte NaN");
#pragma unroll
      for (int w = 0; w < kUnitWords<QUANTIZE_INT4>; ++w) {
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
         self < 0 || self >= protocol_buffers.counters.size_peer))
      common::report_error(__FILE__, __LINE__);
    // Peer tid's counters, their address read from the table: every entry
    // read as a scalar, each lane keeps its peer's.
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        WORLD > protocol_buffers.counters.ptr_array_size)
      common::report_error(__FILE__, __LINE__);
    uint64_t address = 0;
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      const uint64_t entry = reinterpret_cast<uint64_t>(
          ((CountersTable)protocol_buffers.counters.ptr_array)[r]);
      const uint64_t scalar =
          (static_cast<uint64_t>(
               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
                   static_cast<uint32_t>(entry >> 32))))
           << 32) |
          static_cast<uint32_t>(
              __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(entry)));
      address = r == 0 || tid == r ? scalar : address;
    }
    uint32_t* const theirs = reinterpret_cast<uint32_t*>(
        (char*)reinterpret_cast<__attribute__((address_space(1))) char*>(
            address));
    (void)__scoped_atomic_fetch_add(
        theirs +
            static_cast<int64_t>(Counter::tail) *
                protocol_buffers.counters.stride_kind +
            int64_t{blockIdx.x} * protocol_buffers.counters.stride_block +
            int64_t{self} * protocol_buffers.counters.stride_peer,
        1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// A simple_push two-shot send (the reduce-scatter's): each of the phase's
// tiles, loaded from the input at part w's place, into receiver w's inbox at
// this rank's slot, at the rows of the block's k-th pass of the step, in the
// next step's bank; then the phase posted, one added to every peer's counters
// (their tail from this rank, COUNTERS), once, however many tiles the block
// had. A lane group a receiver, w.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY,
          bool QUANTIZE_INT4, bool PIPELINE = true>
DINLINE void simple_push(const DTYPE* input_ptr, int64_t input_stride_m,
                         int64_t input_stride_n, int size_m, int size_n,
                         SimplePushBuffers& protocol_buffers,
                         const common::Part& part) {
  // THE STEP'S PARTS (common.cuh, PART), the kernel's: part w is peer w's,
  // elems_per_part long from offset + w * elems_per_part, the last cut at
  // the step's end, passes_per_part passes of kElemsPerLaneGroup.
  const int offset = part.offset, count = part.count;
  [[maybe_unused]] const int elems_per_part = part.elems_per_part;
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == kWaveSize,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = traits<DTYPE, kPackBytes>::N;
  constexpr int kLanes = THREADS_PER_BLOCK / WORLD;
  static_assert(kLanes * WORLD == THREADS_PER_BLOCK,
                "a block is a group of threads a rank");
  // INT4: a group a lane, the shares whole groups.
  constexpr int kElemsPerLaneGroup =
      kLanes * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  // INT4: a lane's bytes are whole groups, kGroups of them a pass.
  [[maybe_unused]] constexpr int kGroups =
      BYTES_PER_THREAD / (kInt4Group * static_cast<int>(sizeof(DTYPE)));
  static_assert(QUANTIZE_INT4 ? kGroups >= 1 &&
                                    BYTES_PER_THREAD %
                                            (kInt4Group *
                                             static_cast<int>(sizeof(DTYPE))) ==
                                        0
                              : BYTES_PER_THREAD % kPackBytes == 0,
                "a thread moves whole packs (exact) or groups (INT4)");
  constexpr int kPacks =
      (kElemsPerLaneGroup + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // Rank w's share of the slices is slice long, the last one cut at the end.
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0},
          min(int64_t{elems_per_part}, total - int64_t{w} * elems_per_part)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's passes: kElemsPerLaneGroup elements a trip, each an inbox row.
  const int passes_per_part = part.passes_per_part;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && passes_per_part > per_phase)
    common::report_error(__FILE__, __LINE__);

  // This wave's step (STEPS): the phase's (its buffers' step), read from
  // the wave's slot once a launch, then the waits'.
  constexpr int kWaves = THREADS_PER_BLOCK / kWaveSize;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= kWaveSize, "a peer a lane of the first wave");
  const int wave =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) / kWaveSize);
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
  // The passes' rows, in the next step's bank; the Simple step wraps plainly.
  const uint32_t next = protocol_buffers.step + 1u;
  // The block's own region (REGIONS) in it.
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
      static_cast<int64_t>(next % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const int64_t stride_slot = protocol_buffers.inbox.stride_slot,
                stride_m = protocol_buffers.inbox.stride_m,
                stride_n = protocol_buffers.inbox.stride_n;

  // Receiver w's inbox, its address read from the table of inboxes. The lanes
  // of a wave all send to one receiver: the entry is read once. Or they do
  // not: every entry is read as a scalar and each lane keeps its receiver's.
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      WORLD > protocol_buffers.inbox.ptr_array_size)
    common::report_error(__FILE__, __LINE__);
  typedef char* InboxEntry;
  const __attribute__((address_space(4))) InboxEntry* const inboxes =
      (const __attribute__((address_space(4)))
       InboxEntry*)protocol_buffers.inbox.ptr_array;
  const int first_rank = __builtin_amdgcn_readfirstlane(w);
  char* inbox;
  if (__builtin_amdgcn_ballot_w64(w != first_rank) == 0) {
    inbox = inboxes[first_rank];
  } else {
    uint64_t address = 0;
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      const uint64_t entry = reinterpret_cast<uint64_t>(inboxes[r]);
      const uint64_t scalar =
          (static_cast<uint64_t>(
               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
                   static_cast<uint32_t>(entry >> 32))))
           << 32) |
          static_cast<uint32_t>(
              __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(entry)));
      address = r == 0 || w == r ? scalar : address;
    }
    inbox = (char*)reinterpret_cast<__attribute__((address_space(1))) char*>(
        address);
  }
  char* const output = inbox + region;
  const int64_t slot = int64_t{self} * stride_slot;

  // INT4: the inbox's scales start after its values (the host's layout).
  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4 ? (int64_t{protocol_buffers.inbox.size_slot} *
                           protocol_buffers.inbox.size_m *
                           protocol_buffers.inbox.size_n / 2 +
                       kInt4ScalesAlign - 1) /
                          kInt4ScalesAlign * kInt4ScalesAlign
                    : 0;
  // ZERO_COPY: nothing is copied; the receivers read this rank's registered
  // input where it is, after the post below.
  if constexpr (ZERO_COPY) {
    (void)output;
    (void)slot;
    (void)rows_per_slot;
    (void)stride_m;
    (void)stride_n;
    (void)share_w;
    (void)input_ptr;
  } else {
    // The step's passes.
    // THE PIPELINE (common.cuh): load_pass issues pass k's loads; loaded
    // holds the pass's packs, next_loaded the next pass's.
    constexpr int kUnits = QUANTIZE_INT4 ? kGroups : kPacks;
    using Units = DTYPE[kUnits][kUnitPacks<QUANTIZE_INT4>][kPackElems];
    const auto load_pass = [&](int k, Units& loaded) {
      const int lo = k * kElemsPerLaneGroup;
      const int end_w = min(share_w, lo + kElemsPerLaneGroup);
      __builtin_memset(loaded, 0, sizeof(loaded));
      if constexpr (QUANTIZE_INT4) {
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          if (PIPELINE || end_w > lo) {
            // This thread's group of the piece (kInt4GroupPacks packs), read
            // where part w lies in the tensor, row-major. A group past the
            // part's end reads the part's last; TAIL: a pack past the end reads
            // the last pack and is zero. PIPELINE: a pass past the part's end
            // reads the step's first pack (THE PIPELINE: no load is skipped).
            static_assert(sizeof(V) == sizeof(u32x4),
                          "a pack is one 16-byte load");
            const bool past = end_w <= lo;
            const int64_t first =
                past ? int64_t{offset}
                     : int64_t{offset} + int64_t{w} * elems_per_part;
            const int g = lo / kInt4Group + (j * kLanes + tid % kLanes);
            const int groups = TAIL ? (end_w + kInt4Group - 1) / kInt4Group
                                    : end_w / kInt4Group;
            const int at_group = past ? 0 : min(g, groups - 1);
            const int last =
                past   ? 0
                : TAIL ? end_w / kPackElems - 1 - at_group * kInt4GroupPacks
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
              load(loaded[j][p], at);
            }
            if constexpr (TAIL) {
#pragma unroll
              for (int p = 0; p < kInt4GroupPacks; ++p)
                if (p > last)
#pragma unroll
                  for (int e = 0; e < kPackElems; ++e)
                    loaded[j][p][e] = static_cast<DTYPE>(0.0f);
            }
          }
        }
      } else {
        if (PIPELINE || end_w > lo) {
          // This thread's packs of the piece, read where part w lies in the
          // tensor, row-major. A pack past the part's end reads the part's
          // last: it goes nowhere. PIPELINE: a pass past the part's end reads
          // the step's first pack (THE PIPELINE: no load is skipped).
          const bool past = end_w <= lo;
          const int64_t first =
              past ? int64_t{offset}
                   : int64_t{offset} + int64_t{w} * elems_per_part;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = lo / kPackElems + tid % kLanes + p * kLanes;
            const int col = past                     ? 0
                            : n < end_w / kPackElems ? n
                                                     : end_w / kPackElems - 1;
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
            load(loaded[p][0], at);
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    };
    Units loaded;
    if (PIPELINE && passes_per_part > 0) load_pass(0, loaded);
    for (int pass = 0, k = 0; pass < passes_per_part; ++pass, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
        common::report_error(__FILE__, __LINE__);
      const int lo = pass * kElemsPerLaneGroup;
      const int end_w = min(share_w, lo + kElemsPerLaneGroup);
      if constexpr (!PIPELINE) load_pass(k, loaded);
      Units next_loaded;
      if constexpr (PIPELINE) {
        load_pass(min(k + 1, passes_per_part - 1), next_loaded);
        // Issued before the pass's own wait.
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (QUANTIZE_INT4) {
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          // Every lane encodes its group, then stores it if the tile has it.
          uint32_t encoded[kUnitWords<QUANTIZE_INT4>];
          encode<DTYPE, QUANTIZE_INT4>(loaded[j], encoded);
          // The group stored, if the piece has it: its words among the row's
          // values, its scale among the row's scales. TAIL: a last group cut
          // short stores its words alone.
          const int64_t row_at = slot + int64_t{k} * stride_m;
          const int cols = max(end_w - lo, 0);
          const int lane = (j * kLanes + tid % kLanes);
          if (lane < (TAIL ? (cols + kInt4Group - 1) / kInt4Group
                           : cols / kInt4Group)) {
            uint8_t* const values =
                reinterpret_cast<uint8_t*>(output) + row_at / 2;
            char* const scales =
                output + scales_offset + row_at / kInt4Group * kInt4ScaleBytes;
            uint32_t value_at = static_cast<uint32_t>(lane) * 16;
            uint32_t scale_at = static_cast<uint32_t>(lane) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int words_in =
                cols / (kInt4Group / kInt4GroupPacks) - lane * kInt4GroupPacks;
            store<QUANTIZE_INT4, TAIL>(encoded, values + value_at,
                                       scales + scale_at, words_in);
          }
        }
      } else {
        const int cols = max(end_w - lo, 0);
        DTYPE* const to =
            reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = tid % kLanes + p * kLanes;
          if (c >= cols / kPackElems) continue;
          uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(offset));
          uint32_t unit[kUnitWords<QUANTIZE_INT4>];
          encode<DTYPE, QUANTIZE_INT4>(loaded[p], unit);
          store(unit, reinterpret_cast<char*>(to + slot * stride_n) + offset);
        }
      }
      if constexpr (PIPELINE)
        __builtin_memcpy(loaded, next_loaded, sizeof(loaded));
    }
  }

  // The phase posted: the block's stores landed (the inboxes are uncached, so
  // a store that landed is in memory: the post needs no release), then one
  // more to each peer's tail, a lane a peer. The receivers' wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  post<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
}

// A simple_pull two-shot send (the reduce-scatter's): each of the phase's
// tiles, loaded from the input at part w's place, into this rank's own inbox
// at receiver w's slot, at the rows of the block's k-th pass of the step, in
// the next step's bank; then the phase posted, once. A ZERO_COPY tile is
// already where its receiver reads it, this rank's registered input
// (recv_reduce_send), so the send loads and stores nothing and only posts: the
// input was written before the launch, so no store of the block's need land.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY,
          bool QUANTIZE_INT4, bool PIPELINE = true>
DINLINE void simple_pull(const DTYPE* input_ptr, int64_t input_stride_m,
                         int64_t input_stride_n, int size_m, int size_n,
                         SimplePullBuffers& protocol_buffers,
                         const common::Part& part) {
  // THE STEP'S PARTS (common.cuh, PART), the kernel's: part w is peer w's,
  // elems_per_part long from offset + w * elems_per_part, the last cut at
  // the step's end, passes_per_part passes of kElemsPerLaneGroup.
  const int offset = part.offset, count = part.count;
  [[maybe_unused]] const int elems_per_part = part.elems_per_part;
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == kWaveSize,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kWaves = THREADS_PER_BLOCK / kWaveSize;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= kWaveSize, "a peer a lane of the first wave");
  const int self = protocol_buffers.rank;
  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (!ZERO_COPY) {
    constexpr int kPackElems = traits<DTYPE, kPackBytes>::N;
    constexpr int kLanes = THREADS_PER_BLOCK / WORLD;
    static_assert(kLanes * WORLD == THREADS_PER_BLOCK,
                  "a block is a group of threads a rank");
    // INT4: a group a lane, the shares whole groups.
    constexpr int kElemsPerLaneGroup =
        kLanes * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
    // INT4: a lane's bytes are whole groups, kGroups of them a pass.
    [[maybe_unused]] constexpr int kGroups =
        BYTES_PER_THREAD / (kInt4Group * static_cast<int>(sizeof(DTYPE)));
    static_assert(
        QUANTIZE_INT4
            ? kGroups >= 1 &&
                  BYTES_PER_THREAD %
                          (kInt4Group * static_cast<int>(sizeof(DTYPE))) ==
                      0
            : BYTES_PER_THREAD % kPackBytes == 0,
        "a thread moves whole packs (exact) or groups (INT4)");
    constexpr int kPacks =
        (kElemsPerLaneGroup + kPackElems * kLanes - 1) / (kPackElems * kLanes);
    using V = vec<DTYPE, kPackElems>;
    using W = raw_t<sizeof(V)>;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (self < 0 || self >= protocol_buffers.inbox.size_slot))
      common::report_error(__FILE__, __LINE__);
    const int w = (self + tid / kLanes) % WORLD;
    // Rank w's share of the slices is slice long, the last one cut at the end.
    const int64_t total = count;
    const int share_w = static_cast<int>(
        max(int64_t{0},
            min(int64_t{elems_per_part}, total - int64_t{w} * elems_per_part)));
    const int per_phase = protocol_buffers.inbox.size_m;
    // The part's passes: kElemsPerLaneGroup elements a trip, each an inbox row.
    const int passes_per_part = part.passes_per_part;
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && passes_per_part > per_phase)
      common::report_error(__FILE__, __LINE__);

    // This wave's step (STEPS): the phase's (its buffers' step), read from
    // the wave's slot once a launch, then the waits'.
    const int wave = __builtin_amdgcn_readfirstlane(
        static_cast<int>(threadIdx.x) / kWaveSize);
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
    // The passes' rows, in the next step's bank; the Simple step wraps plainly.
    const uint32_t next = protocol_buffers.step + 1u;
    // The block's own region (REGIONS) in it.
    const int64_t region =
        int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
        static_cast<int64_t>(next % kSimpleBanks) *
            protocol_buffers.inbox.stride_bank;
    const int rows_per_slot = protocol_buffers.inbox.size_m;
    const int64_t stride_slot = protocol_buffers.inbox.stride_slot,
                  stride_m = protocol_buffers.inbox.stride_m,
                  stride_n = protocol_buffers.inbox.stride_n;

    // This rank's own inbox: its address is scalar; at receiver w's slot.
    typedef char* InboxEntry;
    char* const output =
        ((const __attribute__((address_space(4))) InboxEntry*)protocol_buffers
             .inbox.ptr_array)[__builtin_amdgcn_readfirstlane(self)] +
        region;
    const int64_t slot = int64_t{w} * stride_slot;

    // INT4: the inbox's scales start after its values (the host's layout).
    [[maybe_unused]] const int64_t scales_offset =
        QUANTIZE_INT4 ? (int64_t{protocol_buffers.inbox.size_slot} *
                             protocol_buffers.inbox.size_m *
                             protocol_buffers.inbox.size_n / 2 +
                         kInt4ScalesAlign - 1) /
                            kInt4ScalesAlign * kInt4ScalesAlign
                      : 0;
    // The step's passes.
    // THE PIPELINE (common.cuh): load_pass issues pass k's loads; loaded
    // holds the pass's packs, next_loaded the next pass's.
    constexpr int kUnits = QUANTIZE_INT4 ? kGroups : kPacks;
    using Units = DTYPE[kUnits][kUnitPacks<QUANTIZE_INT4>][kPackElems];
    const auto load_pass = [&](int k, Units& loaded) {
      const int lo = k * kElemsPerLaneGroup;
      const int end_w = min(share_w, lo + kElemsPerLaneGroup);
      __builtin_memset(loaded, 0, sizeof(loaded));
      if constexpr (QUANTIZE_INT4) {
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          if (PIPELINE || end_w > lo) {
            // This thread's group of the piece (kInt4GroupPacks packs), read
            // where part w lies in the tensor, row-major. A group past the
            // part's end reads the part's last; TAIL: a pack past the end reads
            // the last pack and is zero. PIPELINE: a pass past the part's end
            // reads the step's first pack (THE PIPELINE: no load is skipped).
            static_assert(sizeof(V) == sizeof(u32x4),
                          "a pack is one 16-byte load");
            const bool past = end_w <= lo;
            const int64_t first =
                past ? int64_t{offset}
                     : int64_t{offset} + int64_t{w} * elems_per_part;
            const int g = lo / kInt4Group + (j * kLanes + tid % kLanes);
            const int groups = TAIL ? (end_w + kInt4Group - 1) / kInt4Group
                                    : end_w / kInt4Group;
            const int at_group = past ? 0 : min(g, groups - 1);
            const int last =
                past   ? 0
                : TAIL ? end_w / kPackElems - 1 - at_group * kInt4GroupPacks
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
              load(loaded[j][p], at);
            }
            if constexpr (TAIL) {
#pragma unroll
              for (int p = 0; p < kInt4GroupPacks; ++p)
                if (p > last)
#pragma unroll
                  for (int e = 0; e < kPackElems; ++e)
                    loaded[j][p][e] = static_cast<DTYPE>(0.0f);
            }
          }
        }
      } else {
        if (PIPELINE || end_w > lo) {
          // This thread's packs of the piece, read where part w lies in the
          // tensor, row-major. A pack past the part's end reads the part's
          // last: it goes nowhere. PIPELINE: a pass past the part's end reads
          // the step's first pack (THE PIPELINE: no load is skipped).
          const bool past = end_w <= lo;
          const int64_t first =
              past ? int64_t{offset}
                   : int64_t{offset} + int64_t{w} * elems_per_part;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = lo / kPackElems + tid % kLanes + p * kLanes;
            const int col = past                     ? 0
                            : n < end_w / kPackElems ? n
                                                     : end_w / kPackElems - 1;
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
            load(loaded[p][0], at);
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    };
    Units loaded;
    if (PIPELINE && passes_per_part > 0) load_pass(0, loaded);
    for (int pass = 0, k = 0; pass < passes_per_part; ++pass, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
        common::report_error(__FILE__, __LINE__);
      const int lo = pass * kElemsPerLaneGroup;
      const int end_w = min(share_w, lo + kElemsPerLaneGroup);
      if constexpr (!PIPELINE) load_pass(k, loaded);
      Units next_loaded;
      if constexpr (PIPELINE) {
        load_pass(min(k + 1, passes_per_part - 1), next_loaded);
        // Issued before the pass's own wait.
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (QUANTIZE_INT4) {
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          // Every lane encodes its group, then stores it if the tile has it.
          uint32_t encoded[kUnitWords<QUANTIZE_INT4>];
          encode<DTYPE, QUANTIZE_INT4>(loaded[j], encoded);
          // The group stored, if the piece has it: its words among the row's
          // values, its scale among the row's scales. TAIL: a last group cut
          // short stores its words alone.
          const int64_t row_at = slot + int64_t{k} * stride_m;
          const int cols = max(end_w - lo, 0);
          const int lane = (j * kLanes + tid % kLanes);
          if (lane < (TAIL ? (cols + kInt4Group - 1) / kInt4Group
                           : cols / kInt4Group)) {
            uint8_t* const values =
                reinterpret_cast<uint8_t*>(output) + row_at / 2;
            char* const scales =
                output + scales_offset + row_at / kInt4Group * kInt4ScaleBytes;
            uint32_t value_at = static_cast<uint32_t>(lane) * 16;
            uint32_t scale_at = static_cast<uint32_t>(lane) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int words_in =
                cols / (kInt4Group / kInt4GroupPacks) - lane * kInt4GroupPacks;
            store<QUANTIZE_INT4, TAIL>(encoded, values + value_at,
                                       scales + scale_at, words_in);
          }
        }
      } else {
        const int cols = max(end_w - lo, 0);
        DTYPE* const to =
            reinterpret_cast<DTYPE*>(output) + int64_t{k} * stride_m;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = tid % kLanes + p * kLanes;
          if (c >= cols / kPackElems) continue;
          uint32_t offset = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(offset));
          uint32_t unit[kUnitWords<QUANTIZE_INT4>];
          encode<DTYPE, QUANTIZE_INT4>(loaded[p], unit);
          store(unit, reinterpret_cast<char*>(to + slot * stride_n) + offset);
        }
      }
      if constexpr (PIPELINE)
        __builtin_memcpy(loaded, next_loaded, sizeof(loaded));
    }
  } else {
    (void)input_ptr, (void)input_stride_m, (void)input_stride_n, (void)size_m,
        (void)size_n, (void)offset;
  }

  // The phase posted: the block's stores landed (none to land with ZERO_COPY),
  // then one more to each peer's tail, a lane a peer. The readers' wait
  // advances the step.
  if constexpr (!ZERO_COPY) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  post<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
}

// A Lamport two-shot send (the reduce-scatter's). A wave a peer: wave w sends
// peer w its part of the block's range, loaded from the input, to this rank's
// slot of peer w's inbox, at the block's own row, in the bank of the range's
// step: the next after the one the block's last range left, read from its slot
// (STEPS). A thread moves BYTES_PER_THREAD bytes of the part, whole packs, each
// a sentinel element made 0x7fff: the data is the signal, so nothing is posted.
// Wave `rank` sends nothing: recv_reduce_send reads this rank's own part from
// the input.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD>
DINLINE void lamport(const DTYPE* input_ptr, int64_t input_stride_m,
                     int64_t input_stride_n, int size_m, int size_n,
                     const LamportBuffers& protocol_buffers,
                     uint32_t& last_step, const common::Part& part) {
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
  // THE STEP'S PARTS (common.cuh, PART), the kernel's: part w is peer w's,
  // elems_per_part long, whole packs, the last cut at the step's end. A wave
  // moves a part's first `packs` packs; a thread's pack p is the part's pack
  // lane + p * 64.
  const int offset = part.offset, count = part.count;
  const int elems_per_part = part.elems_per_part;
  const int packs = min(kWaveSize * kPacks, elems_per_part / kPackElems);
  const int lane = static_cast<int>(threadIdx.x);
  const int peer =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int self = protocol_buffers.rank;
  // A debug build's checks: this rank's slot, and the block's row and step
  // slots, exist; a part is whole packs and fits what a wave moves.
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot ||
       static_cast<int>(blockIdx.x) >=
           protocol_buffers.inbox.size_m / kLamportBanks ||
       static_cast<int>(blockIdx.x) >= protocol_buffers.steps.size_block ||
       protocol_buffers.steps.size_wave != kStepWaves ||
       elems_per_part > kWaveSize * kPacks * kPackElems ||
       count % kPackElems != 0))
    common::report_error(__FILE__, __LINE__);

  // The peer's part, read where it lies in the tensor: before the step, so
  // that the loads are on their way while the block's first thread reads it.
  Words mine[kPacks];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
#pragma unroll
    for (int j = 0; j < kWords; ++j) mine[p][j] = 0;
    const int col = lane + p * kWaveSize;
    if (peer != self && col < packs) {
      const int n = peer * (elems_per_part / kPackElems) + col;
      const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
      const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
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

  // The part to this rank's slot of the peer's inbox.
  if (peer == self) return;
  Words* const to = reinterpret_cast<Words*>(
      protocol_buffers.inbox.ptrs[peer] + int64_t{self} * slot_bytes + in_slot);
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int col = lane + p * kWaveSize;
    if (col < packs) {
      // Encoded (no sentinel), then a plain store, not a non-temporal one:
      // 0.35 to 0.5 us a call.
      DTYPE values[1][kPackElems];
      __builtin_memcpy(values, &mine[p], sizeof(values));
      uint32_t unit[kUnitWords<false>];
      encode<DTYPE, false, true>(values, unit);
      store(unit, to + col);
    }
  }
}

}  // namespace hip_custom_communicator::kernels::primitives::send
