#pragma once

// A two-shot's second step: the peers' parts of the block's step in, their sum
// out to every peer. One function a protocol (recv_reduce_send_<protocol>),
// each all of its protocol: the wait, where the step's pieces are, the pieces
// moved, the post. The public function only picks the protocol's.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::recv_reduce_send {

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

// A unit's values from its words: INT4 scaled back from 4 bits; exact as is.
template <typename DTYPE, bool QUANTIZE_INT4>
DINLINE void decode(
    const uint32_t (&unit)[kUnitWords<QUANTIZE_INT4>],
    DTYPE (&values)[kUnitPacks<QUANTIZE_INT4>][traits<DTYPE, kPackBytes>::N]) {
  if constexpr (QUANTIZE_INT4) {
#pragma unroll
    for (int p = 0; p < kInt4GroupPacks; ++p)
      common::dequantize(unit[p], unit[kInt4GroupPacks], values[p]);
  } else {
    __builtin_memcpy(values[0], unit, kPackBytes);
  }
}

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
#if HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER
    protocol_buffers.waited_reduce += wall_clock64() - t0;
#endif
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;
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

// AN INT4 PAYLOAD IN AN INBOX REGION: a step's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// A simple_push two-shot recv_reduce_send: the phase's wait, then each of the
// step's passes of this rank's part, every writer's part of it read from
// this rank's inbox at the writer's slot (a lane group a writer, w), in the
// step's bank, summed across the lane groups (reduce), and the sum sent to
// every rank (BROADCAST: each lane group's to its w), into w's inbox at this
// rank's slot, in the next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY,
          bool QUANTIZE_INT4, bool PIPELINE = true>
DINLINE void simple_push(int size_m, int size_n,
                         SimplePushBuffers& protocol_buffers,
                         const ZeroCopyInputs& zero_copy_inputs,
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
  // A rank's share of the step is its part, the last one cut at the end.
  const int64_t total = count;
  const int share_me = static_cast<int>(max(
      int64_t{0},
      min(int64_t{elems_per_part}, total - int64_t{self} * elems_per_part)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's passes: kElemsPerLaneGroup elements a trip, each an inbox row.
  const int passes_per_part = part.passes_per_part;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && passes_per_part > per_phase)
    common::report_error(__FILE__, __LINE__);

  wait<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // The block's own regions (a slot a writer): the read passes', in the step's
  // bank (the wait's); the sent ones', in the next step's.
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block;
  const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const int64_t stride_slot = protocol_buffers.inbox.stride_slot,
                stride_m = protocol_buffers.inbox.stride_m,
                stride_n = protocol_buffers.inbox.stride_n;

  // This rank's own inbox: its address is scalar.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox.ptr_array_size) &&
                  protocol_buffers.inbox.ptr_array_size == 1
              ? protocol_buffers.inbox.ptr_array[0]
              : ((InboxTable)protocol_buffers.inbox
                     .ptr_array)[__builtin_amdgcn_readfirstlane(self)]) +
      from_region;

  // Receiver w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);
  // Rank w's entry of the table, each lane its own: every entry is read as
  // a scalar and a lane keeps its rank's.
  uint64_t inbox_of_lane = 0;
#pragma unroll
  for (int entry = 0; entry < WORLD; ++entry) {
    const uint64_t address = reinterpret_cast<uint64_t>(
        ((InboxTable)protocol_buffers.inbox.ptr_array)[entry]);
    const uint64_t scalar =
        (static_cast<uint64_t>(
             static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
                 static_cast<uint32_t>(address >> 32))))
         << 32) |
        static_cast<uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address)));
    inbox_of_lane = entry == 0 || w == entry ? scalar : inbox_of_lane;
  }
  char* const output =
      static_cast<char*>(
          __builtin_amdgcn_ballot_w64(w != first_rank) == 0
              ? ((InboxTable)protocol_buffers.inbox
                     .ptr_array)[__builtin_amdgcn_readfirstlane(first_rank)]
              : reinterpret_cast<char*>(
                    (char*)reinterpret_cast<__attribute__((
                        address_space(1))) char*>(inbox_of_lane))) +
      to_region;
  // ZERO_COPY: writer w's part is read from its registered input, where it
  // is, a writer a lane group.
  [[maybe_unused]] const DTYPE* source = nullptr;
  if constexpr (ZERO_COPY) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (zero_copy_inputs.ptr_array == nullptr ||
         zero_copy_inputs.ptr_array_size != WORLD ||
         zero_copy_inputs.stride_n != 1 ||
         zero_copy_inputs.size_n % kPackElems != 0 ||
         (CONTIGUOUS &&
          zero_copy_inputs.stride_m !=
              int64_t{zero_copy_inputs.size_n} * zero_copy_inputs.stride_n)))
      common::report_error(__FILE__, __LINE__);
    // Writer w's input, a writer a lane group.
    // Rank w's entry of the table, each lane its own: every entry is read as
    // a scalar and a lane keeps its rank's.
    uint64_t input_of_lane = 0;
#pragma unroll
    for (int entry = 0; entry < WORLD; ++entry) {
      const uint64_t address = reinterpret_cast<uint64_t>(
          ((ZeroCopyInputsTable)zero_copy_inputs.ptr_array)[entry]);
      const uint64_t scalar =
          (static_cast<uint64_t>(
               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
                   static_cast<uint32_t>(address >> 32))))
           << 32) |
          static_cast<uint32_t>(
              __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address)));
      input_of_lane = entry == 0 || w == entry ? scalar : input_of_lane;
    }
    source = reinterpret_cast<const DTYPE*>(
        (char*)reinterpret_cast<__attribute__((address_space(1))) char*>(
            input_of_lane));
  }
  // Read at writer w's slot; sent at this rank's.
  const int64_t from_slot = int64_t{w} * stride_slot;
  const int64_t to_slot = int64_t{self} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4 ? (((int64_t{protocol_buffers.inbox.size_slot} *
                         protocol_buffers.inbox.size_m) *
                            (protocol_buffers.inbox.size_n) / 2 +
                        kInt4ScalesAlign - 1) /
                       kInt4ScalesAlign * kInt4ScalesAlign)
                    : 0;
  // The step's passes.
  if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
    // Each tile summed by one lane group, every rank's part of it in each
    // thread (a group a thread), summed in registers, quantized once and sent
    // to every rank: lane group q takes the step's passes q, q + WORLD, ..., so
    // no shared memory is needed and a sum is quantized once.
    const int q = tid / kLanes;
    const int in_phase = passes_per_part;
    // THE PIPELINE (common.cuh), a lane group's passes: load_pass issues
    // pass k's loads; got holds the pass's units, next_got the next pass's.
    using Units = uint32_t[kGroups][WORLD][kUnitWords<QUANTIZE_INT4>];
    const auto load_pass = [&](int k, Units& got) {
      const int lo = k * kElemsPerLaneGroup;
      const int end_me = min(share_me, lo + kElemsPerLaneGroup);
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      const int read_me = max(end_me - lo, kInt4Group);
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
#pragma unroll
        for (int i = 0; i < WORLD; ++i) {
          // THE INT4 GROUP READ from the inbox row: its words among the row's
          // values, its scale among the row's scales. A lane past the row's
          // groups reads the last; TAIL: a word past the row's end is zero.
          const char* const group_region = inbox;
          const int64_t group_row =
              int64_t{(self + i) % WORLD} * stride_slot + int64_t{k} * stride_m;
          const int group_cols = read_me;
          const int group_at =
              TAIL ? min((j * kLanes + tid % kLanes),
                         (group_cols + kInt4Group - 1) / kInt4Group - 1)
                   : min((j * kLanes + tid % kLanes),
                         group_cols / kInt4Group - 1);
          uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
          uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
          asm volatile("" : "+v"(value_at));
          asm volatile("" : "+v"(scale_at));
          const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) -
                                1 - group_at * kInt4GroupPacks;
          load<QUANTIZE_INT4, TAIL>(
              got[j][i],
              reinterpret_cast<const uint8_t*>(group_region) + group_row / 2 +
                  value_at,
              group_region + scales_offset +
                  group_row / kInt4Group * kInt4ScaleBytes + scale_at,
              last_word + 1);
        }
      }
    };
    Units got;
    if (PIPELINE && in_phase > 0) load_pass(min(q, in_phase - 1), got);
    for (int k0 = 0; k0 < in_phase; k0 += WORLD) {
      const int k = k0 + q, pass = k;
      if (k >= in_phase) continue;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
        common::report_error(__FILE__, __LINE__);
      const int lo = pass * kElemsPerLaneGroup;
      const int end_me = min(share_me, lo + kElemsPerLaneGroup);
      if constexpr (!PIPELINE) load_pass(k, got);
      Units next_got;
      if constexpr (PIPELINE) {
        load_pass(k + WORLD < in_phase ? k + WORLD : k, next_got);
        // Issued before the pass's own wait.
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
        DTYPE values[WORLD][1][kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int w = 0; w < WORLD; ++w)
          decode<DTYPE, QUANTIZE_INT4>(got[j][w], values[w][0]);
        float sum[1][kInt4GroupPacks][kPackElems];
        reduce<DTYPE, WORLD>(values, sum);
        uint32_t payload[kUnitWords<QUANTIZE_INT4>];
        encode<DTYPE, QUANTIZE_INT4>(sum[0], payload);
#pragma unroll
        for (int i = 0; i < WORLD; ++i) {
          // THE INT4 GROUP STORED, if the row has it: its words among the
          // row's values, its scale among the row's scales. TAIL: a last
          // group cut short stores its words alone.
          char* const group_region =
              ((InboxTable)protocol_buffers.inbox
                   .ptr_array)[__builtin_amdgcn_readfirstlane((self + i) %
                                                              WORLD)] +
              to_region;
          const int64_t group_row = to_slot + int64_t{k} * stride_m;
          const int group_cols = max(end_me - lo, 0);
          const int group_at = (j * kLanes + tid % kLanes);
          if (group_at < (TAIL ? (group_cols + kInt4Group - 1) / kInt4Group
                               : group_cols / kInt4Group)) {
            uint8_t* const group_values =
                reinterpret_cast<uint8_t*>(group_region) + group_row / 2;
            uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
            uint32_t scale_at =
                static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int words_in = group_cols / (kInt4Group / kInt4GroupPacks) -
                                 group_at * kInt4GroupPacks;
            store<QUANTIZE_INT4, TAIL>(
                payload, group_values + value_at,
                group_region + scales_offset +
                    group_row / kInt4Group * kInt4ScaleBytes + scale_at,
                words_in);
          }
        }
      }
      if constexpr (PIPELINE) __builtin_memcpy(got, next_got, sizeof(got));
    }
  } else {
    // THE PIPELINE (common.cuh): load_pass issues pass k's loads; got holds
    // the pass's units, next_got the next pass's.
    constexpr int kUnits = QUANTIZE_INT4 ? kGroups : kPacks;
    using Units = uint32_t[kUnits][kUnitWords<QUANTIZE_INT4>];
    const auto load_pass = [&](int k, Units& got) {
      const int lo = k * kElemsPerLaneGroup;
      const int end_me = min(share_me, lo + kElemsPerLaneGroup);
      if constexpr (QUANTIZE_INT4) {
        // A recv reads at least a group, past the end when the share is empty
        // here: those values go nowhere.
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          {
            // THE INT4 GROUP READ from the inbox row: its words among the row's
            // values, its scale among the row's scales. A lane past the row's
            // groups reads the last; TAIL: a word past the row's end is zero.
            const char* const group_region = inbox;
            const int64_t group_row = from_slot + int64_t{k} * stride_m;
            const int group_cols = max(end_me - lo, kInt4Group);
            const int group_at =
                TAIL ? min((j * kLanes + tid % kLanes),
                           (group_cols + kInt4Group - 1) / kInt4Group - 1)
                     : min((j * kLanes + tid % kLanes),
                           group_cols / kInt4Group - 1);
            uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
            uint32_t scale_at =
                static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) -
                                  1 - group_at * kInt4GroupPacks;
            load<QUANTIZE_INT4, TAIL>(
                got[j],
                reinterpret_cast<const uint8_t*>(group_region) + group_row / 2 +
                    value_at,
                group_region + scales_offset +
                    group_row / kInt4Group * kInt4ScaleBytes + scale_at,
                last_word + 1);
          }
        }
      } else {
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        if constexpr (ZERO_COPY) {
          // A pack past the tile or the input reads the last pack of both,
          // which is the input's: those values go nowhere. Counted from `place`
          // (the tile's packs are few), so a pack's clamp is one 32-bit min.
          const int64_t place =
              int64_t{offset} + int64_t{self} * elems_per_part + lo;
          const int64_t left =
              int64_t{zero_copy_inputs.size_m} * zero_copy_inputs.size_n -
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
                                static_cast<uint32_t>(zero_copy_inputs.size_n)}
                      : e / zero_copy_inputs.size_n;
              at = source + row * zero_copy_inputs.stride_m +
                   (e - row * zero_copy_inputs.size_n) *
                       zero_copy_inputs.stride_n;
            }
            load(got[p], at);
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        } else {
          // A pack past the pass reads the pass's last: it goes nowhere.
          const DTYPE* const from =
              reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = tid % kLanes + p * kLanes;
            const int col =
                n < read_me / kPackElems ? n : read_me / kPackElems - 1;
            uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            load(got[p],
                 reinterpret_cast<const char*>(from + from_slot * stride_n) +
                     offset);
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    };
    Units got;
    if (PIPELINE && passes_per_part > 0) load_pass(0, got);
    for (int pass = 0, k = 0; pass < passes_per_part; ++pass, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
        common::report_error(__FILE__, __LINE__);
      const int lo = pass * kElemsPerLaneGroup;
      const int end_me = min(share_me, lo + kElemsPerLaneGroup);
      if constexpr (!PIPELINE) load_pass(k, got);
      Units next_got;
      if constexpr (PIPELINE) {
        load_pass(min(k + 1, passes_per_part - 1), next_got);
        // Issued before the pass's own wait.
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (QUANTIZE_INT4) {
        // Writer w's part, every lane group's summed (reduce), quantized again.
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          DTYPE parts[1][kInt4GroupPacks][kPackElems];
          decode<DTYPE, QUANTIZE_INT4>(got[j], parts[0]);
          float sum[1][kInt4GroupPacks][kPackElems];
          {
            // Every writer's part of this lane, through the block's shared
            // memory (a writer a lane group): every thread gets them all.
            __shared__ V shared_across[WORLD][kInt4GroupPacks][kLanes];
#pragma unroll
            for (int u = 0; u < 1; ++u)
#pragma unroll
              for (int p = 0; p < kInt4GroupPacks; ++p)
                __builtin_memcpy(&shared_across[tid / kLanes][p][tid % kLanes],
                                 parts[u][p], sizeof(V));
            __syncthreads();
            DTYPE values[WORLD][1][kInt4GroupPacks][kPackElems];
#pragma unroll
            for (int w = 0; w < WORLD; ++w)
#pragma unroll
              for (int u = 0; u < 1; ++u)
#pragma unroll
                for (int p = 0; p < kInt4GroupPacks; ++p)
                  __builtin_memcpy(values[w][u][p],
                                   &shared_across[w][p][tid % kLanes],
                                   sizeof(V));
            // Read before the next tile's parts are written.
            __syncthreads();
            reduce<DTYPE, WORLD>(values, sum);
          }
          uint32_t payload[kUnitWords<QUANTIZE_INT4>];
          encode<DTYPE, QUANTIZE_INT4>(sum[0], payload);
          {
            // THE INT4 GROUP STORED, if the row has it: its words among the
            // row's values, its scale among the row's scales. TAIL: a last
            // group cut short stores its words alone.
            char* const group_region = output;
            const int64_t group_row = to_slot + int64_t{k} * stride_m;
            const int group_cols = max(end_me - lo, 0);
            const int group_at = (j * kLanes + tid % kLanes);
            if (group_at < (TAIL ? (group_cols + kInt4Group - 1) / kInt4Group
                                 : group_cols / kInt4Group)) {
              uint8_t* const group_values =
                  reinterpret_cast<uint8_t*>(group_region) + group_row / 2;
              uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
              uint32_t scale_at =
                  static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
              asm volatile("" : "+v"(value_at));
              asm volatile("" : "+v"(scale_at));
              const int words_in = group_cols / (kInt4Group / kInt4GroupPacks) -
                                   group_at * kInt4GroupPacks;
              store<QUANTIZE_INT4, TAIL>(
                  payload, group_values + value_at,
                  group_region + scales_offset +
                      group_row / kInt4Group * kInt4ScaleBytes + scale_at,
                  words_in);
            }
          }
        }
      } else {
        DTYPE parts[kPacks][1][kPackElems];
#pragma unroll
        for (int p = 0; p < kPacks; ++p)
          decode<DTYPE, QUANTIZE_INT4>(got[p], parts[p]);
        float sum[kPacks][1][kPackElems];
        {
          // Every writer's part of this lane, through the block's shared memory
          // (a writer a lane group): every thread gets them all.
          __shared__ V shared_across[WORLD][kPacks][kLanes];
#pragma unroll
          for (int u = 0; u < kPacks; ++u)
#pragma unroll
            for (int p = 0; p < 1; ++p)
              __builtin_memcpy(&shared_across[tid / kLanes][u][tid % kLanes],
                               parts[u][p], sizeof(V));
          __syncthreads();
          DTYPE values[WORLD][kPacks][1][kPackElems];
#pragma unroll
          for (int w = 0; w < WORLD; ++w)
#pragma unroll
            for (int u = 0; u < kPacks; ++u)
#pragma unroll
              for (int p = 0; p < 1; ++p)
                __builtin_memcpy(values[w][u][p],
                                 &shared_across[w][u][tid % kLanes], sizeof(V));
          // Read before the next tile's parts are written.
          __syncthreads();
          reduce<DTYPE, WORLD>(values, sum);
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
          uint32_t unit[kUnitWords<QUANTIZE_INT4>];
          encode<DTYPE, QUANTIZE_INT4>(sum[p], unit);
          store(unit,
                reinterpret_cast<char*>(to + to_slot * stride_n) + offset);
        }
      }
      if constexpr (PIPELINE) __builtin_memcpy(got, next_got, sizeof(got));
    }
  }

  // The phase posted: the block's stores and loads landed (the inboxes are
  // uncached, so a store that landed is in memory: the post needs no release;
  // a load that landed is a read the next phase's writer may overwrite), then
  // one more to each peer's tail, a lane a peer. The next wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  post<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
}

// A simple_pull two-shot recv_reduce_send: the phase's wait, then each of the
// step's passes of this rank's part, every writer's part of it read from the
// writer's own inbox at this rank's slot (a lane group a writer, w), in the
// step's bank, or with ZERO_COPY from the writer's registered input
// (the launch's ZeroCopyInputs: its send wrote nothing) in the input's layout;
// summed across the lane groups (reduce), and the sum stored once, into this
// rank's own inbox at its own slot (BROADCAST: every rank reads it there, from
// the lanes whose w is this rank; the others' share is that store), in the
// next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY,
          bool QUANTIZE_INT4, bool PIPELINE = true>
DINLINE void simple_pull(int size_m, int size_n,
                         SimplePullBuffers& protocol_buffers,
                         const ZeroCopyInputs& zero_copy_inputs,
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
  // A rank's share of the step is its part, the last one cut at the end.
  const int64_t total = count;
  const int share_me = static_cast<int>(max(
      int64_t{0},
      min(int64_t{elems_per_part}, total - int64_t{self} * elems_per_part)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's passes: kElemsPerLaneGroup elements a trip, each an inbox row.
  const int passes_per_part = part.passes_per_part;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && passes_per_part > per_phase)
    common::report_error(__FILE__, __LINE__);

  wait<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts
  // (ZERO_COPY: before the launch, so no acquire is needed).
  if constexpr (!ZERO_COPY) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // The block's own regions (a slot a writer): the read passes', in the step's
  // bank (the wait's); the sent ones', in the next step's.
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block;
  const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const int64_t stride_slot = protocol_buffers.inbox.stride_slot,
                stride_m = protocol_buffers.inbox.stride_m,
                stride_n = protocol_buffers.inbox.stride_n;

  // This rank's own inbox, where the sum is stored: its address is scalar.
  char* const output = ((InboxTable)protocol_buffers.inbox
                            .ptr_array)[__builtin_amdgcn_readfirstlane(self)] +
                       to_region;
  // Read at this rank's slot; the sum stored at its own too.
  const int64_t from_slot = int64_t{self} * stride_slot;
  const int64_t to_slot = int64_t{self} * stride_slot;
  [[maybe_unused]] const void* inbox = nullptr;
  [[maybe_unused]] const DTYPE* source = nullptr;
  if constexpr (ZERO_COPY) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (zero_copy_inputs.ptr_array == nullptr ||
         zero_copy_inputs.ptr_array_size != WORLD ||
         zero_copy_inputs.stride_n != 1 ||
         zero_copy_inputs.size_n % kPackElems != 0 ||
         (CONTIGUOUS &&
          zero_copy_inputs.stride_m !=
              int64_t{zero_copy_inputs.size_n} * zero_copy_inputs.stride_n)))
      common::report_error(__FILE__, __LINE__);
    // Writer w's input, a writer a lane group.
    // Rank w's entry of the table, each lane its own: every entry is read as
    // a scalar and a lane keeps its rank's.
    uint64_t input_of_lane = 0;
#pragma unroll
    for (int entry = 0; entry < WORLD; ++entry) {
      const uint64_t address = reinterpret_cast<uint64_t>(
          ((ZeroCopyInputsTable)zero_copy_inputs.ptr_array)[entry]);
      const uint64_t scalar =
          (static_cast<uint64_t>(
               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
                   static_cast<uint32_t>(address >> 32))))
           << 32) |
          static_cast<uint32_t>(
              __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address)));
      input_of_lane = entry == 0 || w == entry ? scalar : input_of_lane;
    }
    source = reinterpret_cast<const DTYPE*>(
        (char*)reinterpret_cast<__attribute__((address_space(1))) char*>(
            input_of_lane));
  } else {
    // Writer w's inbox: one for the wave, its address scalar, or one a lane.
    const int first_rank = __builtin_amdgcn_readfirstlane(w);
    // Rank w's entry of the table, each lane its own: every entry is read as
    // a scalar and a lane keeps its rank's.
    uint64_t inbox_of_lane = 0;
#pragma unroll
    for (int entry = 0; entry < WORLD; ++entry) {
      const uint64_t address = reinterpret_cast<uint64_t>(
          ((InboxTable)protocol_buffers.inbox.ptr_array)[entry]);
      const uint64_t scalar =
          (static_cast<uint64_t>(
               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
                   static_cast<uint32_t>(address >> 32))))
           << 32) |
          static_cast<uint32_t>(
              __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address)));
      inbox_of_lane = entry == 0 || w == entry ? scalar : inbox_of_lane;
    }
    inbox =
        static_cast<const char*>(
            __builtin_constant_p(protocol_buffers.inbox.ptr_array_size) &&
                    protocol_buffers.inbox.ptr_array_size == 1
                ? protocol_buffers.inbox.ptr_array[0]
            : __builtin_amdgcn_ballot_w64(w != first_rank) == 0
                ? ((InboxTable)protocol_buffers.inbox
                       .ptr_array)[__builtin_amdgcn_readfirstlane(first_rank)]
                : reinterpret_cast<char*>(
                      (char*)reinterpret_cast<__attribute__((
                          address_space(1))) char*>(inbox_of_lane))) +
        from_region;
  }

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4 ? (((int64_t{protocol_buffers.inbox.size_slot} *
                         protocol_buffers.inbox.size_m) *
                            (protocol_buffers.inbox.size_n) / 2 +
                        kInt4ScalesAlign - 1) /
                       kInt4ScalesAlign * kInt4ScalesAlign)
                    : 0;
  // The step's passes.
  if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
    // Each tile summed by one lane group, every rank's part of it in each
    // thread (a group a thread), summed in registers, quantized once and sent
    // to every rank: lane group q takes the step's passes q, q + WORLD, ..., so
    // no shared memory is needed and a sum is quantized once.
    const int q = tid / kLanes;
    const int in_phase = passes_per_part;
    // THE PIPELINE (common.cuh), a lane group's passes: load_pass issues
    // pass k's loads; got holds the pass's units, next_got the next pass's.
    using Units = uint32_t[kGroups][WORLD][kUnitWords<QUANTIZE_INT4>];
    const auto load_pass = [&](int k, Units& got) {
      const int lo = k * kElemsPerLaneGroup;
      const int end_me = min(share_me, lo + kElemsPerLaneGroup);
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      const int read_me = max(end_me - lo, kInt4Group);
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
#pragma unroll
        for (int i = 0; i < WORLD; ++i) {
          // THE INT4 GROUP READ from the inbox row: its words among the row's
          // values, its scale among the row's scales. A lane past the row's
          // groups reads the last; TAIL: a word past the row's end is zero.
          const char* const group_region =
              ((InboxTable)protocol_buffers.inbox
                   .ptr_array)[__builtin_amdgcn_readfirstlane((self + i) %
                                                              WORLD)] +
              from_region;
          const int64_t group_row = from_slot + int64_t{k} * stride_m;
          const int group_cols = read_me;
          const int group_at =
              TAIL ? min((j * kLanes + tid % kLanes),
                         (group_cols + kInt4Group - 1) / kInt4Group - 1)
                   : min((j * kLanes + tid % kLanes),
                         group_cols / kInt4Group - 1);
          uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
          uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
          asm volatile("" : "+v"(value_at));
          asm volatile("" : "+v"(scale_at));
          const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) -
                                1 - group_at * kInt4GroupPacks;
          load<QUANTIZE_INT4, TAIL>(
              got[j][i],
              reinterpret_cast<const uint8_t*>(group_region) + group_row / 2 +
                  value_at,
              group_region + scales_offset +
                  group_row / kInt4Group * kInt4ScaleBytes + scale_at,
              last_word + 1);
        }
      }
    };
    Units got;
    if (PIPELINE && in_phase > 0) load_pass(min(q, in_phase - 1), got);
    for (int k0 = 0; k0 < in_phase; k0 += WORLD) {
      const int k = k0 + q, pass = k;
      if (k >= in_phase) continue;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
        common::report_error(__FILE__, __LINE__);
      const int lo = pass * kElemsPerLaneGroup;
      const int end_me = min(share_me, lo + kElemsPerLaneGroup);
      if constexpr (!PIPELINE) load_pass(k, got);
      Units next_got;
      if constexpr (PIPELINE) {
        load_pass(k + WORLD < in_phase ? k + WORLD : k, next_got);
        // Issued before the pass's own wait.
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
        DTYPE values[WORLD][1][kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int w = 0; w < WORLD; ++w)
          decode<DTYPE, QUANTIZE_INT4>(got[j][w], values[w][0]);
        float sum[1][kInt4GroupPacks][kPackElems];
        reduce<DTYPE, WORLD>(values, sum);
        uint32_t payload[kUnitWords<QUANTIZE_INT4>];
        encode<DTYPE, QUANTIZE_INT4>(sum[0], payload);
        // Stored once, at this rank's own slot (BROADCAST): every rank reads it
        // there.
        {
          // THE INT4 GROUP STORED, if the row has it: its words among the
          // row's values, its scale among the row's scales. TAIL: a last
          // group cut short stores its words alone.
          char* const group_region = output;
          const int64_t group_row = to_slot + int64_t{k} * stride_m;
          const int group_cols = max(end_me - lo, 0);
          const int group_at = (j * kLanes + tid % kLanes);
          if (group_at < (TAIL ? (group_cols + kInt4Group - 1) / kInt4Group
                               : group_cols / kInt4Group)) {
            uint8_t* const group_values =
                reinterpret_cast<uint8_t*>(group_region) + group_row / 2;
            uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
            uint32_t scale_at =
                static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int words_in = group_cols / (kInt4Group / kInt4GroupPacks) -
                                 group_at * kInt4GroupPacks;
            store<QUANTIZE_INT4, TAIL>(
                payload, group_values + value_at,
                group_region + scales_offset +
                    group_row / kInt4Group * kInt4ScaleBytes + scale_at,
                words_in);
          }
        }
      }
      if constexpr (PIPELINE) __builtin_memcpy(got, next_got, sizeof(got));
    }
  } else {
    // THE PIPELINE (common.cuh): load_pass issues pass k's loads; got holds
    // the pass's units, next_got the next pass's.
    constexpr int kUnits = QUANTIZE_INT4 ? kGroups : kPacks;
    using Units = uint32_t[kUnits][kUnitWords<QUANTIZE_INT4>];
    const auto load_pass = [&](int k, Units& got) {
      const int lo = k * kElemsPerLaneGroup;
      const int end_me = min(share_me, lo + kElemsPerLaneGroup);
      if constexpr (QUANTIZE_INT4) {
        // A recv reads at least a group, past the end when the share is empty
        // here: those values go nowhere.
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          {
            // THE INT4 GROUP READ from the inbox row: its words among the row's
            // values, its scale among the row's scales. A lane past the row's
            // groups reads the last; TAIL: a word past the row's end is zero.
            const char* const group_region = static_cast<const char*>(inbox);
            const int64_t group_row = from_slot + int64_t{k} * stride_m;
            const int group_cols = max(end_me - lo, kInt4Group);
            const int group_at =
                TAIL ? min((j * kLanes + tid % kLanes),
                           (group_cols + kInt4Group - 1) / kInt4Group - 1)
                     : min((j * kLanes + tid % kLanes),
                           group_cols / kInt4Group - 1);
            uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
            uint32_t scale_at =
                static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
            asm volatile("" : "+v"(value_at));
            asm volatile("" : "+v"(scale_at));
            const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) -
                                  1 - group_at * kInt4GroupPacks;
            load<QUANTIZE_INT4, TAIL>(
                got[j],
                reinterpret_cast<const uint8_t*>(group_region) + group_row / 2 +
                    value_at,
                group_region + scales_offset +
                    group_row / kInt4Group * kInt4ScaleBytes + scale_at,
                last_word + 1);
          }
        }
      } else {
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        if constexpr (ZERO_COPY) {
          // A pack past the tile or the input reads the last pack of both,
          // which is the input's: those values go nowhere. Counted from `place`
          // (the tile's packs are few), so a pack's clamp is one 32-bit min.
          const int64_t place =
              int64_t{offset} + int64_t{self} * elems_per_part + lo;
          const int64_t left =
              int64_t{zero_copy_inputs.size_m} * zero_copy_inputs.size_n -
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
                                static_cast<uint32_t>(zero_copy_inputs.size_n)}
                      : e / zero_copy_inputs.size_n;
              at = source + row * zero_copy_inputs.stride_m +
                   (e - row * zero_copy_inputs.size_n) *
                       zero_copy_inputs.stride_n;
            }
            load(got[p], at);
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        } else {
          // A pack past the pass reads the pass's last: it goes nowhere.
          const DTYPE* const from =
              reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = tid % kLanes + p * kLanes;
            const int col =
                n < read_me / kPackElems ? n : read_me / kPackElems - 1;
            uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            load(got[p],
                 reinterpret_cast<const char*>(from + from_slot * stride_n) +
                     offset);
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    };
    Units got;
    if (PIPELINE && passes_per_part > 0) load_pass(0, got);
    for (int pass = 0, k = 0; pass < passes_per_part; ++pass, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
        common::report_error(__FILE__, __LINE__);
      const int lo = pass * kElemsPerLaneGroup;
      const int end_me = min(share_me, lo + kElemsPerLaneGroup);
      if constexpr (!PIPELINE) load_pass(k, got);
      Units next_got;
      if constexpr (PIPELINE) {
        load_pass(min(k + 1, passes_per_part - 1), next_got);
        // Issued before the pass's own wait.
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (QUANTIZE_INT4) {
        // Writer w's part, every lane group's summed (reduce), quantized again.
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          DTYPE parts[1][kInt4GroupPacks][kPackElems];
          decode<DTYPE, QUANTIZE_INT4>(got[j], parts[0]);
          float sum[1][kInt4GroupPacks][kPackElems];
          {
            // Every writer's part of this lane, through the block's shared
            // memory (a writer a lane group): every thread gets them all.
            __shared__ V shared_across[WORLD][kInt4GroupPacks][kLanes];
#pragma unroll
            for (int u = 0; u < 1; ++u)
#pragma unroll
              for (int p = 0; p < kInt4GroupPacks; ++p)
                __builtin_memcpy(&shared_across[tid / kLanes][p][tid % kLanes],
                                 parts[u][p], sizeof(V));
            __syncthreads();
            DTYPE values[WORLD][1][kInt4GroupPacks][kPackElems];
#pragma unroll
            for (int w = 0; w < WORLD; ++w)
#pragma unroll
              for (int u = 0; u < 1; ++u)
#pragma unroll
                for (int p = 0; p < kInt4GroupPacks; ++p)
                  __builtin_memcpy(values[w][u][p],
                                   &shared_across[w][p][tid % kLanes],
                                   sizeof(V));
            // Read before the next tile's parts are written.
            __syncthreads();
            reduce<DTYPE, WORLD>(values, sum);
          }
          uint32_t payload[kUnitWords<QUANTIZE_INT4>];
          encode<DTYPE, QUANTIZE_INT4>(sum[0], payload);
          // Stored once, by the lanes whose w is this rank (BROADCAST).
          {
            // THE INT4 GROUP STORED, if the row has it: its words among the
            // row's values, its scale among the row's scales. TAIL: a last
            // group cut short stores its words alone.
            char* const group_region = output;
            const int64_t group_row = to_slot + int64_t{k} * stride_m;
            const int group_cols = w == self ? max(end_me - lo, 0) : 0;
            const int group_at = (j * kLanes + tid % kLanes);
            if (group_at < (TAIL ? (group_cols + kInt4Group - 1) / kInt4Group
                                 : group_cols / kInt4Group)) {
              uint8_t* const group_values =
                  reinterpret_cast<uint8_t*>(group_region) + group_row / 2;
              uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
              uint32_t scale_at =
                  static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
              asm volatile("" : "+v"(value_at));
              asm volatile("" : "+v"(scale_at));
              const int words_in = group_cols / (kInt4Group / kInt4GroupPacks) -
                                   group_at * kInt4GroupPacks;
              store<QUANTIZE_INT4, TAIL>(
                  payload, group_values + value_at,
                  group_region + scales_offset +
                      group_row / kInt4Group * kInt4ScaleBytes + scale_at,
                  words_in);
            }
          }
        }
      } else {
        DTYPE parts[kPacks][1][kPackElems];
#pragma unroll
        for (int p = 0; p < kPacks; ++p)
          decode<DTYPE, QUANTIZE_INT4>(got[p], parts[p]);
        float sum[kPacks][1][kPackElems];
        {
          // Every writer's part of this lane, through the block's shared memory
          // (a writer a lane group): every thread gets them all.
          __shared__ V shared_across[WORLD][kPacks][kLanes];
#pragma unroll
          for (int u = 0; u < kPacks; ++u)
#pragma unroll
            for (int p = 0; p < 1; ++p)
              __builtin_memcpy(&shared_across[tid / kLanes][u][tid % kLanes],
                               parts[u][p], sizeof(V));
          __syncthreads();
          DTYPE values[WORLD][kPacks][1][kPackElems];
#pragma unroll
          for (int w = 0; w < WORLD; ++w)
#pragma unroll
            for (int u = 0; u < kPacks; ++u)
#pragma unroll
              for (int p = 0; p < 1; ++p)
                __builtin_memcpy(values[w][u][p],
                                 &shared_across[w][u][tid % kLanes], sizeof(V));
          // Read before the next tile's parts are written.
          __syncthreads();
          reduce<DTYPE, WORLD>(values, sum);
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
          uint32_t unit[kUnitWords<QUANTIZE_INT4>];
          encode<DTYPE, QUANTIZE_INT4>(sum[p], unit);
          store(unit,
                reinterpret_cast<char*>(to + to_slot * stride_n) + offset);
        }
      }
      if constexpr (PIPELINE) __builtin_memcpy(got, next_got, sizeof(got));
    }
  }

  // The phase posted: the block's stores and loads landed (the inboxes are
  // uncached, so a store that landed is in memory: the post needs no release;
  // a load that landed is a read the next phase's writer may overwrite), then
  // one more to each peer's tail, a lane a peer. The next wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  post<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
}

// A Lamport two-shot recv_reduce_send. A wave a peer: wave w polls this rank's
// inbox for peer w's copy of this rank's part, at the block's own row, in the
// bank of the range's step (the next after the one the block's last range
// left, STEPS), each pack until no element is the sentinel, then re-arms it;
// wave `rank` reads this rank's own copy from the input. Every wave then has
// every copy (through shared memory), sums them in float, in rank order,
// rounded once, and sends the sum to its peer in the bank of the step after;
// wave `rank` keeps it, in `own` (the recv after stores it with the peers'
// sums). The data is the signal: there is no wait and nothing is posted.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD>
DINLINE void lamport(const DTYPE* input_ptr, int64_t input_stride_m,
                     int64_t input_stride_n, int size_m, int size_n,
                     const LamportBuffers& protocol_buffers,
                     uint32_t& last_step, const common::Part& part,
                     u32x4 (&own)[BYTES_PER_THREAD / 16]) {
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

  // The peer's copy of this rank's part: from this rank's inbox, or with the
  // wave's own rank, from the input.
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
        const int n = self * (elems_per_part / kPackElems) + col;
        const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
        const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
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
        uint32_t unit[kUnitWords<false>];
        encode<DTYPE, false, true>(own, unit);
        __builtin_memcpy(&got[p], unit, sizeof(unit));
      }
    }
  }
  // Polled until none of the part's packs holds the sentinel: a thread's
  // loads stop once its packs have come. No limit and no abort, as AITER's.
  // The wave of this rank's own copy polls nothing. (The old leaves' shape,
  // three blocks each gated on the peer: as one if/else around the poll and
  // its re-arm the compiler scheduled the spin loop differently, 0.17 to
  // 0.22 us a call slower at 8 to 30 tokens.)
  Words* const from = reinterpret_cast<Words*>(
      protocol_buffers.inbox.own + int64_t{peer} * slot_bytes + in_slot);
  polled_load(got, from, peer != self, packs, lane);
  rearm<kPacks>(from, peer != self, packs, lane);

  // Every copy in every thread: through shared memory, a place a peer, thread
  // and pack.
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
  last_step = step;

  // Summed in float, in rank order, rounded once; then made sendable, so
  // every rank holds the same bits.
  Words sum[kPacks];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    // Every copy decoded, then summed in float, in rank order, and encoded
    // (rounded once).
    DTYPE values[WORLD][1][1][kPackElems];
#pragma unroll
    for (int w = 0; w < WORLD; ++w) {
      uint32_t unit[kUnitWords<false>];
      __builtin_memcpy(unit, &copies[w][p], sizeof(unit));
      decode<DTYPE, false>(unit, values[w][0]);
    }
    DTYPE summed[1][1][kPackElems];
    reduce<DTYPE, WORLD>(values, summed);
    uint32_t unit[kUnitWords<false>];
    encode<DTYPE, false, true>(summed[0], unit);
    __builtin_memcpy(&sum[p], unit, sizeof(unit));
  }

  // The sum to the peer, at this rank's slot of its inbox, in the next step's
  // bank; the wave of this rank's own part keeps it.
  if (peer == self) {
#pragma unroll
    for (int p = 0; p < kPacks; ++p) __builtin_memcpy(&own[p], &sum[p], 16);
    return;
  }
  const uint32_t next = step == kLastStep ? 3u : step + 1u;
  const int64_t next_in_slot =
      (int64_t{blockIdx.x} +
       int64_t{next % kLamportBanks} * int64_t{bank_rows}) *
      row_bytes;
  Words* const to =
      reinterpret_cast<Words*>(protocol_buffers.inbox.ptrs[peer] +
                               int64_t{self} * slot_bytes + next_in_slot);
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int col = lane + p * kWaveSize;
    if (col < packs) store(sum[p], to + col);
  }
}

}  // namespace hip_custom_communicator::kernels::primitives::recv_reduce_send
