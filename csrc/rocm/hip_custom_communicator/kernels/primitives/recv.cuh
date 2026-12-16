#pragma once

// A two-shot's last step for a fused op: the peers' sums of the block's step
// in, written to the block's STAGE in shared memory (common.cuh), not to the
// output: the op
// reads its rows there, so the sums make no trip through memory. recv_copy's
// twin (its waits, loads and decodes) with its store on chip. One function a
// protocol, each all of its protocol.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::recv {

using namespace types;
using namespace constants;
using common::stage_store;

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
  int self = protocol_buffers.rank;
  int tid = static_cast<int>(threadIdx.x);
  asm volatile("" : "+s"(self));
  asm volatile("" : "+v"(tid));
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
    protocol_buffers.waited_copy += wall_clock64() - t0;
#endif
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;
}

// AN INT4 PAYLOAD IN AN INBOX REGION: a step's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// A simple_push two-shot recv (the all-gather's): the phase's wait, then
// each of the step's passes of part w, read from this rank's inbox at writer
// w's slot, at the rows of the block's k-th pass of the step, in the step's
// bank, and stored into the stage at part w's place. A lane group a writer,
// w.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, bool TAIL, bool QUANTIZE_INT4>
DINLINE void simple_push(DTYPE* shared_stage, int64_t stage_first,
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
  int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  int tid = static_cast<int>(threadIdx.x);
  asm volatile("" : "+s"(self));
  asm volatile("" : "+v"(tid));
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the step is its part, the last one cut at the end.
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0},
          min(int64_t{elems_per_part}, total - int64_t{w} * elems_per_part)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's passes: kElemsPerLaneGroup elements a trip, each an inbox row.
  const int passes_per_part = part.passes_per_part;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && passes_per_part > per_phase)
    common::report_error(__FILE__, __LINE__);

  wait<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // The passes' rows, the block's own region (REGIONS) in the step's bank
  // (the wait's).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
  // This rank's own inbox: its address is scalar.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox.ptr_array_size) &&
                  protocol_buffers.inbox.ptr_array_size == 1
              ? protocol_buffers.inbox.ptr_array[0]
              : ((InboxTable)protocol_buffers.inbox
                     .ptr_array)[__builtin_amdgcn_readfirstlane(self)]) +
      region;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const int64_t stride_slot = protocol_buffers.inbox.stride_slot,
                stride_m = protocol_buffers.inbox.stride_m,
                stride_n = protocol_buffers.inbox.stride_n;
  const int64_t slot = int64_t{w} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4 ? (((int64_t{protocol_buffers.inbox.size_slot} *
                         protocol_buffers.inbox.size_m) *
                            (protocol_buffers.inbox.size_n) / 2 +
                        kInt4ScalesAlign - 1) /
                       kInt4ScalesAlign * kInt4ScalesAlign)
                    : 0;
  // The step's passes.
  for (int pass = 0, k = 0; pass < passes_per_part; ++pass, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
      common::report_error(__FILE__, __LINE__);
    const int lo = pass * kElemsPerLaneGroup;
    const int end_w = min(share_w, lo + kElemsPerLaneGroup);
    if constexpr (QUANTIZE_INT4) {
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      uint32_t words[kGroups][kUnitWords<QUANTIZE_INT4>];
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
        {
          // THE INT4 GROUP READ from the inbox row: its words among the row's
          // values, its scale among the row's scales. A lane past the row's
          // groups reads the last; TAIL: a word past the row's end is zero.
          const char* const group_region = inbox;
          const int64_t group_row = slot + int64_t{k} * stride_m;
          const int group_cols = max(end_w - lo, kInt4Group);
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
              words[j],
              reinterpret_cast<const uint8_t*>(group_region) + group_row / 2 +
                  value_at,
              group_region + scales_offset +
                  group_row / kInt4Group * kInt4ScaleBytes + scale_at,
              last_word + 1);
        }
      }
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
        DTYPE out[1][kInt4GroupPacks][kPackElems];
        decode<DTYPE, QUANTIZE_INT4>(words[j], out[0]);
        {
          // This thread's group of the piece (kInt4GroupPacks packs), written
          // where part w lies in the stage. A group past the part's
          // end is not written; TAIL: nor a pack past it.
          static_assert(sizeof(V) == sizeof(u32x4),
                        "a pack is one 16-byte store");
          const int64_t first = int64_t{offset} + int64_t{w} * elems_per_part;
          const int g = lo / kInt4Group + (j * kLanes + tid % kLanes);
          const int groups =
              TAIL ? static_cast<int>(((end_w) + kInt4Group - 1) / kInt4Group)
                   : end_w / kInt4Group;
          if (g < groups) {
#pragma unroll
            for (int p = 0; p < kInt4GroupPacks; ++p) {
              if (TAIL && g * kInt4GroupPacks + p >= end_w / kPackElems)
                continue;
              const int64_t e =
                  first + int64_t{g} * kInt4Group + int64_t{p} * kPackElems;
              stage_store(out[0][p], shared_stage + (e - stage_first));
            }
          }
        }
      }
    } else {
      // A recv reads at least a pack, past the end when the share is empty
      // here: those values go nowhere.
      const int read_w = max(end_w - lo, kPackElems);
      uint32_t got[kPacks][kUnitWords<QUANTIZE_INT4>];
      DTYPE out[kPacks][1][kPackElems];
      // A pack past the pass reads the pass's last: it goes nowhere.
      const DTYPE* const from =
          reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = tid % kLanes + p * kLanes;
        const int col = n < read_w / kPackElems ? n : read_w / kPackElems - 1;
        uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(offset));
        load(got[p],
             reinterpret_cast<const char*>(from + slot * stride_n) + offset);
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int p = 0; p < kPacks; ++p)
        decode<DTYPE, QUANTIZE_INT4>(got[p], out[p]);
      {
        // This thread's packs of the piece, written where part w lies in the
        // tensor, row-major. A pack past the part's end is not written.
        const int64_t first = int64_t{offset} + int64_t{w} * elems_per_part;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = lo / kPackElems + tid % kLanes + p * kLanes;
          if (c >= end_w / kPackElems) continue;
          const int64_t e = first + int64_t{c} * kPackElems;
          stage_store(out[p][0], shared_stage + (e - stage_first));
        }
      }
    }
  }
}

// A simple_pull two-shot recv (the all-gather's): the phase's wait, then
// each of the step's passes of part w, read from writer w's own inbox at its
// own slot (the sum it sent every rank, BROADCAST: stored once), at the rows
// of the block's k-th pass of the step, in the step's bank, and stored into
// the stage at part w's place. A lane group a writer, w.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, bool TAIL, bool QUANTIZE_INT4>
DINLINE void simple_pull(DTYPE* shared_stage, int64_t stage_first,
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
  int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  int tid = static_cast<int>(threadIdx.x);
  asm volatile("" : "+s"(self));
  asm volatile("" : "+v"(tid));
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the step is its part, the last one cut at the end.
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0},
          min(int64_t{elems_per_part}, total - int64_t{w} * elems_per_part)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's passes: kElemsPerLaneGroup elements a trip, each an inbox row.
  const int passes_per_part = part.passes_per_part;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && passes_per_part > per_phase)
    common::report_error(__FILE__, __LINE__);

  wait<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // Writer w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);

  // The passes' rows, the block's own region (REGIONS) in the step's bank
  // (the wait's).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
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
  const char* const inbox =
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
      region;
  const int rows_per_slot = protocol_buffers.inbox.size_m;
  const int64_t stride_slot = protocol_buffers.inbox.stride_slot,
                stride_m = protocol_buffers.inbox.stride_m,
                stride_n = protocol_buffers.inbox.stride_n;
  const int64_t slot = int64_t{w} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4 ? (((int64_t{protocol_buffers.inbox.size_slot} *
                         protocol_buffers.inbox.size_m) *
                            (protocol_buffers.inbox.size_n) / 2 +
                        kInt4ScalesAlign - 1) /
                       kInt4ScalesAlign * kInt4ScalesAlign)
                    : 0;
  // The step's passes.
  for (int pass = 0, k = 0; pass < passes_per_part; ++pass, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_per_slot)
      common::report_error(__FILE__, __LINE__);
    const int lo = pass * kElemsPerLaneGroup;
    const int end_w = min(share_w, lo + kElemsPerLaneGroup);
    if constexpr (QUANTIZE_INT4) {
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      uint32_t words[kGroups][kUnitWords<QUANTIZE_INT4>];
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
        {
          // THE INT4 GROUP READ from the inbox row: its words among the row's
          // values, its scale among the row's scales. A lane past the row's
          // groups reads the last; TAIL: a word past the row's end is zero.
          const char* const group_region = inbox;
          const int64_t group_row = slot + int64_t{k} * stride_m;
          const int group_cols = max(end_w - lo, kInt4Group);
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
              words[j],
              reinterpret_cast<const uint8_t*>(group_region) + group_row / 2 +
                  value_at,
              group_region + scales_offset +
                  group_row / kInt4Group * kInt4ScaleBytes + scale_at,
              last_word + 1);
        }
      }
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
        DTYPE out[1][kInt4GroupPacks][kPackElems];
        decode<DTYPE, QUANTIZE_INT4>(words[j], out[0]);
        {
          // This thread's group of the piece (kInt4GroupPacks packs), written
          // where part w lies in the stage. A group past the part's
          // end is not written; TAIL: nor a pack past it.
          static_assert(sizeof(V) == sizeof(u32x4),
                        "a pack is one 16-byte store");
          const int64_t first = int64_t{offset} + int64_t{w} * elems_per_part;
          const int g = lo / kInt4Group + (j * kLanes + tid % kLanes);
          const int groups =
              TAIL ? static_cast<int>(((end_w) + kInt4Group - 1) / kInt4Group)
                   : end_w / kInt4Group;
          if (g < groups) {
#pragma unroll
            for (int p = 0; p < kInt4GroupPacks; ++p) {
              if (TAIL && g * kInt4GroupPacks + p >= end_w / kPackElems)
                continue;
              const int64_t e =
                  first + int64_t{g} * kInt4Group + int64_t{p} * kPackElems;
              stage_store(out[0][p], shared_stage + (e - stage_first));
            }
          }
        }
      }
    } else {
      // A recv reads at least a pack, past the end when the share is empty
      // here: those values go nowhere.
      const int read_w = max(end_w - lo, kPackElems);
      uint32_t got[kPacks][kUnitWords<QUANTIZE_INT4>];
      DTYPE out[kPacks][1][kPackElems];
      // A pack past the pass reads the pass's last: it goes nowhere.
      const DTYPE* const from =
          reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int n = tid % kLanes + p * kLanes;
        const int col = n < read_w / kPackElems ? n : read_w / kPackElems - 1;
        uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(offset));
        load(got[p],
             reinterpret_cast<const char*>(from + slot * stride_n) + offset);
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int p = 0; p < kPacks; ++p)
        decode<DTYPE, QUANTIZE_INT4>(got[p], out[p]);
      {
        // This thread's packs of the piece, written where part w lies in the
        // tensor, row-major. A pack past the part's end is not written.
        const int64_t first = int64_t{offset} + int64_t{w} * elems_per_part;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = lo / kPackElems + tid % kLanes + p * kLanes;
          if (c >= end_w / kPackElems) continue;
          const int64_t e = first + int64_t{c} * kPackElems;
          stage_store(out[p][0], shared_stage + (e - stage_first));
        }
      }
    }
  }
}

// An LL two-shot recv (the all-gather's). Group w polls this rank's inbox
// for peer w's sum of part w, in the bank of the next step, and stores it into
// the stage at part w. Group `rank` waits for nothing: its part is this
// rank's own sum, `own`, recv_reduce_send's. The step is written back.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int ELEMS_PER_GROUP,
          int BLOCK_X, int PACK_BYTES>
DINLINE void
ll(DTYPE* shared_stage, int64_t stage_first, LlBuffers& protocol_buffers,
   uint32_t& last_step, const common::Part& part,
   const common::LlPacks<common::kLlPacks<QUANTIZE_INT4, DTYPE, ELEMS_PER_GROUP,
                                          BLOCK_X, PACK_BYTES>>& own) {
  static_assert(BLOCK_X % kWaveSize == 0, "a group is whole waves");
  constexpr int kPackElems = kLlPackElems<QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kPacks = common::kLlPacks<QUANTIZE_INT4, DTYPE, ELEMS_PER_GROUP,
                                          BLOCK_X, PACK_BYTES>;
  // THE STEP'S PARTS (common.cuh, PART): part w is peer w's, `packs` long, the
  // last cut at the step's end.
  const int packs = part.elems_per_part / kPackElems;
  const int lane = static_cast<int>(threadIdx.x);
  const int peer =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int self = protocol_buffers.rank;
  common::ll_read_step<BLOCK_X>(protocol_buffers, last_step);
  const uint32_t step = common::ll_next_step(last_step);

  common::LlPacks<kPacks> got;
  common::ll_receive<BLOCK_X>(got, protocol_buffers, peer, step, peer != self,
                              packs);
  if (peer == self) got = own;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    DTYPE values[kPackElems];
    common::decode_pack<DTYPE, QUANTIZE_INT4, kPackElems>(got.packs[p], values);
    const int col = lane + p * BLOCK_X;
    const int n = peer * packs + col;
    if (col < packs && n < part.count / kPackElems) {
      const int64_t e = int64_t{part.offset} + int64_t{n} * kPackElems;
      stage_store(values, shared_stage + (e - stage_first));
    }
  }

  last_step = step;
  common::ll_write_step<BLOCK_X, WORLD>(protocol_buffers, step);
}

// A Lamport two-shot recv (the all-gather's). Whole waves a peer: a thread of
// peer w polls this rank's inbox for peer w's sum of part w, at the block's own
// row, in the bank of the range's step (the next after the one the block's last
// range left, STEPS, written back once the range is read), each pack until no
// element is the sentinel, then re-arms it, and stores it into the stage at
// part w. A thread of peer `rank` polls nothing: its part is this rank's own
// sum, `own`, recv_reduce_send's.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK>
DINLINE void lamport(
    DTYPE* shared_stage, int64_t stage_first,
    const LamportBuffers& protocol_buffers, uint32_t& last_step,
    const common::Part& part,
    const common::LamportUnits<QUANTIZE_INT4, BYTES_PER_THREAD>& own) {
  static_assert(sizeof(DTYPE) == 2, "the sentinel is a 2-byte NaN");
  static_assert(
      common::lamport_bytes_per_thread_fits(QUANTIZE_INT4, BYTES_PER_THREAD),
      "a thread moves whole packs, or whole INT4 groups");
  static_assert(kWaveSize >= kStepWaves, "a wave writes the block's steps");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == kWaveSize, "a wave is 64 threads");
#endif
  // THE BLOCK: kLanes threads a peer, whole waves.
  constexpr int kLanes = THREADS_PER_BLOCK / WORLD;
  // A thread's units (common.cuh, LAMPORT'S UNIT): an exact pack, or an INT4
  // group of kPacks.
  constexpr int kUnits =
      BYTES_PER_THREAD / common::kLamportUnitBytes<QUANTIZE_INT4>;
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  constexpr int kUnitElems = kUnitN<DTYPE, QUANTIZE_INT4>;
  constexpr int kPacks = kUnitElems / kPackElems;
  using Unit = common::LamportUnit<kUnitWords<QUANTIZE_INT4>>;
  // THE STEP'S PARTS (common.cuh, PART), the kernel's: part w is peer w's,
  // elems_per_part long, whole units, the last cut at the step's end. A peer's
  // threads move a part's first `units` units.
  const int offset = part.offset, count = part.count;
  const int elems_per_part = part.elems_per_part;
  const int units = min(kLanes * kUnits, elems_per_part / kUnitElems);
  const int lane = static_cast<int>(threadIdx.x);
  const int peer =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int self = protocol_buffers.rank;
  // A debug build's checks: this rank's slot, and the block's row and step
  // slots, exist; a part is whole packs and fits what a peer's threads move.
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot ||
       static_cast<int>(blockIdx.x) >=
           protocol_buffers.inbox.size_m / kLamportBanks ||
       static_cast<int>(blockIdx.x) >= protocol_buffers.steps.size_block ||
       protocol_buffers.steps.size_wave != kStepWaves ||
       elems_per_part > kLanes * kUnits * kUnitElems ||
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

  // The peer's sum, from this rank's inbox, polled until none of the part's
  // packs holds the sentinel: a thread's loads stop once its packs have come.
  // No limit and no abort, as AITER's. The wave of this rank's own part
  // polls nothing: recv_reduce_send wrote it. (The old leaves' shape, three
  // blocks each gated on the peer, as in recv_reduce_send.)
  Unit got[kUnits] = {};
  char* const from = reinterpret_cast<char*>(protocol_buffers.inbox.own) +
                     int64_t{peer} * slot_bytes + in_slot;
  common::polled_load<QUANTIZE_INT4, kLanes>(got, from, peer != self, units,
                                             lane);
  common::rearm<QUANTIZE_INT4, kLanes, kUnits>(from, peer != self, units, lane);

  // Peer w's sum is part w of the range, written where it lies in the stage.
  if (peer == self) {
#pragma unroll
    for (int u = 0; u < kUnits; ++u) got[u] = own.units[u];
  }
  {
#pragma unroll
    for (int u = 0; u < kUnits; ++u) {
      const int col = lane + u * kLanes;
      if (col < units) {
        DTYPE values[kPacks][kPackElems];
        decode<DTYPE, QUANTIZE_INT4>(got[u].words, values);
#pragma unroll
        for (int q = 0; q < kPacks; ++q) {
          const int n = peer * (elems_per_part / kPackElems) + col * kPacks + q;
          if (n < count / kPackElems) {
            const int64_t e = int64_t{offset} + int64_t{n} * kPackElems;
            stage_store(values[q], shared_stage + (e - stage_first));
          }
        }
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

}  // namespace hip_custom_communicator::kernels::primitives::recv
