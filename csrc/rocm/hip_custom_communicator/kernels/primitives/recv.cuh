#pragma once

// A two-shot's last step for a fused op: the peers' sums of the block's chunk
// in, HELD in the thread's registers, not written. recv_copy's twin without
// its store: the op that follows reads the sums from the registers and writes
// the output once, so the sums make no trip through memory.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::recv {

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
    protocol_buffers.waited_copy += wall_clock64() - t0;
#endif
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;
}

// WHERE A THREAD'S HELD VALUES LIE, for the op that takes them: tile t's
// pack q is element base + t * kTileStride + (q / kGroupPacks) * kGroupStride
// + (q % kGroupPacks) * kPackElems of the range (base: the thread's first,
// the recv's out), and is a sum where that pack ends at or before `end`.
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, bool QUANTIZE_INT4>
struct Held {
  static constexpr int kLanes = THREADS_PER_BLOCK / WORLD;
  static constexpr int kPackElems = traits<DTYPE, kPackBytes>::N;
  static constexpr int kTileStride =
      kLanes * BYTES_PER_THREAD / static_cast<int>(sizeof(DTYPE));
  static constexpr int kPacks = BYTES_PER_THREAD / kPackBytes;
  static constexpr int kGroupPacks = QUANTIZE_INT4 ? kInt4GroupPacks : 1;
  static constexpr int kGroupStride =
      QUANTIZE_INT4 ? kLanes * kInt4Group : kLanes * kPackElems;
  static constexpr int kLaneStride = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  // What is held: a tile's units as they came, undecoded (an INT4 group's
  // words and scale, 5 words for 32 values; an exact pack's words), so the
  // registers hold the inbox's format, not a register a value.
  static constexpr int kUnits = kPacks / kGroupPacks;
  static constexpr int kWords = kUnitWords<QUANTIZE_INT4>;
  // Pack p of a held unit, decoded.
  static DINLINE void pack(const uint32_t (&unit)[kWords], int p,
                           DTYPE (&values)[kPackElems]) {
    if constexpr (QUANTIZE_INT4) {
      common::dequantize(unit[p], unit[kInt4GroupPacks], values);
    } else {
      __builtin_memcpy(values, unit, kPackBytes);
    }
  }
};

// A simple_pull two-shot recv, HELD: recv_copy::simple_pull's wait and reads
// (each of the phase's tiles of slice w, from writer w's own inbox at its own
// slot), each tile's units held, undecoded, in held[tile] instead of stored.
// The caller sizes the range so a slice is at most HOLD_TILES tiles. Out:
// `base` and `end`, the held values' places in the range (Held).
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK, bool TAIL, bool QUANTIZE_INT4, int HOLD_TILES>
DINLINE void simple_pull(
    SimplePullBuffers& protocol_buffers, int count,
    uint32_t (&held)[HOLD_TILES][BYTES_PER_THREAD / kPackBytes /
                                 (QUANTIZE_INT4 ? kInt4GroupPacks : 1)]
                    [kUnitWords<QUANTIZE_INT4>],
    int& base, int& end) {
  using L =
      Held<DTYPE, WORLD, BYTES_PER_THREAD, THREADS_PER_BLOCK, QUANTIZE_INT4>;
  constexpr int kRangeUnit =
      QUANTIZE_INT4 ? kInt4Group : traits<DTYPE, kPackBytes>::N;
  const int range_units =
      TAIL ? (count + kRangeUnit - 1) / kRangeUnit : count / kRangeUnit;
  const int slice = (range_units + WORLD - 1) / WORLD * kRangeUnit;
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == kWaveSize,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kPackElems = L::kPackElems;
  constexpr int kLanes = L::kLanes;
  static_assert(kLanes * WORLD == THREADS_PER_BLOCK,
                "a block is a group of threads a rank");
  constexpr int kTileN = L::kTileStride;
  [[maybe_unused]] constexpr int kGroups =
      BYTES_PER_THREAD / (kInt4Group * static_cast<int>(sizeof(DTYPE)));
  static_assert(QUANTIZE_INT4 ? kGroups >= 1 &&
                                    BYTES_PER_THREAD %
                                            (kInt4Group *
                                             static_cast<int>(sizeof(DTYPE))) ==
                                        0
                              : BYTES_PER_THREAD % kPackBytes == 0,
                "a thread moves whole packs (exact) or groups (INT4)");
  static_assert(!QUANTIZE_INT4 || kGroups * kInt4GroupPacks == L::kPacks,
                "a tile's held packs are its groups' packs");
  // What follows from the rank and the thread is computed here, at the
  // recv, not hoisted out of the caller's loop: hoisted, it would stay held
  // through the steps before (recv_reduce_send's sum is the kernel's most
  // registers).
  int self = protocol_buffers.rank;
  int tid = static_cast<int>(threadIdx.x);
  asm volatile("" : "+s"(self));
  asm volatile("" : "+v"(tid));
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    common::report_error(__FILE__, __LINE__);
  const int w = (self + tid / kLanes) % WORLD;
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int tiles = (slice + kTileN - 1) / kTileN;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (tiles > protocol_buffers.inbox.size_m || tiles > HOLD_TILES))
    common::report_error(__FILE__, __LINE__);
  base = w * slice + (tid % kLanes) * L::kLaneStride;
  end = w * slice + share_w;

  wait<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // Writer w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox.stride_bank;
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
  // The phase's tiles, each into its held row; a tile past the slice holds
  // nothing that is read.
#pragma unroll
  for (int k = 0; k < HOLD_TILES; ++k) {
    if (k >= tiles) break;
    const int lo = k * kTileN;
    const int end_w = min(share_w, lo + kTileN);
    if constexpr (QUANTIZE_INT4) {
      uint32_t (&words)[kGroups][kUnitWords<QUANTIZE_INT4>] = held[k];
#pragma unroll
      for (int j = 0; j < kGroups; ++j) {
        // THE INT4 GROUP READ, as recv_copy's: a lane past the row's groups
        // reads the last; TAIL: a word past the row's end is zero.
        const int64_t group_row = slot + int64_t{k} * stride_m;
        const int group_cols = max(end_w - lo, kInt4Group);
        const int group_at =
            TAIL
                ? min((j * kLanes + tid % kLanes),
                      (group_cols + kInt4Group - 1) / kInt4Group - 1)
                : min((j * kLanes + tid % kLanes), group_cols / kInt4Group - 1);
        uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
        uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
        asm volatile("" : "+v"(value_at));
        asm volatile("" : "+v"(scale_at));
        const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) - 1 -
                              group_at * kInt4GroupPacks;
        load<QUANTIZE_INT4, TAIL>(
            words[j],
            reinterpret_cast<const uint8_t*>(inbox) + group_row / 2 + value_at,
            inbox + scales_offset + group_row / kInt4Group * kInt4ScaleBytes +
                scale_at,
            last_word + 1);
      }
    } else {
      const int read_w = max(end_w - lo, kPackElems);
      uint32_t (&got)[L::kPacks][kUnitWords<QUANTIZE_INT4>] = held[k];
      const DTYPE* const from =
          reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
      for (int p = 0; p < L::kPacks; ++p) {
        const int n = tid % kLanes + p * kLanes;
        const int col = n < read_w / kPackElems ? n : read_w / kPackElems - 1;
        uint32_t at = static_cast<uint32_t>(col) * uint32_t{kPackBytes};
        asm volatile("" : "+v"(at));
        load(got[p],
             reinterpret_cast<const char*>(from + slot * stride_n) + at);
      }
    }
  }
}

}  // namespace hip_custom_communicator::kernels::primitives::recv
