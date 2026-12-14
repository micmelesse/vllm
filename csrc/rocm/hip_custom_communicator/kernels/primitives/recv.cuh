#pragma once

// A fused two-shot's last step: the peers' sums of the block's chunk in, and
// nothing moved. One function a protocol, each all of its protocol: the wait,
// and where the sums are, handed to the op as a row source (common.cuh, THE
// ROW SOURCES) that loads a row's packs where they lie, so the sums make no
// trip through the output (recv_copy's store, then the op's load of it). A
// part is whole rows (the leaf's `unit` a row), so a row's sum lies whole in
// its owner's slot, row-major.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::recv {

using namespace types;
using namespace constants;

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

// THE RANGE'S PARTS, as the send's and recv_reduce_send's (WORLD equal parts of
// whole units, `unit` elements, the last cut at the range's end), of whole
// rows: part w's rows, from the range's first, rows_a_part long.
template <int WORLD, bool TAIL>
DINLINE int rows_a_part(int size_n, int count, int unit) {
  const int range_units = TAIL ? (count + unit - 1) / unit : count / unit;
  const int slice = (range_units + WORLD - 1) / WORLD * unit;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && slice % size_n != 0)
    common::report_error(__FILE__, __LINE__);
  return slice / size_n;
}

// The region's INT4 scales: after every slot's values (the host's layout).
template <bool QUANTIZE_INT4, typename BUFFERS>
DINLINE int64_t scales_offset(const BUFFERS& protocol_buffers) {
  return QUANTIZE_INT4 ? (int64_t{protocol_buffers.inbox.size_slot} *
                              protocol_buffers.inbox.size_m *
                              protocol_buffers.inbox.size_n / 2 +
                          kInt4ScalesAlign - 1) /
                             kInt4ScalesAlign * kInt4ScalesAlign
                       : 0;
}

// A simple_push two-shot recv: the phase's wait, then the sums' place: this
// rank's inbox, part w at writer w's slot (recv_reduce_send sent it there), in
// the block's region of the step's bank.
template <typename DTYPE, int WORLD, int THREADS_PER_BLOCK, bool TAIL,
          bool QUANTIZE_INT4>
DINLINE common::InboxRows<DTYPE, QUANTIZE_INT4, false> simple_push(
    int size_n, SimplePushBuffers& protocol_buffers, int offset, int count,
    int unit) {
  const int rows = rows_a_part<WORLD, TAIL>(size_n, count, unit);
  wait<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
  // The op's loads are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return {protocol_buffers.inbox.ptr_array,
          protocol_buffers.rank,
          int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
              static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
                  protocol_buffers.inbox.stride_bank,
          protocol_buffers.inbox.stride_slot,
          scales_offset<QUANTIZE_INT4>(protocol_buffers),
          offset / size_n,
          rows,
          size_n};
}

// A simple_pull two-shot recv: the phase's wait, then the sums' place: part w
// in its owner's own inbox at its own slot (recv_reduce_send stored it once
// there, BROADCAST), in the block's region of the step's bank. The op loads
// it from there; the owner rewrites that bank only after this rank's next
// post, which follows the op's loads.
template <typename DTYPE, int WORLD, int THREADS_PER_BLOCK, bool TAIL,
          bool QUANTIZE_INT4>
DINLINE common::InboxRows<DTYPE, QUANTIZE_INT4, true> simple_pull(
    int size_n, SimplePullBuffers& protocol_buffers, int offset, int count,
    int unit) {
  const int rows = rows_a_part<WORLD, TAIL>(size_n, count, unit);
  wait<WORLD, THREADS_PER_BLOCK, 1, kWaveSize>(protocol_buffers);
  // The op's loads are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return {protocol_buffers.inbox.ptr_array,
          protocol_buffers.rank,
          int64_t{blockIdx.x} * protocol_buffers.inbox.stride_block +
              static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
                  protocol_buffers.inbox.stride_bank,
          protocol_buffers.inbox.stride_slot,
          scales_offset<QUANTIZE_INT4>(protocol_buffers),
          offset / size_n,
          rows,
          size_n};
}

}  // namespace hip_custom_communicator::kernels::primitives::recv
