#pragma once

// sync: where a stage's sends must be visible before its recvs read, by its
// protocol (sync_simple; ll and lamport carry the signal in their data and
// need none).

#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// A Simple sync: the block's sends landed, one added to every peer's counters
// (their tail from this rank, which counts the syncs posted to it), every
// peer's post waited for, and the step advanced. Blocks of one index pair
// across ranks. The step's bank is the inbox's: a send writes the next step's,
// a recv reads the step's, so a bank is written again only after the sync that
// follows its reads.
template <int WORLD, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          bool STARTED = false>
DINLINE void sync_simple(int self, uint32_t* const* counters_ptr_array,
                         int counters_ptr_array_size,
                         int64_t counters_stride_kind,
                         int64_t counters_stride_block,
                         int64_t counters_stride_peer, int counters_size_block,
                         int counters_size_peer, uint32_t& step,
                         uint32_t* step_at, uint32_t* block_steps,
                         int64_t steps_stride_wave, uint32_t* status_ptr,
                         int64_t status_stride_field, int status_size_field,
                         uint64_t timeout_ticks) {
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(WORLD <= WAVE_SIZE && kStepWaves <= WAVE_SIZE,
                "a peer and a step slot a lane of the first wave");
  const int tid = static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x);
  const auto offset = [&](int peer) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= counters_size_block || peer < 0 ||
         peer >= counters_size_peer))
      internal::check_failed();
    return static_cast<int64_t>(Counter::tail) * counters_stride_kind +
           int64_t{blockIdx.x} * counters_stride_block +
           int64_t{peer} * counters_stride_peer;
  };
  // The block's stores and loads landed, then the step to each peer, a lane a
  // peer. The inboxes are uncached, so a store that landed is in memory: the
  // post needs no release (an L2 writeback a sync a block).
  // EXPERIMENT (timing): STARTED, release's first barrier: the reads that
  // follow are of data written before the launch (a zero-copy phase), so the
  // block's stores need not have landed and no acquire is needed.
  if constexpr (!STARTED) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (kWaves > 1) __syncthreads();
  // EXPERIMENT post-add: the post is one more to each peer's tail (COUNTERS:
  // a peer's tail counts the syncs this block has posted to it, so it equals
  // the step: both start at 0 and both advance by one a sync, the Simple
  // step wrapping plainly). It needs no step, so it leaves before the step is
  // read, and the read's latency overlaps the post's flight.
  if (tid < WORLD) {
    uint32_t* const theirs = lane_ptr_array_at<uint32_t, WORLD>(
        counters_ptr_array, counters_ptr_array_size, tid);
    (void)__scoped_atomic_fetch_add(theirs + offset(self), 1u, __ATOMIC_RELAXED,
                                    __MEMORY_SCOPE_SYSTEM);
  }
  // The phase's step (ProtocolBuffers' step), read from the wave's slot if
  // this is the launch's first Simple call (0, read again where the slot
  // holds 0: the same value). The Simple step wraps plainly, as the counters
  // do (its banks of two still alternate).
  const uint32_t last = step != 0
                            ? step
                            : __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED,
                                                     __MEMORY_SCOPE_SYSTEM);
  const uint32_t next = last + 1u;
  // The block's step to every slot of the block (STEPS), wave 0 a lane a slot,
  // while the posts travel: the slots are read at the next launch's start
  // (within a launch the step is the register), and no other wave has a store
  // of its own for its next load to wait behind.
  if (tid < kStepWaves)
    __scoped_atomic_store_n(block_steps + int64_t{tid} * steps_stride_wave,
                            next, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  if (tid < WORLD) {
    // Each peer's step, in this rank's counters.
    const uint32_t* const mine =
        ptr_array_at(counters_ptr_array, counters_ptr_array_size, self) +
        offset(tid);
    // A peer that has passed this sync may already have posted the next one
    // (it cannot pass that without this block's post), so either is here.
    const uint32_t after = next + 1u;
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
      if (__builtin_amdgcn_ballot_w64(aborted) == 0 && waited <= timeout_ticks)
        continue;
      if (!aborted && !here)
        give_up(status_ptr, status_stride_field, status_size_field,
                Where::peer_barrier, self, static_cast<uint32_t>(tid), seen,
                next, waited);
      __builtin_amdgcn_endpgm();
    }
    if constexpr (!STARTED) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  if constexpr (kWaves > 1) __syncthreads();
  step = next;
}

}  // namespace internal

template <int WORLD, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, Protocol PROTOCOL,
          bool STARTED = false>
DINLINE void sync(ProtocolBuffers& protocol_buffers) {
  if constexpr (PROTOCOL == Protocol::simple_push ||
                PROTOCOL == Protocol::simple_pull) {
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
    internal::sync_simple<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, STARTED>(
        protocol_buffers.rank, protocol_buffers.counters_ptr_array,
        protocol_buffers.counters_ptr_array_size,
        protocol_buffers.counters_stride_kind,
        protocol_buffers.counters_stride_block,
        protocol_buffers.counters_stride_peer,
        protocol_buffers.counters_size_block,
        protocol_buffers.counters_size_peer, protocol_buffers.step,
        block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave,
        block_steps, protocol_buffers.steps_stride_wave,
        protocol_buffers.status_ptr, protocol_buffers.status_stride_field,
        protocol_buffers.status_size_field, protocol_buffers.timeout_ticks);
  }
}

// A Simple launch's opening, every block before its first send (LAYOUTS): a
// sync, started (nothing sent yet), where the launch's layout is not the last
// launch's. The banks order a block's sends after its peers' blocks' reads of
// the same rows only while the layout stays: a peer that has passed a launch's
// last sync runs the next launch while this rank still reads the last phase,
// and where the layout moved, that launch's first sends land in rows this
// rank is reading. A peer's block posts the opening sync once its launch has
// begun, so its last launch has ended, and its reads with it. Each block reads
// its slot, the last launch's layout or none, and writes this launch's; block
// 0's slot holds the last launch's grid, so block 0 clears the slots of the
// blocks that launch had and this one does not (the others are clear): every
// rank's block decides alike. Each wave's step is read here, beside the slot.
template <int WORLD, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, Protocol PROTOCOL>
DINLINE void sync_layout(ProtocolBuffers& protocol_buffers) {
  if constexpr (PROTOCOL == Protocol::simple_push ||
                PROTOCOL == Protocol::simple_pull) {
    constexpr int kThreads = BLOCK_X * BLOCK_Y;
    constexpr int kWaves = kThreads / WAVE_SIZE;
    const int tid = static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE_SIZE);
    const int grid = static_cast<int>(gridDim.x);
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (grid > protocol_buffers.layouts_size_block ||
         static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block))
      internal::check_failed();
    const uint32_t layout[kLayoutWords] = {
        static_cast<uint32_t>(grid),
        static_cast<uint32_t>(protocol_buffers.rows_a_block),
        static_cast<uint32_t>(protocol_buffers.inbox_stride_m),
        static_cast<uint32_t>(protocol_buffers.inbox_size_m)};
    uint32_t* const layouts = protocol_buffers.layouts_ptr;
    const int64_t stride = protocol_buffers.layouts_stride_block;
    uint32_t* const mine = layouts + int64_t{blockIdx.x} * stride;
    // The wave's step, in hand before the barrier: the opening sync's wave 0
    // writes every wave's slot.
    if (protocol_buffers.step == 0)
      protocol_buffers.step =
          __builtin_amdgcn_readfirstlane(__scoped_atomic_load_n(
              protocol_buffers.steps_ptr +
                  int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
                  int64_t{wave} * protocol_buffers.steps_stride_wave,
              __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM));
    uint32_t last[kLayoutWords];
    bool moved = false;
#pragma unroll
    for (int w = 0; w < kLayoutWords; ++w) {
      last[w] = __scoped_atomic_load_n(mine + w, __ATOMIC_RELAXED,
                                       __MEMORY_SCOPE_DEVICE);
      moved = moved || last[w] != layout[w];
    }
    moved = __builtin_amdgcn_readfirstlane(moved);
    // Every wave has read the slot before any writes it.
    if constexpr (kWaves > 1) __syncthreads();
    if (tid < kLayoutWords) {
      const uint32_t word = tid == 0   ? layout[0]
                            : tid == 1 ? layout[1]
                            : tid == 2 ? layout[2]
                                       : layout[3];
      __scoped_atomic_store_n(mine + tid, word, __ATOMIC_RELAXED,
                              __MEMORY_SCOPE_DEVICE);
    }
    if (blockIdx.x == 0) {
      const int cleared =
          static_cast<int>(__builtin_amdgcn_readfirstlane(last[0]));
      for (int i = grid * kLayoutWords + tid; i < cleared * kLayoutWords;
           i += kThreads)
        __scoped_atomic_store_n(
            layouts + int64_t{i / kLayoutWords} * stride + i % kLayoutWords, 0u,
            __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    if (moved)
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL, true>(
          protocol_buffers);
  }
}

}  // namespace hip_custom_communicator
