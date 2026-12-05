#pragma once

// recv_reduce_send: a two-shot's middle phase, by its protocol. Each phase
// leaf (recv_reduce_send_simple_push, recv_reduce_send_simple_pull) does all
// its protocol does, top to bottom: its wait, where its parts are, their
// loads, their sum, where the sum goes, its stores and its post.
// recv_reduce_copy: a one-shot's receiving phase, by its protocol. Each leaf
// (recv_reduce_copy_ll, _lamport, _simple_push, _simple_pull) does all its
// protocol does, top to bottom: its wait (Simple) or its polls (LL, Lamport:
// the data is the signal), where every rank's copy is, their loads, their sum
// and its stores into the output.
// THE NEXT PRIMITIVES (next::, send.cuh's): neither has a per-tile version.

#include "dequantize.cuh"
#include "reduce.cuh"
#include "store.cuh"
#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

namespace next {

// A simple_push two-shot recv_reduce_send: the phase's wait, then each of the
// phase's tiles of this rank's slice, every writer's part of it read from
// this rank's inbox at the writer's slot (a lane group a writer, w), in the
// step's bank, summed across the lane groups (reduce), and the sum sent to
// every rank (BROADCAST: each lane group's to its w), into w's inbox at this
// rank's slot, in the next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool QUANTIZE_INT4, Walk WALK>
DINLINE void recv_reduce_send_simple_push(int size_m, int size_n,
                                          ProtocolBuffers& protocol_buffers,
                                          int first, int tiles, int slice) {
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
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
  constexpr int kPacks =
      (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total =
      WALK == Walk::rows ? int64_t{size_n} : int64_t{size_m} * size_n;
  const int share_me = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{self} * slice)));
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

  // The block's own regions (a chunk a slot): the read tiles', in the step's
  // bank (the wait's); the sent ones', in the next step's.
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block;
  const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;

  // This rank's own inbox: its address is scalar.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
      from_region;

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
      to_region;
  // Read at writer w's slot; sent at this rank's.
  const int64_t from_slot = int64_t{w} * stride_slot;
  const int64_t to_slot = int64_t{self} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4
          ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                   protocol_buffers.inbox_size_m,
                               protocol_buffers.inbox_size_n)
          : 0;
  // The phase's tiles.
  if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
    // Each tile summed by one lane group, every rank's part of it in each
    // thread (a group a thread), summed in registers, quantized once and sent
    // to every rank: lane group q takes the phase's tiles q, q + WORLD, ..., so
    // no shared memory is needed and a sum is quantized once.
    const int q = tid / kLanes;
    const int in_phase = min(per_phase, (tiles - first + grid - 1) / grid);
    for (int k0 = 0; k0 < in_phase; k0 += WORLD) {
      const int k = k0 + q, tile = first + k * grid;
      if (k >= in_phase) continue;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      int row = 0, lo = tile * kTileN;
      if constexpr (WALK == Walk::rows) {
        const int2 at = rows_walk_at(tile, (slice + kTileN - 1) / kTileN);
        row = at.x, lo = at.y * kTileN;
      }
      const int end_me = min(share_me, lo + kTileN);
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      const int read_me = max(end_me - lo, kInt4Group);
      uint32_t got[WORLD][1][kInt4GroupPacks][2];
#pragma unroll
      for (int i = 0; i < WORLD; ++i)
        int4_get<TAIL>(
            inbox,
            int64_t{(self + i) % WORLD} * stride_slot + int64_t{k} * stride_m,
            scales_offset, tid % kLanes, read_me, got[i][0]);
      float sum[1][kInt4GroupPacks][kPackElems];
      dequantize<DTYPE>(got, sum);
      uint32_t payload[1][kInt4GroupPacks][2];
      quantize(sum, payload);
#pragma unroll
      for (int i = 0; i < WORLD; ++i)
        int4_put<TAIL>(ptr_array_at(protocol_buffers.inbox_ptr_array,
                                    protocol_buffers.inbox_ptr_array_size,
                                    (self + i) % WORLD) +
                           to_region,
                       to_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_me - lo, 0), payload[0]);
    }
  } else {
    for (int tile = first, k = 0; k < per_phase && tile < tiles;
         tile += grid, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      int row = 0, lo = tile * kTileN;
      if constexpr (WALK == Walk::rows) {
        const int2 at = rows_walk_at(tile, (slice + kTileN - 1) / kTileN);
        row = at.x, lo = at.y * kTileN;
      }
      const int end_me = min(share_me, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        // Writer w's part, every lane group's summed (reduce), quantized again.
        // A recv reads at least a group, past the end when the share is empty
        // here: those values go nowhere.
        uint32_t got[kInt4GroupPacks][2];
        int4_get<TAIL>(inbox, from_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_me - lo, kInt4Group), got);
        DTYPE parts[kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int p = 0; p < kInt4GroupPacks; ++p) dequantize(got[p], parts[p]);
        float sum[1][kInt4GroupPacks][kPackElems];
        reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(parts, sum[0]);
        uint32_t payload[1][kInt4GroupPacks][2];
        quantize(sum, payload);
        int4_put<TAIL>(output, to_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_me - lo, 0), payload[0]);
      } else {
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        DTYPE got[1][kPacks][kPackElems];
        // A pack past the tile reads the tile's last: it goes nowhere.
        const DTYPE* const from =
            reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int n = tid % kLanes + p * kLanes;
          const int col =
              n < read_me / kPackElems ? n : read_me / kPackElems - 1;
          uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
          asm volatile("" : "+v"(offset));
          const W raw =
              *(const __attribute__((address_space(1)))
                W*)(reinterpret_cast<const char*>(from + from_slot * stride_n) +
                    offset);
          __builtin_memcpy(got[0][p], &raw, sizeof(V));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        DTYPE sum[1][kPacks][kPackElems];
        reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(got[0], sum[0]);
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
          W raw;
          __builtin_memcpy(&raw, sum[0][p], sizeof(V));
          *(__attribute__((address_space(1)))
            W*)(reinterpret_cast<char*>(to + to_slot * stride_n) + offset) =
              raw;
        }
      }
    }
  }

  // The phase posted: the block's stores and loads landed (the inboxes are
  // uncached, so a store that landed is in memory: the post needs no release;
  // a load that landed is a read the next phase's writer may overwrite), then
  // one more to each peer's tail, a lane a peer. The next wait advances the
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

// A simple_pull two-shot recv_reduce_send: the phase's wait, then each of the
// phase's tiles of this rank's slice, every writer's part of it read from the
// writer's own inbox at this rank's slot (a lane group a writer, w), in the
// step's bank, or with ZERO_COPY from the writer's registered input
// (ProtocolBuffers' inputs: its send wrote nothing) in the input's layout;
// summed across the lane groups (reduce), and the sum stored once, into this
// rank's own inbox at its own slot (BROADCAST: every rank reads it there, from
// the lanes whose w is this rank; the others' share is that store), in the
// next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool ZERO_COPY, bool QUANTIZE_INT4, Walk WALK>
DINLINE void recv_reduce_send_simple_pull(int size_m, int size_n,
                                          ProtocolBuffers& protocol_buffers,
                                          int first, int tiles, int slice) {
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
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
  constexpr int kPacks =
      (kTileN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    internal::check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total =
      WALK == Walk::rows ? int64_t{size_n} : int64_t{size_m} * size_n;
  const int share_me = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{self} * slice)));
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
    // ZERO_COPY: the reads that follow are of data written before the
    // launch, so no acquire is needed.
    if constexpr (!ZERO_COPY) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  if constexpr (kWaves > 1) __syncthreads();
  protocol_buffers.step = next;

  // The block's own regions (a chunk a slot): the read tiles', in the step's
  // bank (the wait's); the sent ones', in the next step's.
  const int64_t block_region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block;
  const int64_t from_region =
      block_region +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int64_t to_region =
      block_region +
      static_cast<int64_t>((protocol_buffers.step + 1u) % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;

  // This rank's own inbox, where the sum is stored: its address is scalar.
  char* const output =
      ptr_array_at(protocol_buffers.inbox_ptr_array,
                   protocol_buffers.inbox_ptr_array_size, self) +
      to_region;
  // Read at this rank's slot; the sum stored at its own too.
  const int64_t from_slot = int64_t{self} * stride_slot;
  const int64_t to_slot = int64_t{self} * stride_slot;
  [[maybe_unused]] const void* inbox = nullptr;
  [[maybe_unused]] const DTYPE* source = nullptr;
  if constexpr (ZERO_COPY) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (protocol_buffers.inputs_ptr_array == nullptr ||
         protocol_buffers.inputs_ptr_array_size != WORLD ||
         protocol_buffers.inputs_stride_n != 1 ||
         protocol_buffers.inputs_size_n % kPackElems != 0 ||
         (CONTIGUOUS && protocol_buffers.inputs_stride_m !=
                            int64_t{protocol_buffers.inputs_size_n} *
                                protocol_buffers.inputs_stride_n)))
      internal::check_failed();
    // Writer w's input, a writer a lane group.
    source = lane_ptr_array_at<const DTYPE, WORLD>(
        protocol_buffers.inputs_ptr_array,
        protocol_buffers.inputs_ptr_array_size, w);
  } else {
    // Writer w's inbox: one for the wave, its address scalar, or one a lane.
    const int first_rank = __builtin_amdgcn_readfirstlane(w);
    inbox = static_cast<const char*>(
                __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                        protocol_buffers.inbox_ptr_array_size == 1
                    ? protocol_buffers.inbox_ptr_array[0]
                : __builtin_amdgcn_ballot_w64(w != first_rank) == 0
                    ? ptr_array_at(protocol_buffers.inbox_ptr_array,
                                   protocol_buffers.inbox_ptr_array_size,
                                   first_rank)
                    : lane_ptr_array_at<void, WORLD>(
                          protocol_buffers.inbox_ptr_array,
                          protocol_buffers.inbox_ptr_array_size, w)) +
            from_region;
  }

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4
          ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                   protocol_buffers.inbox_size_m,
                               protocol_buffers.inbox_size_n)
          : 0;
  // The phase's tiles.
  if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
    // Each tile summed by one lane group, every rank's part of it in each
    // thread (a group a thread), summed in registers, quantized once and sent
    // to every rank: lane group q takes the phase's tiles q, q + WORLD, ..., so
    // no shared memory is needed and a sum is quantized once.
    const int q = tid / kLanes;
    const int in_phase = min(per_phase, (tiles - first + grid - 1) / grid);
    for (int k0 = 0; k0 < in_phase; k0 += WORLD) {
      const int k = k0 + q, tile = first + k * grid;
      if (k >= in_phase) continue;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      int row = 0, lo = tile * kTileN;
      if constexpr (WALK == Walk::rows) {
        const int2 at = rows_walk_at(tile, (slice + kTileN - 1) / kTileN);
        row = at.x, lo = at.y * kTileN;
      }
      const int end_me = min(share_me, lo + kTileN);
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      const int read_me = max(end_me - lo, kInt4Group);
      uint32_t got[WORLD][1][kInt4GroupPacks][2];
#pragma unroll
      for (int i = 0; i < WORLD; ++i)
        int4_get<TAIL>(ptr_array_at(protocol_buffers.inbox_ptr_array,
                                    protocol_buffers.inbox_ptr_array_size,
                                    (self + i) % WORLD) +
                           from_region,
                       from_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, read_me, got[i][0]);
      float sum[1][kInt4GroupPacks][kPackElems];
      dequantize<DTYPE>(got, sum);
      uint32_t payload[1][kInt4GroupPacks][2];
      quantize(sum, payload);
      // Stored once, at this rank's own slot (BROADCAST): every rank reads it
      // there.
      int4_put<TAIL>(output, to_slot + int64_t{k} * stride_m, scales_offset,
                     tid % kLanes, max(end_me - lo, 0), payload[0]);
    }
  } else {
    for (int tile = first, k = 0; k < per_phase && tile < tiles;
         tile += grid, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        internal::check_failed();
      int row = 0, lo = tile * kTileN;
      if constexpr (WALK == Walk::rows) {
        const int2 at = rows_walk_at(tile, (slice + kTileN - 1) / kTileN);
        row = at.x, lo = at.y * kTileN;
      }
      const int end_me = min(share_me, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        // Writer w's part, every lane group's summed (reduce), quantized again.
        // A recv reads at least a group, past the end when the share is empty
        // here: those values go nowhere.
        uint32_t got[kInt4GroupPacks][2];
        int4_get<TAIL>(static_cast<const char*>(inbox),
                       from_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, max(end_me - lo, kInt4Group), got);
        DTYPE parts[kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int p = 0; p < kInt4GroupPacks; ++p) dequantize(got[p], parts[p]);
        float sum[1][kInt4GroupPacks][kPackElems];
        reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(parts, sum[0]);
        uint32_t payload[1][kInt4GroupPacks][2];
        quantize(sum, payload);
        // Stored once, by the lanes whose w is this rank (BROADCAST).
        int4_put<TAIL>(output, to_slot + int64_t{k} * stride_m, scales_offset,
                       tid % kLanes, w == self ? max(end_me - lo, 0) : 0,
                       payload[0]);
      } else {
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        DTYPE got[1][kPacks][kPackElems];
        if constexpr (ZERO_COPY) {
          // A pack past the tile or the input reads the last pack of both,
          // which is the input's: those values go nowhere. Counted from `place`
          // (the tile's packs are few), so a pack's clamp is one 32-bit min.
          const int64_t place = int64_t{self} * slice + lo;
          const int64_t left = int64_t{protocol_buffers.inputs_size_m} *
                                   protocol_buffers.inputs_size_n -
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
                                static_cast<uint32_t>(
                                    protocol_buffers.inputs_size_n)}
                      : e / protocol_buffers.inputs_size_n;
              at = source + row * protocol_buffers.inputs_stride_m +
                   (e - row * protocol_buffers.inputs_size_n) *
                       protocol_buffers.inputs_stride_n;
            }
            const W raw = *(const __attribute__((address_space(1))) W*)(at);
            __builtin_memcpy(got[0][p], &raw, sizeof(V));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        } else {
          // A pack past the tile reads the tile's last: it goes nowhere.
          const DTYPE* const from =
              reinterpret_cast<const DTYPE*>(inbox) + int64_t{k} * stride_m;
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int n = tid % kLanes + p * kLanes;
            const int col =
                n < read_me / kPackElems ? n : read_me / kPackElems - 1;
            uint32_t offset = static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(offset));
            const W raw = *(
                const __attribute__((address_space(1)))
                W*)(reinterpret_cast<const char*>(from + from_slot * stride_n) +
                    offset);
            __builtin_memcpy(got[0][p], &raw, sizeof(V));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
        DTYPE sum[1][kPacks][kPackElems];
        reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(got[0], sum[0]);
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
          W raw;
          __builtin_memcpy(&raw, sum[0][p], sizeof(V));
          *(__attribute__((address_space(1)))
            W*)(reinterpret_cast<char*>(to + to_slot * stride_n) + offset) =
              raw;
        }
      }
    }
  }

  // The phase posted: the block's stores and loads landed (the inboxes are
  // uncached, so a store that landed is in memory: the post needs no release;
  // a load that landed is a read the next phase's writer may overwrite), then
  // one more to each peer's tail, a lane a peer. The next wait advances the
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
DINLINE void recv_reduce_copy_ll(DTYPE* output_ptr, int64_t output_stride_m,
                                 int64_t output_stride_n, int size_m,
                                 int size_n, ProtocolBuffers& protocol_buffers,
                                 int first, int tiles) {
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
  constexpr int kPackElems =
      kTilePackElems<Protocol::ll, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  constexpr bool kWhole = kPacks * kPackElems * kThreadsN == kTileN;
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
  (void)tiles;

  // The phase's tile.
  const int tiles_n = (size_n + kTileN - 1) / kTileN;
  const int tile_m = first / tiles_n * TILE_M,
            tile_n = first % tiles_n * kTileN;
  const int rows = min(TILE_M, size_m - tile_m);
  const int clip_n = kWhole ? size_n : min(size_n, tile_n + kTileN);
  const int cols = min(kTileN, size_n - tile_n);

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
      writer + kRanks > protocol_buffers.inbox_size_slot)
    internal::check_failed();
  const int self = protocol_buffers.rank;
  const void* const inbox =
      __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
              protocol_buffers.inbox_ptr_array_size == 1
          ? protocol_buffers.inbox_ptr_array[0]
          : ptr_array_at(protocol_buffers.inbox_ptr_array,
                         protocol_buffers.inbox_ptr_array_size, self);
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot;
  const int inbox_m = protocol_buffers.inbox_size_m;
  const char* const from =
      reinterpret_cast<const char*>(inbox) +
      int64_t{writer} * stride_slot * int64_t{sizeof(DTYPE)} * kLineScale;
  const uint32_t slot_bytes =
      static_cast<uint32_t>(stride_slot * int64_t{sizeof(DTYPE)} * kLineScale);
  const uint32_t half = static_cast<uint32_t>(protocol_buffers.inbox_stride_m *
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
        internal::check_failed();
      const int n = tid % kThreadsN + p * kThreadsN;
      const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
      line_at[i][p] = static_cast<uint32_t>(row) * half * kLineScale +
                      static_cast<uint32_t>(pack) * uint32_t{kLineBytes};
      waits[i][p] = row_in < clip_m && n < cols / kPackElems;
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
        for (int p = 0; p < kPacks; ++p)
#pragma unroll
          for (int h = 0; h < kLines; ++h) {
            uint32_t at = static_cast<uint32_t>(c) * slot_bytes +
                          line_at[i][p] + h * half;
            asm volatile("" : "+v"(at));
            got[c][i][p][h] =
                __builtin_nontemporal_load((const global_u32x4*)(from + at));
          }

    asm volatile("" ::: "memory");
    bool missing = false;
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int p = 0; p < kPacks; ++p)
#pragma unroll
          for (int h = 0; h < kLines; ++h)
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
      for (int c = 0; c < kRanks; ++c)
#pragma unroll
        for (int i = 0; i < kRows; ++i)
#pragma unroll
          for (int p = 0; p < kPacks; ++p)
#pragma unroll
            for (int h = 0; h < kLines; ++h)
              if (waits[i][p] && (got[c][i][p][h][1] != flags[i] ||
                                  got[c][i][p][h][3] != flags[i])) {
                peer = writer + c;
                seen = got[c][i][p][h][1];
                want = flags[i];
              }
      give_up(status_ptr, status_stride_field,
              protocol_buffers.status_size_field, Where::start, self, peer,
              seen, want, waited);
    }
    __builtin_amdgcn_endpgm();
  }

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
          const uint32_t encoded[2] = {line[0], line[2]};
          dequantize(encoded, into[c][i][p]);
        } else {
          uint32_t words[2 * kLines];
#pragma unroll
          for (int h = 0; h < kLines; ++h) {
            words[2 * h] = got[c][i][p][h][0];
            words[2 * h + 1] = got[c][i][p][h][2];
          }
          __builtin_memcpy(into[c][i][p], words, sizeof(V));
        }
      }
  if constexpr (BLOCK_Y > 1) {
    __shared__ DTYPE exchanged[WORLD][BLOCK_X][kRows][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
      __builtin_memcpy(exchanged[y * kRanks + c][tid], into[c],
                       sizeof(into[c]));
    __syncthreads();
#pragma unroll
    for (int c = 0; c < WORLD; ++c)
      __builtin_memcpy(copies[c], exchanged[c][tid], sizeof(copies[c]));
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
          block_steps + int64_t{lane} * protocol_buffers.steps_stride_wave,
          advanced, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }

  // Summed in float, in rank order, rounded once, and stored.
  DTYPE sum[kRows][kPacks][kPackElems];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float acc = static_cast<float>(copies[0][i][p][j]);
#pragma unroll
        for (int r = 1; r < WORLD; ++r)
          acc += static_cast<float>(copies[r][i][p][j]);
        sum[i][p][j] = static_cast<DTYPE>(acc);
      }
  store<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
      sum, output_ptr, 0, 0, output_stride_m, output_stride_n, 1, size_m,
      size_n, size_m, clip_n, tile_m, tile_n, 1);
}

// A Lamport one-shot recv_reduce_copy: the phase's tile (a block's one,
// `first`), every rank's copy of it in this rank's inbox, at the block's own
// row, in the bank of the tile's step: the next after the one the block's
// last tile left, read from the wave's slot (STEPS), and written back once the
// tile is read. Each pack is polled until no element is the sentinel (the data
// is the signal: there is no separate wait), then re-armed. A block of BLOCK_Y
// rows of threads, each the same tile: row y reads the copies of writers
// y * kRanks on, then the rows exchange them. The copies summed in float, in
// rank order, rounded once and stored into the output.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_copy_lamport(DTYPE* output_ptr,
                                      int64_t output_stride_m,
                                      int64_t output_stride_n, int size_m,
                                      int size_n,
                                      ProtocolBuffers& protocol_buffers,
                                      int first, int tiles) {
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
  static_assert(WORLD % BLOCK_Y == 0,
                "rows of threads read every writer's copy, whole rows each");
  static_assert(!QUANTIZE_INT4 && sizeof(DTYPE) == 2,
                "the sentinel is a 2-byte NaN");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRanks = WORLD / BLOCK_Y;
  constexpr int kRows = 1;
  constexpr int kThreadsM = 1;
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems =
      kTilePackElems<Protocol::lamport, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  constexpr bool kWhole = kPacks * kPackElems * kThreadsN == kTileN;
  using Got = DTYPE[kRanks][kRows][kPacks][kPackElems];
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  constexpr int kHalves = sizeof(V) / 2;
  (void)tiles;

  // The phase's tile.
  const int tiles_n = (size_n + kTileN - 1) / kTileN;
  const int tile_m = first / tiles_n * TILE_M,
            tile_n = first % tiles_n * kTileN;
  const int rows = min(TILE_M, size_m - tile_m);
  const int clip_n = kWhole ? size_n : min(size_n, tile_n + kTileN);
  const int cols = min(kTileN, size_n - tile_n);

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
      writer + kRanks > protocol_buffers.inbox_size_slot)
    internal::check_failed();
  const int self = protocol_buffers.rank;
  const void* const inbox =
      __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
              protocol_buffers.inbox_ptr_array_size == 1
          ? protocol_buffers.inbox_ptr_array[0]
          : ptr_array_at(protocol_buffers.inbox_ptr_array,
                         protocol_buffers.inbox_ptr_array_size, self);
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot;
  const int inbox_m = protocol_buffers.inbox_size_m;
  char* const from = const_cast<char*>(reinterpret_cast<const char*>(inbox)) +
                     int64_t{writer} * stride_slot * int64_t{sizeof(DTYPE)};
  const uint32_t slot_bytes =
      static_cast<uint32_t>(stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});
  const int bank_rows = inbox_m / kLamportBanks;

  // Each pack's place, and whether it is the tile's (a lane past it reads the
  // last pack and waits on nothing).
  uint32_t at[kRows][kPacks];
  bool waits[kRows][kPacks];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      const int row =
          row_in + static_cast<int>(flags[i] % kLamportBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (row < 0 || row >= inbox_m || flags[i] == 0))
        internal::check_failed();
      const int n = tid % kThreadsN + p * kThreadsN;
      const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
      at[i][p] = static_cast<uint32_t>(row) * row_bytes +
                 static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
      waits[i][p] = row_in < clip_m && n < cols / kPackElems;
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
        for (int p = 0; p < kPacks; ++p) {
          uint32_t a = static_cast<uint32_t>(c) * slot_bytes + at[i][p];
          asm volatile("" : "+v"(a));
          got[c][i][p] = __builtin_nontemporal_load(
              (const __attribute__((address_space(1))) W*)(from + a));
        }
    asm volatile("" ::: "memory");
    bool missing = false;
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          uint16_t h[kHalves];
          __builtin_memcpy(h, &got[c][i][p], sizeof(h));
          empty[c][i][p] = false;
#pragma unroll
          for (int e = 0; e < kHalves; ++e)
            empty[c][i][p] |= h[e] == kLamportEmpty;
          // & not &&, as LL's.
          missing |= waits[i][p] & empty[c][i][p];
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
          for (int p = 0; p < kPacks; ++p)
            if (waits[i][p] && empty[c][i][p]) peer = writer + c;
      give_up(status_ptr, status_stride_field,
              protocol_buffers.status_size_field, Where::start, self, peer,
              kLamportEmpty, flags[0], waited);
    }
    __builtin_amdgcn_endpgm();
  }

  // The data: into every rank's copies (one row of threads), or this row's
  // (several, exchanged next).
  DTYPE copies[WORLD][kRows][kPacks][kPackElems];
  Got row_copies;
  Got& into = BLOCK_Y == 1 ? reinterpret_cast<Got&>(copies) : row_copies;
#pragma unroll
  for (int c = 0; c < kRanks; ++c)
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int p = 0; p < kPacks; ++p)
        __builtin_memcpy(into[c][i][p], &got[c][i][p], sizeof(V));

  // Re-arm what was read. A peer writes this bank again only after this
  // rank's sends two tiles on (three banks, CONNECTION), and those come
  // after this wave's next recv_reduce_copy has polled: a wave's loads and
  // stores complete in the order it issues them, so a poll that returns has
  // these stores behind it.
  // No wait here or before the sends.
  W cleared;
  __builtin_memset(&cleared, 0xff, sizeof(cleared));
#pragma unroll
  for (int c = 0; c < kRanks; ++c)
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int p = 0; p < kPacks; ++p)
        if (waits[i][p])
          __builtin_nontemporal_store(
              cleared,
              (__attribute__((address_space(1)))
               W*)(from + static_cast<uint32_t>(c) * slot_bytes + at[i][p]));
  if constexpr (BLOCK_Y > 1) {
    __shared__ DTYPE exchanged[WORLD][BLOCK_X][kRows][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
      __builtin_memcpy(exchanged[y * kRanks + c][tid], into[c],
                       sizeof(into[c]));
    __syncthreads();
#pragma unroll
    for (int c = 0; c < WORLD; ++c)
      __builtin_memcpy(copies[c], exchanged[c][tid], sizeof(copies[c]));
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
          block_steps + int64_t{lane} * protocol_buffers.steps_stride_wave,
          advanced, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }

  // Summed in float, in rank order, rounded once, and stored.
  DTYPE sum[kRows][kPacks][kPackElems];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float acc = static_cast<float>(copies[0][i][p][j]);
#pragma unroll
        for (int r = 1; r < WORLD; ++r)
          acc += static_cast<float>(copies[r][i][p][j]);
        sum[i][p][j] = static_cast<DTYPE>(acc);
      }
  store<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
      sum, output_ptr, 0, 0, output_stride_m, output_stride_n, 1, size_m,
      size_n, size_m, clip_n, tile_m, tile_n, 1);
}

// A simple_push one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in this rank's inbox at the writer's
// slot, at the row of the block's k-th tile of the phase, in the step's bank;
// summed in float, in rank order, rounded once, and stored into the output.
// Nothing is posted (the next phase's send_all posts).
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, Walk WALK>
DINLINE void recv_reduce_copy_simple_push(DTYPE* output_ptr,
                                          int64_t output_stride_m,
                                          int64_t output_stride_n, int size_m,
                                          int size_n,
                                          ProtocolBuffers& protocol_buffers,
                                          int first, int tiles) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_push tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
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
  // This rank's own inbox: its address is scalar; writer c's copy at slot c.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : ptr_array_at(protocol_buffers.inbox_ptr_array,
                             protocol_buffers.inbox_ptr_array_size, self)) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)});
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
        const W w = *(const __attribute__((address_space(1))) W*)(inbox + at);
        __builtin_memcpy(copies[c][0][p], &w, sizeof(V));
      }
    }
    DTYPE sum[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float acc = static_cast<float>(copies[0][0][p][j]);
#pragma unroll
        for (int r = 1; r < WORLD; ++r)
          acc += static_cast<float>(copies[r][0][p][j]);
        sum[0][p][j] = static_cast<DTYPE>(acc);
      }
    store<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        sum, output_ptr, 0, 0, output_stride_m, output_stride_n, 1, size_m,
        size_n, size_m, clip_n, tile_m, tile_n, 1);
  }
}

// A simple_pull one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in its writer's own inbox at this
// rank's slot, at the row of the block's k-th tile of the phase, in the step's
// bank; summed in float, in rank order, rounded once, and stored into the
// output. Nothing is posted (the next phase's send_all posts).
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, Walk WALK>
DINLINE void recv_reduce_copy_simple_pull(DTYPE* output_ptr,
                                          int64_t output_stride_m,
                                          int64_t output_stride_n, int size_m,
                                          int size_n,
                                          ProtocolBuffers& protocol_buffers,
                                          int first, int tiles) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_pull tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple phase is one row of threads");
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
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)});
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
    DTYPE copies[WORLD][1][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < WORLD; ++c) {
      // Writer c's copy, in its own inbox, at this rank's slot.
      const char* const from =
          ptr_array_at(protocol_buffers.inbox_ptr_array,
                       protocol_buffers.inbox_ptr_array_size, c) +
          region + static_cast<int64_t>(self) * slot_bytes;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        // A pack past the tile reads the tile's last: it goes nowhere.
        const int n = tid % kThreadsN + p * kThreadsN;
        const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        const W w = *(const __attribute__((address_space(1))) W*)(from + at);
        __builtin_memcpy(copies[c][0][p], &w, sizeof(V));
      }
    }
    DTYPE sum[1][kPacks][kPackElems];
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float acc = static_cast<float>(copies[0][0][p][j]);
#pragma unroll
        for (int r = 1; r < WORLD; ++r)
          acc += static_cast<float>(copies[r][0][p][j]);
        sum[0][p][j] = static_cast<DTYPE>(acc);
      }
    store<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
        sum, output_ptr, 0, 0, output_stride_m, output_stride_n, 1, size_m,
        size_n, size_m, clip_n, tile_m, tile_n, 1);
  }
}

}  // namespace next

}  // namespace internal

namespace next {

// A two-shot's recv_reduce_send, a phase of it: the phase's wait, then the
// block's tiles first, first + grid, ... of this rank's slice (tiles of
// them, a slice `slice` elements of the size_m x size_n input), every rank's
// part of each read, summed and the sum sent to every rank, by PROTOCOL's
// leaf, then the phase posted once. The wait advances the step.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY,
          Walk WALK = Walk::interleaved>
DINLINE void recv_reduce_send(int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int first,
                              int tiles, int slice) {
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
    internal::next::recv_reduce_send_simple_push<
        DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
        CONTIGUOUS, TAIL, QUANTIZE_INT4, WALK>(size_m, size_n, protocol_buffers,
                                               first, tiles, slice);
  else
    internal::next::recv_reduce_send_simple_pull<
        DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES,
        CONTIGUOUS, TAIL, ZERO_COPY, QUANTIZE_INT4, WALK>(
        size_m, size_n, protocol_buffers, first, tiles, slice);
}

// A one-shot's recv_reduce_copy, a phase of it: the block's tiles first,
// first + grid, ... (tiles of them, TILE_M x TILE_N of the size_m x size_n
// output, a Simple phase a chunk's rows of them, an LL or Lamport phase one),
// every rank's copy of each received, summed in float in rank order, rounded
// once and stored into the output, by PROTOCOL's leaf. A Simple phase waits
// first; LL and Lamport poll their data. Each advances the step; nothing is
// posted (the next phase's send_all posts).
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, Walk WALK = Walk::interleaved>
DINLINE void recv_reduce_copy(DTYPE* output_ptr, int64_t output_stride_m,
                              int64_t output_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int first,
                              int tiles) {
  static_assert(WALK == Walk::interleaved ||
                    PROTOCOL == Protocol::simple_push ||
                    PROTOCOL == Protocol::simple_pull,
                "a rows walk is the Simple protocols'");
  if constexpr (PROTOCOL == Protocol::ll)
    internal::next::recv_reduce_copy_ll<QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
                                        TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                        PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        protocol_buffers, first, tiles);
  else if constexpr (PROTOCOL == Protocol::lamport)
    internal::next::recv_reduce_copy_lamport<QUANTIZE_INT4, DTYPE, WORLD,
                                             TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
                                             WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        protocol_buffers, first, tiles);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    internal::next::recv_reduce_copy_simple_push<
        QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
        WAVE_SIZE, PACK_BYTES, WALK>(output_ptr, output_stride_m,
                                     output_stride_n, size_m, size_n,
                                     protocol_buffers, first, tiles);
  else
    internal::next::recv_reduce_copy_simple_pull<
        QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
        WAVE_SIZE, PACK_BYTES, WALK>(output_ptr, output_stride_m,
                                     output_stride_n, size_m, size_n,
                                     protocol_buffers, first, tiles);
}

}  // namespace next

}  // namespace hip_custom_communicator
