#pragma once

// A two-shot's last step: the peers' sums of the block's chunk in, written to
// the output. One function a protocol (recv_copy_<protocol>), each all of its
// protocol: the wait, where the chunk's pieces are, the pieces moved, the post.
// The public function only picks the protocol's.

#include "common.cuh"
#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives {
// The phase's wait: every peer's post of the phase before (its tail from
// this block's peer, in this rank's counters, COUNTERS), then the step
// advanced to it. The step is read from the wave's slot if this is the
// launch's first Simple call (0), and the block's next is written to every
// slot of the block (STEPS), wave 0 a lane a slot, while the posts travel:
// the slots are read at the next launch's start. A peer that has passed
// this wait may already have posted the next phase (it cannot pass that
// without this block's post), so either is here.
template <int WORLD, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, typename BUFFERS>
DINLINE void recv_copy_wait(BUFFERS& protocol_buffers) {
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
    report_error(__FILE__, __LINE__);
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
      report_error(__FILE__, __LINE__);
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
        report_error(__FILE__, __LINE__);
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

// AN INT4 PAYLOAD IN AN INBOX REGION: a chunk's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// A simple_push two-shot recv (the all-gather's): the phase's wait, then
// each of the phase's tiles of slice w, read from this rank's inbox at writer
// w's slot, at the rows of the block's k-th tile of the phase, in the step's
// bank, and stored into the output at slice w's place. A lane group a writer,
// w.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool QUANTIZE_INT4>
DINLINE void recv_copy_simple_push(DTYPE* output_ptr, int64_t output_stride_m,
                                   int64_t output_stride_n, int size_m,
                                   int size_n,
                                   SimplePushBuffers& protocol_buffers,
                                   int offset, int count) {
  // THE RANGE'S PARTS: WORLD equal parts of whole units (a pack; an INT4
  // group), the last cut at the range's end. Part w is peer w's, `slice` long.
  constexpr int kRangeUnit =
      QUANTIZE_INT4 ? kInt4Group : traits<DTYPE, PACK_BYTES>::N;
  const int range_units =
      TAIL ? (count + kRangeUnit - 1) / kRangeUnit : count / kRangeUnit;
  [[maybe_unused]] const int slice =
      (range_units + WORLD - 1) / WORLD * kRangeUnit;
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
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    report_error(__FILE__, __LINE__);

  recv_copy_wait<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // The tiles' rows, the block's own region (REGIONS) in the step's bank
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
  const int rows_a_chunk = protocol_buffers.inbox.size_m;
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
  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      report_error(__FILE__, __LINE__);
    [[maybe_unused]] const int row = 0;
    const int lo = tile * kTileN;
    const int end_w = min(share_w, lo + kTileN);
    if constexpr (QUANTIZE_INT4) {
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      uint32_t words[kInt4GroupPacks][2];
      {
        // THE INT4 GROUP READ from the inbox row: its words among the row's
        // values, its scale among the row's scales. A lane past the row's
        // groups reads the last; TAIL: a word past the row's end is zero.
        const char* const group_region = inbox;
        const int64_t group_row = slot + int64_t{k} * stride_m;
        const int group_cols = max(end_w - lo, kInt4Group);
        const int group_at =
            TAIL ? min(tid % kLanes,
                       (group_cols + kInt4Group - 1) / kInt4Group - 1)
                 : min(tid % kLanes, group_cols / kInt4Group - 1);
        uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
        uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
        asm volatile("" : "+v"(value_at));
        asm volatile("" : "+v"(scale_at));
        const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) - 1 -
                              group_at * kInt4GroupPacks;
        const u32x4 packed =
            *(const global_u32x4*)(reinterpret_cast<const uint8_t*>(
                                       group_region) +
                                   group_row / 2 + value_at);
        const uint32_t scale_bits = __builtin_bit_cast(
            uint16_t,
            *(const global_f16*)(group_region + scales_offset +
                                 group_row / kInt4Group * kInt4ScaleBytes +
                                 scale_at));
#pragma unroll
        for (int word = 0; word < kInt4GroupPacks; ++word) {
          (words)[word][0] =
              TAIL && word > last_word ? kInt4ZeroWord : packed[word];
          (words)[word][1] = scale_bits;
        }
      }
      DTYPE out[1][kInt4GroupPacks][kPackElems];
#pragma unroll
      for (int p = 0; p < kInt4GroupPacks; ++p)
        dequantize(words[p][0], words[p][1], out[0][p]);
      {
        // This thread's group of the piece (kInt4GroupPacks packs), written
        // where part w lies in the tensor, row-major. A group past the part's
        // end is not written; TAIL: nor a pack past it.
        static_assert(sizeof(V) == sizeof(u32x4),
                      "a pack is one 16-byte store");
        const int64_t first = int64_t{offset} + int64_t{w} * slice;
        const int g = lo / kInt4Group + tid % kLanes;
        const int groups =
            TAIL ? static_cast<int>(((end_w) + kInt4Group - 1) / kInt4Group)
                 : end_w / kInt4Group;
        if (g < groups) {
          [[maybe_unused]] uint32_t byte =
              static_cast<uint32_t>(g) * (kInt4Group * sizeof(DTYPE));
          asm volatile("" : "+v"(byte));
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p) {
            if (TAIL && g * kInt4GroupPacks + p >= end_w / kPackElems) continue;
            DTYPE* at;
            if constexpr (CONTIGUOUS) {
              at = reinterpret_cast<DTYPE*>(
                       reinterpret_cast<char*>(output_ptr +
                                               first * output_stride_n) +
                       byte) +
                   p * kPackElems;
            } else {
              const int64_t e =
                  first + int64_t{g} * kInt4Group + int64_t{p} * kPackElems;
              at = output_ptr + e * output_stride_n;
              if (output_stride_m != int64_t{size_n} * output_stride_n) {
                const int64_t r = e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
                at = output_ptr + r * output_stride_m +
                     (e - r * size_n) * output_stride_n;
              }
            }
            u32x4 raw;
            __builtin_memcpy(&raw, out[0][p], sizeof(raw));
            *(global_u32x4*)(at) = raw;
          }
        }
      }
    } else {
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
        const W raw = *(
            const __attribute__((address_space(1)))
            W*)(reinterpret_cast<const char*>(from + slot * stride_n) + offset);
        __builtin_memcpy(out[0][p], &raw, sizeof(V));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
      {
        // This thread's packs of the piece, written where part w lies in the
        // tensor, row-major. A pack past the part's end is not written.
        const int64_t first = int64_t{offset} + int64_t{w} * slice;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = lo / kPackElems + tid % kLanes + p * kLanes;
          if (c >= end_w / kPackElems) continue;
          DTYPE* at;
          if constexpr (CONTIGUOUS) {
            uint32_t byte = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(byte));
            at = reinterpret_cast<DTYPE*>(
                reinterpret_cast<char*>(output_ptr + first * output_stride_n) +
                byte);
          } else {
            const int64_t e = first + int64_t{c} * kPackElems;
            at = output_ptr + e * output_stride_n;
            if (output_stride_m != int64_t{size_n} * output_stride_n) {
              const int64_t r = e < (int64_t{1} << 31)
                                    ? int64_t{static_cast<uint32_t>(e) /
                                              static_cast<uint32_t>(size_n)}
                                    : e / size_n;
              at = output_ptr + r * output_stride_m +
                   (e - r * size_n) * output_stride_n;
            }
          }
          W raw;
          __builtin_memcpy(&raw, out[0][p], sizeof(V));
          *(__attribute__((address_space(1))) W*)(at) = raw;
        }
      }
    }
  }
}

// A simple_pull two-shot recv (the all-gather's): the phase's wait, then
// each of the phase's tiles of slice w, read from writer w's own inbox at its
// own slot (the sum it sent every rank, BROADCAST: stored once), at the rows
// of the block's k-th tile of the phase, in the step's bank, and stored into
// the output at slice w's place. A lane group a writer, w.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool QUANTIZE_INT4>
DINLINE void recv_copy_simple_pull(DTYPE* output_ptr, int64_t output_stride_m,
                                   int64_t output_stride_n, int size_m,
                                   int size_n,
                                   SimplePullBuffers& protocol_buffers,
                                   int offset, int count) {
  // THE RANGE'S PARTS: WORLD equal parts of whole units (a pack; an INT4
  // group), the last cut at the range's end. Part w is peer w's, `slice` long.
  constexpr int kRangeUnit =
      QUANTIZE_INT4 ? kInt4Group : traits<DTYPE, PACK_BYTES>::N;
  const int range_units =
      TAIL ? (count + kRangeUnit - 1) / kRangeUnit : count / kRangeUnit;
  [[maybe_unused]] const int slice =
      (range_units + WORLD - 1) / WORLD * kRangeUnit;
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
      (self < 0 || self >= protocol_buffers.inbox.size_slot))
    report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    report_error(__FILE__, __LINE__);

  recv_copy_wait<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // Writer w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);

  // The tiles' rows, the block's own region (REGIONS) in the step's bank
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
  const int rows_a_chunk = protocol_buffers.inbox.size_m;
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
  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      report_error(__FILE__, __LINE__);
    [[maybe_unused]] const int row = 0;
    const int lo = tile * kTileN;
    const int end_w = min(share_w, lo + kTileN);
    if constexpr (QUANTIZE_INT4) {
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      uint32_t words[kInt4GroupPacks][2];
      {
        // THE INT4 GROUP READ from the inbox row: its words among the row's
        // values, its scale among the row's scales. A lane past the row's
        // groups reads the last; TAIL: a word past the row's end is zero.
        const char* const group_region = inbox;
        const int64_t group_row = slot + int64_t{k} * stride_m;
        const int group_cols = max(end_w - lo, kInt4Group);
        const int group_at =
            TAIL ? min(tid % kLanes,
                       (group_cols + kInt4Group - 1) / kInt4Group - 1)
                 : min(tid % kLanes, group_cols / kInt4Group - 1);
        uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
        uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
        asm volatile("" : "+v"(value_at));
        asm volatile("" : "+v"(scale_at));
        const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) - 1 -
                              group_at * kInt4GroupPacks;
        const u32x4 packed =
            *(const global_u32x4*)(reinterpret_cast<const uint8_t*>(
                                       group_region) +
                                   group_row / 2 + value_at);
        const uint32_t scale_bits = __builtin_bit_cast(
            uint16_t,
            *(const global_f16*)(group_region + scales_offset +
                                 group_row / kInt4Group * kInt4ScaleBytes +
                                 scale_at));
#pragma unroll
        for (int word = 0; word < kInt4GroupPacks; ++word) {
          (words)[word][0] =
              TAIL && word > last_word ? kInt4ZeroWord : packed[word];
          (words)[word][1] = scale_bits;
        }
      }
      DTYPE out[1][kInt4GroupPacks][kPackElems];
#pragma unroll
      for (int p = 0; p < kInt4GroupPacks; ++p)
        dequantize(words[p][0], words[p][1], out[0][p]);
      {
        // This thread's group of the piece (kInt4GroupPacks packs), written
        // where part w lies in the tensor, row-major. A group past the part's
        // end is not written; TAIL: nor a pack past it.
        static_assert(sizeof(V) == sizeof(u32x4),
                      "a pack is one 16-byte store");
        const int64_t first = int64_t{offset} + int64_t{w} * slice;
        const int g = lo / kInt4Group + tid % kLanes;
        const int groups =
            TAIL ? static_cast<int>(((end_w) + kInt4Group - 1) / kInt4Group)
                 : end_w / kInt4Group;
        if (g < groups) {
          [[maybe_unused]] uint32_t byte =
              static_cast<uint32_t>(g) * (kInt4Group * sizeof(DTYPE));
          asm volatile("" : "+v"(byte));
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p) {
            if (TAIL && g * kInt4GroupPacks + p >= end_w / kPackElems) continue;
            DTYPE* at;
            if constexpr (CONTIGUOUS) {
              at = reinterpret_cast<DTYPE*>(
                       reinterpret_cast<char*>(output_ptr +
                                               first * output_stride_n) +
                       byte) +
                   p * kPackElems;
            } else {
              const int64_t e =
                  first + int64_t{g} * kInt4Group + int64_t{p} * kPackElems;
              at = output_ptr + e * output_stride_n;
              if (output_stride_m != int64_t{size_n} * output_stride_n) {
                const int64_t r = e < (int64_t{1} << 31)
                                      ? int64_t{static_cast<uint32_t>(e) /
                                                static_cast<uint32_t>(size_n)}
                                      : e / size_n;
                at = output_ptr + r * output_stride_m +
                     (e - r * size_n) * output_stride_n;
              }
            }
            u32x4 raw;
            __builtin_memcpy(&raw, out[0][p], sizeof(raw));
            *(global_u32x4*)(at) = raw;
          }
        }
      }
    } else {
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
        const W raw = *(
            const __attribute__((address_space(1)))
            W*)(reinterpret_cast<const char*>(from + slot * stride_n) + offset);
        __builtin_memcpy(out[0][p], &raw, sizeof(V));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
      {
        // This thread's packs of the piece, written where part w lies in the
        // tensor, row-major. A pack past the part's end is not written.
        const int64_t first = int64_t{offset} + int64_t{w} * slice;
#pragma unroll
        for (int p = 0; p < kPacks; ++p) {
          const int c = lo / kPackElems + tid % kLanes + p * kLanes;
          if (c >= end_w / kPackElems) continue;
          DTYPE* at;
          if constexpr (CONTIGUOUS) {
            uint32_t byte = static_cast<uint32_t>(c) * uint32_t{sizeof(V)};
            asm volatile("" : "+v"(byte));
            at = reinterpret_cast<DTYPE*>(
                reinterpret_cast<char*>(output_ptr + first * output_stride_n) +
                byte);
          } else {
            const int64_t e = first + int64_t{c} * kPackElems;
            at = output_ptr + e * output_stride_n;
            if (output_stride_m != int64_t{size_n} * output_stride_n) {
              const int64_t r = e < (int64_t{1} << 31)
                                    ? int64_t{static_cast<uint32_t>(e) /
                                              static_cast<uint32_t>(size_n)}
                                    : e / size_n;
              at = output_ptr + r * output_stride_m +
                   (e - r * size_n) * output_stride_n;
            }
          }
          W raw;
          __builtin_memcpy(&raw, out[0][p], sizeof(V));
          *(__attribute__((address_space(1))) W*)(at) = raw;
        }
      }
    }
  }
}

// A Lamport two-shot recv_copy (the all-gather's): every rank's sum of its
// part in this rank's inbox, at the block's own row, in the bank of the tile's
// step (the next after the one the block's last tile left, STEPS, written
// back once the tile is read), each pack polled until no element is the
// sentinel, then re-armed, and stored into the output at that rank's part.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_copy_lamport(DTYPE* output_ptr, int64_t output_stride_m,
                               int64_t output_stride_n, int size_m, int size_n,
                               LamportBuffers& protocol_buffers, int offset,
                               int count) {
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
  using Got = DTYPE[kRanks][kRows][kPacks][kPackElems];
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  constexpr int kHalves = sizeof(V) / 2;
  (void)count;
  // THE RANGE'S PARTS: WORLD equal parts of whole packs; part w is rank w's,
  // `slice` long, the last cut at the range's end. A tile is a part: every
  // rank moves `slice` of each, and what lies past the range's end is clipped
  // where it is loaded and not written where it is stored.
  const int slice = (count / kPackElems + WORLD - 1) / WORLD * kPackElems;

  // The phase's tile.
  const int rows = TILE_M;
  const int cols = min(kTileN, slice);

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
    report_error(__FILE__, __LINE__);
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
    report_error(__FILE__, __LINE__);
  const int self = protocol_buffers.rank;
  const void* const inbox =
      __builtin_constant_p(protocol_buffers.inbox.ptr_array_size) &&
              protocol_buffers.inbox.ptr_array_size == 1
          ? protocol_buffers.inbox.ptr_array[0]
          : ((InboxTable)protocol_buffers.inbox
                 .ptr_array)[__builtin_amdgcn_readfirstlane(self)];
  const int64_t stride_slot = protocol_buffers.inbox.stride_slot;
  const int inbox_m = protocol_buffers.inbox.size_m;
  char* const from = const_cast<char*>(reinterpret_cast<const char*>(inbox)) +
                     int64_t{writer} * stride_slot * int64_t{sizeof(DTYPE)};
  const uint32_t slot_bytes =
      static_cast<uint32_t>(stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox.stride_m * int64_t{sizeof(DTYPE)});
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
        report_error(__FILE__, __LINE__);
      const int n = tid % kThreadsN + p * kThreadsN;
      const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
      at[i][p] = static_cast<uint32_t>(row) * row_bytes +
                 static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
      waits[i][p] = row_in < clip_m && n < cols / kPackElems;
    }

  // Polled until no pack the tile has holds the sentinel.
  uint32_t* const status_ptr = protocol_buffers.status.ptr;
  const int64_t status_stride_field = protocol_buffers.status.stride_field;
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
                     status_stride_field] = kLamportEmpty;
          status_ptr[static_cast<int64_t>(StatusField::want) *
                     status_stride_field] = flags[0];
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
              static_cast<uint32_t>(kLamportEmpty),
              static_cast<uint32_t>(flags[0]),
              static_cast<unsigned long long>(waited));
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG) __builtin_amdgcn_endpgm();
        __builtin_trap();
      }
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
          block_steps + int64_t{lane} * protocol_buffers.steps.stride_wave,
          advanced, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }

  // Rank c's sum is part c of the range: this thread's packs of it, written
  // where the part lies in the tensor, row-major; a pack past the part or the
  // range's end is not written.
#pragma unroll
  for (int c = 0; c < WORLD; ++c)
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
      const int in_part = static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      const int n = c * (slice / kPackElems) + in_part;
      if (in_part >= cols / kPackElems || n >= count / kPackElems) continue;
      const int64_t e = int64_t{offset} + int64_t{n} * kPackElems;
      DTYPE* to = output_ptr + e * output_stride_n;
      if (output_stride_m != int64_t{size_n} * output_stride_n) {
        const int64_t row = e / size_n;
        to = output_ptr + row * output_stride_m +
             (e - row * size_n) * output_stride_n;
      }
      Raw raw;
      __builtin_memcpy(&raw, copies[c][0][p], sizeof(raw));
      *(__attribute__((address_space(1))) Raw*)(to) = raw;
    }
}

// A two-shot's recv (the all-gather's), a phase of it: the phase's wait, then
// the block's tiles first, first + grid, ... of every rank's slice (tiles of
// them, a slice `slice` elements of the size_m x size_n output), each from its
// lane group's writer, stored into the output, by PROTOCOL's leaf. The wait
// advances the step; nothing is posted (the next phase's send posts).
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          bool CONTIGUOUS, bool TAIL>
DINLINE void recv_copy(DTYPE* output_ptr, int64_t output_stride_m,
                       int64_t output_stride_n, int size_m, int size_n,
                       ProtocolBuffers& protocol_buffers, int offset,
                       int count) {
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && protocol_buffers.protocol != PROTOCOL)
    report_error(__FILE__, __LINE__);
  // A Lamport phase moves whole packs of a strided or contiguous tensor.
  static_assert(PROTOCOL != Protocol::lamport || !TAIL,
                "a Lamport two-shot has no tail");
  if constexpr (PROTOCOL == Protocol::lamport)
    recv_copy_lamport<QUANTIZE_INT4, DTYPE, WORLD, 1, TILE_N, BLOCK_X, BLOCK_Y,
                      WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        protocol_buffers.lamport, offset, count);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    recv_copy_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                          PACK_BYTES, CONTIGUOUS, TAIL, QUANTIZE_INT4>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        protocol_buffers.simple_push, offset, count);
  else if constexpr (PROTOCOL == Protocol::simple_pull)
    recv_copy_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                          PACK_BYTES, CONTIGUOUS, TAIL, QUANTIZE_INT4>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        protocol_buffers.simple_pull, offset, count);
  else
    static_assert(false, "a protocol with no recv_copy");
}

}  // namespace hip_custom_communicator::kernels::primitives
