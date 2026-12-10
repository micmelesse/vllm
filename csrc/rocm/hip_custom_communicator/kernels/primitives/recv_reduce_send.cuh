#pragma once

// A two-shot's second step: the peers' parts of the block's chunk in, their sum
// out to every peer. One function a protocol (recv_reduce_send_<protocol>),
// each all of its protocol: the wait, where the chunk's pieces are, the pieces
// moved, the post. The public function only picks the protocol's.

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
DINLINE void recv_reduce_send_wait(BUFFERS& protocol_buffers) {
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

// The phase posted: the block's waves meet, then one more to each peer's tail
// (COUNTERS), a lane a peer. The caller's stores have landed before the call.
template <int WORLD, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, typename BUFFERS>
DINLINE void recv_reduce_send_post(BUFFERS& protocol_buffers) {
  const int self = protocol_buffers.rank;
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters.size_block ||
         self >= protocol_buffers.counters.size_peer))
      report_error(__FILE__, __LINE__);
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

// AN INT4 PAYLOAD IN AN INBOX REGION: a chunk's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// A simple_push two-shot recv_reduce_send: the phase's wait, then each of the
// phase's tiles of this rank's slice, every writer's part of it read from
// this rank's inbox at the writer's slot (a lane group a writer, w), in the
// step's bank, summed across the lane groups (reduce), and the sum sent to
// every rank (BROADCAST: each lane group's to its w), into w's inbox at this
// rank's slot, in the next step's bank; then the phase posted, once.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool ZERO_COPY, bool QUANTIZE_INT4>
DINLINE void recv_reduce_send_simple_push(int size_m, int size_n,
                                          SimplePushBuffers& protocol_buffers,
                                          const InputsBuffer& inputs_buffer,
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
  const int share_me = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{self} * slice)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    report_error(__FILE__, __LINE__);

  recv_reduce_send_wait<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // The block's own regions (a chunk a slot): the read tiles', in the step's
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
  const int rows_a_chunk = protocol_buffers.inbox.size_m;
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
        (inputs_buffer.ptr_array == nullptr ||
         inputs_buffer.ptr_array_size != WORLD || inputs_buffer.stride_n != 1 ||
         inputs_buffer.size_n % kPackElems != 0 ||
         (CONTIGUOUS &&
          inputs_buffer.stride_m !=
              int64_t{inputs_buffer.size_n} * inputs_buffer.stride_n)))
      report_error(__FILE__, __LINE__);
    // Writer w's input, a writer a lane group.
    // Rank w's entry of the table, each lane its own: every entry is read as
    // a scalar and a lane keeps its rank's.
    uint64_t input_of_lane = 0;
#pragma unroll
    for (int entry = 0; entry < WORLD; ++entry) {
      const uint64_t address = reinterpret_cast<uint64_t>(
          ((InputsTable)inputs_buffer.ptr_array)[entry]);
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
  // The phase's tiles.
  if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
    // Each tile summed by one lane group, every rank's part of it in each
    // thread (a group a thread), summed in registers, quantized once and sent
    // to every rank: lane group q takes the phase's tiles q, q + WORLD, ..., so
    // no shared memory is needed and a sum is quantized once.
    const int q = tid / kLanes;
    const int in_phase = tiles;
    for (int k0 = 0; k0 < in_phase; k0 += WORLD) {
      const int k = k0 + q, tile = k;
      if (k >= in_phase) continue;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        report_error(__FILE__, __LINE__);
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_me = min(share_me, lo + kTileN);
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      const int read_me = max(end_me - lo, kInt4Group);
      uint32_t got[WORLD][1][kInt4GroupPacks][2];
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
          (got[i][0])[word][0] =
              TAIL && word > last_word ? kInt4ZeroWord : packed[word];
          (got[i][0])[word][1] = scale_bits;
        }
      }
      float sum[1][kInt4GroupPacks][kPackElems];
      {
        // EVERY WRITER'S GROUP DECODED AND SUMMED in float.
#pragma unroll
        for (int pack = 0; pack < kInt4GroupPacks; ++pack) {
#pragma unroll
          for (int e = 0; e < kPackElems; ++e) sum[0][pack][e] = 0.0f;
          int writer = 0;
          if constexpr (kBf16<DTYPE>) {
            // Two writers a trip: their values rounded to bf16 and added by
            // one dot product with ones.
            const bf16x2 ones = __builtin_bit_cast(bf16x2, 0x3f803f80u);
#pragma unroll
            for (; writer + 1 < WORLD; writer += 2) {
              float first[kPackElems], second[kPackElems];
              const uint32_t first_pack[2] = {got[writer][0][pack][0],
                                              got[writer][0][0][1]};
              dequantize(first_pack[0], first_pack[1], first);
              const uint32_t second_pack[2] = {got[writer + 1][0][pack][0],
                                               got[writer + 1][0][0][1]};
              dequantize(second_pack[0], second_pack[1], second);
#pragma unroll
              for (int e = 0; e < kPackElems; ++e)
                sum[0][pack][e] = __builtin_amdgcn_fdot2_f32_bf16(
                    __builtin_convertvector(f32x2{first[e], second[e]}, bf16x2),
                    ones, sum[0][pack][e], false);
#pragma unroll
              for (int e = 0; e < kPackElems; ++e)
                asm volatile("" ::"v"(sum[0][pack][e]));
            }
          }
#pragma unroll
          for (; writer < WORLD; ++writer) {
            float first[kPackElems];
            const uint32_t first_pack[2] = {got[writer][0][pack][0],
                                            got[writer][0][0][1]};
            dequantize(first_pack[0], first_pack[1], first);
#pragma unroll
            for (int e = 0; e < kPackElems; ++e)
              sum[0][pack][e] +=
                  static_cast<float>(static_cast<DTYPE>(first[e]));
#pragma unroll
            for (int e = 0; e < kPackElems; ++e)
              asm volatile("" ::"v"(sum[0][pack][e]));
          }
        }
      }
      // The group's range, its scale, then each pack's word.
      uint32_t extreme = 0;
#pragma unroll
      for (int g = 0; g < kInt4GroupPacks; ++g)
        extreme = max(extreme, quantization_extreme(sum[0][g]));
      const uint32_t scale_bits = quantization_scale(extreme);
      uint32_t payload[kInt4GroupPacks];
#pragma unroll
      for (int g = 0; g < kInt4GroupPacks; ++g)
        payload[g] = quantize(sum[0][g], scale_bits);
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
        const int group_at = tid % kLanes;
        if (group_at < (TAIL ? (group_cols + kInt4Group - 1) / kInt4Group
                             : group_cols / kInt4Group)) {
          uint8_t* const group_values =
              reinterpret_cast<uint8_t*>(group_region) + group_row / 2;
          uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
          uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
          asm volatile("" : "+v"(value_at));
          asm volatile("" : "+v"(scale_at));
          const int words_in = group_cols / (kInt4Group / kInt4GroupPacks) -
                               group_at * kInt4GroupPacks;
          if (!TAIL || words_in >= kInt4GroupPacks) {
            *(global_u32x4*)(group_values + value_at) =
                u32x4{payload[0], payload[1], payload[2], payload[3]};
          } else {
#pragma unroll
            for (int word = 0; word < kInt4GroupPacks; ++word)
              if (word < words_in)
                *(global_u32*)(group_values + value_at +
                               word * kInt4WordBytes) = payload[word];
          }
          *(global_f16*)(group_region + scales_offset +
                         group_row / kInt4Group * kInt4ScaleBytes + scale_at) =
              __builtin_bit_cast(__fp16, static_cast<uint16_t>(scale_bits));
        }
      }
    }
  } else {
    for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        report_error(__FILE__, __LINE__);
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_me = min(share_me, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        // Writer w's part, every lane group's summed (reduce), quantized again.
        // A recv reads at least a group, past the end when the share is empty
        // here: those values go nowhere.
        uint32_t got[kInt4GroupPacks][2];
        {
          // THE INT4 GROUP READ from the inbox row: its words among the row's
          // values, its scale among the row's scales. A lane past the row's
          // groups reads the last; TAIL: a word past the row's end is zero.
          const char* const group_region = inbox;
          const int64_t group_row = from_slot + int64_t{k} * stride_m;
          const int group_cols = max(end_me - lo, kInt4Group);
          const int group_at =
              TAIL ? min(tid % kLanes,
                         (group_cols + kInt4Group - 1) / kInt4Group - 1)
                   : min(tid % kLanes, group_cols / kInt4Group - 1);
          uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
          uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
          asm volatile("" : "+v"(value_at));
          asm volatile("" : "+v"(scale_at));
          const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) -
                                1 - group_at * kInt4GroupPacks;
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
            (got)[word][0] =
                TAIL && word > last_word ? kInt4ZeroWord : packed[word];
            (got)[word][1] = scale_bits;
          }
        }
        DTYPE parts[kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int p = 0; p < kInt4GroupPacks; ++p)
          dequantize(got[p][0], got[p][1], parts[p]);
        float sum[1][kInt4GroupPacks][kPackElems];
        {
          // The writers' parts summed across the lane groups, through the
          // block's shared memory: every thread gets its lane's sum.
          __shared__ V across[WORLD][kInt4GroupPacks][kLanes];
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p)
            __builtin_memcpy(&across[tid / kLanes][p][tid % kLanes], parts[p],
                             sizeof(V));
          __syncthreads();
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p) {
            float x[kPackElems];
            V v = across[0][p][tid % kLanes];
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r) {
              v = across[r][p][tid % kLanes];
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                x[j] = x[j] + static_cast<float>(
                                  reinterpret_cast<const DTYPE*>(&v)[j]);
            }
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              sum[0][p][j] = static_cast<float>(x[j]);
          }
          __syncthreads();
        }
        // The group's range, its scale, then each pack's word.
        uint32_t extreme = 0;
#pragma unroll
        for (int g = 0; g < kInt4GroupPacks; ++g)
          extreme = max(extreme, quantization_extreme(sum[0][g]));
        const uint32_t scale_bits = quantization_scale(extreme);
        uint32_t payload[kInt4GroupPacks];
#pragma unroll
        for (int g = 0; g < kInt4GroupPacks; ++g)
          payload[g] = quantize(sum[0][g], scale_bits);
        {
          // THE INT4 GROUP STORED, if the row has it: its words among the
          // row's values, its scale among the row's scales. TAIL: a last
          // group cut short stores its words alone.
          char* const group_region = output;
          const int64_t group_row = to_slot + int64_t{k} * stride_m;
          const int group_cols = max(end_me - lo, 0);
          const int group_at = tid % kLanes;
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
            if (!TAIL || words_in >= kInt4GroupPacks) {
              *(global_u32x4*)(group_values + value_at) =
                  u32x4{payload[0], payload[1], payload[2], payload[3]};
            } else {
#pragma unroll
              for (int word = 0; word < kInt4GroupPacks; ++word)
                if (word < words_in)
                  *(global_u32*)(group_values + value_at +
                                 word * kInt4WordBytes) = payload[word];
            }
            *(global_f16*)(group_region + scales_offset +
                           group_row / kInt4Group * kInt4ScaleBytes +
                           scale_at) =
                __builtin_bit_cast(__fp16, static_cast<uint16_t>(scale_bits));
          }
        }
      } else {
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        DTYPE got[1][kPacks][kPackElems];
        if constexpr (ZERO_COPY) {
          // A pack past the tile or the input reads the last pack of both,
          // which is the input's: those values go nowhere. Counted from `place`
          // (the tile's packs are few), so a pack's clamp is one 32-bit min.
          const int64_t place = int64_t{offset} + int64_t{self} * slice + lo;
          const int64_t left =
              int64_t{inputs_buffer.size_m} * inputs_buffer.size_n - place;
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
                                static_cast<uint32_t>(inputs_buffer.size_n)}
                      : e / inputs_buffer.size_n;
              at = source + row * inputs_buffer.stride_m +
                   (e - row * inputs_buffer.size_n) * inputs_buffer.stride_n;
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
        {
          // The writers' parts summed across the lane groups, through the
          // block's shared memory: every thread gets its lane's sum.
          __shared__ V across[WORLD][kPacks][kLanes];
#pragma unroll
          for (int p = 0; p < kPacks; ++p)
            __builtin_memcpy(&across[tid / kLanes][p][tid % kLanes], got[0][p],
                             sizeof(V));
          __syncthreads();
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            float x[kPackElems];
            V v = across[0][p][tid % kLanes];
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r) {
              v = across[r][p][tid % kLanes];
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                x[j] = x[j] + static_cast<float>(
                                  reinterpret_cast<const DTYPE*>(&v)[j]);
            }
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              sum[0][p][j] = static_cast<DTYPE>(x[j]);
          }
          __syncthreads();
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
  recv_reduce_send_post<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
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
          bool ZERO_COPY, bool QUANTIZE_INT4>
DINLINE void recv_reduce_send_simple_pull(int size_m, int size_n,
                                          SimplePullBuffers& protocol_buffers,
                                          const InputsBuffer& inputs_buffer,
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
  const int share_me = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{self} * slice)));
  const int per_phase = protocol_buffers.inbox.size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    report_error(__FILE__, __LINE__);

  recv_reduce_send_wait<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
  // The reads that follow are of what the peers wrote before their posts
  // (ZERO_COPY: before the launch, so no acquire is needed).
  if constexpr (!ZERO_COPY) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  // The block's own regions (a chunk a slot): the read tiles', in the step's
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
  const int rows_a_chunk = protocol_buffers.inbox.size_m;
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
        (inputs_buffer.ptr_array == nullptr ||
         inputs_buffer.ptr_array_size != WORLD || inputs_buffer.stride_n != 1 ||
         inputs_buffer.size_n % kPackElems != 0 ||
         (CONTIGUOUS &&
          inputs_buffer.stride_m !=
              int64_t{inputs_buffer.size_n} * inputs_buffer.stride_n)))
      report_error(__FILE__, __LINE__);
    // Writer w's input, a writer a lane group.
    // Rank w's entry of the table, each lane its own: every entry is read as
    // a scalar and a lane keeps its rank's.
    uint64_t input_of_lane = 0;
#pragma unroll
    for (int entry = 0; entry < WORLD; ++entry) {
      const uint64_t address = reinterpret_cast<uint64_t>(
          ((InputsTable)inputs_buffer.ptr_array)[entry]);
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
  // The phase's tiles.
  if constexpr (QUANTIZE_INT4 && kInt4SumInRegisters<WORLD>) {
    // Each tile summed by one lane group, every rank's part of it in each
    // thread (a group a thread), summed in registers, quantized once and sent
    // to every rank: lane group q takes the phase's tiles q, q + WORLD, ..., so
    // no shared memory is needed and a sum is quantized once.
    const int q = tid / kLanes;
    const int in_phase = tiles;
    for (int k0 = 0; k0 < in_phase; k0 += WORLD) {
      const int k = k0 + q, tile = k;
      if (k >= in_phase) continue;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        report_error(__FILE__, __LINE__);
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_me = min(share_me, lo + kTileN);
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      const int read_me = max(end_me - lo, kInt4Group);
      uint32_t got[WORLD][1][kInt4GroupPacks][2];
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
          (got[i][0])[word][0] =
              TAIL && word > last_word ? kInt4ZeroWord : packed[word];
          (got[i][0])[word][1] = scale_bits;
        }
      }
      float sum[1][kInt4GroupPacks][kPackElems];
      {
        // EVERY WRITER'S GROUP DECODED AND SUMMED in float.
#pragma unroll
        for (int pack = 0; pack < kInt4GroupPacks; ++pack) {
#pragma unroll
          for (int e = 0; e < kPackElems; ++e) sum[0][pack][e] = 0.0f;
          int writer = 0;
          if constexpr (kBf16<DTYPE>) {
            // Two writers a trip: their values rounded to bf16 and added by
            // one dot product with ones.
            const bf16x2 ones = __builtin_bit_cast(bf16x2, 0x3f803f80u);
#pragma unroll
            for (; writer + 1 < WORLD; writer += 2) {
              float first[kPackElems], second[kPackElems];
              const uint32_t first_pack[2] = {got[writer][0][pack][0],
                                              got[writer][0][0][1]};
              dequantize(first_pack[0], first_pack[1], first);
              const uint32_t second_pack[2] = {got[writer + 1][0][pack][0],
                                               got[writer + 1][0][0][1]};
              dequantize(second_pack[0], second_pack[1], second);
#pragma unroll
              for (int e = 0; e < kPackElems; ++e)
                sum[0][pack][e] = __builtin_amdgcn_fdot2_f32_bf16(
                    __builtin_convertvector(f32x2{first[e], second[e]}, bf16x2),
                    ones, sum[0][pack][e], false);
#pragma unroll
              for (int e = 0; e < kPackElems; ++e)
                asm volatile("" ::"v"(sum[0][pack][e]));
            }
          }
#pragma unroll
          for (; writer < WORLD; ++writer) {
            float first[kPackElems];
            const uint32_t first_pack[2] = {got[writer][0][pack][0],
                                            got[writer][0][0][1]};
            dequantize(first_pack[0], first_pack[1], first);
#pragma unroll
            for (int e = 0; e < kPackElems; ++e)
              sum[0][pack][e] +=
                  static_cast<float>(static_cast<DTYPE>(first[e]));
#pragma unroll
            for (int e = 0; e < kPackElems; ++e)
              asm volatile("" ::"v"(sum[0][pack][e]));
          }
        }
      }
      // The group's range, its scale, then each pack's word.
      uint32_t extreme = 0;
#pragma unroll
      for (int g = 0; g < kInt4GroupPacks; ++g)
        extreme = max(extreme, quantization_extreme(sum[0][g]));
      const uint32_t scale_bits = quantization_scale(extreme);
      uint32_t payload[kInt4GroupPacks];
#pragma unroll
      for (int g = 0; g < kInt4GroupPacks; ++g)
        payload[g] = quantize(sum[0][g], scale_bits);
      // Stored once, at this rank's own slot (BROADCAST): every rank reads it
      // there.
      {
        // THE INT4 GROUP STORED, if the row has it: its words among the
        // row's values, its scale among the row's scales. TAIL: a last
        // group cut short stores its words alone.
        char* const group_region = output;
        const int64_t group_row = to_slot + int64_t{k} * stride_m;
        const int group_cols = max(end_me - lo, 0);
        const int group_at = tid % kLanes;
        if (group_at < (TAIL ? (group_cols + kInt4Group - 1) / kInt4Group
                             : group_cols / kInt4Group)) {
          uint8_t* const group_values =
              reinterpret_cast<uint8_t*>(group_region) + group_row / 2;
          uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
          uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
          asm volatile("" : "+v"(value_at));
          asm volatile("" : "+v"(scale_at));
          const int words_in = group_cols / (kInt4Group / kInt4GroupPacks) -
                               group_at * kInt4GroupPacks;
          if (!TAIL || words_in >= kInt4GroupPacks) {
            *(global_u32x4*)(group_values + value_at) =
                u32x4{payload[0], payload[1], payload[2], payload[3]};
          } else {
#pragma unroll
            for (int word = 0; word < kInt4GroupPacks; ++word)
              if (word < words_in)
                *(global_u32*)(group_values + value_at +
                               word * kInt4WordBytes) = payload[word];
          }
          *(global_f16*)(group_region + scales_offset +
                         group_row / kInt4Group * kInt4ScaleBytes + scale_at) =
              __builtin_bit_cast(__fp16, static_cast<uint16_t>(scale_bits));
        }
      }
    }
  } else {
    for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
        report_error(__FILE__, __LINE__);
      [[maybe_unused]] const int row = 0;
      const int lo = tile * kTileN;
      const int end_me = min(share_me, lo + kTileN);
      if constexpr (QUANTIZE_INT4) {
        // Writer w's part, every lane group's summed (reduce), quantized again.
        // A recv reads at least a group, past the end when the share is empty
        // here: those values go nowhere.
        uint32_t got[kInt4GroupPacks][2];
        {
          // THE INT4 GROUP READ from the inbox row: its words among the row's
          // values, its scale among the row's scales. A lane past the row's
          // groups reads the last; TAIL: a word past the row's end is zero.
          const char* const group_region = static_cast<const char*>(inbox);
          const int64_t group_row = from_slot + int64_t{k} * stride_m;
          const int group_cols = max(end_me - lo, kInt4Group);
          const int group_at =
              TAIL ? min(tid % kLanes,
                         (group_cols + kInt4Group - 1) / kInt4Group - 1)
                   : min(tid % kLanes, group_cols / kInt4Group - 1);
          uint32_t value_at = static_cast<uint32_t>(group_at) * 16;
          uint32_t scale_at = static_cast<uint32_t>(group_at) * kInt4ScaleBytes;
          asm volatile("" : "+v"(value_at));
          asm volatile("" : "+v"(scale_at));
          const int last_word = group_cols / (kInt4Group / kInt4GroupPacks) -
                                1 - group_at * kInt4GroupPacks;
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
            (got)[word][0] =
                TAIL && word > last_word ? kInt4ZeroWord : packed[word];
            (got)[word][1] = scale_bits;
          }
        }
        DTYPE parts[kInt4GroupPacks][kPackElems];
#pragma unroll
        for (int p = 0; p < kInt4GroupPacks; ++p)
          dequantize(got[p][0], got[p][1], parts[p]);
        float sum[1][kInt4GroupPacks][kPackElems];
        {
          // The writers' parts summed across the lane groups, through the
          // block's shared memory: every thread gets its lane's sum.
          __shared__ V across[WORLD][kInt4GroupPacks][kLanes];
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p)
            __builtin_memcpy(&across[tid / kLanes][p][tid % kLanes], parts[p],
                             sizeof(V));
          __syncthreads();
#pragma unroll
          for (int p = 0; p < kInt4GroupPacks; ++p) {
            float x[kPackElems];
            V v = across[0][p][tid % kLanes];
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r) {
              v = across[r][p][tid % kLanes];
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                x[j] = x[j] + static_cast<float>(
                                  reinterpret_cast<const DTYPE*>(&v)[j]);
            }
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              sum[0][p][j] = static_cast<float>(x[j]);
          }
          __syncthreads();
        }
        // The group's range, its scale, then each pack's word.
        uint32_t extreme = 0;
#pragma unroll
        for (int g = 0; g < kInt4GroupPacks; ++g)
          extreme = max(extreme, quantization_extreme(sum[0][g]));
        const uint32_t scale_bits = quantization_scale(extreme);
        uint32_t payload[kInt4GroupPacks];
#pragma unroll
        for (int g = 0; g < kInt4GroupPacks; ++g)
          payload[g] = quantize(sum[0][g], scale_bits);
        // Stored once, by the lanes whose w is this rank (BROADCAST).
        {
          // THE INT4 GROUP STORED, if the row has it: its words among the
          // row's values, its scale among the row's scales. TAIL: a last
          // group cut short stores its words alone.
          char* const group_region = output;
          const int64_t group_row = to_slot + int64_t{k} * stride_m;
          const int group_cols = w == self ? max(end_me - lo, 0) : 0;
          const int group_at = tid % kLanes;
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
            if (!TAIL || words_in >= kInt4GroupPacks) {
              *(global_u32x4*)(group_values + value_at) =
                  u32x4{payload[0], payload[1], payload[2], payload[3]};
            } else {
#pragma unroll
              for (int word = 0; word < kInt4GroupPacks; ++word)
                if (word < words_in)
                  *(global_u32*)(group_values + value_at +
                                 word * kInt4WordBytes) = payload[word];
            }
            *(global_f16*)(group_region + scales_offset +
                           group_row / kInt4Group * kInt4ScaleBytes +
                           scale_at) =
                __builtin_bit_cast(__fp16, static_cast<uint16_t>(scale_bits));
          }
        }
      } else {
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        DTYPE got[1][kPacks][kPackElems];
        if constexpr (ZERO_COPY) {
          // A pack past the tile or the input reads the last pack of both,
          // which is the input's: those values go nowhere. Counted from `place`
          // (the tile's packs are few), so a pack's clamp is one 32-bit min.
          const int64_t place = int64_t{offset} + int64_t{self} * slice + lo;
          const int64_t left =
              int64_t{inputs_buffer.size_m} * inputs_buffer.size_n - place;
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
                                static_cast<uint32_t>(inputs_buffer.size_n)}
                      : e / inputs_buffer.size_n;
              at = source + row * inputs_buffer.stride_m +
                   (e - row * inputs_buffer.size_n) * inputs_buffer.stride_n;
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
        {
          // The writers' parts summed across the lane groups, through the
          // block's shared memory: every thread gets its lane's sum.
          __shared__ V across[WORLD][kPacks][kLanes];
#pragma unroll
          for (int p = 0; p < kPacks; ++p)
            __builtin_memcpy(&across[tid / kLanes][p][tid % kLanes], got[0][p],
                             sizeof(V));
          __syncthreads();
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            float x[kPackElems];
            V v = across[0][p][tid % kLanes];
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              x[j] = static_cast<float>(reinterpret_cast<const DTYPE*>(&v)[j]);
#pragma unroll
            for (int r = 1; r < WORLD; ++r) {
              v = across[r][p][tid % kLanes];
#pragma unroll
              for (int j = 0; j < kPackElems; ++j)
                x[j] = x[j] + static_cast<float>(
                                  reinterpret_cast<const DTYPE*>(&v)[j]);
            }
#pragma unroll
            for (int j = 0; j < kPackElems; ++j)
              sum[0][p][j] = static_cast<DTYPE>(x[j]);
          }
          __syncthreads();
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
  recv_reduce_send_post<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE>(protocol_buffers);
}

// A Lamport two-shot recv_reduce_send: every rank's copy of this rank's part
// in this rank's inbox, at the block's own row, in the bank of the tile's
// step (the next after the one the block's last tile left, STEPS, written
// back once the tile is read), each pack polled until no element is the
// sentinel, then re-armed; the copies summed in float, in rank order, rounded
// once; and the sum to every rank in the bank of the step after. The data is
// the signal: there is no wait and nothing is posted.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_send_lamport(int size_m, int size_n,
                                      LamportBuffers& protocol_buffers,
                                      int offset, int count) {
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
  (void)size_m;
  (void)size_n;
  (void)offset;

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

  // Summed in float, in rank order, rounded once.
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
  // The sum to every rank, at this rank's slot of its inbox, at the block's
  // own row, in the bank of the next step: the all-gather's tile. Each pack
  // goes whole, a sentinel element made 0x7fff.
  const int64_t self_slot_bytes =
      int64_t{self} * stride_slot * int64_t{sizeof(DTYPE)};
  uint32_t sent_flags[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
    sent_flags[i] = flags[i] == kLastStep ? 3u : flags[i] + 1u;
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
                       self_slot_bytes;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      if (!(kRows == 1 && kThreadsM == 1) && row_in >= clip_m) continue;
      const int row =
          row_in + static_cast<int>(sent_flags[i] % kLamportBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (row >= inbox_m || sent_flags[i] == 0))
        report_error(__FILE__, __LINE__);
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        uint16_t h[kHalves];
        __builtin_memcpy(h, sum[i][p], sizeof(h));
#pragma unroll
        for (int e = 0; e < kHalves; ++e)
          if (h[e] == kLamportEmpty) h[e] = 0x7fff;
        W w;
        __builtin_memcpy(&w, h, sizeof(w));
        uint32_t to = static_cast<uint32_t>(row) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(to));
        __builtin_nontemporal_store(
            w, (__attribute__((address_space(1))) W*)(slot + to));
      }
    }
  }
}

// A two-shot's recv_reduce_send, a phase of it: the phase's wait, then the
// block's tiles first, first + grid, ... of this rank's slice (tiles of
// them, a slice `slice` elements of the size_m x size_n input), every rank's
// part of each read, summed and the sum sent to every rank, by PROTOCOL's
// leaf, then the phase posted once. The wait advances the step.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
DINLINE void recv_reduce_send(int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers,
                              const InputsBuffer& inputs_buffer, int offset,
                              int count) {
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && protocol_buffers.protocol != PROTOCOL)
    report_error(__FILE__, __LINE__);
  static_assert(!ZERO_COPY || PROTOCOL == Protocol::simple_push ||
                    PROTOCOL == Protocol::simple_pull,
                "ZERO_COPY is a Simple protocol's");
  static_assert(!ZERO_COPY || !QUANTIZE_INT4,
                "a ZERO_COPY tile is read as written: exact");
  // A Lamport phase moves whole packs of a strided or contiguous tensor.
  static_assert(PROTOCOL != Protocol::lamport || !TAIL,
                "a Lamport two-shot has no tail");
  if constexpr (PROTOCOL == Protocol::lamport)
    recv_reduce_send_lamport<QUANTIZE_INT4, DTYPE, WORLD, 1, TILE_N, BLOCK_X,
                             BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        size_m, size_n, protocol_buffers.lamport, offset, count);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    recv_reduce_send_simple_push<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                 WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                                 ZERO_COPY, QUANTIZE_INT4>(
        size_m, size_n, protocol_buffers.simple_push, inputs_buffer, offset,
        count);
  else if constexpr (PROTOCOL == Protocol::simple_pull)
    recv_reduce_send_simple_pull<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
                                 WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                                 ZERO_COPY, QUANTIZE_INT4>(
        size_m, size_n, protocol_buffers.simple_pull, inputs_buffer, offset,
        count);
  else
    static_assert(false, "a protocol with no recv_reduce_send");
}

}  // namespace hip_custom_communicator::kernels::primitives
