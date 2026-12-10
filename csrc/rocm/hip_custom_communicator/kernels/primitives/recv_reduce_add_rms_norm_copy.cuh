#pragma once

// add_rms_norm's last step of the one-shot: every peer's copy of the range
// in, summed; the residual added, the row's norm, the output written.
// A communication primitive with the op's step inside it (comms, comp,
// comms): the step is this file's own code, shared with no other file.
// One function a protocol (namespace internal); the public function only picks
// the protocol's.

#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator {

namespace internal::recv_reduce_add_rms_norm_copy {

// A checked build's failed check reported: one line saying where (the file
// and line of the check, the block and thread), from the wave's first active
// lane, then the wave ends. A trap halts the GPU on some machines (a hang that
// says nothing); this way the launch finishes, a peer waiting on this rank
// gives up, and the results the wave did not write fail the caller's test.
[[noreturn]] inline __device__ __attribute__((noinline)) void report_error(
    const char* file, int line) {
  const uint64_t active = __builtin_amdgcn_read_exec();
  const uint32_t lane =
      __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
  if (lane == static_cast<uint32_t>(__builtin_ctzll(active)))
    printf(
        "hip_custom_communicator check failed: %s:%d block %u thread (%u, "
        "%u)\n",
        file, line, blockIdx.x, threadIdx.x, threadIdx.y);
  __builtin_amdgcn_endpgm();
}

// AN INT4 PAYLOAD IN AN INBOX REGION: a chunk's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// THE OP'S STEP ON A ROW, all of it here: the residual added and written, the
// row's norm, the output written. The norm needs the whole row's sum of
// squares before any element is scaled, so the step is two passes over the
// row, a span a trip (a span: as many packs as the block's registers hold),
// with the block's sum between them.
// STORED: the row's sums are in the output (its pieces were stored as they
// arrived) and are read from there; else every thread holds its packs of the
// whole row in `sums`. CHUNKED: the row is more spans than one, so the second
// pass reads each span again; else what the first pass read is still held.
template <bool STORED, bool CHUNKED, bool RESIDUAL, typename DTYPE,
          typename WEIGHT_DTYPE, int TILE_N, int BLOCK_X, int WAVE_SIZE,
          int PACK_BYTES>
DINLINE void add_rms_norm(int row, const DTYPE* sums, DTYPE* output_ptr,
                          int64_t output_stride_m, int size_n,
                          const DTYPE* residual_ptr, int64_t residual_stride_m,
                          const WEIGHT_DTYPE* weight_ptr,
                          DTYPE* residual_output_ptr,
                          int64_t residual_output_stride_m, float eps) {
  static_assert(STORED || !CHUNKED, "a row in registers is one span");
  static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
  constexpr int P = traits<DTYPE, PACK_BYTES>::N;
  constexpr int K = (TILE_N + P * BLOCK_X - 1) / (P * BLOCK_X);
  constexpr int kSpan = K * P * BLOCK_X;
  const int lane = static_cast<int>(threadIdx.x) % BLOCK_X;
  const int spans_end = CHUNKED ? size_n : 1;
  DTYPE x[1][K][P];
  [[maybe_unused]] DTYPE res[1][K][P];

  // PASS 1: the row's sum of squares, this thread's part of it.
  float total = 0.0f;
  for (int c = 0; c < spans_end; c += kSpan) {
    if constexpr (STORED) {
      // This thread's packs of the span, from the output.
      {
        using Pack = vec<DTYPE, P>;
        const Pack* const from = reinterpret_cast<const Pack*>(output_ptr);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int n = c / P + lane + k * BLOCK_X;
          const int pack = n < size_n / P ? n : size_n / P - 1;
          int64_t at = int64_t{row} * (output_stride_m / P) + pack;
          asm volatile("" : "+v"(at));
          Pack v;
          if constexpr (sizeof(Pack) == 16) {
            const u32x4 raw = *(const global_u32x4*)(from + at);
            __builtin_memcpy(&v, &raw, 16);
          } else {
            v = from[at];
          }
          __builtin_memcpy(x[0][k], &v, sizeof(v));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      }
    } else {
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j) x[0][k][j] = sums[k * P + j];
    }
    if constexpr (RESIDUAL) {
      // ...and of the residual.
      {
        using Pack = vec<DTYPE, P>;
        const Pack* const from = reinterpret_cast<const Pack*>(residual_ptr);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int n = c / P + lane + k * BLOCK_X;
          const int pack = n < size_n / P ? n : size_n / P - 1;
          int64_t at = int64_t{row} * (residual_stride_m / P) + pack;
          asm volatile("" : "+v"(at));
          Pack v;
          if constexpr (sizeof(Pack) == 16) {
            const u32x4 raw = *(const global_u32x4*)(from + at);
            __builtin_memcpy(&v, &raw, 16);
          } else {
            v = from[at];
          }
          __builtin_memcpy(res[0][k], &v, sizeof(v));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float squares = 0.0f;
#pragma unroll
      for (int j = 0; j < P; ++j) {
        float v = static_cast<float>(x[0][k][j]);
        if constexpr (RESIDUAL) v += static_cast<float>(res[0][k][j]);
        squares = fmaf(v, v, squares);
      }
      // A pack past the row is selected out of the sum.
      const int pack = c / P + lane + k * BLOCK_X;
      total += pack < size_n / P ? squares : 0.0f;
    }
  }

  // THE BLOCK'S SUM: within each wave (lane to lane, then the wave's last
  // lane holds it), then across the waves through the block's shared memory.
  constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
  __shared__ float partial[kSumWaves];
  total = __builtin_bit_cast(
              float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                              0xb1, 0xf, 0xf, false)) +
          total;
  total = __builtin_bit_cast(
              float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                              0x4e, 0xf, 0xf, false)) +
          total;
  total = __builtin_bit_cast(
              float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                              0x141, 0xf, 0xf, false)) +
          total;
  total = __builtin_bit_cast(
              float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, total),
                                              0x140, 0xf, 0xf, false)) +
          total;
  total = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                        0, __builtin_bit_cast(int, total),
                                        0x142, 0xa, 0xf, false)) +
          total;
  total = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                                        0, __builtin_bit_cast(int, total),
                                        0x143, 0xc, 0xf, false)) +
          total;
  total = __builtin_bit_cast(
      float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, total), 63));
  if (threadIdx.x % WAVE_SIZE == 0) partial[threadIdx.x / WAVE_SIZE] = total;
  __syncthreads();
  total = partial[0];
#pragma unroll
  for (int wave = 1; wave < kSumWaves; ++wave) total = total + partial[wave];
  __syncthreads();

  // PASS 2: the row scaled by its inverse RMS, rounded to the weight's type as
  // the model's own norm rounds it, times the weight; the residual sum and the
  // output written.
  const float scale = rsqrtf(total * (1.0f / static_cast<float>(size_n)) + eps);
  for (int c = 0; c < spans_end; c += kSpan) {
    if constexpr (CHUNKED) {
      // This thread's packs of the span again, from the output...
      {
        using Pack = vec<DTYPE, P>;
        const Pack* const from = reinterpret_cast<const Pack*>(output_ptr);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int n = c / P + lane + k * BLOCK_X;
          const int pack = n < size_n / P ? n : size_n / P - 1;
          int64_t at = int64_t{row} * (output_stride_m / P) + pack;
          asm volatile("" : "+v"(at));
          Pack v;
          if constexpr (sizeof(Pack) == 16) {
            const u32x4 raw = *(const global_u32x4*)(from + at);
            __builtin_memcpy(&v, &raw, 16);
          } else {
            v = from[at];
          }
          __builtin_memcpy(x[0][k], &v, sizeof(v));
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (RESIDUAL) {
        // ...and of the residual.
        {
          using Pack = vec<DTYPE, P>;
          const Pack* const from = reinterpret_cast<const Pack*>(residual_ptr);
#pragma unroll
          for (int k = 0; k < K; ++k) {
            const int n = c / P + lane + k * BLOCK_X;
            const int pack = n < size_n / P ? n : size_n / P - 1;
            int64_t at = int64_t{row} * (residual_stride_m / P) + pack;
            asm volatile("" : "+v"(at));
            Pack v;
            if constexpr (sizeof(Pack) == 16) {
              const u32x4 raw = *(const global_u32x4*)(from + at);
              __builtin_memcpy(&v, &raw, 16);
            } else {
              v = from[at];
            }
            __builtin_memcpy(res[0][k], &v, sizeof(v));
          }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
    // The weight's packs of the span.
    WEIGHT_DTYPE weight[1][K][P];
    {
      using Pack = vec<WEIGHT_DTYPE, P>;
      const Pack* const from = reinterpret_cast<const Pack*>(weight_ptr);
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int n = c / P + lane + k * BLOCK_X;
        const int pack = n < size_n / P ? n : size_n / P - 1;
        int64_t at = pack;
        asm volatile("" : "+v"(at));
        Pack v;
        if constexpr (sizeof(Pack) == 16) {
          const u32x4 raw = *(const global_u32x4*)(from + at);
          __builtin_memcpy(&v, &raw, 16);
        } else {
          v = from[at];
        }
        __builtin_memcpy(weight[0][k], &v, sizeof(v));
      }
      asm volatile("" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
    [[maybe_unused]] DTYPE added[1][K][P];
    DTYPE normed[1][K][P];
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j) {
        float v = static_cast<float>(x[0][k][j]);
        if constexpr (RESIDUAL) {
          v += static_cast<float>(res[0][k][j]);
          added[0][k][j] = static_cast<DTYPE>(v);
        }
        float y = static_cast<float>(static_cast<WEIGHT_DTYPE>(v * scale));
        y *= static_cast<float>(weight[0][k][j]);
        normed[0][k][j] = static_cast<DTYPE>(static_cast<WEIGHT_DTYPE>(y));
      }
    if constexpr (RESIDUAL) {
      // The residual sum written; a pack past the row is not.
      {
        using Pack = vec<DTYPE, P>;
        Pack* const to_row = reinterpret_cast<Pack*>(residual_output_ptr) +
                             int64_t{row} * (residual_output_stride_m / P);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int n = c / P + lane + k * BLOCK_X;
          if (n >= size_n / P) continue;
          uint32_t byte = static_cast<uint32_t>(n) * uint32_t{sizeof(Pack)};
          asm volatile("" : "+v"(byte));
          Pack* const to =
              reinterpret_cast<Pack*>(reinterpret_cast<char*>(to_row) + byte);
          Pack v;
          __builtin_memcpy(&v, added[0][k], sizeof(v));
          if constexpr (sizeof(Pack) == 16) {
            u32x4 raw;
            __builtin_memcpy(&raw, &v, 16);
            *(global_u32x4*)(to) = raw;
          } else {
            *to = v;
          }
        }
      }
    }
    // The output written; a pack past the row is not.
    {
      using Pack = vec<DTYPE, P>;
      Pack* const to_row = reinterpret_cast<Pack*>(output_ptr) +
                           int64_t{row} * (output_stride_m / P);
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int n = c / P + lane + k * BLOCK_X;
        if (n >= size_n / P) continue;
        uint32_t byte = static_cast<uint32_t>(n) * uint32_t{sizeof(Pack)};
        asm volatile("" : "+v"(byte));
        Pack* const to =
            reinterpret_cast<Pack*>(reinterpret_cast<char*>(to_row) + byte);
        Pack v;
        __builtin_memcpy(&v, normed[0][k], sizeof(v));
        if constexpr (sizeof(Pack) == 16) {
          u32x4 raw;
          __builtin_memcpy(&raw, &v, 16);
          *(global_u32x4*)(to) = raw;
        } else {
          *to = v;
        }
      }
    }
  }
  if constexpr (STORED) (void)sums;
}

// A simple_push one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in this rank's inbox at the writer's
// slot, at the row of the block's k-th tile of the phase, in the step's bank;
// summed in float, in rank order, rounded once, and stored into the output.
// Nothing is posted (the next phase's send_all posts).
template <bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int ROW_TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES>
DINLINE void simple_push(DTYPE* output_ptr, int64_t output_stride_m,
                         int64_t output_stride_n, int size_m, int size_n,
                         const DTYPE* residual_ptr, int64_t residual_stride_m,
                         int64_t residual_stride_n,
                         const WEIGHT_DTYPE* weight_ptr,
                         int64_t weight_stride_n, DTYPE* residual_output_ptr,
                         int64_t residual_output_stride_m,
                         int64_t residual_output_stride_n, float eps,
                         ProtocolBuffers& protocol_buffers, int offset,
                         int count) {
  static_assert(ROW_TILE_N == TILE_N, "the one-shot's piece is the row's span");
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
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    report_error(__FILE__, __LINE__);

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
    report_error(__FILE__, __LINE__);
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
      report_error(__FILE__, __LINE__);
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        ((CountersTable)protocol_buffers
             .counters_ptr_array)[__builtin_amdgcn_readfirstlane(self)] +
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
              : ((InboxTable)protocol_buffers
                     .inbox_ptr_array)[__builtin_amdgcn_readfirstlane(self)]) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      report_error(__FILE__, __LINE__);
    const int cols = min(kTileN, count - tile * kTileN);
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
    if constexpr (!CHUNKED) {
      // The range is one whole row, one piece: every thread holds its packs
      // of it, and the op's step is taken there.
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (tiles != 1 || count != size_n || offset % size_n != 0))
        report_error(__FILE__, __LINE__);
      add_rms_norm<false, false, RESIDUAL, DTYPE, WEIGHT_DTYPE, ROW_TILE_N,
                   BLOCK_X, WAVE_SIZE, PACK_BYTES>(
          offset / size_n, &sum[0][0][0], output_ptr, output_stride_m, size_n,
          residual_ptr, residual_stride_m, weight_ptr, residual_output_ptr,
          residual_output_stride_m, eps);
    } else {
      // This thread's packs of the piece, written where the range lies in the
      // tensor, row-major; a pack past the range's end is not written.
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
        const int n = tile * kTileN / kPackElems +
                      static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
        if (n >= count / kPackElems) continue;
        const int64_t e = int64_t{offset} + int64_t{n} * kPackElems;
        DTYPE* at = output_ptr + e * output_stride_n;
        if (output_stride_m != int64_t{size_n} * output_stride_n) {
          const int64_t row = e / size_n;
          at = output_ptr + row * output_stride_m +
               (e - row * size_n) * output_stride_n;
        }
        Raw raw;
        __builtin_memcpy(&raw, sum[0][p], sizeof(raw));
        *(__attribute__((address_space(1))) Raw*)(at) = raw;
      }
    }
  }
  if constexpr (CHUNKED) {
    constexpr int kRowPacks = kPacks;
    (void)kRowPacks;
    // The rows that end in this range have all their sums in the output (each
    // piece stored by its threads): the op's step on each, from there.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    for (int row = offset / size_n; row < (offset + count) / size_n; ++row)
      add_rms_norm<true, CHUNKED, RESIDUAL, DTYPE, WEIGHT_DTYPE, ROW_TILE_N,
                   BLOCK_X, WAVE_SIZE, PACK_BYTES>(
          row, nullptr, output_ptr, output_stride_m, size_n, residual_ptr,
          residual_stride_m, weight_ptr, residual_output_ptr,
          residual_output_stride_m, eps);
  }
  (void)residual_stride_n;
  (void)weight_stride_n;
  (void)residual_output_stride_n;
}

// A simple_pull one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in its writer's own inbox at this
// rank's slot, at the row of the block's k-th tile of the phase, in the step's
// bank; summed in float, in rank order, rounded once, and stored into the
// output. Nothing is posted (the next phase's send_all posts).
template <bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int ROW_TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES>
DINLINE void simple_pull(DTYPE* output_ptr, int64_t output_stride_m,
                         int64_t output_stride_n, int size_m, int size_n,
                         const DTYPE* residual_ptr, int64_t residual_stride_m,
                         int64_t residual_stride_n,
                         const WEIGHT_DTYPE* weight_ptr,
                         int64_t weight_stride_n, DTYPE* residual_output_ptr,
                         int64_t residual_output_stride_m,
                         int64_t residual_output_stride_n, float eps,
                         ProtocolBuffers& protocol_buffers, int offset,
                         int count) {
  static_assert(ROW_TILE_N == TILE_N, "the one-shot's piece is the row's span");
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
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    report_error(__FILE__, __LINE__);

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
    report_error(__FILE__, __LINE__);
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
      report_error(__FILE__, __LINE__);
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        ((CountersTable)protocol_buffers
             .counters_ptr_array)[__builtin_amdgcn_readfirstlane(self)] +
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
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      report_error(__FILE__, __LINE__);
    const int cols = min(kTileN, count - tile * kTileN);
    DTYPE copies[WORLD][1][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < WORLD; ++c) {
      // Writer c's copy, in its own inbox, at this rank's slot.
      const char* const from =
          ((InboxTable)protocol_buffers
               .inbox_ptr_array)[__builtin_amdgcn_readfirstlane(c)] +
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
    if constexpr (!CHUNKED) {
      // The range is one whole row, one piece: every thread holds its packs
      // of it, and the op's step is taken there.
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (tiles != 1 || count != size_n || offset % size_n != 0))
        report_error(__FILE__, __LINE__);
      add_rms_norm<false, false, RESIDUAL, DTYPE, WEIGHT_DTYPE, ROW_TILE_N,
                   BLOCK_X, WAVE_SIZE, PACK_BYTES>(
          offset / size_n, &sum[0][0][0], output_ptr, output_stride_m, size_n,
          residual_ptr, residual_stride_m, weight_ptr, residual_output_ptr,
          residual_output_stride_m, eps);
    } else {
      // This thread's packs of the piece, written where the range lies in the
      // tensor, row-major; a pack past the range's end is not written.
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
        const int n = tile * kTileN / kPackElems +
                      static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
        if (n >= count / kPackElems) continue;
        const int64_t e = int64_t{offset} + int64_t{n} * kPackElems;
        DTYPE* at = output_ptr + e * output_stride_n;
        if (output_stride_m != int64_t{size_n} * output_stride_n) {
          const int64_t row = e / size_n;
          at = output_ptr + row * output_stride_m +
               (e - row * size_n) * output_stride_n;
        }
        Raw raw;
        __builtin_memcpy(&raw, sum[0][p], sizeof(raw));
        *(__attribute__((address_space(1))) Raw*)(at) = raw;
      }
    }
  }
  if constexpr (CHUNKED) {
    constexpr int kRowPacks = kPacks;
    (void)kRowPacks;
    // The rows that end in this range have all their sums in the output (each
    // piece stored by its threads): the op's step on each, from there.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    for (int row = offset / size_n; row < (offset + count) / size_n; ++row)
      add_rms_norm<true, CHUNKED, RESIDUAL, DTYPE, WEIGHT_DTYPE, ROW_TILE_N,
                   BLOCK_X, WAVE_SIZE, PACK_BYTES>(
          row, nullptr, output_ptr, output_stride_m, size_n, residual_ptr,
          residual_stride_m, weight_ptr, residual_output_ptr,
          residual_output_stride_m, eps);
  }
  (void)residual_stride_n;
  (void)weight_stride_n;
  (void)residual_output_stride_n;
}

}  // namespace internal::recv_reduce_add_rms_norm_copy

template <Protocol PROTOCOL, bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_add_rms_norm_copy(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, float eps,
    ProtocolBuffers& protocol_buffers, int offset, int count) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the fused add_rms_norm is simple_push's or simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_reduce_add_rms_norm_copy::simple_push<
        RESIDUAL, WEIGHT_DTYPE, CHUNKED, QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
        TILE_N, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, residual_output_ptr, residual_output_stride_m,
        residual_output_stride_n, eps, protocol_buffers, offset, count);
  else
    internal::recv_reduce_add_rms_norm_copy::simple_pull<
        RESIDUAL, WEIGHT_DTYPE, CHUNKED, QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
        TILE_N, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, residual_output_ptr, residual_output_stride_m,
        residual_output_stride_n, eps, protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
