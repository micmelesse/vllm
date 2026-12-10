#pragma once

// add_rms_norm's last step of the two-shot: part w of the range's sums
// from peer w, stored; then for each row that ends in the range the residual
// added, the row's norm, the output written.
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

namespace internal::recv_add_rms_norm_copy {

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

// INT4 decode, this file's own: a word of 8 values and its group's fp16 scale
// to a pack.
template <typename U, int P>
DINLINE void dequantize(const uint32_t (&encoded)[2], U (&output)[P]) {
  const uint32_t word = encoded[0];
  const float scale = static_cast<float>(
      __builtin_bit_cast(__fp16, static_cast<uint16_t>(encoded[1])));
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      ((encoded[1] >> 16) != 0 || !__builtin_isfinite(scale)))
    report_error(__FILE__, __LINE__);
  static_assert(P == 8, "a word is 8 values");
  static_assert(std::is_same_v<U, float> || sizeof(U) == 2,
                "fp32 terms or a 16-bit dtype");
  const float scale16 = scale * 0.0625f;

  const float bias = scale * -(1024.0f - kInt4Lowest);
  const float bias16 = scale * -(64.0f - kInt4Lowest);
  float term[P];
  uint32_t p0, p1, p2, p3;
  // 0x6400 is 1024 in fp16. OR-ing a nibble into it gives 1024 + q exactly.
  asm volatile(
      "v_and_or_b32 %[p0], %[w], %[m0], %[magic]\n\t"
      "v_and_or_b32 %[p1], %[w], %[m1], %[magic]\n\t"
      "v_lshrrev_b32 %[p2], 8, %[w]\n\t"
      "v_and_or_b32 %[p3], %[p2], %[m1], %[magic]\n\t"
      "v_and_or_b32 %[p2], %[p2], %[m0], %[magic]\n\t"
      "v_fma_mix_f32 %[t0], %[p0], %[s], %[b] op_sel_hi:[1,0,0]\n\t"
      "v_fma_mix_f32 %[t1], %[p0], %[s], %[b] op_sel:[1,0,0] "
      "op_sel_hi:[1,0,0]\n\t"
      "v_fma_mix_f32 %[t2], %[p1], %[s16], %[b16] op_sel_hi:[1,0,0]\n\t"
      "v_fma_mix_f32 %[t3], %[p1], %[s16], %[b16] op_sel:[1,0,0] "
      "op_sel_hi:[1,0,0]\n\t"
      "v_fma_mix_f32 %[t4], %[p2], %[s], %[b] op_sel_hi:[1,0,0]\n\t"
      "v_fma_mix_f32 %[t5], %[p2], %[s], %[b] op_sel:[1,0,0] "
      "op_sel_hi:[1,0,0]\n\t"
      "v_fma_mix_f32 %[t6], %[p3], %[s16], %[b16] op_sel_hi:[1,0,0]\n\t"
      "v_fma_mix_f32 %[t7], %[p3], %[s16], %[b16] op_sel:[1,0,0] "
      "op_sel_hi:[1,0,0]"
      : [p0] "=&v"(p0), [p1] "=&v"(p1), [p2] "=&v"(p2), [p3] "=&v"(p3),
        [t0] "=&v"(term[0]), [t1] "=&v"(term[1]), [t2] "=&v"(term[2]),
        [t3] "=&v"(term[3]), [t4] "=&v"(term[4]), [t5] "=&v"(term[5]),
        [t6] "=&v"(term[6]), [t7] "=&v"(term[7])
      : [w] "v"(word), [m0] "s"(0x000F000Fu), [m1] "s"(0x00F000F0u),
        [magic] "v"(0x64006400u), [s] "v"(scale), [b] "v"(bias),
        [s16] "v"(scale16), [b16] "v"(bias16));
  if constexpr (std::is_same_v<U, float>) {
#pragma unroll
    for (int j = 0; j < P; ++j) output[j] = term[j];
  } else {
    u32x4 packed;
#pragma unroll
    for (int w = 0; w < P / 2; ++w) {
      const float a = term[2 * w], b = term[2 * w + 1];
      if constexpr (kBf16<U>)
        packed[w] = __builtin_bit_cast(
            uint32_t, __builtin_convertvector(f32x2{a, b}, bf16x2));
      else
        packed[w] = static_cast<uint32_t>(
                        __builtin_bit_cast(uint16_t, static_cast<U>(a))) |
                    static_cast<uint32_t>(
                        __builtin_bit_cast(uint16_t, static_cast<U>(b)))
                        << 16;
    }
    __builtin_memcpy(output, &packed, sizeof(packed));
  }
}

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

// A simple_push two-shot recv (the all-gather's): the phase's wait, then
// each of the phase's tiles of slice w, read from this rank's inbox at writer
// w's slot, at the rows of the block's k-th tile of the phase, in the step's
// bank, and stored into the output at slice w's place. A lane group a writer,
// w.
template <bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED, typename DTYPE,
          int WORLD, int TILE_N, int ROW_TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool QUANTIZE_INT4>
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
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int per_phase = protocol_buffers.inbox_size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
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
  // This rank's own inbox: its address is scalar.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : ((InboxTable)protocol_buffers
                     .inbox_ptr_array)[__builtin_amdgcn_readfirstlane(self)]) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  const int64_t slot = int64_t{w} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4 ? (((int64_t{protocol_buffers.inbox_size_slot} *
                         protocol_buffers.inbox_size_m) *
                            (protocol_buffers.inbox_size_n) / 2 +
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
      for (int p = 0; p < kInt4GroupPacks; ++p) dequantize(words[p], out[0][p]);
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
  constexpr int kRowPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kRowPacks =
      (ROW_TILE_N + kRowPackElems * BLOCK_X - 1) / (kRowPackElems * BLOCK_X);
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
  (void)residual_stride_n;
  (void)weight_stride_n;
  (void)residual_output_stride_n;
}

// A simple_pull two-shot recv (the all-gather's): the phase's wait, then
// each of the phase's tiles of slice w, read from writer w's own inbox at its
// own slot (the sum it sent every rank, BROADCAST: stored once), at the rows
// of the block's k-th tile of the phase, in the step's bank, and stored into
// the output at slice w's place. A lane group a writer, w.
template <bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED, typename DTYPE,
          int WORLD, int TILE_N, int ROW_TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS, bool TAIL,
          bool QUANTIZE_INT4>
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
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    report_error(__FILE__, __LINE__);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = (self + tid / kLanes) % WORLD;
  // A rank's share of the slices is slice long, the last one cut at the end.
  const int64_t total = count;
  const int share_w = static_cast<int>(
      max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
  const int per_phase = protocol_buffers.inbox_size_m;
  // The part's pieces: kTileN elements a trip, each an inbox row.
  const int tiles = (slice + kTileN - 1) / kTileN;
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

  // Writer w's inbox: one for the wave, its address scalar, or one a lane.
  const int first_rank = __builtin_amdgcn_readfirstlane(w);

  // The tiles' rows, the block's own region (REGIONS) in the step's bank
  // (the wait's).
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(protocol_buffers.step % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  // Rank w's entry of the table, each lane its own: every entry is read as
  // a scalar and a lane keeps its rank's.
  uint64_t inbox_of_lane = 0;
#pragma unroll
  for (int entry = 0; entry < WORLD; ++entry) {
    const uint64_t address = reinterpret_cast<uint64_t>(
        ((InboxTable)protocol_buffers.inbox_ptr_array)[entry]);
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
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
          : __builtin_amdgcn_ballot_w64(w != first_rank) == 0
              ? ((InboxTable)protocol_buffers
                     .inbox_ptr_array)[__builtin_amdgcn_readfirstlane(
                    first_rank)]
              : reinterpret_cast<char*>(
                    (char*)reinterpret_cast<__attribute__((
                        address_space(1))) char*>(inbox_of_lane))) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  const int64_t slot = int64_t{w} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4 ? (((int64_t{protocol_buffers.inbox_size_slot} *
                         protocol_buffers.inbox_size_m) *
                            (protocol_buffers.inbox_size_n) / 2 +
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
      for (int p = 0; p < kInt4GroupPacks; ++p) dequantize(words[p], out[0][p]);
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
  constexpr int kRowPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kRowPacks =
      (ROW_TILE_N + kRowPackElems * BLOCK_X - 1) / (kRowPackElems * BLOCK_X);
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
  (void)residual_stride_n;
  (void)weight_stride_n;
  (void)residual_output_stride_n;
}

}  // namespace internal::recv_add_rms_norm_copy

// TILE_N: the elements a group of threads moves a trip (a piece of a part).
// ROW_TILE_N: the elements of a row the block's registers hold, the op's
// step's span.
template <Protocol PROTOCOL, bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_N,
          int ROW_TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL>
DINLINE void recv_add_rms_norm_copy(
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
    internal::recv_add_rms_norm_copy::simple_push<
        RESIDUAL, WEIGHT_DTYPE, CHUNKED, DTYPE, WORLD, TILE_N, ROW_TILE_N,
        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
        QUANTIZE_INT4>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, residual_output_ptr, residual_output_stride_m,
        residual_output_stride_n, eps, protocol_buffers, offset, count);
  else
    internal::recv_add_rms_norm_copy::simple_pull<
        RESIDUAL, WEIGHT_DTYPE, CHUNKED, DTYPE, WORLD, TILE_N, ROW_TILE_N,
        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
        QUANTIZE_INT4>(
        output_ptr, output_stride_m, output_stride_n, size_m, size_n,
        residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
        weight_stride_n, residual_output_ptr, residual_output_stride_m,
        residual_output_stride_n, eps, protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
