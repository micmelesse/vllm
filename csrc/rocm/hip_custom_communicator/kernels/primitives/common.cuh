#pragma once

// THE FUNCTIONS THE PRIMITIVES SHARE, and the only ones: a checked build's
// failed check reported, and the INT4 encode and decode. Everything else a
// primitive needs is in its own file.

#include "constants.cuh"
#include "types.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::primitives::common {

using namespace types;
using namespace constants;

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

// THE RANK A ROW OF THREADS DEALS WITH, its c-th: with one row every rank in
// turn, a constant; with BLOCK_Y rows the row's own WORLD / BLOCK_Y, the
// SIMD thread's scalar.
template <int WORLD, int BLOCK_Y>
DINLINE int lamport_row_rank(int c) {
  if constexpr (BLOCK_Y == 1) return c;
  return __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)) *
             (WORLD / BLOCK_Y) +
         c;
}

// A rank's inbox, chosen among the addresses the buffers carry by value: a
// chain of selects in scalar registers, no load and no array in memory.
template <int WORLD>
DINLINE char* lamport_inbox(const LamportBuffers& protocol_buffers, int rank) {
  if (__builtin_constant_p(rank)) return protocol_buffers.inbox.ptrs[rank];
  char* inbox = protocol_buffers.inbox.ptrs[0];
#pragma unroll
  for (int r = 1; r < WORLD; ++r)
    inbox = rank == r ? protocol_buffers.inbox.ptrs[r] : inbox;
  return inbox;
}

// LAMPORT'S STEP OF A BLOCK (STEPS), once a launch: the block's first thread
// reads it and every thread takes it from shared memory; the leaves after the
// first have it in the buffers. A step read by every SIMD thread at system
// scope held each one's first loads behind it. The steps are this rank's own
// memory, written by its own kernels alone, so the load and the store are
// plain: at system scope the first thread's load took 1,365 cycles.
DINLINE uint32_t lamport_step(LamportBuffers& protocol_buffers) {
  if (protocol_buffers.step == kStepNotRead) {
    __shared__ uint32_t held;
    if (threadIdx.x == 0 && threadIdx.y == 0)
      held = *(protocol_buffers.steps.ptr +
               int64_t{blockIdx.x} * protocol_buffers.steps.stride_block);
    __syncthreads();
    protocol_buffers.step = held;
  }
  // A step is never kStepNotRead, and the compiler is told: a later leaf's
  // read above is then no code. Left in, its load made the compiler wait for
  // every memory operation before the leaf's first poll, the sends before
  // it among them: 2,360 cycles a SIMD thread.
  __builtin_assume(protocol_buffers.step != kStepNotRead);
  return protocol_buffers.step;
}

// The step a leaf leaves the next.
DINLINE void lamport_step_set(LamportBuffers& protocol_buffers, uint32_t step) {
  __builtin_assume(step != kStepNotRead);
  protocol_buffers.step = step;
}

// The step a kernel's last leaf leaves the block: kept in the buffers, and
// written to every slot of the block by its first threads, a lane a slot.
DINLINE void lamport_step_store(LamportBuffers& protocol_buffers,
                                uint32_t step) {
  lamport_step_set(protocol_buffers, step);
  if (threadIdx.y == 0 && threadIdx.x < static_cast<uint32_t>(kStepWaves))
    *(protocol_buffers.steps.ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps.stride_block +
      int64_t{threadIdx.x} * protocol_buffers.steps.stride_wave) = step;
}

// INT4, a group's range: the value of greatest magnitude among a pack's, sign
// kept, as a key. Of two keys the greater is the greater magnitude's, so a
// group's is the max of its packs' keys, wherever they lie.
template <typename T, int P>
DINLINE uint32_t quantization_extreme(const T (&pack)[P]) {
  uint32_t key = 0;
#pragma unroll
  for (int j = 0; j < P; ++j) {
    const uint32_t bits =
        __builtin_bit_cast(uint32_t, static_cast<float>(pack[j]));
    key = max(key, (bits << 1) | (bits >> 31));
  }
  return key;
}

// INT4, a group's scale (its fp16 bits) from its extreme's key. The signed
// extreme lands on the lowest level, so it is never clipped.
DINLINE uint32_t quantization_scale(uint32_t key) {
  const float extreme = __builtin_bit_cast(float, (key >> 1) | (key << 31));
  return __builtin_bit_cast(
      uint16_t,
      static_cast<__fp16>(
          fminf(fmaxf(extreme * (1.0f / kInt4Lowest), -65504.0f), 65504.0f)));
}

// INT4 encode: a pack and its group's scale to a word of 8 values, 4 bits a
// value.
template <typename T, int P>
DINLINE uint32_t quantize(const T (&pack)[P], uint32_t scale_bits) {
  static_assert(P * 4 == 32, "a pack is one word of 8 values");
  const float scale = static_cast<float>(
      __builtin_bit_cast(__fp16, static_cast<uint16_t>(scale_bits)));
  const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
  constexpr float kLowest = 12582912.0f;
  constexpr float kBias = -kInt4Lowest;
  constexpr float kLevels = kInt4Highest - kInt4Lowest;
  uint32_t q[P];
#pragma unroll
  for (int p = 0; p < P / 2; ++p) {
#pragma clang fp contract(off)
    const f32x2 y = f32x2{static_cast<float>(pack[2 * p]),
                          static_cast<float>(pack[2 * p + 1])} *
                        f32x2{inv, inv} +
                    f32x2{kLowest + kBias, kLowest + kBias};
#pragma unroll
    for (int e = 0; e < 2; ++e)
      q[2 * p + e] = __builtin_bit_cast(
          uint32_t, __builtin_amdgcn_fmed3f(y[e], kLowest, kLowest + kLevels));
  }
  // Two values a byte, then the bytes into the word.
  uint32_t even_low, even_high, odd_low, odd_high;
  asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(even_low) : "v"(q[2]), "v"(q[0]));
  asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(even_high) : "v"(q[6]), "v"(q[4]));
  asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(odd_low) : "v"(q[3]), "v"(q[1]));
  asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(odd_high) : "v"(q[7]), "v"(q[5]));
  return __builtin_amdgcn_perm(
      __builtin_amdgcn_perm(odd_high, odd_low, 0x0c0c0400u),
      __builtin_amdgcn_perm(even_high, even_low, 0x0c0c0400u), 0x05040100u);
}

// INT4 decode: a word of 8 values and its group's scale to a pack.
template <typename U, int P>
DINLINE void dequantize(uint32_t word, uint32_t scale_bits, U (&output)[P]) {
  const float scale = static_cast<float>(
      __builtin_bit_cast(__fp16, static_cast<uint16_t>(scale_bits)));
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      ((scale_bits >> 16) != 0 || !__builtin_isfinite(scale)))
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

}  // namespace hip_custom_communicator::kernels::primitives::common
