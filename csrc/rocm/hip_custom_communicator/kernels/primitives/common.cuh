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

// SHARED MEMORY, the standard. Where a value lives: registers, where the
// thread that makes it is the thread that uses it; shared memory, where it
// changes hands between a block's threads (a layout the producer and the
// consumer do not share, or a reduction), sized by the unit that crosses, at
// compile time, from the kernel's template arguments; global memory, only
// what crosses blocks or ranks (the inboxes) and the outputs, never a scratch
// between two steps of one block. Every variable naming shared memory, a
// __shared__ declaration or a pointer into one, is shared_<what>.

// AN INT4 PAYLOAD'S SIZES: its groups, where its scales start after its
// values, and its bytes. The host lays out an inbox by them; the leaves size
// their chunks by them.
__host__ __device__ constexpr int64_t int4_groups(int64_t n) {
  return (n + kInt4Group - 1) / kInt4Group;
}
__host__ __device__ constexpr int64_t int4_scales_offset(int64_t m, int64_t n) {
  return (m * n / 2 + kInt4ScalesAlign - 1) / kInt4ScalesAlign *
         kInt4ScalesAlign;
}
__host__ __device__ constexpr int64_t int4_payload_bytes(int64_t m, int64_t n) {
  return int4_scales_offset(m, n) + m * int4_groups(n) * kInt4ScaleBytes;
}

// A SIMPLE CHUNK ROW, in elements: what a block sends a peer a row of its
// chunk. The one-shot's tile (rounded to whole packs a thread); the
// two-shot's part, a rank's share of the tile.
__host__ __device__ constexpr int64_t simple_row_elems(bool two_shot,
                                                       int64_t world,
                                                       int64_t threads,
                                                       int64_t bytes_per_thread,
                                                       int64_t elem_bytes) {
  const int64_t pack = kPackBytes / elem_bytes;
  const int64_t tile = threads * bytes_per_thread / elem_bytes;
  return two_shot
             ? threads / world * bytes_per_thread / elem_bytes
             : (tile + pack * threads - 1) / (pack * threads) * pack * threads;
}

// A Simple chunk's rows: as many as chunk_bytes holds, a row counted at what
// crosses: exact, its elements; INT4, its payload (values and scales, every
// writer's slot together, as the inbox lays them out).
__host__ __device__ constexpr int64_t simple_rows_a_chunk(int64_t world,
                                                          int64_t row_elems,
                                                          int64_t elem_bytes,
                                                          bool quantize_int4,
                                                          int64_t chunk_bytes) {
  if (!quantize_int4) return chunk_bytes / (row_elems * elem_bytes);
  int64_t rows =
      chunk_bytes / (row_elems / 2 + int4_groups(row_elems) * kInt4ScaleBytes);
  while (rows > 0 &&
         int4_payload_bytes(world * rows, row_elems) > world * chunk_bytes)
    --rows;
  return rows;
}

// The fewest bytes a peer of a Simple chunk of `rows` rows takes
// (simple_rows_a_chunk's inverse): what the host lays the inbox out by.
__host__ __device__ constexpr int64_t simple_chunk_bytes(int64_t world,
                                                         int64_t rows,
                                                         int64_t row_elems,
                                                         int64_t elem_bytes,
                                                         bool quantize_int4) {
  if (!quantize_int4) return rows * row_elems * elem_bytes;
  const int64_t bytes =
      rows * (row_elems / 2 + int4_groups(row_elems) * kInt4ScaleBytes);
  const int64_t payload =
      (int4_payload_bytes(world * rows, row_elems) + world - 1) / world;
  return bytes > payload ? bytes : payload;
}

// THE STAGE: a fused op's sums on chip, one chunk. A fused leaf's last step
// (recv, the two-shot's; recv_reduce, the one-shot's) stores a range's sums
// into the block's stage, and the op reads its rows there. A chunk is
// chunk_size bytes of sums (a template argument of the leaf), the stage a
// static array of it. Simple: whole chunk rows, each a tile (every peer's
// part of a chunk row, two-shot; a tile row, one-shot), whatever the world;
// the inbox's chunk is what those rows take a peer (simple_chunk_bytes). LL,
// Lamport: chunk_size bytes, several of their steps (their inboxes hold a
// step). A range is as many whole rows as the stage holds; the host refuses
// a row longer than a chunk (row_past_chunk).
__host__ __device__ constexpr int64_t simple_stage_rows(
    bool two_shot, int64_t world, int64_t threads, int64_t bytes_per_thread,
    int64_t elem_bytes, int64_t chunk_bytes) {
  return chunk_bytes / ((two_shot ? world : 1) *
                        simple_row_elems(two_shot, world, threads,
                                         bytes_per_thread, elem_bytes) *
                        elem_bytes);
}
__host__ __device__ constexpr int64_t simple_stage_elems(
    bool two_shot, int64_t world, int64_t threads, int64_t bytes_per_thread,
    int64_t elem_bytes, int64_t chunk_bytes) {
  return simple_stage_rows(two_shot, world, threads, bytes_per_thread,
                           elem_bytes, chunk_bytes) *
         (two_shot ? world : 1) *
         simple_row_elems(two_shot, world, threads, bytes_per_thread,
                          elem_bytes);
}

// A PROTOCOL'S STEP, in elements: what a leaf's round of communication moves.
// Simple one-shot: chunk_size_m tile rows where a row is more than the
// block's registers hold (CHUNKED), else the row; Simple two-shot: a part a
// peer a chunk row; LL: a tile row (CHUNKED), else the row; Lamport: a wave's
// part (one-shot), a part a peer (two-shot).
__host__ __device__ constexpr int simple_step(bool two_shot, bool chunked,
                                              int world, int threads,
                                              int bytes_per_thread,
                                              int elem_bytes, int chunk_size_m,
                                              int size_n) {
  if (two_shot)
    return world * chunk_size_m *
           (threads / world * bytes_per_thread / elem_bytes);
  const int pack = kPackBytes / elem_bytes;
  const int tile =
      (threads * bytes_per_thread / elem_bytes + pack - 1) / pack * pack;
  return chunked ? chunk_size_m * tile : size_n;
}
__host__ __device__ constexpr int ll_step(bool chunked, int threads_a_row,
                                          int bytes_per_thread, int elem_bytes,
                                          int size_n) {
  const int pack =
      (kPackBytes < kLinePayloadBytes ? kPackBytes : kLinePayloadBytes) /
      elem_bytes;
  const int tile =
      (threads_a_row * bytes_per_thread / elem_bytes + pack - 1) / pack * pack;
  return chunked ? tile : size_n;
}
__host__ __device__ constexpr int lamport_step(bool two_shot, int world,
                                               int bytes_per_thread,
                                               int elem_bytes) {
  const int part = kWaveSize * bytes_per_thread / elem_bytes;
  return two_shot ? world * part : part;
}

// A RANGE: as many whole rows as the stage (`stage_elems`) holds, at least
// one, and no more than the block's band; one step or several.
__host__ __device__ constexpr int stage_rows(int stage_elems, int size_n,
                                             int rows_a_block) {
  const int rows = stage_elems / size_n > 1 ? stage_elems / size_n : 1;
  return rows < rows_a_block ? rows : (rows_a_block > 1 ? rows_a_block : 1);
}

// THE STAGE'S STORE of a pack (16 bytes or less) at `at`: element e of the
// tensor (flattened, row-major) is at shared_stage[e - stage_first],
// stage_first the range's first row's first element.
template <typename U>
DINLINE void stage_store(const U& unit, void* at) {
  using Raw = raw_t<sizeof(U)>;
  Raw raw;
  __builtin_memcpy(&raw, &unit, sizeof(U));
  *static_cast<Raw*>(at) = raw;
}

}  // namespace hip_custom_communicator::kernels::primitives::common
