#pragma once

// THE FUNCTIONS THE PRIMITIVES SHARE, and the only ones: a checked build's
// failed check reported, the INT4 encode and decode, and the row sources an op
// reads its rows' sums from. Everything else a primitive needs is in its own
// file.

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

// THE ROW SOURCES: where the sums of an op's rows lie, and how a thread's packs
// of one are loaded. An op takes a source and calls source.load(row, packs,
// values): the row's packs `packs` (indices of packs of kPackBytes of DTYPE,
// each one the row has), into values, every load issued before any is used.
// The op knows rows and packs only, the source the layout. A row is the
// tensor's row index, whichever the source.

// A row source in a tensor: row r's pack c at ptr + r * stride_m + c * P
// elements. The output, where a recv_copy or recv_reduce_copy stored the sums;
// also the residual, and the weight (stride_m 0: every row the same).
template <typename T>
struct TensorRows {
  const T* ptr;
  int64_t stride_m;

  template <int K, int P>
  DINLINE void load(int row, const int (&packs)[K], T (&values)[K][P]) const {
    using Pack = vec<T, P>;
    const Pack* const from = reinterpret_cast<const Pack*>(ptr);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int64_t at = int64_t{row} * (stride_m / P) + packs[k];
      asm volatile("" : "+v"(at));
      Pack v;
      if constexpr (sizeof(Pack) == 16) {
        const u32x4 raw = *(const global_u32x4*)(from + at);
        __builtin_memcpy(&v, &raw, 16);
      } else {
        v = from[at];
      }
      __builtin_memcpy(values[k], &v, sizeof(v));
    }
  }
};

// A row source in the Simple inboxes, where a recv (recv.cuh) leaves a fused
// two-shot's sums, a part a range of whole rows (the leaf's `unit` a row): the
// range's rows from `first`, `rows_a_part` of them a part (the last parts
// short or empty). Part w is its owner's sum, in the block's region of the
// step's bank, at slot w: of rank w's inbox (IN_OWNERS: simple_pull, where the
// owner stored it once) or of this rank's (simple_push, where the owner sent
// it), its rows size_n elements apart, row-major, as recv_reduce_send stored
// the part's flat elements (REGIONS: a slot's rows are contiguous). A pack of
// row r is element e of the region: exact, its 16 bytes there; INT4 (AN INT4
// PAYLOAD IN AN INBOX REGION, recv_copy.cuh), its word, the pack's 8 values,
// at byte e / 2 and its group's scale at scales_offset + e / kInt4Group
// scales, decoded once every word and scale is loaded. A part's groups start
// at its slot's start, so a group is never two parts'; TAIL (a row ends in a
// partial group) it may be two rows' of one part, quantized together.
template <typename DTYPE, bool QUANTIZE_INT4, bool IN_OWNERS>
struct InboxRows {
  char* const* inbox_ptr_array;
  int self;
  int64_t region, stride_slot, scales_offset;
  int first, rows_a_part, size_n;

  template <int K, int P>
  DINLINE void load(int row, const int (&packs)[K],
                    DTYPE (&values)[K][P]) const {
    static_assert(P * static_cast<int>(sizeof(DTYPE)) == kPackBytes,
                  "a pack is kPackBytes");
    // The row's part and its place in the part: the same for every lane.
    const int w = __builtin_amdgcn_readfirstlane((row - first) / rows_a_part);
    const int in_part = row - first - w * rows_a_part;
    const char* const region_ptr =
        ((InboxTable)inbox_ptr_array)
            [IN_OWNERS ? w : __builtin_amdgcn_readfirstlane(self)] +
        region;
    const uint32_t row_at = static_cast<uint32_t>(int64_t{w} * stride_slot +
                                                  int64_t{in_part} * size_n);
    [[maybe_unused]] uint32_t words[K], scales[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      uint32_t e = row_at + static_cast<uint32_t>(packs[k]) * P;
      asm volatile("" : "+v"(e));
      if constexpr (QUANTIZE_INT4) {
        static_assert(P * 4 == 32, "a pack is one word of 8 values");
        words[k] = *(const global_u32*)(region_ptr + e / 2);
        scales[k] = __builtin_bit_cast(
            uint16_t, *(const global_f16*)(region_ptr + scales_offset +
                                           e / kInt4Group * kInt4ScaleBytes));
      } else {
        const u32x4 raw =
            *(const global_u32x4*)(region_ptr + e * uint32_t{sizeof(DTYPE)});
        __builtin_memcpy(values[k], &raw, kPackBytes);
      }
    }
    if constexpr (QUANTIZE_INT4) {
#pragma unroll
      for (int k = 0; k < K; ++k) dequantize(words[k], scales[k], values[k]);
    }
  }
};

}  // namespace hip_custom_communicator::kernels::primitives::common
