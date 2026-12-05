#pragma once

// quantize: values to INT4 packs, a group's words and its fp16 scale.

#include "types.cuh"

namespace hip_custom_communicator {

namespace internal {

// AN INT4 PAYLOAD IN AN INBOX REGION: a chunk's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// Group g of the row at `at` stored, of `cols` elements there (TAIL: a last
// group cut short stores its words alone).
template <bool TAIL>
DINLINE void int4_put(char* region, int64_t at, int64_t scales_offset, int g,
                      int cols, const uint32_t (&encoded)[kInt4GroupPacks][2]) {
  if (g >= (TAIL ? static_cast<int>(int4_groups(cols)) : cols / kInt4Group))
    return;
  uint8_t* const values = reinterpret_cast<uint8_t*>(region) + at / 2;
  char* const scales =
      region + scales_offset + at / kInt4Group * kInt4ScaleBytes;
  uint32_t value_at = static_cast<uint32_t>(g) * 16;
  uint32_t scale_at = static_cast<uint32_t>(g) * kInt4ScaleBytes;
  asm volatile("" : "+v"(value_at));
  asm volatile("" : "+v"(scale_at));
  const int words_in =
      cols / (kInt4Group / kInt4GroupPacks) - g * kInt4GroupPacks;
  if (!TAIL || words_in >= kInt4GroupPacks) {
    *(global_u32x4*)(values + value_at) =
        u32x4{encoded[0][0], encoded[1][0], encoded[2][0], encoded[3][0]};
  } else {
#pragma unroll
    for (int k = 0; k < kInt4GroupPacks; ++k)
      if (k < words_in)
        *(global_u32*)(values + value_at + k * kInt4WordBytes) = encoded[k][0];
  }
  *(global_f16*)(scales + scale_at) =
      __builtin_bit_cast(__fp16, static_cast<uint16_t>(encoded[0][1]));
}

}  // namespace internal

template <int LOWEST = kInt4Lowest, int HIGHEST = kInt4Highest, int PACKS,
          typename T, int P>
DINLINE void quantize(const T (&input)[PACKS][P],
                      uint32_t (&encoded)[PACKS][2]) {
  constexpr int THREAD_PACKS = PACKS;
  uint32_t words[PACKS];
  float scale;
  static_assert(P * 4 == 32, "a pack is one word of 8 values");
  static_assert(THREAD_PACKS == 1 || THREAD_PACKS == kInt4GroupPacks,
                "a pack a thread (its quad's group) or a group a thread");

  float x[THREAD_PACKS][P];
  uint32_t key = 0;
#pragma unroll
  for (int k = 0; k < THREAD_PACKS; ++k)
#pragma unroll
    for (int j = 0; j < P; ++j) {
      x[k][j] = static_cast<float>(input[k][j]);
      const uint32_t bits = __builtin_bit_cast(uint32_t, x[k][j]);
      key = max(key, (bits << 1) | (bits >> 31));
    }
  if constexpr (THREAD_PACKS == 1) {
    key = max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                       static_cast<int>(key), 0xb1, 0xf, 0xf, false)));
    key = max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                       static_cast<int>(key), 0x4e, 0xf, 0xf, false)));
  }
  const float extreme = __builtin_bit_cast(float, (key >> 1) | (key << 31));

  // The group's signed extreme lands on the lowest level, so it is never
  // clipped.
  scale = static_cast<float>(static_cast<__fp16>(
      fminf(fmaxf(extreme * (1.0f / LOWEST), -65504.0f), 65504.0f)));
  const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;

  const auto word = [](const float (&v)[P], float inverse) {
    constexpr float kLowest = 12582912.0f;
    constexpr float kBias = -LOWEST;
    constexpr float kLevels = HIGHEST - LOWEST;
    uint32_t q[P];
#pragma unroll
    for (int p = 0; p < P / 2; ++p) {
#pragma clang fp contract(off)
      const f32x2 y = f32x2{v[2 * p], v[2 * p + 1]} * f32x2{inverse, inverse} +
                      f32x2{kLowest + kBias, kLowest + kBias};
#pragma unroll
      for (int e = 0; e < 2; ++e)
        q[2 * p + e] = __builtin_bit_cast(
            uint32_t,
            __builtin_amdgcn_fmed3f(y[e], kLowest, kLowest + kLevels));
    }

    const auto nibbles = [](uint32_t high, uint32_t low) {
      uint32_t byte;

      asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(byte) : "v"(high), "v"(low));
      return byte;
    };
    const uint32_t even_low = nibbles(q[2], q[0]),
                   even_high = nibbles(q[6], q[4]);
    const uint32_t odd_low = nibbles(q[3], q[1]),
                   odd_high = nibbles(q[7], q[5]);
    return __builtin_amdgcn_perm(
        __builtin_amdgcn_perm(odd_high, odd_low, 0x0c0c0400u),
        __builtin_amdgcn_perm(even_high, even_low, 0x0c0c0400u), 0x05040100u);
  };
#pragma unroll
  for (int k = 0; k < THREAD_PACKS; ++k) words[k] = word(x[k], inv);

  const uint32_t bits =
      __builtin_bit_cast(uint16_t, static_cast<__fp16>(scale));
#pragma unroll
  for (int k = 0; k < PACKS; ++k) {
    encoded[k][0] = words[k];
    encoded[k][1] = bits;
  }
}

template <typename T, int K, int P>
DINLINE void quantize(const T (&input)[1][K][P], uint32_t (&encoded)[1][K][2]) {
  static_assert(K % kInt4GroupPacks == 0, "a thread holds whole groups");
#pragma unroll
  for (int jg = 0; jg < K / kInt4GroupPacks; ++jg)
    quantize(reinterpret_cast<const T(&)[kInt4GroupPacks][P]>(
                 input[0][jg * kInt4GroupPacks]),
             reinterpret_cast<uint32_t (&)[kInt4GroupPacks][2]>(
                 encoded[0][jg * kInt4GroupPacks]));
}

}  // namespace hip_custom_communicator
