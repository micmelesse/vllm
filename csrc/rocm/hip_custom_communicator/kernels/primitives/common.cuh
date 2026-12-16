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
// values, and its bytes. The host lays out an inbox by them; the leaves find
// a row's scales by them.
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

// THE SPLIT, the chain from thread to call (hip_custom_communicator.py,
// the configs), a level a knob, the host and the kernels by these functions
// alone. Bytes are input bytes at every level, INT4 included.
// THE TILES. A tile is a piece of a loop sized to fit a memory, and is named
// for it, <memory>_tile. Its size is the control; the count is derived.
//   register tile        one pass, bytes_per_block = bytes_per_thread x
//                        threads_per_block; of the AttnRes blocks,
//                        attn_res_blocks_per_register_tile
//   shared memory tile   bytes_per_shared_memory_tile (the fused ops'): whole
//                        rows, or a part of one that its blocks share (Lamport)
//   inbox tile           bytes_per_inbox_tile (plain Simple's): whole passes
// and, derived:
//   passes_per_inbox_tile = bytes_per_inbox_tile / bytes_per_block
//   bytes_per_round = bytes_per_inbox_tile x blocks_per_grid
//   rows_per_shared_memory_tile =
//       floor(bytes_per_shared_memory_tile / bytes_per_row)
//   rows_per_band = ceil(rows_per_call / blocks_per_grid)
//   two-shot: bytes_per_part = bytes_per_inbox_tile / world, a rank's part;
//       bytes_per_lane_group = bytes_per_block / world, a pass of a part
// A step: one round of the protocol over a piece of the block's data
// (Simple: one sync round). Block b takes steps b, b + grid, ... (plain) or
// its band's rows a step at a time (fused).
__host__ __device__ constexpr int64_t bytes_per_block(
    int64_t threads_per_block, int64_t bytes_per_thread) {
  return threads_per_block * bytes_per_thread;
}
__host__ __device__ constexpr int64_t bytes_per_lane_group(
    int64_t world, int64_t threads_per_block, int64_t bytes_per_thread) {
  return bytes_per_block(threads_per_block, bytes_per_thread) / world;
}

// A PASS, in elements: what a part moves a trip, an inbox row. The
// two-shot's: a lane group's (bytes_per_lane_group); the one-shot's: the
// block's (bytes_per_block).
__host__ __device__ constexpr int64_t elems_per_pass(bool two_shot,
                                                     int64_t world,
                                                     int64_t threads_per_block,
                                                     int64_t bytes_per_thread,
                                                     int64_t elem_bytes) {
  return (two_shot
              ? bytes_per_lane_group(world, threads_per_block, bytes_per_thread)
              : bytes_per_block(threads_per_block, bytes_per_thread)) /
         elem_bytes;
}

// BAND: a plain block's share of the call, ceil(elems_per_call / grid) in
// whole units (a pack; an INT4 group), contiguous, the last cut at the
// call's end (the fused ops' bands are whole rows instead). It is walked in
// equal steps of whole units, as few as keep each within the config's
// elems_per_step (the inbox's step), so every block has the same work and
// none a short last round.
struct Band {
  int begin, end, elems_per_step;
};
__host__ __device__ constexpr Band band(int block, int grid, int elems_per_call,
                                        int elems_per_unit,
                                        int elems_per_inbox_tile) {
  const int units_per_call =
      (elems_per_call + elems_per_unit - 1) / elems_per_unit;
  const int units_per_band = (units_per_call + grid - 1) / grid;
  const int units_per_inbox_tile = elems_per_inbox_tile / elems_per_unit;
  const int steps_per_band =
      (units_per_band + units_per_inbox_tile - 1) / units_per_inbox_tile;
  const int units_per_step =
      steps_per_band > 0
          ? (units_per_band + steps_per_band - 1) / steps_per_band
          : 1;
  const int elems_per_band = units_per_band * elems_per_unit;
  const int begin = block * elems_per_band < elems_per_call
                        ? block * elems_per_band
                        : elems_per_call;
  const int end = begin + elems_per_band < elems_per_call
                      ? begin + elems_per_band
                      : elems_per_call;
  return Band{begin, end, units_per_step * elems_per_unit};
}

// PART: a step's `count` elements from `offset`, cut in `parts` equal parts
// of whole units (a pack; an INT4 group), the last cut at the step's end:
// rank w's part is elems_per_part long from offset + w * elems_per_part,
// passes_per_part passes of elems_per_pass. The two-shot's parts are the
// world; the one-shot's one (a rank sends every peer the whole step). The
// kernel computes it once a step and hands it to the primitives; the host
// sizes the inbox by a whole step's.
struct Part {
  int offset, count, elems_per_part, passes_per_part;
};
__host__ __device__ constexpr Part part(int offset, int count,
                                        int elems_per_unit, int parts,
                                        int elems_per_pass) {
  const int elems_per_part =
      ((count + elems_per_unit - 1) / elems_per_unit + parts - 1) / parts *
      elems_per_unit;
  return Part{offset, count, elems_per_part,
              (elems_per_part + elems_per_pass - 1) / elems_per_pass};
}

// THE INBOX: what a peer of a Simple step takes a bank, its part's passes
// (passes_per_part rows of elems_per_row), counted at what crosses: exact,
// its elements; INT4, its payload (values and scales, every writer's slot
// together, as the inbox lays them out). The host lays the inbox out by it;
// Python's simple_regions sizes the regions by it.
__host__ __device__ constexpr int64_t inbox_bytes_per_peer(
    int64_t world, int64_t passes_per_part, int64_t elems_per_row,
    int64_t elem_bytes, bool quantize_int4) {
  if (!quantize_int4) return passes_per_part * elems_per_row * elem_bytes;
  const int64_t bytes =
      passes_per_part *
      (elems_per_row / 2 + int4_groups(elems_per_row) * kInt4ScaleBytes);
  const int64_t payload =
      (int4_payload_bytes(world * passes_per_part, elems_per_row) + world - 1) /
      world;
  return bytes > payload ? bytes : payload;
}

// THE REGISTER TILE, in elements: what a fused op's block holds in registers a
// trip, whole packs a thread (as many as the block's pass needs), the
// block's threads. A row longer than one is TILED_N: the op takes it a
// tile a trip.
__host__ __device__ constexpr int elems_per_register_tile(int elems_per_block,
                                                          int threads_per_block,
                                                          int elems_per_pack) {
  return (elems_per_block + elems_per_pack * threads_per_block - 1) /
         (elems_per_pack * threads_per_block) * elems_per_pack *
         threads_per_block;
}

// THE STAGE: a fused op's sums on chip, one step. A fused leaf's last
// primitive (recv, the two-shot's; recv_reduce, the one-shot's) stores a
// step's sums into the block's stage, and the op reads its rows there. The
// stage is a static array of bytes_per_shared_memory_tile (a template argument
// of the kernel), every protocol's; a step is as many whole rows of the block's
// band as it holds (rows_per_shared_memory_tile; the host refuses a row longer
// than a step: row_past_step). Simple: a step is one sync round, its parts the
// rows' (PART), the inbox's rows a whole step's passes. LL and Lamport: a
// step is as many of their exchanges as cover its rows (their inboxes hold
// one, the flag in the data).
__host__ __device__ constexpr int rows_per_shared_memory_tile(
    int bytes_per_shared_memory_tile, int bytes_per_row) {
  return bytes_per_shared_memory_tile / bytes_per_row;
}

// AN EXCHANGE, in elements: what LL's or Lamport's round moves. LL: a
// group's pass, whole packs (INT4: whole groups); Lamport: a wave's part
// (one-shot), a part a peer (two-shot).
__host__ __device__ constexpr int ll_elems_per_exchange(bool quantize_int4,
                                                        int threads_per_group,
                                                        int bytes_per_thread,
                                                        int elem_bytes) {
  const int elems_per_unit =
      quantize_int4
          ? kInt4Group
          : (kPackBytes < kLinePayloadBytes ? kPackBytes : kLinePayloadBytes) /
                elem_bytes;
  return (threads_per_group * bytes_per_thread / elem_bytes + elems_per_unit -
          1) /
         elems_per_unit * elems_per_unit;
}
// A fused op's elements on LL, what its register tile is made of: a group's
// pass; in the two-shot, whose groups hold a part each, the block's.
__host__ __device__ constexpr int ll_elems_per_op(bool two_shot, int world,
                                                  int elems_per_group) {
  return two_shot ? world * elems_per_group : elems_per_group;
}
__host__ __device__ constexpr int lamport_elems_per_exchange(
    bool two_shot, int world, int bytes_per_thread, int threads_per_block,
    int elem_bytes) {
  const int elems_per_part =
      threads_per_block / world * bytes_per_thread / elem_bytes;
  return two_shot ? world * elems_per_part : elems_per_part;
}

// THE SENTINEL, the 2-byte 0xffff, is never sent: a half of a unit's words
// that is one is changed. An exact element, a NaN, goes as 0x7fff, a NaN too,
// and so does an INT4 scale; in an INT4 word it is four values at the highest
// level, the first of which goes a level lower.
template <bool QUANTIZE_INT4, int WORDS>
DINLINE void clear_sentinel(uint32_t (&unit)[WORDS]) {
#pragma unroll
  for (int w = 0; w < WORDS; ++w) {
    const uint32_t flip = QUANTIZE_INT4 && w < WORDS - 1 ? 0x1u : 0x8000u;
    uint32_t m = 0;
    if ((unit[w] & 0xffffu) == 0xffffu) m |= flip;
    if ((unit[w] >> 16) == 0xffffu) m |= flip << 16;
    unit[w] ^= m;
  }
}

// A PACK'S UNIT, held as 32-bit words: an exact pack (PACK_ELEMS
// values; an LL pack is a line's payload, 8 bytes or less) or an LL INT4
// pack (a word of 8 values, 4 bits each, and its group's scale: the group is
// 4 lanes' packs), or a Lamport INT4 group (4 words and their scale).
template <typename DTYPE, bool QUANTIZE_INT4, int PACK_ELEMS>
inline constexpr int kPackWords =
    QUANTIZE_INT4 ? PACK_ELEMS / 8 + 1
    : PACK_ELEMS * static_cast<int>(sizeof(DTYPE)) / 4 < 2
        ? 2
        : PACK_ELEMS * static_cast<int>(sizeof(DTYPE)) / 4;

// The max of a value over each group of four lanes (lanes 4g to 4g + 3), in
// each of them. Two rounds: each lane with the other of its pair (0 with 1, 2
// with 3), then each pair with the other pair (0 with 2, 1 with 3).
DINLINE uint32_t group_max(uint32_t value) {
  uint32_t most = value;
  most = max(most, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                       static_cast<int>(most), 0xb1, 0xf, 0xf, false)));
  most = max(most, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                       static_cast<int>(most), 0x4e, 0xf, 0xf, false)));
  return most;
}

// A unit's words from its values: INT4 scaled by its group's largest
// magnitude (the group's 4 lanes', so every lane of the group calls this) and
// rounded to 4 bits; exact rounded to DTYPE, the words past it zero.
// Lamport's format reserves the 2-byte 0xffff (the sentinel): with SENTINEL,
// a half that is 0xffff goes as 0x7fff, both NaN.
template <typename DTYPE, bool QUANTIZE_INT4, int PACK_ELEMS,
          bool SENTINEL = false, typename T>
DINLINE void encode_pack(
    const T (&values)[PACK_ELEMS],
    uint32_t (&unit)[kPackWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>]) {
  if constexpr (QUANTIZE_INT4) {
    // A lane's group is its own (Lamport), or its 4 lanes' (LL).
    constexpr int kPacks = PACK_ELEMS / 8;
    T packs[kPacks][8];
    __builtin_memcpy(packs, values, sizeof(packs));
    uint32_t extreme = 0;
#pragma unroll
    for (int g = 0; g < kPacks; ++g)
      extreme = max(extreme, quantization_extreme(packs[g]));
    if constexpr (kPacks < kInt4GroupPacks) extreme = group_max(extreme);
    const uint32_t scale_bits = quantization_scale(extreme);
#pragma unroll
    for (int g = 0; g < kPacks; ++g) unit[g] = quantize(packs[g], scale_bits);
    unit[kPacks] = scale_bits;
    if constexpr (SENTINEL) clear_sentinel<QUANTIZE_INT4>(unit);
  } else {
    DTYPE rounded[PACK_ELEMS];
#pragma unroll
    for (int e = 0; e < PACK_ELEMS; ++e)
      rounded[e] = static_cast<DTYPE>(values[e]);
#pragma unroll
    for (int w = 0; w < kPackWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>; ++w)
      unit[w] = 0;
    __builtin_memcpy(unit, rounded, sizeof(rounded));
    if constexpr (SENTINEL) {
      static_assert(sizeof(DTYPE) == 2, "the sentinel is a 2-byte NaN");
      clear_sentinel<QUANTIZE_INT4>(unit);
    }
  }
}

// A unit's values from its words: INT4 scaled back from 4 bits; exact as is.
template <typename DTYPE, bool QUANTIZE_INT4, int PACK_ELEMS>
DINLINE void decode_pack(
    const uint32_t (&unit)[kPackWords<DTYPE, QUANTIZE_INT4, PACK_ELEMS>],
    DTYPE (&values)[PACK_ELEMS]) {
  if constexpr (QUANTIZE_INT4) {
    constexpr int kPacks = PACK_ELEMS / 8;
    DTYPE packs[kPacks][8];
#pragma unroll
    for (int g = 0; g < kPacks; ++g)
      dequantize(unit[g], unit[kPacks], packs[g]);
    __builtin_memcpy(values, packs, sizeof(packs));
  } else {
    __builtin_memcpy(values, unit, sizeof(values));
  }
}

// SIMPLE'S ONE-SHOT: a thread's unit is a pack (exact) or a group of packs
// (INT4), and either is 16 bytes of an inbox row; a group's scale is among
// the inbox's scales, after its values, at an eighth of its words' offset.
template <bool QUANTIZE_INT4>
inline constexpr int kSimpleUnitPacks = QUANTIZE_INT4 ? kInt4GroupPacks : 1;
inline constexpr int kSimpleUnitBytes = kInt4GroupPacks * kInt4WordBytes;
inline constexpr int kSimpleUnitBytesPerScaleByte =
    kSimpleUnitBytes / kInt4ScaleBytes;

// The bytes of `elems` elements of an inbox row: INT4's are its words'.
template <bool QUANTIZE_INT4, typename DTYPE>
DINLINE int64_t simple_row_bytes(int64_t elems) {
  return QUANTIZE_INT4 ? elems / 2 : elems * int64_t{sizeof(DTYPE)};
}

// From a slot, `slot` bytes into its inbox's values, to the slot's scales.
template <bool QUANTIZE_INT4, typename INBOX>
DINLINE int64_t simple_scales(const INBOX& inbox, int64_t slot) {
  if constexpr (!QUANTIZE_INT4) return 0;
  return int4_scales_offset(int64_t{inbox.size_slot} * inbox.size_m,
                            inbox.size_n) -
         slot + slot / kSimpleUnitBytesPerScaleByte;
}

// THE FLAGGED STORE, LL's store and its post in one: each line of the unit
// (its next two words, the next line `half` on) with the row's step, `flag`,
// in both 8-byte halves beside them, stored non-temporally: a reader that
// sees the flag in both halves has the whole line.
template <int WORDS>
DINLINE void flagged_store(const uint32_t (&unit)[WORDS], uint32_t flag,
                           char* at, uint32_t half) {
#pragma unroll
  for (int h = 0; h < WORDS / 2; ++h)
    __builtin_nontemporal_store(u32x4{unit[2 * h], flag, unit[2 * h + 1], flag},
                                (global_u32x4*)(at + h * half));
}

// THE FLAGGED LOAD, LL's load and its wait in one: every line this thread
// reads, of each of its RANKS writers' slots (the next `slot_bytes` on, from
// `from`), loaded again until each line the tile has (`waits`) carries its
// row's step, `flags`, in both halves: the data is the signal. A wait past
// the timeout, or an abort, is given up: the first to give up says where in
// the status region, then the wave stops.
template <int RANKS, int ROWS, int PACKS, int LINES, typename BUFFERS>
DINLINE void flagged_load(u32x4 (&got)[RANKS][ROWS][PACKS][LINES],
                          const char* from, uint32_t slot_bytes,
                          const uint32_t (&line_at)[ROWS][PACKS], uint32_t half,
                          const bool (&waits)[ROWS][PACKS],
                          const uint32_t (&flags)[ROWS],
                          const BUFFERS& protocol_buffers, int writer,
                          int self) {
  uint32_t* const status_ptr = protocol_buffers.status.ptr;
  const int64_t status_stride_field = protocol_buffers.status.stride_field;
  const uint64_t t0 = wall_clock64();
  for (uint32_t n = 1;; ++n) {
#pragma unroll
    for (int c = 0; c < RANKS; ++c)
#pragma unroll
      for (int i = 0; i < ROWS; ++i)
#pragma unroll
        for (int p = 0; p < PACKS; ++p)
#pragma unroll
          for (int h = 0; h < LINES; ++h) {
            uint32_t at = static_cast<uint32_t>(c) * slot_bytes +
                          line_at[i][p] + h * half;
            asm volatile("" : "+v"(at));
            got[c][i][p][h] =
                __builtin_nontemporal_load((const global_u32x4*)(from + at));
          }

    asm volatile("" ::: "memory");
    bool missing = false;
#pragma unroll
    for (int c = 0; c < RANKS; ++c)
#pragma unroll
      for (int i = 0; i < ROWS; ++i)
#pragma unroll
        for (int p = 0; p < PACKS; ++p)
#pragma unroll
          for (int h = 0; h < LINES; ++h)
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
      for (int c = 0; c < RANKS; ++c)
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int p = 0; p < PACKS; ++p)
#pragma unroll
            for (int h = 0; h < LINES; ++h)
              if (waits[i][p] && (got[c][i][p][h][1] != flags[i] ||
                                  got[c][i][p][h][3] != flags[i])) {
                peer = writer + c;
                seen = got[c][i][p][h][1];
                want = flags[i];
              }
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
                     status_stride_field] = seen;
          status_ptr[static_cast<int64_t>(StatusField::want) *
                     status_stride_field] = want;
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
              static_cast<uint32_t>(seen), static_cast<uint32_t>(want),
              static_cast<unsigned long long>(waited));
        if (HIP_CUSTOM_COMMUNICATOR_DEBUG) __builtin_amdgcn_endpgm();
        __builtin_trap();
      }
    }
    __builtin_amdgcn_endpgm();
  }
}

// LL'S TWO-SHOT: a group of BLOCK_X threads a peer (peers_per_group 1), an
// exchange WORLD parts of at most ELEMS_PER_GROUP elements, a group's pass, so
// a row of the inbox is the one-shot's. A thread's pack p is the part's pack
// lane + p * BLOCK_X, a line of the row.
template <bool QUANTIZE_INT4, typename DTYPE, int ELEMS_PER_GROUP, int BLOCK_X,
          int PACK_BYTES>
inline constexpr int kLlPacks =
    (ELEMS_PER_GROUP +
     kLlPackElems<QUANTIZE_INT4, DTYPE, PACK_BYTES> * BLOCK_X - 1) /
    (kLlPackElems<QUANTIZE_INT4, DTYPE, PACK_BYTES> * BLOCK_X);
// A thread's packs, encoded: the kernel's for this rank's own sum.
template <int PACKS>
struct LlPacks {
  uint32_t packs[PACKS][kLinePayloadBytes / 4];
};
// The wave's step (STEPS, constants.cuh), read once a launch; the leaves after
// the first have it from the op, in `last_step`.
template <int BLOCK_X>
DINLINE uint32_t* ll_step_at(const LlBuffers& buffers) {
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / kWaveSize);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= buffers.steps.size_block ||
       buffers.steps.size_wave != kStepWaves))
    report_error(__FILE__, __LINE__);
  return buffers.steps.ptr + int64_t{blockIdx.x} * buffers.steps.stride_block +
         int64_t{wave} * buffers.steps.stride_wave;
}
template <int BLOCK_X>
DINLINE void ll_read_step(const LlBuffers& buffers, uint32_t& last_step) {
  if (last_step == kStepNotRead)
    last_step = __scoped_atomic_load_n(ll_step_at<BLOCK_X>(buffers),
                                       __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}
DINLINE uint32_t ll_next_step(uint32_t step) {
  return step == kLastStep ? 3u : step + 1u;
}
// The step the block is left at: each wave its slot, and wave 0 the slots of
// the waves the block does not have, a lane each.
template <int BLOCK_X, int BLOCK_Y>
DINLINE void ll_write_step(const LlBuffers& buffers, uint32_t step) {
  constexpr int kWaves = BLOCK_X * BLOCK_Y / kWaveSize;
  static_assert(BLOCK_X % kWaveSize == 0 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  __scoped_atomic_store_n(ll_step_at<BLOCK_X>(buffers), step, __ATOMIC_RELAXED,
                          __MEMORY_SCOPE_SYSTEM);
  const int lane = static_cast<int>(threadIdx.x);
  if (threadIdx.y == 0 && lane >= kWaves && lane < kStepWaves)
    __scoped_atomic_store_n(
        buffers.steps.ptr + int64_t{blockIdx.x} * buffers.steps.stride_block +
            int64_t{lane} * buffers.steps.stride_wave,
        step, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}
// The block's row of writer `writer`'s slot in rank `owner`'s inbox, in
// `step`'s bank.
DINLINE char* ll_row(const LlBuffers& buffers, int owner, int writer,
                     uint32_t step) {
  constexpr int64_t kElemBytes = 2 * kLineBytes / kLinePayloadBytes;
  const int bank_rows = buffers.inbox.size_m / kLlBanks;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (writer < 0 || writer >= buffers.inbox.size_slot ||
       static_cast<int>(blockIdx.x) >= bank_rows || step == 0))
    report_error(__FILE__, __LINE__);
  const int64_t row =
      int64_t{blockIdx.x} + int64_t{step % kLlBanks} * int64_t{bank_rows};
  return ((InboxTable)
              buffers.inbox.ptr_array)[__builtin_amdgcn_readfirstlane(owner)] +
         (int64_t{writer} * buffers.inbox.stride_slot +
          row * buffers.inbox.stride_m) *
             kElemBytes;
}
// A thread's packs from peer `writer`, polled until each of the part's `packs`
// carries the step (flagged_load, its limit and its abort with it). `polls`
// false (the group of this rank's own part) waits for nothing; a pack that was
// not waited for is zero.
template <int BLOCK_X, int PACKS>
DINLINE void ll_receive(LlPacks<PACKS>& unit, LlBuffers& buffers, int writer,
                        uint32_t step, bool polls, int packs) {
  uint32_t line_at[1][PACKS];
  bool waits[1][PACKS];
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    const int col = static_cast<int>(threadIdx.x) + p * BLOCK_X;
    line_at[0][p] = static_cast<uint32_t>(min(col, packs - 1) * kLineBytes);
    waits[0][p] = polls && col < packs;
  }
  const uint32_t flags[1] = {step};
  u32x4 got[1][1][PACKS][1];
  flagged_load(got, ll_row(buffers, buffers.rank, writer, step), 0, line_at, 0,
               waits, flags, buffers, writer, buffers.rank);
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    uint32_t line[4];
    __builtin_memcpy(line, &got[0][0][p][0], sizeof(line));
    unit.packs[p][0] = waits[0][p] ? line[0] : 0;
    unit.packs[p][1] = waits[0][p] ? line[2] : 0;
  }
}
// A thread's packs to rank `owner`, those of the part's `packs`.
template <int BLOCK_X, int PACKS>
DINLINE void ll_send(const LlPacks<PACKS>& unit, const LlBuffers& buffers,
                     int owner, uint32_t step, int packs) {
  char* const to = ll_row(buffers, owner, buffers.rank, step);
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    const int col = static_cast<int>(threadIdx.x) + p * BLOCK_X;
    if (col < packs)
      flagged_store(unit.packs[p], step, to + col * kLineBytes, 0);
  }
}

// LAMPORT'S UNIT, what its data is seen to arrive by: an exact pack
// (kPackBytes), or an INT4 group (kInt4Group values: a word a pack, then the
// scale), so a thread has the whole of each of its units. A thread's unit u is
// the part's unit lane + u * LANES, LANES the block's
// threads a peer (threads_per_block / world). A row of an inbox holds the
// units' packs (INT4: words), 16 bytes a unit, then INT4's scales, 2 bytes a
// unit.
template <bool QUANTIZE_INT4>
inline constexpr int kLamportUnitBytes =
    QUANTIZE_INT4 ? kInt4GroupPacks * kPackBytes : kPackBytes;
constexpr int kLamportWordsBytes = 16;
template <int WORDS>
struct alignas(WORDS % 4 == 0 ? 16 : 4) LamportUnit {
  uint32_t words[WORDS];
};
// A thread's units, the kernel's for this rank's own sum.
template <bool QUANTIZE_INT4, int BYTES_PER_THREAD>
struct LamportUnits {
  LamportUnit<QUANTIZE_INT4 ? kInt4GroupPacks + 1 : kPackBytes / 4>
      units[BYTES_PER_THREAD / kLamportUnitBytes<QUANTIZE_INT4>];
};
__host__ __device__ constexpr int lamport_row_bytes(bool quantize_int4,
                                                    int bytes_per_thread,
                                                    int lanes) {
  return lanes * (quantize_int4 ? bytes_per_thread / kInt4GroupPacks +
                                      bytes_per_thread / (2 * kInt4Group) *
                                          kInt4ScaleBytes
                                : bytes_per_thread);
}
// A Lamport thread moves whole units.
__host__ __device__ constexpr bool lamport_bytes_per_thread_fits(
    bool quantize_int4, int bytes_per_thread) {
  const int unit =
      quantize_int4 ? kLamportUnitBytes<true> : kLamportUnitBytes<false>;
  return bytes_per_thread >= unit && bytes_per_thread % unit == 0;
}
// A Lamport block is whole waves a peer.
__host__ __device__ constexpr bool lamport_threads_per_block_fits(
    int threads_per_block, int world) {
  return threads_per_block >= kWaveSize * world &&
         threads_per_block % (kWaveSize * world) == 0;
}

// THE POLL (Lamport's): a thread's units of the row at `from`, those of the
// `units` there are, loaded again until no 2-byte half of any is the sentinel:
// the data is the signal. No limit and no abort, as AITER's. `polls` false
// (the wave of this rank's own part) loads nothing.
template <bool QUANTIZE_INT4, int LANES, int UNITS, int WORDS>
DINLINE void polled_load(LamportUnit<WORDS> (&got)[UNITS], const char* from,
                         bool polls, int units, int lane) {
  bool missing;
  do {
    asm volatile("" ::: "memory");
    missing = false;
    if (polls) {
#pragma unroll
      for (int u = 0; u < UNITS; ++u) {
        const int col = lane + u * LANES;
        if (col < units) {
          const u32x4 words = __builtin_nontemporal_load(
              reinterpret_cast<const u32x4*>(from) + col);
          __builtin_memcpy(got[u].words, &words, sizeof(words));
          if constexpr (QUANTIZE_INT4)
            got[u].words[WORDS - 1] = __builtin_nontemporal_load(
                reinterpret_cast<const uint16_t*>(
                    from + UNITS * LANES * kLamportWordsBytes) +
                col);
#pragma unroll
          for (int w = 0; w < WORDS; ++w) {
            missing |= (got[u].words[w] & 0xffffu) == 0xffffu;
            missing |= (got[u].words[w] >> 16) == 0xffffu;
          }
        }
      }
    }
  } while (missing);
}

// THE RE-ARM, after a poll: what it read is the sentinel again, so the bank's
// next use waits for new data (Lamport's slot freed: no counters).
template <bool QUANTIZE_INT4, int LANES, int UNITS>
DINLINE void rearm(char* from, bool polls, int units, int lane) {
  const u32x4 sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
  if (polls) {
#pragma unroll
    for (int u = 0; u < UNITS; ++u) {
      const int col = lane + u * LANES;
      if (col < units) {
        __builtin_nontemporal_store(sentinel,
                                    reinterpret_cast<u32x4*>(from) + col);
        if constexpr (QUANTIZE_INT4)
          __builtin_nontemporal_store(
              uint16_t{0xffffu},
              reinterpret_cast<uint16_t*>(from +
                                          UNITS * LANES * kLamportWordsBytes) +
                  col);
      }
    }
  }
}

// THE STAGE'S STORE of a pack (16 bytes or less) at `at`: element e of the
// tensor (flattened, row-major) is at shared_stage[e - stage_first],
// stage_first the step's first row's first element.
template <typename U>
DINLINE void stage_store(const U& unit, void* at) {
  using Raw = raw_t<sizeof(U)>;
  Raw raw;
  __builtin_memcpy(&raw, &unit, sizeof(U));
  *static_cast<Raw*>(at) = raw;
}

// The sum of a value over a wave's lanes, in every lane. Six rounds, each
// adding a lane's partner's partial sum to its own: its pair's, its four's,
// its eight's, its row of sixteen's, then the row before's, then the half
// before's. The wave's last lane then holds the whole sum, and every lane
// reads it.
DINLINE float wave_sum(float value) {
  float total = value;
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
  return __builtin_bit_cast(
      float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, total), 63));
}

// A SHARED ROW: a row of `parts` blocks, a part each, taken in step. Columns
// [first, last) are this block's; the row's sums are every part's, added in the
// parts' order, so the blocks of a row (and every rank) hold the same bits.
// A part's sums go to the row's other blocks through `mailbox`, this rank's own
// slot of its own Lamport inbox, which no exchange uses: a row a block, armed
// with the sentinel, a column a sender, kSlots messages of kWords each.
// A whole row is one part (whole_row).
struct RowPart {
  static constexpr int kMaxParts = 4, kSlots = 8, kWords = 32;
  int first, last;
  int part, parts, first_block;
  char* mailbox;
  int64_t row_bytes;
  int sums;
};

// The block's columns are the whole row.
DINLINE RowPart whole_row(int elems_per_row) {
  RowPart row{};
  row.last = elems_per_row;
  row.parts = 1;
  return row;
}

// The part of a shared row that is `block`'s: `parts` blocks in a row share
// one, a step at most each, whole units.
template <typename DTYPE>
DINLINE RowPart row_part(int elems_per_row, int elems_per_shared_memory_tile,
                         int elems_per_unit, int block,
                         const LamportBuffers& buffers) {
  RowPart row{};
  row.parts = (elems_per_row + elems_per_shared_memory_tile - 1) /
              elems_per_shared_memory_tile;
  const int part_n =
      ((elems_per_row + row.parts - 1) / row.parts + elems_per_unit - 1) /
      elems_per_unit * elems_per_unit;
  row.part = block % row.parts;
  row.first = min(elems_per_row, row.part * part_n);
  row.last = min(elems_per_row, row.first + part_n);
  row.first_block = block - row.part;
  row.row_bytes = buffers.inbox.stride_m * int64_t{sizeof(DTYPE)};
  row.mailbox = buffers.inbox.own + int64_t{buffers.rank} *
                                        buffers.inbox.stride_slot *
                                        int64_t{sizeof(DTYPE)};
  return row;
}

// THE BLOCK'S SUM of each of these values: within each wave (lane to lane, then
// the wave's last lane holds it), then across the waves through the block's
// shared memory.
template <int WAVE_SIZE, int THREADS, int VALUES>
DINLINE void block_sum(float (&values)[VALUES], int thread) {
  constexpr int kSumWaves = (THREADS + WAVE_SIZE - 1) / WAVE_SIZE;
  __shared__ float shared_partial[VALUES][kSumWaves];
#pragma unroll
  for (int value = 0; value < VALUES; ++value)
    values[value] = wave_sum(values[value]);
  if (thread % WAVE_SIZE == 0) {
#pragma unroll
    for (int value = 0; value < VALUES; ++value)
      shared_partial[value][thread / WAVE_SIZE] = values[value];
  }
  __syncthreads();
#pragma unroll
  for (int value = 0; value < VALUES; ++value) {
    float total = shared_partial[value][0];
#pragma unroll
    for (int wave = 1; wave < kSumWaves; ++wave)
      total = total + shared_partial[value][wave];
    values[value] = total;
  }
  __syncthreads();
}

// The row's sum of each of these values: the block's (wave by wave, then the
// waves' through shared memory), then the parts'. A thread of the first wave a
// value. A message is freed by its reader, and a sender is at most one message
// ahead of it, so kSlots are never all in use.
template <int WAVE_SIZE, int THREADS, int VALUES>
DINLINE void shared_row_sum(float (&values)[VALUES], RowPart& row, int thread) {
  static_assert(VALUES <= RowPart::kWords && VALUES <= WAVE_SIZE,
                "a message holds the values, a thread each");
  constexpr int kSumWaves = (THREADS + WAVE_SIZE - 1) / WAVE_SIZE;
  constexpr uint32_t kEmpty = 0xffffffffu;
  __shared__ float shared_partial[VALUES][kSumWaves];
  __shared__ float shared_total[VALUES];
#pragma unroll
  for (int value = 0; value < VALUES; ++value)
    values[value] = wave_sum(values[value]);
  if (thread % WAVE_SIZE == 0) {
#pragma unroll
    for (int value = 0; value < VALUES; ++value)
      shared_partial[value][thread / WAVE_SIZE] = values[value];
  }
  __syncthreads();
  if (thread < VALUES) {
    float own = shared_partial[thread][0];
#pragma unroll
    for (int wave = 1; wave < kSumWaves; ++wave)
      own = own + shared_partial[thread][wave];
    uint32_t bits = __builtin_bit_cast(uint32_t, own);
    if (bits == kEmpty) bits = 0x7fc00000u;  // a NaN still
    const auto word = [&](int block, int sender) {
      return reinterpret_cast<uint32_t*>(row.mailbox +
                                         int64_t{row.first_block + block} *
                                             row.row_bytes) +
             (sender * RowPart::kSlots + row.sums % RowPart::kSlots) *
                 RowPart::kWords +
             thread;
    };
    for (int other = 0; other < row.parts; ++other)
      if (other != row.part)
        __builtin_nontemporal_store(bits, word(other, row.part));
    float total = 0.0f;
    for (int other = 0; other < row.parts; ++other) {
      uint32_t got = bits;
      if (other != row.part) {
        uint32_t* const from = word(row.part, other);
        do {
          asm volatile("" ::: "memory");
          got = __builtin_nontemporal_load(from);
        } while (got == kEmpty);
        __builtin_nontemporal_store(kEmpty, from);
      }
      const float theirs = __builtin_bit_cast(float, got);
      total = other == 0 ? theirs : total + theirs;
    }
    shared_total[thread] = total;
  }
  __syncthreads();
#pragma unroll
  for (int value = 0; value < VALUES; ++value)
    values[value] = shared_total[value];
  ++row.sums;
}

// THE ROW'S SUM of each of these values: the block's own, or, of a shared row,
// every part's.
template <int WAVE_SIZE, int THREADS, bool SHARED_ROW, int VALUES>
DINLINE void row_sum(float (&values)[VALUES], RowPart& row, int thread) {
  if constexpr (SHARED_ROW)
    shared_row_sum<WAVE_SIZE, THREADS>(values, row, thread);
  else
    block_sum<WAVE_SIZE, THREADS>(values, thread);
}

}  // namespace hip_custom_communicator::kernels::primitives::common
