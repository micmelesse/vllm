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
// alone. Bytes are input bytes at every level, INT4 included:
//   bytes_per_block = bytes_per_thread x threads_per_block   one pass
//   passes_per_step = bytes_per_step / bytes_per_block       plain Simple:
//   whole bytes_per_round = bytes_per_step x blocks_per_grid       a step each
//   block two-shot: bytes_per_part = bytes_per_step / world        a rank's
//   part
//             bytes_per_lane_group = bytes_per_block / world a pass of a part
//   fused:    rows_per_step = floor(bytes_per_step / bytes_per_row)
//             rows_per_band = ceil(rows_per_call / blocks_per_grid)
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
                                        int max_elems_per_step) {
  const int units_per_call =
      (elems_per_call + elems_per_unit - 1) / elems_per_unit;
  const int units_per_band = (units_per_call + grid - 1) / grid;
  const int max_units_per_step = max_elems_per_step / elems_per_unit;
  const int steps_per_band =
      (units_per_band + max_units_per_step - 1) / max_units_per_step;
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

// THE OP'S SPAN, in elements: what a fused op's block holds in registers a
// trip, whole packs a thread (as many as the block's pass needs), the
// block's threads. A row longer than a span is CHUNKED: the op takes it a
// span a trip.
__host__ __device__ constexpr int elems_per_span(int elems_per_block,
                                                 int threads_per_block,
                                                 int elems_per_pack) {
  return (elems_per_block + elems_per_pack * threads_per_block - 1) /
         (elems_per_pack * threads_per_block) * elems_per_pack *
         threads_per_block;
}

// THE STAGE: a fused op's sums on chip, one step. A fused leaf's last
// primitive (recv, the two-shot's; recv_reduce, the one-shot's) stores a
// step's sums into the block's stage, and the op reads its rows there. The
// stage is a static array of bytes_per_step (a template argument of the
// kernel), every protocol's; a step is as many whole rows of the block's
// band as it holds (rows_per_step; the host refuses a row longer than a
// step: row_past_step). Simple: a step is one sync round, its parts the
// rows' (PART), the inbox's rows a whole step's passes. LL and Lamport: a
// step is as many of their exchanges as cover its rows (their inboxes hold
// one, the flag in the data).
__host__ __device__ constexpr int rows_per_step(int bytes_per_step,
                                                int bytes_per_row) {
  return bytes_per_step / bytes_per_row;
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
__host__ __device__ constexpr int lamport_elems_per_exchange(
    bool two_shot, int world, int bytes_per_thread, int elem_bytes) {
  const int elems_per_part = kWaveSize * bytes_per_thread / elem_bytes;
  return two_shot ? world * elems_per_part : elems_per_part;
}

// LAMPORT'S INT4 UNIT. A thread takes a whole group (kInt4Group values,
// kLamportInt4BytesPerThread input bytes), so its scale needs no other lane:
// the group's words, then a word with its scale, 20 bytes for 64. A wave's
// units in an inbox row: lane l's words at 16 l, its scale's word at
// kWaveSize * 16 + 4 l. The format reserves the 2-byte 0xffff (the sentinel):
// in a word it is four values at the highest level, and goes as 0xfffe, the
// first of them a level lower; a scale's, a NaN, goes as 0x7fff.
constexpr int kLamportInt4BytesPerThread = 2 * kInt4Group;
constexpr int kLamportInt4RowBytes =
    kWaveSize * (kInt4GroupPacks * kInt4WordBytes + kInt4WordBytes);
struct LamportInt4Unit {
  uint32_t words[kInt4GroupPacks + 1];
};

// A fused op's bytes a thread on Lamport: what its span is made of. An INT4
// thread moves 64 bytes of the all-reduce, more than the op's trip wants.
__host__ __device__ constexpr int lamport_op_bytes_per_thread(
    int bytes_per_thread) {
  return bytes_per_thread > 32 ? 32 : bytes_per_thread;
}

// A group's values, from the tensor: pack q of the group is pack
// `first_pack + q` of the piece at `offset`, one past the piece's `packs` its
// last. Read at 2-byte alignment, as Lamport's exact packs are.
template <typename DTYPE>
DINLINE void lamport_int4_load(DTYPE (&values)[kInt4GroupPacks][8],
                               const DTYPE* input_ptr, int64_t input_stride_m,
                               int64_t input_stride_n, int size_n, int offset,
                               int first_pack, int packs) {
  static_assert(sizeof(DTYPE) == 2, "a pack is 8 values of 2 bytes");
  using Unaligned = u32x4 __attribute__((aligned(2)));
#pragma unroll
  for (int q = 0; q < kInt4GroupPacks; ++q) {
    const int pack = min(first_pack + q, packs - 1);
    const int64_t e = int64_t{offset} + int64_t{pack} * 8;
    const DTYPE* at = input_ptr + e * input_stride_n;
    if (input_stride_m != int64_t{size_n} * input_stride_n) {
      const int64_t row = e / size_n;
      at = input_ptr + row * input_stride_m +
           (e - row * size_n) * input_stride_n;
    }
    const u32x4 raw = *reinterpret_cast<const Unaligned*>(at);
    __builtin_memcpy(&values[q], &raw, sizeof(raw));
  }
}

template <typename T>
DINLINE void lamport_int4_encode(const T (&values)[kInt4GroupPacks][8],
                                 LamportInt4Unit& unit) {
  uint32_t key = 0;
#pragma unroll
  for (int q = 0; q < kInt4GroupPacks; ++q)
    key = max(key, quantization_extreme(values[q]));
  const uint32_t scale_bits = quantization_scale(key);
#pragma unroll
  for (int q = 0; q < kInt4GroupPacks; ++q) {
    uint32_t word = quantize(values[q], scale_bits);
    if ((word & 0xffffu) == 0xffffu) word ^= 0x1u;
    if ((word >> 16) == 0xffffu) word ^= 0x10000u;
    unit.words[q] = word;
  }
  unit.words[kInt4GroupPacks] = scale_bits == 0xffffu ? 0x7fffu : scale_bits;
}

template <typename U>
DINLINE void lamport_int4_decode(const LamportInt4Unit& unit,
                                 U (&values)[kInt4GroupPacks][8]) {
#pragma unroll
  for (int q = 0; q < kInt4GroupPacks; ++q)
    dequantize(unit.words[q], unit.words[kInt4GroupPacks], values[q]);
}

// A unit to a peer's inbox row: plain stores, as Lamport's exact ones.
DINLINE void lamport_int4_store(const LamportInt4Unit& unit, char* row,
                                int lane) {
  *reinterpret_cast<u32x4*>(row + lane * 16) =
      u32x4{unit.words[0], unit.words[1], unit.words[2], unit.words[3]};
  *reinterpret_cast<uint32_t*>(row + kWaveSize * 16 + lane * 4) =
      unit.words[kInt4GroupPacks];
}

// A unit from this rank's inbox row, loaded until no 2-byte half of it is the
// sentinel, then the sentinel stored there again (polled_load and rearm, the
// exact packs'). `polls` false loads and stores nothing.
DINLINE void lamport_int4_poll(LamportInt4Unit& unit, char* row, bool polls,
                               int lane) {
  bool missing;
  do {
    asm volatile("" ::: "memory");
    missing = false;
    if (polls) {
      const u32x4 words = __builtin_nontemporal_load(
          reinterpret_cast<const u32x4*>(row + lane * 16));
      const uint32_t scale = __builtin_nontemporal_load(
          reinterpret_cast<const uint32_t*>(row + kWaveSize * 16 + lane * 4));
#pragma unroll
      for (int q = 0; q < kInt4GroupPacks; ++q) unit.words[q] = words[q];
      unit.words[kInt4GroupPacks] = scale;
#pragma unroll
      for (int q = 0; q <= kInt4GroupPacks; ++q) {
        missing |= (unit.words[q] & 0xffffu) == 0xffffu;
        missing |= (unit.words[q] >> 16) == 0xffffu;
      }
    }
  } while (missing);
  if (polls) {
    const u32x4 empty{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    __builtin_nontemporal_store(empty,
                                reinterpret_cast<u32x4*>(row + lane * 16));
    __builtin_nontemporal_store(
        0xffffffffu,
        reinterpret_cast<uint32_t*>(row + kWaveSize * 16 + lane * 4));
  }
}

// LAMPORT INT4's step and rows (STEPS, constants.cuh), as the exact leaves
// spell them out. The block's step, read once a launch by its first thread.
DINLINE void lamport_int4_read_step(const LamportBuffers& buffers,
                                    uint32_t& last_step) {
  if (last_step != kStepNotRead) return;
  __shared__ uint32_t shared_held;
  if (threadIdx.x == 0 && threadIdx.y == 0)
    shared_held =
        buffers.steps.ptr[int64_t{blockIdx.x} * buffers.steps.stride_block];
  __syncthreads();
  last_step = shared_held;
}
DINLINE uint32_t lamport_int4_next_step(uint32_t step) {
  return step == kLastStep ? 3u : step + 1u;
}
// The block's row of writer `writer`'s slot in `inbox`, in `step`'s bank.
DINLINE char* lamport_int4_row(const LamportBuffers& buffers, void* inbox,
                               int writer, uint32_t step) {
  const int bank_rows = buffers.inbox.size_m / kLamportBanks;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (writer < 0 || writer >= buffers.inbox.size_slot ||
       static_cast<int>(blockIdx.x) >= bank_rows ||
       static_cast<int>(blockIdx.x) >= buffers.steps.size_block ||
       buffers.steps.size_wave != kStepWaves))
    report_error(__FILE__, __LINE__);
  return static_cast<char*>(inbox) +
         int64_t{writer} * buffers.inbox.stride_slot * 2 +
         (int64_t{blockIdx.x} +
          int64_t{step % kLamportBanks} * int64_t{bank_rows}) *
             buffers.inbox.stride_m * 2;
}
// The step the launch leaves the block, in every one of its slots.
DINLINE void lamport_int4_write_step(const LamportBuffers& buffers,
                                     uint32_t step) {
  if (threadIdx.y == 0 && threadIdx.x < static_cast<uint32_t>(kStepWaves))
    buffers.steps.ptr[int64_t{blockIdx.x} * buffers.steps.stride_block +
                      int64_t{threadIdx.x} * buffers.steps.stride_wave] = step;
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

}  // namespace hip_custom_communicator::kernels::primitives::common
