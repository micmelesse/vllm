#pragma once

// AttnRes's last step of the two-shot: part w of the range's sums from
// peer w, stored; then for each row that ends in the range the block
// attention residual and its norms, the outputs written.
// A communication primitive with the op's step inside it (comms, comp,
// comms): the step is this file's own code, shared with no other file.
// One function a protocol (namespace internal); the public function only picks
// the protocol's.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>
#include <type_traits>

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator {

namespace internal {

// EVERYTHING THIS PRIMITIVE USES IS IN THIS FILE: it includes nothing of ours.
// What it is handed (the protocol buffers, the protocol) it takes as template
// arguments. The types and constants below are this file's own copies of the
// layout host and device agree on; the op kernels hold the ones the host
// reads (kernels/types.cuh).
namespace recv_add_attn_res_rms_norm_copy {

// THE CONSTANTS host and device both read.

// Lamport's sentinel: an inbox position holds it until its data arrives. It is
// a NaN in bf16 and fp16, and a sent 0xffff becomes 0x7fff, also a NaN, so
// data never carries it.
constexpr uint16_t kLamportEmpty = 0xffff;

// STEPS: a block's step names its rounds, a round a tile: the next after the
// last (0 is none). LL writes it in every line and waits for it; Lamport takes
// its bank from it; the Simple protocols post it to their counters. It is the
// protocol's memory, kept between calls and launches: a slot a block and wave,
// kStepWaves a block, each written by its wave alone (a store need not land
// before its wave goes on, so two waves storing one slot could leave the
// older step last). send reads its wave's slot; recv reads it, advances it
// and writes it back, and wave 0 writes the same step to the slots of the
// waves the launch's block does not have, so every slot of a block holds the
// block's step when a launch ends, whatever the next launch's block size. The
// Simple protocols' step is a phase's, held in a register (ProtocolBuffers'
// step): each wave reads its slot at the launch's first primitive,
// and each wait advances the register and has wave 0 write the block's step
// to all of the block's slots, a lane a slot (one writer, so no older step
// lands last). A leaf takes the step as a Connection (types.cuh), its first
// word.
// LL alternates two banks; Lamport three, so a bank it re-armed is written
// again only after this rank's sends two tiles later, and the next tile's recv
// polls before those: a poll that returns has the wave's earlier stores, the
// re-arm, behind it (recv_lamport), so nothing waits for the re-arm. The wrap
// skips 0 and keeps consecutive steps in different banks of two and of three
// (0xfffffffe, then 3).
constexpr int kConnectionWords = 4;
constexpr int kStepWaves = 16;
constexpr int kLlBanks = 2;
constexpr int kLamportBanks = 3;
constexpr int kSimpleBanks = 2;
constexpr uint32_t kLastStep = 0xfffffffeu;

#ifndef HIP_CUSTOM_COMMUNICATOR_DEBUG
  #define HIP_CUSTOM_COMMUNICATOR_DEBUG 0
#endif

constexpr int kInt4Group = 32;
constexpr int kInt4Lowest = -8;
constexpr int kInt4Highest = 7;
constexpr int kInt4WordBytes = 4;
constexpr int kInt4ScaleBytes = 2;
constexpr uint32_t kInt4ZeroWord = 0x88888888u;

constexpr int kInt4GroupPacks = kInt4Group / (2 * kInt4WordBytes);

// Whether an INT4 two-shot sums a tile in one lane group's registers, every
// rank's part of it in each thread, quantized once and sent to every rank
// (true), or a lane group a rank, reduced across them (false). Measured on
// gfx950 against release: the register sum is 1 to 6 us faster at TP 4 and
// 3.5 to 5 us slower at TP 8, where each thread holds 8 ranks' parts.
template <int WORLD>
inline constexpr bool kInt4SumInRegisters = WORLD <= 4;

constexpr int64_t kInt4ScalesAlign = 256;
constexpr int kLineBytes = 16;
constexpr int kLinePayloadBytes = kLineBytes / 2;

// THE TYPES host and device both read.

template <typename DTYPE, int VEC_SIZE>
struct __align__(sizeof(DTYPE) * VEC_SIZE) vec {
  DTYPE d[VEC_SIZE];
};

template <typename DTYPE, int PACK_BYTES>
struct traits {
  static constexpr int N = PACK_BYTES / sizeof(DTYPE);
};

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) u32x4 global_u32x4;
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

// A pack's raw bytes, moved in one access.
template <int BYTES>
using raw_t = std::conditional_t<
    BYTES == 16, u32x4,
    std::conditional_t<BYTES == 8, u32x2,
                       std::conditional_t<BYTES == 4, uint32_t, uint16_t>>>;

// A block's connection: its step, then what a protocol keeps with it (STEPS,
// constants.cuh).
using Connection = int32_t[1][1][kConnectionWords];

enum class Where : uint32_t {
  start = 1,
  peer_barrier,
};

enum class FlagState : uint32_t {
  clear = 0,
  arrived = 1,
};

enum class FaultState : uint32_t {
  none = 0,
  writing = 1,
  written = 2,
};

enum class StatusField : int {
  abort,
  state,
  where,
  rank,
  block,
  peer,
  count,
  want,
  elapsed_low,

  elapsed_high,
};

constexpr int kStatusFields = static_cast<int>(StatusField::elapsed_high) + 1;

typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

template <typename U>
constexpr bool kBf16 = sizeof(U) == 2 && std::numeric_limits<U>::digits == 8;

typedef __attribute__((address_space(1))) uint32_t global_u32;
typedef __attribute__((address_space(1))) __fp16 global_f16;

// How a receiver knows a peer's data has arrived. ll: a flag in every line,
// half the line payload. lamport: the data, its sentinel gone. simple_push:
// the data in the receiver's inbox, then a counter (COUNTERS). simple_pull:
// the data in the sender's own inbox, then a counter; the receiver loads it.
enum class Protocol { ll, lamport, simple_push, simple_pull };

// The elements a thread packs per access in the one-shot's tile. An LL line is
// half data, so exact LL packs no wider than a line's payload; Lamport's is all
// data.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int PACK_BYTES>
constexpr int kTilePackElems =
    QUANTIZE_INT4 || PROTOCOL != Protocol::ll
        ? traits<DTYPE, PACK_BYTES>::N
        : (PACK_BYTES < kLinePayloadBytes ? PACK_BYTES : kLinePayloadBytes) /
              static_cast<int>(sizeof(DTYPE));

// COUNTERS: a Simple protocol's head and tail, a pair a block and peer, in
// each rank's buffer of that protocol after its inbox, polled where they live.
// A block's tail[peer] is the last round peer sent it; its head[peer] the last
// round peer read from it. A round is a tile, named by the block's step.
// simple_push and simple_pull each have their own; no protocol touches
// another's.
enum class Counter : int { tail, head };

// THE INT4 PAYLOAD'S SIZES, which host and device both compute.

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

// THIS FILE'S OWN copies of what every primitive needs (nothing is shared
// with another file): a checked build's failed check, a pointer table's
// entry, a wait given up, an INT4 group to and from an inbox.

// A checked build's failed check: it says where, from the wave's first active
// lane, then ends the wave. A trap halts the GPU on some machines (a hang that
// says nothing); this way the launch finishes, a peer waiting on this rank
// gives up the same way (give_up), and the results the wave did not write
// fail the caller's test.
[[noreturn]] inline __device__ __attribute__((noinline)) void
recv_add_attn_res_rms_norm_copy_check_failed(
    const char* file = __builtin_FILE(), int line = __builtin_LINE()) {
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

template <typename U = void, typename T>
DINLINE std::conditional_t<std::is_void_v<U>, T, U>*
recv_add_attn_res_rms_norm_copy_ptr_array_at(T* const* x_ptr_array,
                                             int x_ptr_array_size, int r) {
  r = __builtin_amdgcn_readfirstlane(r);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (r < 0 || r >= x_ptr_array_size))
    recv_add_attn_res_rms_norm_copy_check_failed();
  typedef T* Entry;
  return reinterpret_cast<std::conditional_t<std::is_void_v<U>, T, U>*>(
      ((const __attribute__((address_space(4))) Entry*)x_ptr_array)[r]);
}

template <typename U, int WORLD, typename T>
DINLINE std::conditional_t<std::is_void_v<U>, T, U>*
recv_add_attn_res_rms_norm_copy_lane_ptr_array_at(T* const* x_ptr_array,
                                                  int x_ptr_array_size, int r) {
  static_assert(WORLD >= 1, "a world has a rank");
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (WORLD - 1 < 0 || WORLD - 1 >= x_ptr_array_size))
    recv_add_attn_res_rms_norm_copy_check_failed();
  const auto scalar = [](T* p) {
    const auto u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo =
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi =
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
    return (uint64_t{hi} << 32) | lo;
  };
  uint64_t at = scalar(recv_add_attn_res_rms_norm_copy_ptr_array_at(
      x_ptr_array, x_ptr_array_size, 0));
#pragma unroll
  for (int k = 1; k < WORLD; ++k) {
    const uint64_t p = scalar(recv_add_attn_res_rms_norm_copy_ptr_array_at(
        x_ptr_array, x_ptr_array_size, k));
    at = r == k ? p : at;
  }
  auto* const global =
      reinterpret_cast<__attribute__((address_space(1))) char*>(at);
  return reinterpret_cast<std::conditional_t<std::is_void_v<U>, T, U>*>(
      (char*)global);
}

DINLINE void recv_add_attn_res_rms_norm_copy_give_up(
    uint32_t* status_ptr, int64_t status_stride_field, int status_size_field,
    Where where, int rank, uint32_t peer, uint32_t count, uint32_t want,
    uint64_t waited) {
  const auto word = [&](StatusField f) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int64_t>(f) < 0 ||
         static_cast<int64_t>(f) >= status_size_field))
      recv_add_attn_res_rms_norm_copy_check_failed();
    return status_ptr + static_cast<int64_t>(f) * status_stride_field;
  };
  uint32_t none = static_cast<uint32_t>(FaultState::none);
  if (__scoped_atomic_compare_exchange_n(
          word(StatusField::state), &none,
          static_cast<uint32_t>(FaultState::writing), false, __ATOMIC_RELAXED,
          __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)) {
    *word(StatusField::where) = static_cast<uint32_t>(where);
    *word(StatusField::rank) = static_cast<uint32_t>(rank);
    *word(StatusField::block) = blockIdx.x;
    *word(StatusField::peer) = peer;
    *word(StatusField::count) = count;
    *word(StatusField::want) = want;
    *word(StatusField::elapsed_low) = static_cast<uint32_t>(waited);
    *word(StatusField::elapsed_high) = static_cast<uint32_t>(waited >> 32);
    __scoped_atomic_store_n(word(StatusField::state),
                            static_cast<uint32_t>(FaultState::written),
                            __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  }
  // A checked build says what it waited for, a line a wave, before it stops:
  // the trap alone says only that something did.
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (threadIdx.x & 63) == 0)
    printf(
        "hip_custom_communicator give_up: where %u rank %d block %u thread "
        "(%u, %u) peer %u count %u want %u waited %llu ticks\n",
        static_cast<uint32_t>(where), rank, blockIdx.x, threadIdx.x,
        threadIdx.y, peer, count, want,
        static_cast<unsigned long long>(waited));
  // A checked build's launch finishes (check_failed); a normal build stops.
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG) __builtin_amdgcn_endpgm();
  __builtin_trap();
}

// AN INT4 PAYLOAD IN AN INBOX REGION: a chunk's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// Group g of the row at `at` of an INT4 payload in an inbox region (int4_put),
// of `cols` elements there (at least a group): its words, each with the scale.
// A group past them reads the last; a last group's words past them are zeros.
template <bool TAIL>
DINLINE void recv_add_attn_res_rms_norm_copy_int4_get(
    const char* region, int64_t at, int64_t scales_offset, int g, int cols,
    uint32_t (&got)[kInt4GroupPacks][2]) {
  const int a = TAIL ? min(g, static_cast<int>(int4_groups(cols)) - 1)
                     : min(g, cols / kInt4Group - 1);
  const uint8_t* const values =
      reinterpret_cast<const uint8_t*>(region) + at / 2;
  const char* const scales =
      region + scales_offset + at / kInt4Group * kInt4ScaleBytes;
  uint32_t value_at = static_cast<uint32_t>(a) * 16;
  uint32_t scale_at = static_cast<uint32_t>(a) * kInt4ScaleBytes;
  asm volatile("" : "+v"(value_at));
  asm volatile("" : "+v"(scale_at));
  const int last =
      cols / (kInt4Group / kInt4GroupPacks) - 1 - a * kInt4GroupPacks;
  const u32x4 words = *(const global_u32x4*)(values + value_at);
  const uint32_t scale =
      __builtin_bit_cast(uint16_t, *(const global_f16*)(scales + scale_at));
#pragma unroll
  for (int k = 0; k < kInt4GroupPacks; ++k) {
    got[k][0] = TAIL && k > last ? kInt4ZeroWord : words[k];
    got[k][1] = scale;
  }
}

// THIS FILE'S OWN (nothing here is shared with another file): a row of a
// tensor of this rank's to and from a thread's registers, and a block's sum.

// INT4 decode, this file's own: a word of 8 values and its group's fp16 scale
// to a pack.
template <typename U, int P>
DINLINE void recv_add_attn_res_rms_norm_copy_dequantize_pack(
    const uint32_t (&encoded)[2], U (&output)[P]) {
  const uint32_t word = encoded[0];
  const float scale = static_cast<float>(
      __builtin_bit_cast(__fp16, static_cast<uint16_t>(encoded[1])));
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      ((encoded[1] >> 16) != 0 || !__builtin_isfinite(scale)))
    recv_add_attn_res_rms_norm_copy_check_failed();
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

// This thread's packs of a row, into registers: pack k of the thread is the
// row's pack offs_n / P + thread + k * BLOCK_X; one past the row reads the
// row's last. The row's packs are contiguous.
template <int BLOCK_X, typename T, int K, int P>
DINLINE void recv_add_attn_res_rms_norm_copy_load_row(const T* input,
                                                      int64_t stride_m, int row,
                                                      int offs_n, int size_n,
                                                      T (&output)[1][K][P]) {
  using Pack = vec<T, P>;
  const Pack* const from = reinterpret_cast<const Pack*>(input);
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int n =
        offs_n / P + static_cast<int>(threadIdx.x) % BLOCK_X + k * BLOCK_X;
    const int pack = n < size_n / P ? n : size_n / P - 1;
    int64_t at = int64_t{row} * (stride_m / P) + pack;
    asm volatile("" : "+v"(at));
    Pack v;
    if constexpr (sizeof(Pack) == 16) {
      const u32x4 raw = *(const global_u32x4*)(from + at);
      __builtin_memcpy(&v, &raw, 16);
    } else {
      v = from[at];
    }
    __builtin_memcpy(output[0][k], &v, sizeof(v));
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

// This thread's packs of a row, from registers; a pack past the row is not
// written.
template <int BLOCK_X, typename T, int K, int P>
DINLINE void recv_add_attn_res_rms_norm_copy_store_row(
    const T (&input)[1][K][P], T* output, int64_t stride_m, int row, int offs_n,
    int size_n) {
  using Pack = vec<T, P>;
  Pack* const to_row =
      reinterpret_cast<Pack*>(output) + int64_t{row} * (stride_m / P);
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int n =
        offs_n / P + static_cast<int>(threadIdx.x) % BLOCK_X + k * BLOCK_X;
    if (n >= size_n / P) continue;
    uint32_t byte = static_cast<uint32_t>(n) * uint32_t{sizeof(Pack)};
    asm volatile("" : "+v"(byte));
    Pack* const to =
        reinterpret_cast<Pack*>(reinterpret_cast<char*>(to_row) + byte);
    Pack v;
    __builtin_memcpy(&v, input[0][k], sizeof(v));
    if constexpr (sizeof(Pack) == 16) {
      u32x4 raw;
      __builtin_memcpy(&raw, &v, 16);
      *(global_u32x4*)(to) = raw;
    } else {
      *to = v;
    }
  }
}

// Each of a thread's N values summed over the block's threads: within each
// wave, then across the waves through the block's shared memory.
template <int BLOCK_X, int WAVE_SIZE, int N>
DINLINE void recv_add_attn_res_rms_norm_copy_block_sum(float (&values)[1][N]) {
  static_assert(WAVE_SIZE == 64, "the DPP sequence is for 64-lane waves");
  constexpr int kSumWaves = (BLOCK_X + WAVE_SIZE - 1) / WAVE_SIZE;
  __shared__ float partial[N][kSumWaves];
#pragma unroll
  for (int n = 0; n < N; ++n) {
    float x = values[0][n];
    x = __builtin_bit_cast(
            float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0xb1,
                                            0xf, 0xf, false)) +
        x;
    x = __builtin_bit_cast(
            float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x4e,
                                            0xf, 0xf, false)) +
        x;
    x = __builtin_bit_cast(
            float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x141,
                                            0xf, 0xf, false)) +
        x;
    x = __builtin_bit_cast(
            float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x140,
                                            0xf, 0xf, false)) +
        x;
    x = __builtin_bit_cast(
            float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                               0x142, 0xa, 0xf, false)) +
        x;
    x = __builtin_bit_cast(
            float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                               0x143, 0xc, 0xf, false)) +
        x;
    x = __builtin_bit_cast(
        float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), 63));
    values[0][n] = x;
  }
  if (threadIdx.x % WAVE_SIZE == 0) {
#pragma unroll
    for (int n = 0; n < N; ++n)
      partial[n][threadIdx.x / WAVE_SIZE] = values[0][n];
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < N; ++n) {
    float x = partial[n][0];
#pragma unroll
    for (int wave = 1; wave < kSumWaves; ++wave) x = x + partial[n][wave];
    values[0][n] = x;
  }
  __syncthreads();
}

// Calls f with the integral_constant that equals value, of those below COUNT:
// a run-time number picks the code built for it.
template <int COUNT, typename F, int AT = 0>
DINLINE void recv_add_attn_res_rms_norm_copy_one_below(int value, F&& f) {
  if constexpr (AT < COUNT) {
    if (value == AT)
      f(std::integral_constant<int, AT>{});
    else
      recv_add_attn_res_rms_norm_copy_one_below<COUNT, F, AT + 1>(
          value, static_cast<F&&>(f));
  }
}

// THE OP'S STEP on a row in registers (every thread holds its packs of the
// whole row): the prefix added and stored, the softmax over the earlier
// blocks and the new prefix, the output's norm, the output stored.
template <int TILE_K, int BLOCK_X, int WAVE_SIZE, typename DTYPE, int K, int P>
DINLINE void recv_add_attn_res_rms_norm_copy_row_in_registers(
    const DTYPE (&sum)[1][K][P], const DTYPE* prefix_ptr,
    int64_t prefix_stride_m, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, const DTYPE* norm_weight_ptr,
    const DTYPE* qk_weight_ptr, const DTYPE* output_norm_weight_ptr,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m, DTYPE* output_ptr,
    int64_t output_stride_m, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int input_size_m, int input_size_n,
    int offs_m, int num_blocks, float eps, float output_eps) {
  constexpr int ROWS = 1;
  constexpr int offs_n = 0;
  const float inv_hidden = 1.0f / static_cast<float>(input_size_n);
  (void)input_size_m;
  const auto pack_at = [&](int k) {
    return static_cast<int>(threadIdx.x) % BLOCK_X + k * BLOCK_X;
  };

  DTYPE new_prefix[ROWS][K][P];
  if (prefix_ptr != nullptr) {
    DTYPE old_prefix[ROWS][K][P];
    recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
        prefix_ptr, prefix_stride_m, offs_m, offs_n, input_size_n, old_prefix);
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j)
          new_prefix[i][k][j] =
              static_cast<DTYPE>(static_cast<float>(old_prefix[i][k][j]) +
                                 static_cast<float>(sum[i][k][j]));
  } else {
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j) new_prefix[i][k][j] = sum[i][k][j];
  }
  recv_add_attn_res_rms_norm_copy_store_row<BLOCK_X>(
      new_prefix, prefix_output_ptr, prefix_output_stride_m, offs_m, offs_n,
      input_size_n);
  if (block_output_ptr != nullptr)
    recv_add_attn_res_rms_norm_copy_store_row<BLOCK_X>(
        new_prefix, block_output_ptr, block_output_stride_m, offs_m, offs_n,
        input_size_n);

  float acc[ROWS][K][P];
#pragma unroll
  for (int i = 0; i < ROWS; ++i)
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        acc[i][k][j] = static_cast<float>(new_prefix[i][k][j]);
  if (num_blocks != 0) {
    DTYPE norm_weight[1][K][P], qk_weight[1][K][P];
    recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
        norm_weight_ptr, 0, 0, offs_n, input_size_n, norm_weight);
    recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
        qk_weight_ptr, 0, 0, offs_n, input_size_n, qk_weight);
    float w[1][K][P];
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        w[0][k][j] = static_cast<float>(norm_weight[0][k][j]) *
                     static_cast<float>(qk_weight[0][k][j]);

#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j) acc[i][k][j] = float(0);

    float softmax_max[ROWS], softmax_denominator[ROWS];
#pragma unroll
    for (int m = 0; m < ROWS; ++m) {
      softmax_max[m] = -INFINITY;
      softmax_denominator[m] = 0.0f;
    }

    // A tile is BLOCKS earlier blocks, and after them the new prefix where
    // PREFIX: the sources of one softmax step. Every load of the tile is issued
    // before any of it is used, the prefix comes from the registers that hold
    // it and not from the memory it was just stored to, and a tile holds no
    // padding: the last one is built for the blocks that are left.
    const auto softmax_step = [&](int src0, auto blocks, auto prefix) {
      constexpr int BLOCKS = decltype(blocks)::value;
      constexpr int N = BLOCKS + (decltype(prefix)::value ? 1 : 0);
      DTYPE v[N][ROWS][K][P];
#pragma unroll
      for (int s = 0; s < BLOCKS; ++s)
        recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
            blocks_ptr + int64_t{src0 + s} * (blocks_stride_r), blocks_stride_m,
            offs_m, offs_n, input_size_n, v[s]);
      if constexpr (decltype(prefix)::value) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              v[BLOCKS][i][k][j] = new_prefix[i][k][j];
      }
      float sums[1][ROWS * 2 * N];
#pragma unroll
      for (int s = 0; s < N; ++s) {
        float ss[ROWS], dw[ROWS];
#pragma unroll
        for (int m = 0; m < ROWS; ++m) {
          ss[m] = 0.0f;
          dw[m] = 0.0f;
#pragma unroll
          for (int k = 0; k < K; ++k) {
            float ss_k = 0.0f, dw_k = 0.0f;
#pragma unroll
            for (int j = 0; j < P; ++j) {
              const float x = static_cast<float>(v[s][m][k][j]);
              ss_k = fmaf(x, x, ss_k);
              dw_k = fmaf(x, w[0][k][j], dw_k);
            }
            // Packs past the row are loaded clamped and may hold data another
            // thread has not stored yet. Select, never multiply, so it cannot
            // reach the sums.
            const bool in_row = pack_at(k) < input_size_n / P;
            ss[m] += in_row ? ss_k : 0.0f;
            dw[m] += in_row ? dw_k : 0.0f;
          }
        }
#pragma unroll
        for (int m = 0; m < ROWS; ++m) {
          sums[0][(m * N + s) * 2] = ss[m];
          sums[0][(m * N + s) * 2 + 1] = dw[m];
        }
      }
      recv_add_attn_res_rms_norm_copy_block_sum<BLOCK_X, WAVE_SIZE>(sums);
#pragma unroll
      for (int m = 0; m < ROWS; ++m) {
        float logit[N];
        float new_max = softmax_max[m];
#pragma unroll
        for (int s = 0; s < N; ++s) {
          logit[s] = sums[0][(m * N + s) * 2 + 1] *
                     rsqrtf(sums[0][(m * N + s) * 2] * inv_hidden + eps);
          new_max = fmaxf(new_max, logit[s]);
        }
        const float old_scale = __expf(softmax_max[m] - new_max);
        softmax_denominator[m] *= old_scale;
        softmax_max[m] = new_max;
#pragma unroll
        for (int k = 0; k < K; ++k)
#pragma unroll
          for (int j = 0; j < P; ++j) acc[m][k][j] *= old_scale;
#pragma unroll
        for (int s = 0; s < N; ++s) {
          const float scale = __expf(logit[s] - new_max);
          softmax_denominator[m] += scale;
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              acc[m][k][j] =
                  fmaf(static_cast<float>(v[s][m][k][j]), scale, acc[m][k][j]);
        }
      }
    };
    const int full = num_blocks / TILE_K * TILE_K;
    for (int src0 = 0; src0 < full; src0 += TILE_K)
      softmax_step(src0, std::integral_constant<int, TILE_K>{},
                   std::false_type{});
    // The blocks left over, fewer than TILE_K, go with the prefix.
    recv_add_attn_res_rms_norm_copy_one_below<TILE_K>(
        num_blocks - full,
        [&](auto left) { softmax_step(full, left, std::true_type{}); });
    float inv_den[ROWS];
#pragma unroll
    for (int m = 0; m < ROWS; ++m) inv_den[m] = 1.0f / softmax_denominator[m];
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j) acc[i][k][j] *= inv_den[i];
  }

  DTYPE result[ROWS][K][P];
  if (output_norm_weight_ptr != nullptr) {
    DTYPE output_norm_weight[1][K][P];
    recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
        output_norm_weight_ptr, 0, 0, offs_n, input_size_n, output_norm_weight);
    // The output's norm: the row's sum of squares (a pack past the row is
    // selected out), every thread's summed, then the row scaled by its
    // inverse RMS times the weight.
    float ss[1][1] = {{0.0f}};
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float ss_k = 0.0f;
#pragma unroll
      for (int j = 0; j < P; ++j) ss_k = fmaf(acc[0][k][j], acc[0][k][j], ss_k);
      ss[0][0] += pack_at(k) < input_size_n / P ? ss_k : 0.0f;
    }
    recv_add_attn_res_rms_norm_copy_block_sum<BLOCK_X, WAVE_SIZE>(ss);
    const float scale = rsqrtf(ss[0][0] * inv_hidden + output_eps);
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int j = 0; j < P; ++j)
        result[0][k][j] =
            static_cast<DTYPE>(acc[0][k][j] * scale *
                               static_cast<float>(output_norm_weight[0][k][j]));
  } else {
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < P; ++j)
          result[i][k][j] = static_cast<DTYPE>(acc[i][k][j]);
  }
  recv_add_attn_res_rms_norm_copy_store_row<BLOCK_X>(
      result, output_ptr, output_stride_m, offs_m, offs_n, input_size_n);
}

// THE OP'S STEP on a row whose sums are stored in the output. A row the
// block's registers hold is read and taken there; a wider one a span a trip:
// the prefix, the softmax's logits over the spans (kept in the block's
// shared memory), the output's norm over the spans, the output.
template <int TILE_K, int BLOCK_X, int WAVE_SIZE, int K, int P, bool CHUNKED,
          typename DTYPE>
DINLINE void recv_add_attn_res_rms_norm_copy_row_stored(
    const DTYPE* prefix_ptr, int64_t prefix_stride_m, const DTYPE* blocks_ptr,
    int64_t blocks_stride_m, int64_t blocks_stride_r,
    const DTYPE* norm_weight_ptr, const DTYPE* qk_weight_ptr,
    const DTYPE* output_norm_weight_ptr, DTYPE* prefix_output_ptr,
    int64_t prefix_output_stride_m, DTYPE* output_ptr, int64_t output_stride_m,
    DTYPE* block_output_ptr, int64_t block_output_stride_m, int input_size_m,
    int input_size_n, int offs_m, int num_blocks, float eps, float output_eps) {
  constexpr int ROWS = 1;
  constexpr int tile_n = K * P * BLOCK_X;
  const float inv_hidden = 1.0f / static_cast<float>(input_size_n);
  const DTYPE* const sum_ptr = output_ptr;
  const int64_t sum_stride_m = output_stride_m;
  if constexpr (CHUNKED) {
    const int n_all = input_size_n;
    const auto pack_at = [&](int k, int c) {
      return c / P + static_cast<int>(threadIdx.x) % BLOCK_X + k * BLOCK_X;
    };

    for (int c = 0; c < n_all; c += tile_n) {
      DTYPE d[ROWS][K][P];
      recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(sum_ptr, sum_stride_m,
                                                        offs_m, c, n_all, d);
      DTYPE new_prefix[ROWS][K][P];
      if (prefix_ptr != nullptr) {
        DTYPE old_prefix[ROWS][K][P];
        recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
            prefix_ptr, prefix_stride_m, offs_m, c, n_all, old_prefix);
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              new_prefix[i][k][j] =
                  static_cast<DTYPE>(static_cast<float>(old_prefix[i][k][j]) +
                                     static_cast<float>(d[i][k][j]));
      } else {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j) new_prefix[i][k][j] = d[i][k][j];
      }
      recv_add_attn_res_rms_norm_copy_store_row<BLOCK_X>(
          new_prefix, prefix_output_ptr, prefix_output_stride_m, offs_m, c,
          n_all);
      if (block_output_ptr != nullptr)
        recv_add_attn_res_rms_norm_copy_store_row<BLOCK_X>(
            new_prefix, block_output_ptr, block_output_stride_m, offs_m, c,
            n_all);
    }

    const auto source = [&](int src, int c, DTYPE(&v)[ROWS][K][P]) {
      const bool block = src < num_blocks;
      const DTYPE* const source_ptr = block ? blocks_ptr : prefix_output_ptr;
      recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
          source_ptr + int64_t{block ? src : 0} * (block ? blocks_stride_r : 0),
          block ? blocks_stride_m : prefix_output_stride_m, offs_m, c, n_all,
          v);
    };
    extern __shared__ float wide_logits[];
    const int sources = num_blocks + 1;
    float softmax_max[ROWS], softmax_denominator[ROWS];
#pragma unroll
    for (int m = 0; m < ROWS; ++m) {
      softmax_max[m] = -INFINITY;
      softmax_denominator[m] = 0.0f;
    }
    if (num_blocks != 0) {
      for (int src0 = 0; src0 < sources; src0 += TILE_K) {
        float sums[1][ROWS * 2 * TILE_K];
#pragma unroll
        for (int q = 0; q < ROWS * 2 * TILE_K; ++q) sums[0][q] = 0.0f;
        for (int c = 0; c < n_all; c += tile_n) {
          DTYPE norm_weight[1][K][P], qk_weight[1][K][P];
          recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
              norm_weight_ptr, 0, 0, c, n_all, norm_weight);
          recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
              qk_weight_ptr, 0, 0, c, n_all, qk_weight);
#pragma unroll
          for (int s = 0; s < TILE_K; ++s) {
            const int src = src0 + s < sources ? src0 + s : num_blocks;
            DTYPE v[ROWS][K][P];
            source(src, c, v);
#pragma unroll
            for (int m = 0; m < ROWS; ++m)
#pragma unroll
              for (int k = 0; k < K; ++k) {
                float ss_k = 0.0f, dw_k = 0.0f;
#pragma unroll
                for (int j = 0; j < P; ++j) {
                  const float x = static_cast<float>(v[m][k][j]);
                  ss_k = fmaf(x, x, ss_k);
                  dw_k = fmaf(x,
                              static_cast<float>(norm_weight[0][k][j]) *
                                  static_cast<float>(qk_weight[0][k][j]),
                              dw_k);
                }
                const bool in = pack_at(k, c) < n_all / P;
                sums[0][(m * TILE_K + s) * 2] += in ? ss_k : 0.0f;
                sums[0][(m * TILE_K + s) * 2 + 1] += in ? dw_k : 0.0f;
              }
          }
        }
        recv_add_attn_res_rms_norm_copy_block_sum<BLOCK_X, WAVE_SIZE>(sums);
#pragma unroll
        for (int m = 0; m < ROWS; ++m)
#pragma unroll
          for (int s = 0; s < TILE_K; ++s) {
            if (src0 + s >= sources) continue;
            const float logit =
                sums[0][(m * TILE_K + s) * 2 + 1] *
                rsqrtf(sums[0][(m * TILE_K + s) * 2] * inv_hidden + eps);
            if (threadIdx.x == 0) wide_logits[m * sources + src0 + s] = logit;
            const float new_max = fmaxf(softmax_max[m], logit);
            softmax_denominator[m] =
                softmax_denominator[m] * __expf(softmax_max[m] - new_max) +
                __expf(logit - new_max);
            softmax_max[m] = new_max;
          }
      }
      __syncthreads();
    }

    const auto mix = [&](int c, float (&acc)[ROWS][K][P]) {
      if (num_blocks == 0) {
        DTYPE v[ROWS][K][P];
        source(num_blocks, c, v);
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              acc[i][k][j] = static_cast<float>(v[i][k][j]);
        return;
      }
#pragma unroll
      for (int i = 0; i < ROWS; ++i)
#pragma unroll
        for (int k = 0; k < K; ++k)
#pragma unroll
          for (int j = 0; j < P; ++j) acc[i][k][j] = 0.0f;
      for (int src = 0; src < sources; ++src) {
        DTYPE v[ROWS][K][P];
        source(src, c, v);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
          const float p =
              __expf(wide_logits[i * sources + src] - softmax_max[i]) /
              softmax_denominator[i];
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              acc[i][k][j] =
                  fmaf(static_cast<float>(v[i][k][j]), p, acc[i][k][j]);
        }
      }
    };

    // The output's norm: the row's sum of squares over the spans (a pack past
    // the row is selected out), every thread's summed.
    float scale = 0.0f;
    if (output_norm_weight_ptr != nullptr) {
      float ss[1][1] = {{0.0f}};
      for (int c = 0; c < n_all; c += tile_n) {
        float acc[ROWS][K][P];
        mix(c, acc);
#pragma unroll
        for (int k = 0; k < K; ++k) {
          float ss_k = 0.0f;
#pragma unroll
          for (int j = 0; j < P; ++j)
            ss_k = fmaf(acc[0][k][j], acc[0][k][j], ss_k);
          ss[0][0] += pack_at(k, c) < n_all / P ? ss_k : 0.0f;
        }
      }
      recv_add_attn_res_rms_norm_copy_block_sum<BLOCK_X, WAVE_SIZE>(ss);
      scale = rsqrtf(ss[0][0] * inv_hidden + output_eps);
    }
    for (int c = 0; c < n_all; c += tile_n) {
      float acc[ROWS][K][P];
      mix(c, acc);
      DTYPE result[ROWS][K][P];
      if (output_norm_weight_ptr != nullptr) {
        DTYPE output_norm_weight[1][K][P];
        recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
            output_norm_weight_ptr, 0, 0, c, n_all, output_norm_weight);
#pragma unroll
        for (int k = 0; k < K; ++k)
#pragma unroll
          for (int j = 0; j < P; ++j)
            result[0][k][j] = static_cast<DTYPE>(
                acc[0][k][j] * scale *
                static_cast<float>(output_norm_weight[0][k][j]));
      } else {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
          for (int k = 0; k < K; ++k)
#pragma unroll
            for (int j = 0; j < P; ++j)
              result[i][k][j] = static_cast<DTYPE>(acc[i][k][j]);
      }
      recv_add_attn_res_rms_norm_copy_store_row<BLOCK_X>(
          result, output_ptr, output_stride_m, offs_m, c, n_all);
    }
    __syncthreads();

  } else {
    DTYPE sum[1][K][P];
    recv_add_attn_res_rms_norm_copy_load_row<BLOCK_X>(
        sum_ptr, sum_stride_m, offs_m, 0, input_size_n, sum);
    recv_add_attn_res_rms_norm_copy_row_in_registers<TILE_K, BLOCK_X,
                                                     WAVE_SIZE>(
        sum, prefix_ptr, prefix_stride_m, blocks_ptr, blocks_stride_m,
        blocks_stride_r, norm_weight_ptr, qk_weight_ptr, output_norm_weight_ptr,
        prefix_output_ptr, prefix_output_stride_m, output_ptr, output_stride_m,
        block_output_ptr, block_output_stride_m, input_size_m, input_size_n,
        offs_m, num_blocks, eps, output_eps);
  }
}

// A simple_push two-shot recv (the all-gather's): the phase's wait, then
// each of the phase's tiles of slice w, read from this rank's inbox at writer
// w's slot, at the rows of the block's k-th tile of the phase, in the step's
// bank, and stored into the output at slice w's place. A lane group a writer,
// w.
template <int TILE_K, bool CHUNKED, typename DTYPE, int WORLD, int TILE_N,
          int ROW_TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL, bool QUANTIZE_INT4,
          typename BUFFERS>
DINLINE void recv_add_attn_res_rms_norm_copy_simple_push(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* prefix_ptr, int64_t prefix_stride_m,
    int64_t prefix_stride_n, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    int num_blocks, float eps, float output_eps, BUFFERS& protocol_buffers,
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
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    recv_add_attn_res_rms_norm_copy_check_failed();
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
    recv_add_attn_res_rms_norm_copy_check_failed();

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
    recv_add_attn_res_rms_norm_copy_check_failed();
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
      recv_add_attn_res_rms_norm_copy_check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        recv_add_attn_res_rms_norm_copy_ptr_array_at(
            protocol_buffers.counters_ptr_array,
            protocol_buffers.counters_ptr_array_size, self) +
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
        recv_add_attn_res_rms_norm_copy_check_failed();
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
      if (!aborted && !here)
        recv_add_attn_res_rms_norm_copy_give_up(
            status_ptr, status_stride_field, protocol_buffers.status_size_field,
            Where::peer_barrier, self, static_cast<uint32_t>(tid), seen, next,
            waited);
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
              : recv_add_attn_res_rms_norm_copy_ptr_array_at(
                    protocol_buffers.inbox_ptr_array,
                    protocol_buffers.inbox_ptr_array_size, self)) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  const int64_t slot = int64_t{w} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4
          ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                   protocol_buffers.inbox_size_m,
                               protocol_buffers.inbox_size_n)
          : 0;
  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      recv_add_attn_res_rms_norm_copy_check_failed();
    [[maybe_unused]] const int row = 0;
    const int lo = tile * kTileN;
    const int end_w = min(share_w, lo + kTileN);
    if constexpr (QUANTIZE_INT4) {
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      uint32_t words[kInt4GroupPacks][2];
      recv_add_attn_res_rms_norm_copy_int4_get<TAIL>(
          inbox, slot + int64_t{k} * stride_m, scales_offset, tid % kLanes,
          max(end_w - lo, kInt4Group), words);
      DTYPE out[1][kInt4GroupPacks][kPackElems];
#pragma unroll
      for (int p = 0; p < kInt4GroupPacks; ++p)
        recv_add_attn_res_rms_norm_copy_dequantize_pack(words[p], out[0][p]);
      {
        // This thread's group of the piece (kInt4GroupPacks packs), written
        // where part w lies in the tensor, row-major. A group past the part's
        // end is not written; TAIL: nor a pack past it.
        static_assert(sizeof(V) == sizeof(u32x4),
                      "a pack is one 16-byte store");
        const int64_t first = int64_t{offset} + int64_t{w} * slice;
        const int g = lo / kInt4Group + tid % kLanes;
        const int groups =
            TAIL ? static_cast<int>(int4_groups(end_w)) : end_w / kInt4Group;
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
    recv_add_attn_res_rms_norm_copy_row_stored<
        TILE_K, BLOCK_X, WAVE_SIZE, kRowPacks, kRowPackElems, CHUNKED, DTYPE>(
        prefix_ptr, prefix_stride_m, blocks_ptr, blocks_stride_m,
        blocks_stride_r, norm_weight_ptr, qk_weight_ptr, output_norm_weight_ptr,
        prefix_output_ptr, prefix_output_stride_m, output_ptr, output_stride_m,
        block_output_ptr, block_output_stride_m, size_m, size_n, row,
        num_blocks, eps, output_eps);
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
}

// A simple_pull two-shot recv (the all-gather's): the phase's wait, then
// each of the phase's tiles of slice w, read from writer w's own inbox at its
// own slot (the sum it sent every rank, BROADCAST: stored once), at the rows
// of the block's k-th tile of the phase, in the step's bank, and stored into
// the output at slice w's place. A lane group a writer, w.
template <int TILE_K, bool CHUNKED, typename DTYPE, int WORLD, int TILE_N,
          int ROW_TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL, bool QUANTIZE_INT4,
          typename BUFFERS>
DINLINE void recv_add_attn_res_rms_norm_copy_simple_pull(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* prefix_ptr, int64_t prefix_stride_m,
    int64_t prefix_stride_n, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    int num_blocks, float eps, float output_eps, BUFFERS& protocol_buffers,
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
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    recv_add_attn_res_rms_norm_copy_check_failed();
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
    recv_add_attn_res_rms_norm_copy_check_failed();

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
    recv_add_attn_res_rms_norm_copy_check_failed();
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
      recv_add_attn_res_rms_norm_copy_check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        recv_add_attn_res_rms_norm_copy_ptr_array_at(
            protocol_buffers.counters_ptr_array,
            protocol_buffers.counters_ptr_array_size, self) +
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
        recv_add_attn_res_rms_norm_copy_check_failed();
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
      if (!aborted && !here)
        recv_add_attn_res_rms_norm_copy_give_up(
            status_ptr, status_stride_field, protocol_buffers.status_size_field,
            Where::peer_barrier, self, static_cast<uint32_t>(tid), seen, next,
            waited);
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
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
          : __builtin_amdgcn_ballot_w64(w != first_rank) == 0
              ? recv_add_attn_res_rms_norm_copy_ptr_array_at(
                    protocol_buffers.inbox_ptr_array,
                    protocol_buffers.inbox_ptr_array_size, first_rank)
              : recv_add_attn_res_rms_norm_copy_lane_ptr_array_at<void, WORLD>(
                    protocol_buffers.inbox_ptr_array,
                    protocol_buffers.inbox_ptr_array_size, w)) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot,
                stride_m = protocol_buffers.inbox_stride_m,
                stride_n = protocol_buffers.inbox_stride_n;
  const int64_t slot = int64_t{w} * stride_slot;

  [[maybe_unused]] const int64_t scales_offset =
      QUANTIZE_INT4
          ? int4_scales_offset(int64_t{protocol_buffers.inbox_size_slot} *
                                   protocol_buffers.inbox_size_m,
                               protocol_buffers.inbox_size_n)
          : 0;
  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      recv_add_attn_res_rms_norm_copy_check_failed();
    [[maybe_unused]] const int row = 0;
    const int lo = tile * kTileN;
    const int end_w = min(share_w, lo + kTileN);
    if constexpr (QUANTIZE_INT4) {
      // A recv reads at least a group, past the end when the share is empty
      // here: those values go nowhere.
      uint32_t words[kInt4GroupPacks][2];
      recv_add_attn_res_rms_norm_copy_int4_get<TAIL>(
          inbox, slot + int64_t{k} * stride_m, scales_offset, tid % kLanes,
          max(end_w - lo, kInt4Group), words);
      DTYPE out[1][kInt4GroupPacks][kPackElems];
#pragma unroll
      for (int p = 0; p < kInt4GroupPacks; ++p)
        recv_add_attn_res_rms_norm_copy_dequantize_pack(words[p], out[0][p]);
      {
        // This thread's group of the piece (kInt4GroupPacks packs), written
        // where part w lies in the tensor, row-major. A group past the part's
        // end is not written; TAIL: nor a pack past it.
        static_assert(sizeof(V) == sizeof(u32x4),
                      "a pack is one 16-byte store");
        const int64_t first = int64_t{offset} + int64_t{w} * slice;
        const int g = lo / kInt4Group + tid % kLanes;
        const int groups =
            TAIL ? static_cast<int>(int4_groups(end_w)) : end_w / kInt4Group;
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
    recv_add_attn_res_rms_norm_copy_row_stored<
        TILE_K, BLOCK_X, WAVE_SIZE, kRowPacks, kRowPackElems, CHUNKED, DTYPE>(
        prefix_ptr, prefix_stride_m, blocks_ptr, blocks_stride_m,
        blocks_stride_r, norm_weight_ptr, qk_weight_ptr, output_norm_weight_ptr,
        prefix_output_ptr, prefix_output_stride_m, output_ptr, output_stride_m,
        block_output_ptr, block_output_stride_m, size_m, size_n, row,
        num_blocks, eps, output_eps);
  (void)prefix_stride_n;
  (void)blocks_stride_n;
  (void)norm_weight_stride_n;
  (void)qk_weight_stride_n;
  (void)output_norm_weight_stride_n;
  (void)prefix_output_stride_n;
  (void)block_output_stride_n;
}

}  // namespace recv_add_attn_res_rms_norm_copy

}  // namespace internal

// TILE_N: the elements a group of threads moves a trip (a piece of a part).
// ROW_TILE_N: the elements of a row the block's registers hold, the op's
// step's span.
template <auto PROTOCOL, int TILE_K, bool CHUNKED, bool QUANTIZE_INT4,
          typename DTYPE, int WORLD, int TILE_N, int ROW_TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, bool CONTIGUOUS,
          bool TAIL, typename BUFFERS>
DINLINE void recv_add_attn_res_rms_norm_copy(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* prefix_ptr, int64_t prefix_stride_m,
    int64_t prefix_stride_n, const DTYPE* blocks_ptr, int64_t blocks_stride_m,
    int64_t blocks_stride_r, int64_t blocks_stride_n,
    const DTYPE* norm_weight_ptr, int64_t norm_weight_stride_n,
    const DTYPE* qk_weight_ptr, int64_t qk_weight_stride_n,
    const DTYPE* output_norm_weight_ptr, int64_t output_norm_weight_stride_n,
    DTYPE* prefix_output_ptr, int64_t prefix_output_stride_m,
    int64_t prefix_output_stride_n, DTYPE* block_output_ptr,
    int64_t block_output_stride_m, int64_t block_output_stride_n,
    int num_blocks, float eps, float output_eps, BUFFERS& protocol_buffers,
    int offset, int count) {
  using Protocol = decltype(PROTOCOL);
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the fused AttnRes is simple_push's or simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_add_attn_res_rms_norm_copy::
        recv_add_attn_res_rms_norm_copy_simple_push<
            TILE_K, CHUNKED, DTYPE, WORLD, TILE_N, ROW_TILE_N, BLOCK_X, BLOCK_Y,
            WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, QUANTIZE_INT4>(
            output_ptr, output_stride_m, output_stride_n, size_m, size_n,
            prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
            blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
            norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
            output_norm_weight_ptr, output_norm_weight_stride_n,
            prefix_output_ptr, prefix_output_stride_m, prefix_output_stride_n,
            block_output_ptr, block_output_stride_m, block_output_stride_n,
            num_blocks, eps, output_eps, protocol_buffers, offset, count);
  else
    internal::recv_add_attn_res_rms_norm_copy::
        recv_add_attn_res_rms_norm_copy_simple_pull<
            TILE_K, CHUNKED, DTYPE, WORLD, TILE_N, ROW_TILE_N, BLOCK_X, BLOCK_Y,
            WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, QUANTIZE_INT4>(
            output_ptr, output_stride_m, output_stride_n, size_m, size_n,
            prefix_ptr, prefix_stride_m, prefix_stride_n, blocks_ptr,
            blocks_stride_m, blocks_stride_r, blocks_stride_n, norm_weight_ptr,
            norm_weight_stride_n, qk_weight_ptr, qk_weight_stride_n,
            output_norm_weight_ptr, output_norm_weight_stride_n,
            prefix_output_ptr, prefix_output_stride_m, prefix_output_stride_n,
            block_output_ptr, block_output_stride_m, block_output_stride_n,
            num_blocks, eps, output_eps, protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
