#pragma once

// A one-shot's last step: every peer's copy of the block's chunk in, summed,
// written to the output. One function a protocol (namespace internal), each all
// of its protocol: the wait, where the chunk's pieces are, the pieces moved,
// the post. The public function only picks the protocol's.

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
namespace recv_reduce_copy {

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
recv_reduce_copy_check_failed(const char* file = __builtin_FILE(),
                              int line = __builtin_LINE()) {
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
recv_reduce_copy_ptr_array_at(T* const* x_ptr_array, int x_ptr_array_size,
                              int r) {
  r = __builtin_amdgcn_readfirstlane(r);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (r < 0 || r >= x_ptr_array_size))
    recv_reduce_copy_check_failed();
  typedef T* Entry;
  return reinterpret_cast<std::conditional_t<std::is_void_v<U>, T, U>*>(
      ((const __attribute__((address_space(4))) Entry*)x_ptr_array)[r]);
}

DINLINE void recv_reduce_copy_give_up(uint32_t* status_ptr,
                                      int64_t status_stride_field,
                                      int status_size_field, Where where,
                                      int rank, uint32_t peer, uint32_t count,
                                      uint32_t want, uint64_t waited) {
  const auto word = [&](StatusField f) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int64_t>(f) < 0 ||
         static_cast<int64_t>(f) >= status_size_field))
      recv_reduce_copy_check_failed();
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

// INT4 decode, this file's own: a word of 8 values and its group's fp16 scale
// to a pack.
template <typename U, int P>
DINLINE void recv_reduce_copy_dequantize_pack(const uint32_t (&encoded)[2],
                                              U (&output)[P]) {
  const uint32_t word = encoded[0];
  const float scale = static_cast<float>(
      __builtin_bit_cast(__fp16, static_cast<uint16_t>(encoded[1])));
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      ((encoded[1] >> 16) != 0 || !__builtin_isfinite(scale)))
    recv_reduce_copy_check_failed();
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

// An LL one-shot recv_reduce_copy: the phase's tile (a block's one, `first`),
// every rank's copy of it in this rank's inbox, at the block's own row, in
// the bank of the tile's step: the next after the one the block's last tile
// left, read from the wave's slot (STEPS), and written back once the tile is
// read. Each line is polled until it carries its row's step (the data is the
// signal: there is no separate wait). A block of BLOCK_Y rows of threads, each
// the same tile: row y reads the copies of writers y * kRanks on, then the
// rows exchange them. The copies summed in float, in rank order, rounded once
// and stored into the output.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void recv_reduce_copy_ll(DTYPE* output_ptr, int64_t output_stride_m,
                                 int64_t output_stride_n, int size_m,
                                 int size_n, BUFFERS& protocol_buffers,
                                 int offset, int count) {
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
  static_assert(WORLD % BLOCK_Y == 0,
                "rows of threads read every writer's copy, whole rows each");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRanks = WORLD / BLOCK_Y;
  constexpr int kRows = 1;
  constexpr int kThreadsM = 1;
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems =
      kTilePackElems<Protocol::ll, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using Got = DTYPE[kRanks][kRows][kPacks][kPackElems];
  using V = vec<DTYPE, kPackElems>;
  constexpr int kLines = QUANTIZE_INT4 || sizeof(V) <= kLinePayloadBytes
                             ? 1
                             : sizeof(V) / kLinePayloadBytes;
  static_assert((QUANTIZE_INT4 ? kPackElems == kInt4Group / kInt4GroupPacks
                               : sizeof(V) <= kLinePayloadBytes ||
                                     sizeof(V) % kLinePayloadBytes == 0) &&
                    kLines >= 1 && kLines <= 2 && sizeof(u32x4) == kLineBytes,
                "a pack is one or two lines, an INT4 pack a word of 8 values");
  constexpr int kLineScale = kLineBytes / kLinePayloadBytes;
  (void)count;

  // The phase's tile.
  const int rows = TILE_M;
  const int cols = min(kTileN, count - 0);

  // This wave's step (STEPS), and the tile's: the next after the one the
  // block's last tile left (CONNECTION, types.cuh), of each row that exists.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    recv_reduce_copy_check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave;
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
      writer + kRanks > protocol_buffers.inbox_size_slot)
    recv_reduce_copy_check_failed();
  const int self = protocol_buffers.rank;
  const void* const inbox =
      __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
              protocol_buffers.inbox_ptr_array_size == 1
          ? protocol_buffers.inbox_ptr_array[0]
          : recv_reduce_copy_ptr_array_at(protocol_buffers.inbox_ptr_array,
                                          protocol_buffers.inbox_ptr_array_size,
                                          self);
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot;
  const int inbox_m = protocol_buffers.inbox_size_m;
  const char* const from =
      reinterpret_cast<const char*>(inbox) +
      int64_t{writer} * stride_slot * int64_t{sizeof(DTYPE)} * kLineScale;
  const uint32_t slot_bytes =
      static_cast<uint32_t>(stride_slot * int64_t{sizeof(DTYPE)} * kLineScale);
  const uint32_t half = static_cast<uint32_t>(protocol_buffers.inbox_stride_m *
                                              int64_t{sizeof(DTYPE)});
  const int bank_rows = inbox_m / kLlBanks;

  // Each line's place, and whether it is the tile's (a lane past it reads the
  // last pack and waits on nothing).
  uint32_t line_at[kRows][kPacks];
  bool waits[kRows][kPacks];
#pragma unroll
  for (int i = 0; i < kRows; ++i)
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      const int row =
          row_in + static_cast<int>(flags[i] % kLlBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (row < 0 || row >= inbox_m || flags[i] == 0))
        recv_reduce_copy_check_failed();
      const int n = tid % kThreadsN + p * kThreadsN;
      const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
      line_at[i][p] = static_cast<uint32_t>(row) * half * kLineScale +
                      static_cast<uint32_t>(pack) * uint32_t{kLineBytes};
      waits[i][p] = row_in < clip_m && n < cols / kPackElems;
    }

  // Polled until every line the tile has carries its row's step.
  uint32_t* const status_ptr = protocol_buffers.status_ptr;
  const int64_t status_stride_field = protocol_buffers.status_stride_field;
  u32x4 got[kRanks][kRows][kPacks][kLines];
  const uint64_t t0 = wall_clock64();
  for (uint32_t n = 1;; ++n) {
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int p = 0; p < kPacks; ++p)
#pragma unroll
          for (int h = 0; h < kLines; ++h) {
            uint32_t at = static_cast<uint32_t>(c) * slot_bytes +
                          line_at[i][p] + h * half;
            asm volatile("" : "+v"(at));
            got[c][i][p][h] =
                __builtin_nontemporal_load((const global_u32x4*)(from + at));
          }

    asm volatile("" ::: "memory");
    bool missing = false;
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int p = 0; p < kPacks; ++p)
#pragma unroll
          for (int h = 0; h < kLines; ++h)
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
      for (int c = 0; c < kRanks; ++c)
#pragma unroll
        for (int i = 0; i < kRows; ++i)
#pragma unroll
          for (int p = 0; p < kPacks; ++p)
#pragma unroll
            for (int h = 0; h < kLines; ++h)
              if (waits[i][p] && (got[c][i][p][h][1] != flags[i] ||
                                  got[c][i][p][h][3] != flags[i])) {
                peer = writer + c;
                seen = got[c][i][p][h][1];
                want = flags[i];
              }
      recv_reduce_copy_give_up(status_ptr, status_stride_field,
                               protocol_buffers.status_size_field, Where::start,
                               self, peer, seen, want, waited);
    }
    __builtin_amdgcn_endpgm();
  }

  // The data, out of the lines' halves: into every rank's copies (one row of
  // threads), or this row's (several, exchanged next).
  DTYPE copies[WORLD][kRows][kPacks][kPackElems];
  Got row_copies;
  Got& into = BLOCK_Y == 1 ? reinterpret_cast<Got&>(copies) : row_copies;
#pragma unroll
  for (int c = 0; c < kRanks; ++c)
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        if constexpr (QUANTIZE_INT4) {
          // A line past the tile was not waited for and holds whatever the
          // inbox last held: it goes nowhere, so it is not decoded (a
          // checked build's dequantize rejects a scale no rank wrote).
          if (!waits[i][p]) {
#pragma unroll
            for (int j = 0; j < kPackElems; ++j) into[c][i][p][j] = {};
            continue;
          }
          uint32_t line[4];
          // Copy the payload out whole. Reading it as vector elements
          // decoded the wrong word.
          __builtin_memcpy(line, &got[c][i][p][0], sizeof(line));
          const uint32_t encoded[2] = {line[0], line[2]};
          recv_reduce_copy_dequantize_pack(encoded, into[c][i][p]);
        } else {
          uint32_t words[2 * kLines];
#pragma unroll
          for (int h = 0; h < kLines; ++h) {
            words[2 * h] = got[c][i][p][h][0];
            words[2 * h + 1] = got[c][i][p][h][2];
          }
          __builtin_memcpy(into[c][i][p], words, sizeof(V));
        }
      }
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
          block_steps + int64_t{lane} * protocol_buffers.steps_stride_wave,
          advanced, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }

  // Summed in float, in rank order, rounded once, and stored.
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
  // This thread's packs of the piece, written where the range lies in the
  // tensor, row-major; a pack past the range's end is not written.
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
    const int n =
        0 / kPackElems + static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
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

// A Lamport one-shot recv_reduce_copy: the phase's tile (a block's one,
// `first`), every rank's copy of it in this rank's inbox, at the block's own
// row, in the bank of the tile's step: the next after the one the block's
// last tile left, read from the wave's slot (STEPS), and written back once the
// tile is read. Each pack is polled until no element is the sentinel (the data
// is the signal: there is no separate wait), then re-armed. A block of BLOCK_Y
// rows of threads, each the same tile: row y reads the copies of writers
// y * kRanks on, then the rows exchange them. The copies summed in float, in
// rank order, rounded once and stored into the output.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void recv_reduce_copy_lamport(DTYPE* output_ptr,
                                      int64_t output_stride_m,
                                      int64_t output_stride_n, int size_m,
                                      int size_n, BUFFERS& protocol_buffers,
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

  // The phase's tile.
  const int rows = TILE_M;
  const int cols = min(kTileN, count - 0);

  // This wave's step (STEPS), and the tile's: the next after the one the
  // block's last tile left (CONNECTION, types.cuh), of each row that exists.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    recv_reduce_copy_check_failed();
  uint32_t* const block_steps =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{wave} * protocol_buffers.steps_stride_wave;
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
      writer + kRanks > protocol_buffers.inbox_size_slot)
    recv_reduce_copy_check_failed();
  const int self = protocol_buffers.rank;
  const void* const inbox =
      __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
              protocol_buffers.inbox_ptr_array_size == 1
          ? protocol_buffers.inbox_ptr_array[0]
          : recv_reduce_copy_ptr_array_at(protocol_buffers.inbox_ptr_array,
                                          protocol_buffers.inbox_ptr_array_size,
                                          self);
  const int64_t stride_slot = protocol_buffers.inbox_stride_slot;
  const int inbox_m = protocol_buffers.inbox_size_m;
  char* const from = const_cast<char*>(reinterpret_cast<const char*>(inbox)) +
                     int64_t{writer} * stride_slot * int64_t{sizeof(DTYPE)};
  const uint32_t slot_bytes =
      static_cast<uint32_t>(stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});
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
        recv_reduce_copy_check_failed();
      const int n = tid % kThreadsN + p * kThreadsN;
      const int pack = n < cols / kPackElems ? n : cols / kPackElems - 1;
      at[i][p] = static_cast<uint32_t>(row) * row_bytes +
                 static_cast<uint32_t>(pack) * uint32_t{sizeof(V)};
      waits[i][p] = row_in < clip_m && n < cols / kPackElems;
    }

  // Polled until no pack the tile has holds the sentinel.
  uint32_t* const status_ptr = protocol_buffers.status_ptr;
  const int64_t status_stride_field = protocol_buffers.status_stride_field;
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
      recv_reduce_copy_give_up(status_ptr, status_stride_field,
                               protocol_buffers.status_size_field, Where::start,
                               self, peer, kLamportEmpty, flags[0], waited);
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
          block_steps + int64_t{lane} * protocol_buffers.steps_stride_wave,
          advanced, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }

  // Summed in float, in rank order, rounded once, and stored.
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
  // This thread's packs of the piece, written where the range lies in the
  // tensor, row-major; a pack past the range's end is not written.
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
    const int n =
        0 / kPackElems + static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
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

// A simple_push one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in this rank's inbox at the writer's
// slot, at the row of the block's k-th tile of the phase, in the step's bank;
// summed in float, in rank order, rounded once, and stored into the output.
// Nothing is posted (the next phase's send_all posts).
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void recv_reduce_copy_simple_push(DTYPE* output_ptr,
                                          int64_t output_stride_m,
                                          int64_t output_stride_n, int size_m,
                                          int size_n, BUFFERS& protocol_buffers,
                                          int offset, int count) {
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
    recv_reduce_copy_check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    recv_reduce_copy_check_failed();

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
    recv_reduce_copy_check_failed();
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
      recv_reduce_copy_check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        recv_reduce_copy_ptr_array_at(protocol_buffers.counters_ptr_array,
                                      protocol_buffers.counters_ptr_array_size,
                                      self) +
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
        recv_reduce_copy_check_failed();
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
        recv_reduce_copy_give_up(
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
  // This rank's own inbox: its address is scalar; writer c's copy at slot c.
  const char* const inbox =
      static_cast<const char*>(
          __builtin_constant_p(protocol_buffers.inbox_ptr_array_size) &&
                  protocol_buffers.inbox_ptr_array_size == 1
              ? protocol_buffers.inbox_ptr_array[0]
              : recv_reduce_copy_ptr_array_at(
                    protocol_buffers.inbox_ptr_array,
                    protocol_buffers.inbox_ptr_array_size, self)) +
      region;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      recv_reduce_copy_check_failed();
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

// A simple_pull one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in its writer's own inbox at this
// rank's slot, at the row of the block's k-th tile of the phase, in the step's
// bank; summed in float, in rank order, rounded once, and stored into the
// output. Nothing is posted (the next phase's send_all posts).
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void recv_reduce_copy_simple_pull(DTYPE* output_ptr,
                                          int64_t output_stride_m,
                                          int64_t output_stride_n, int size_m,
                                          int size_n, BUFFERS& protocol_buffers,
                                          int offset, int count) {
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
    recv_reduce_copy_check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    recv_reduce_copy_check_failed();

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
    recv_reduce_copy_check_failed();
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
      recv_reduce_copy_check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        recv_reduce_copy_ptr_array_at(protocol_buffers.counters_ptr_array,
                                      protocol_buffers.counters_ptr_array_size,
                                      self) +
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
        recv_reduce_copy_check_failed();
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
        recv_reduce_copy_give_up(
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
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const uint32_t slot_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)});
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      recv_reduce_copy_check_failed();
    const int cols = min(kTileN, count - tile * kTileN);
    DTYPE copies[WORLD][1][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < WORLD; ++c) {
      // Writer c's copy, in its own inbox, at this rank's slot.
      const char* const from = recv_reduce_copy_ptr_array_at(
                                   protocol_buffers.inbox_ptr_array,
                                   protocol_buffers.inbox_ptr_array_size, c) +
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

}  // namespace recv_reduce_copy

}  // namespace internal

// A one-shot's recv_reduce_copy, a phase of it: the block's tiles first,
// first + grid, ... (tiles of them, TILE_M x TILE_N of the size_m x size_n
// output, a Simple phase a chunk's rows of them, an LL or Lamport phase one),
// every rank's copy of each received, summed in float in rank order, rounded
// once and stored into the output, by PROTOCOL's leaf. A Simple phase waits
// first; LL and Lamport poll their data. Each advances the step; nothing is
// posted (the next phase's send_all posts).
template <auto PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, typename BUFFERS>
DINLINE void recv_reduce_copy(DTYPE* output_ptr, int64_t output_stride_m,
                              int64_t output_stride_n, int size_m, int size_n,
                              BUFFERS& protocol_buffers, int offset,
                              int count) {
  using Protocol = decltype(PROTOCOL);
  if constexpr (PROTOCOL == Protocol::ll)
    internal::recv_reduce_copy::recv_reduce_copy_ll<
        QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
        WAVE_SIZE, PACK_BYTES>(output_ptr, output_stride_m, output_stride_n,
                               size_m, size_n, protocol_buffers, offset, count);
  else if constexpr (PROTOCOL == Protocol::lamport)
    internal::recv_reduce_copy::recv_reduce_copy_lamport<
        QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
        WAVE_SIZE, PACK_BYTES>(output_ptr, output_stride_m, output_stride_n,
                               size_m, size_n, protocol_buffers, offset, count);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_reduce_copy::recv_reduce_copy_simple_push<
        QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
        WAVE_SIZE, PACK_BYTES>(output_ptr, output_stride_m, output_stride_n,
                               size_m, size_n, protocol_buffers, offset, count);
  else
    internal::recv_reduce_copy::recv_reduce_copy_simple_pull<
        QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
        WAVE_SIZE, PACK_BYTES>(output_ptr, output_stride_m, output_stride_n,
                               size_m, size_n, protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
