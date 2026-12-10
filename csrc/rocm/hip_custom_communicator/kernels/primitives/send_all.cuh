#pragma once

// A one-shot's first step: every peer the block's whole chunk.
// One function a protocol (namespace internal), each all of its protocol: the
// wait, where the chunk's pieces are, the pieces moved, the post. The public
// function only picks the protocol's.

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
namespace send_all {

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
send_all_check_failed(const char* file = __builtin_FILE(),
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
DINLINE std::conditional_t<std::is_void_v<U>, T, U>* send_all_ptr_array_at(
    T* const* x_ptr_array, int x_ptr_array_size, int r) {
  r = __builtin_amdgcn_readfirstlane(r);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (r < 0 || r >= x_ptr_array_size))
    send_all_check_failed();
  typedef T* Entry;
  return reinterpret_cast<std::conditional_t<std::is_void_v<U>, T, U>*>(
      ((const __attribute__((address_space(4))) Entry*)x_ptr_array)[r]);
}

template <typename U, int WORLD, typename T>
DINLINE std::conditional_t<std::is_void_v<U>, T, U>* send_all_lane_ptr_array_at(
    T* const* x_ptr_array, int x_ptr_array_size, int r) {
  static_assert(WORLD >= 1, "a world has a rank");
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (WORLD - 1 < 0 || WORLD - 1 >= x_ptr_array_size))
    send_all_check_failed();
  const auto scalar = [](T* p) {
    const auto u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo =
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi =
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
    return (uint64_t{hi} << 32) | lo;
  };
  uint64_t at = scalar(send_all_ptr_array_at(x_ptr_array, x_ptr_array_size, 0));
#pragma unroll
  for (int k = 1; k < WORLD; ++k) {
    const uint64_t p =
        scalar(send_all_ptr_array_at(x_ptr_array, x_ptr_array_size, k));
    at = r == k ? p : at;
  }
  auto* const global =
      reinterpret_cast<__attribute__((address_space(1))) char*>(at);
  return reinterpret_cast<std::conditional_t<std::is_void_v<U>, T, U>*>(
      (char*)global);
}

// INT4 encode, this file's own (a pack a thread, its group the packs of four
// lanes): each pack to a word of 8 values, 4 bits a value, and the group's fp16
// scale.
template <typename T, int P>
DINLINE void send_all_quantize_pack(const T (&input)[1][P],
                                    uint32_t (&encoded)[1][2]) {
  static_assert(P * 4 == 32, "a pack is one word of 8 values");
  float x[1][P];
  // The group's value of greatest magnitude, sign kept.
  uint32_t key = 0;
#pragma unroll
  for (int k = 0; k < 1; ++k)
#pragma unroll
    for (int j = 0; j < P; ++j) {
      x[k][j] = static_cast<float>(input[k][j]);
      const uint32_t bits = __builtin_bit_cast(uint32_t, x[k][j]);
      key = max(key, (bits << 1) | (bits >> 31));
    }
  // The group's extreme is its four lanes'.
  key = max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                     static_cast<int>(key), 0xb1, 0xf, 0xf, false)));
  key = max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                     static_cast<int>(key), 0x4e, 0xf, 0xf, false)));
  const float extreme = __builtin_bit_cast(float, (key >> 1) | (key << 31));
  // The signed extreme lands on the lowest level, so it is never clipped.
  const float scale = static_cast<float>(static_cast<__fp16>(
      fminf(fmaxf(extreme * (1.0f / kInt4Lowest), -65504.0f), 65504.0f)));
  const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
  const uint32_t scale_bits =
      __builtin_bit_cast(uint16_t, static_cast<__fp16>(scale));
  constexpr float kLowest = 12582912.0f;
  constexpr float kBias = -kInt4Lowest;
  constexpr float kLevels = kInt4Highest - kInt4Lowest;
#pragma unroll
  for (int k = 0; k < 1; ++k) {
    uint32_t q[P];
#pragma unroll
    for (int p = 0; p < P / 2; ++p) {
#pragma clang fp contract(off)
      const f32x2 y = f32x2{x[k][2 * p], x[k][2 * p + 1]} * f32x2{inv, inv} +
                      f32x2{kLowest + kBias, kLowest + kBias};
#pragma unroll
      for (int e = 0; e < 2; ++e)
        q[2 * p + e] = __builtin_bit_cast(
            uint32_t,
            __builtin_amdgcn_fmed3f(y[e], kLowest, kLowest + kLevels));
    }
    // Two values a byte, then the bytes into the word.
    uint32_t even_low, even_high, odd_low, odd_high;
    asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(even_low) : "v"(q[2]), "v"(q[0]));
    asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(even_high) : "v"(q[6]), "v"(q[4]));
    asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(odd_low) : "v"(q[3]), "v"(q[1]));
    asm("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(odd_high) : "v"(q[7]), "v"(q[5]));
    encoded[k][0] = __builtin_amdgcn_perm(
        __builtin_amdgcn_perm(odd_high, odd_low, 0x0c0c0400u),
        __builtin_amdgcn_perm(even_high, even_low, 0x0c0c0400u), 0x05040100u);
    encoded[k][1] = scale_bits;
  }
}

// An LL one-shot send_all: the phase's tile (a block's one, `first`), loaded
// from the input (INT4: quantized once), to every rank, at this rank's slot of
// its inbox, at the block's own row, in the bank of the tile's step: the next
// after the one the block's last tile left, read from the wave's slot (STEPS).
// Half of each line is the data, half its row's step: the data is the signal,
// so nothing is posted.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void send_all_ll(const DTYPE* input_ptr, int64_t input_stride_m,
                         int64_t input_stride_n, int size_m, int size_n,
                         BUFFERS& protocol_buffers, int offset, int count) {
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRows = 1;
  constexpr int kThreadsM = 1;
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems =
      kTilePackElems<Protocol::ll, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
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
  constexpr int64_t kElemBytes = QUANTIZE_INT4 ? 2 : int64_t{sizeof(DTYPE)};
  (void)count;

  // The phase's tile, loaded (and quantized once, to every rank).
  const int rows = TILE_M;
  const int cols = min(kTileN, count - 0);
  DTYPE mine[kRows][kPacks][kPackElems];
  // This thread's packs of the piece, read where the range lies in the tensor,
  // row-major (a pack past the range's end reads the range's last).
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
    const int n =
        0 / kPackElems + static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
    const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
    const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
    const DTYPE* at = input_ptr + e * input_stride_n;
    if (input_stride_m != int64_t{size_n} * input_stride_n) {
      const int64_t row = e / size_n;
      at = input_ptr + row * input_stride_m +
           (e - row * size_n) * input_stride_n;
    }
    const Raw raw = *(const __attribute__((address_space(1))) Raw*)(at);
    __builtin_memcpy(mine[0][p], &raw, sizeof(raw));
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  [[maybe_unused]] uint32_t payload[kRows][kPacks][2];
  if constexpr (QUANTIZE_INT4) {
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
      for (int p = 0; p < kPacks; ++p)
        send_all_quantize_pack(
            reinterpret_cast<const DTYPE(&)[1][kPackElems]>(mine[i][p]),
            reinterpret_cast<uint32_t (&)[1][2]>(payload[i][p]));
  }

  // This rank's slot in each receiver's inbox.
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    send_all_check_failed();
  const int inbox_m = protocol_buffers.inbox_size_m;
  const int bank_rows = inbox_m / kLlBanks;
  const uint32_t half =
      static_cast<uint32_t>(protocol_buffers.inbox_stride_m * kElemBytes);
  const int64_t slot_bytes = int64_t{self} *
                             protocol_buffers.inbox_stride_slot * kElemBytes *
                             kLineScale;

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
    send_all_check_failed();
  uint32_t* const step_at =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
      int64_t{wave} * protocol_buffers.steps_stride_wave;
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
    // Left in a vector register: a readfirstlane is convergent, so a send to
    // each rank would keep its own, the sends' stores could not share a
    // branch, and each rank's address load would wait in its own.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }

  // Every rank.
#pragma unroll
  for (int r = 0; r < WORLD; ++r) {
    // A block of BLOCK_Y rows of threads sends to r from the row that receives
    // its copy (recv_reduce_copy's rows): row r / (WORLD / BLOCK_Y).
    if constexpr (BLOCK_Y > 1)
      if (r / (WORLD / BLOCK_Y) !=
          __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)))
        continue;
    // One peer for the wave: its memory's address is scalar.
    const int owner = __builtin_amdgcn_readfirstlane(r);
    char* const slot =
        send_all_ptr_array_at(protocol_buffers.inbox_ptr_array,
                              protocol_buffers.inbox_ptr_array_size, owner) +
        slot_bytes;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      if (!(kRows == 1 && kThreadsM == 1) && row_in >= clip_m) continue;
      const int row =
          row_in + static_cast<int>(flags[i] % kLlBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (row >= inbox_m || flags[i] == 0))
        send_all_check_failed();
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        // A lane past the tile stores nothing: recv_reduce_copy waits on the
        // tile's lanes alone, and a lane clamped onto the last pack wrote that
        // line with its own wave's flag, so a wave a step behind tore a later
        // step's line (block 256 at tile 512: a whole wave past the tile;
        // 2026-12-03).
        if (col >= cols / kPackElems) continue;
        uint32_t words[2 * kLines] = {};
        if constexpr (QUANTIZE_INT4) {
          words[0] = payload[i][p][0];
          words[1] = payload[i][p][1];
        } else {
          __builtin_memcpy(words, mine[i][p], sizeof(V));
        }
        uint32_t at = static_cast<uint32_t>(row) * half * kLineScale +
                      static_cast<uint32_t>(col) * uint32_t{kLineBytes};
        asm volatile("" : "+v"(at));
#pragma unroll
        for (int h = 0; h < kLines; ++h)
          __builtin_nontemporal_store(
              // The flag is in both 8-byte halves, so a reader that sees both
              // has the whole line.
              u32x4{words[2 * h], flags[i], words[2 * h + 1], flags[i]},
              (global_u32x4*)(slot + at + h * half));
      }
    }
  }
}

// A Lamport one-shot send_all: the phase's tile (a block's one, `first`),
// loaded from the input, to every rank, at this rank's slot of its inbox, at
// the block's own row, in the bank of the tile's step: the next after the one
// the block's last tile left, read from the wave's slot (STEPS). Each pack
// goes whole, a sentinel element made 0x7fff: the data is the signal, so
// nothing is posted.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void send_all_lamport(const DTYPE* input_ptr, int64_t input_stride_m,
                              int64_t input_stride_n, int size_m, int size_n,
                              BUFFERS& protocol_buffers, int offset,
                              int count) {
  static_assert(TILE_M == 1, "a connection's step is one inbox row's");
  static_assert(!QUANTIZE_INT4 && sizeof(DTYPE) == 2,
                "the sentinel is a 2-byte NaN");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == WAVE_SIZE,
                "the compiler's wave is not the one handed");
#endif
  constexpr int kRows = 1;
  constexpr int kThreadsM = 1;
  constexpr int kThreadsN = BLOCK_X;
  constexpr int kPackElems =
      kTilePackElems<Protocol::lamport, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  using V = vec<DTYPE, kPackElems>;
  using W = raw_t<sizeof(V)>;
  constexpr int kHalves = sizeof(V) / 2;
  (void)count;

  // The phase's tile, loaded.
  const int rows = TILE_M;
  const int cols = min(kTileN, count - 0);
  DTYPE mine[kRows][kPacks][kPackElems];
  // This thread's packs of the piece, read where the range lies in the tensor,
  // row-major (a pack past the range's end reads the range's last).
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
    const int n =
        0 / kPackElems + static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
    const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
    const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
    const DTYPE* at = input_ptr + e * input_stride_n;
    if (input_stride_m != int64_t{size_n} * input_stride_n) {
      const int64_t row = e / size_n;
      at = input_ptr + row * input_stride_m +
           (e - row * size_n) * input_stride_n;
    }
    const Raw raw = *(const __attribute__((address_space(1))) Raw*)(at);
    __builtin_memcpy(mine[0][p], &raw, sizeof(raw));
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);

  // This rank's slot in each receiver's inbox.
  const int self = protocol_buffers.rank;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (self < 0 || self >= protocol_buffers.inbox_size_slot))
    send_all_check_failed();
  const int inbox_m = protocol_buffers.inbox_size_m;
  const int bank_rows = inbox_m / kLamportBanks;
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});
  const int64_t slot_bytes = int64_t{self} *
                             protocol_buffers.inbox_stride_slot *
                             int64_t{sizeof(DTYPE)};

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
    send_all_check_failed();
  uint32_t* const step_at =
      protocol_buffers.steps_ptr +
      int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
      int64_t{wave} * protocol_buffers.steps_stride_wave;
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
    // Left in a vector register: a readfirstlane is convergent, so a send to
    // each rank would keep its own, the sends' stores could not share a
    // branch, and each rank's address load would wait in its own.
    flags[i] = row < clip_m ? (last == kLastStep ? 3u : last + 1u) : last;
  }

  // Every rank.
#pragma unroll
  for (int r = 0; r < WORLD; ++r) {
    // A block of BLOCK_Y rows of threads sends to r from the row that receives
    // its copy (recv_reduce_copy's rows): row r / (WORLD / BLOCK_Y).
    if constexpr (BLOCK_Y > 1)
      if (r / (WORLD / BLOCK_Y) !=
          __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y)))
        continue;
    // One peer for the wave: its memory's address is scalar.
    const int owner = __builtin_amdgcn_readfirstlane(r);
    char* const slot =
        send_all_ptr_array_at(protocol_buffers.inbox_ptr_array,
                              protocol_buffers.inbox_ptr_array_size, owner) +
        slot_bytes;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int row_in =
          offs_m + (kThreadsM == 1 ? i : tid / kThreadsN + i * kThreadsM);
      if (!(kRows == 1 && kThreadsM == 1) && row_in >= clip_m) continue;
      const int row =
          row_in + static_cast<int>(flags[i] % kLamportBanks) * bank_rows;
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (row >= inbox_m || flags[i] == 0))
        send_all_check_failed();
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        uint16_t h[kHalves];
        __builtin_memcpy(h, mine[i][p], sizeof(h));
#pragma unroll
        for (int e = 0; e < kHalves; ++e)
          if (h[e] == kLamportEmpty) h[e] = 0x7fff;
        W w;
        __builtin_memcpy(&w, h, sizeof(w));
        uint32_t at = static_cast<uint32_t>(row) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        __builtin_nontemporal_store(
            w, (__attribute__((address_space(1))) W*)(slot + at));
      }
    }
  }
}

// A simple_push one-shot send_all: each of the phase's tiles, loaded from the
// input, into every rank's inbox at this rank's slot, at the row of the
// block's k-th tile of the phase, in the next step's bank, one receiver a
// wave; then the phase posted, one added to every peer's counters (their tail
// from this rank, COUNTERS), once, however many tiles the block had.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void send_all_simple_push(const DTYPE* input_ptr,
                                  int64_t input_stride_m,
                                  int64_t input_stride_n, int size_m,
                                  int size_n, BUFFERS& protocol_buffers,
                                  int offset, int count) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_push tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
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
    send_all_check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    send_all_check_failed();

  // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
  // the wave's slot once a launch, then the waits'.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE, "a peer a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    send_all_check_failed();
  if (protocol_buffers.step == 0)
    protocol_buffers.step = __scoped_atomic_load_n(
        protocol_buffers.steps_ptr +
            int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
            int64_t{wave} * protocol_buffers.steps_stride_wave,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  // The tiles' rows, in the next step's bank; the Simple step wraps plainly.
  const uint32_t next = protocol_buffers.step + 1u;
  // The block's own region (REGIONS) in it.
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(next % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t slot_offset = region + int64_t{self} *
                                           protocol_buffers.inbox_stride_slot *
                                           int64_t{sizeof(DTYPE)};
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      send_all_check_failed();
    const int cols = min(kTileN, count - tile * kTileN);
    DTYPE mine[1][kPacks][kPackElems];
    // This thread's packs of the piece, read where the range lies in the
    // tensor, row-major (a pack past the range's end reads the range's last).
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
      const int n = tile * kTileN / kPackElems +
                    static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
      const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
      const DTYPE* at = input_ptr + e * input_stride_n;
      if (input_stride_m != int64_t{size_n} * input_stride_n) {
        const int64_t row = e / size_n;
        at = input_ptr + row * input_stride_m +
             (e - row * size_n) * input_stride_n;
      }
      const Raw raw = *(const __attribute__((address_space(1))) Raw*)(at);
      __builtin_memcpy(mine[0][p], &raw, sizeof(raw));
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    // Every rank, one for the wave: its memory's address is scalar.
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      const int owner = __builtin_amdgcn_readfirstlane(r);
      char* const slot =
          send_all_ptr_array_at(protocol_buffers.inbox_ptr_array,
                                protocol_buffers.inbox_ptr_array_size, owner) +
          slot_offset;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        W w;
        __builtin_memcpy(&w, mine[0][p], sizeof(w));
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        *(__attribute__((address_space(1))) W*)(slot + at) = w;
      }
    }
  }

  // The phase posted: the block's stores landed (the inboxes are uncached, so
  // a store that landed is in memory: the post needs no release), then one
  // more to each peer's tail, a lane a peer. The receivers' wait advances the
  // step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         self >= protocol_buffers.counters_size_peer))
      send_all_check_failed();
    uint32_t* const theirs = send_all_lane_ptr_array_at<uint32_t, WORLD>(
        protocol_buffers.counters_ptr_array,
        protocol_buffers.counters_ptr_array_size, tid);
    (void)__scoped_atomic_fetch_add(
        theirs +
            static_cast<int64_t>(Counter::tail) *
                protocol_buffers.counters_stride_kind +
            int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
            int64_t{self} * protocol_buffers.counters_stride_peer,
        1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// A simple_pull one-shot send_all: each of the phase's tiles, loaded from the
// input, into this rank's own inbox, a copy at every receiver's slot (a
// connection a pair of ranks, NCCL's), at the row of the block's k-th tile of
// the phase, in the next step's bank; then the phase posted, once.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void send_all_simple_pull(const DTYPE* input_ptr,
                                  int64_t input_stride_m,
                                  int64_t input_stride_n, int size_m,
                                  int size_n, BUFFERS& protocol_buffers,
                                  int offset, int count) {
  static_assert(!QUANTIZE_INT4 && TILE_M == 1,
                "a simple_pull tile is an exact one of one row");
  static_assert(BLOCK_Y == 1, "a Simple send is one row of threads");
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
    send_all_check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    send_all_check_failed();

  // This wave's step (STEPS): the phase's (ProtocolBuffers' step), read from
  // the wave's slot once a launch, then the waits'.
  constexpr int kWaves = BLOCK_X * BLOCK_Y / WAVE_SIZE;
  static_assert(kWaves >= 1 && kWaves <= kStepWaves,
                "a block's waves have their steps");
  static_assert(WORLD <= WAVE_SIZE, "a peer a lane of the first wave");
  const int wave = __builtin_amdgcn_readfirstlane(
      static_cast<int>(threadIdx.y * BLOCK_X + threadIdx.x) / WAVE_SIZE);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (static_cast<int>(blockIdx.x) >= protocol_buffers.steps_size_block ||
       protocol_buffers.steps_size_wave != kStepWaves))
    send_all_check_failed();
  if (protocol_buffers.step == 0)
    protocol_buffers.step = __scoped_atomic_load_n(
        protocol_buffers.steps_ptr +
            int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
            int64_t{wave} * protocol_buffers.steps_stride_wave,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  // The tiles' rows, in the next step's bank; the Simple step wraps plainly.
  const uint32_t next = protocol_buffers.step + 1u;
  // The block's own region (REGIONS) in it.
  const int64_t region =
      int64_t{blockIdx.x} * protocol_buffers.inbox_stride_block +
      static_cast<int64_t>(next % kSimpleBanks) *
          protocol_buffers.inbox_stride_bank;
  const int rows_a_chunk = protocol_buffers.inbox_size_m;
  const int64_t slot_bytes =
      protocol_buffers.inbox_stride_slot * int64_t{sizeof(DTYPE)};
  const uint32_t row_bytes = static_cast<uint32_t>(
      protocol_buffers.inbox_stride_m * int64_t{sizeof(DTYPE)});
  // This rank's own inbox: its address is scalar.
  char* const output = static_cast<char*>(send_all_ptr_array_at(
                           protocol_buffers.inbox_ptr_array,
                           protocol_buffers.inbox_ptr_array_size, self)) +
                       region;

  // The phase's tiles.
  for (int tile = 0, k = 0; tile < tiles; ++tile, ++k) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG && k + 1 > rows_a_chunk)
      send_all_check_failed();
    const int cols = min(kTileN, count - tile * kTileN);
    DTYPE mine[1][kPacks][kPackElems];
    // This thread's packs of the piece, read where the range lies in the
    // tensor, row-major (a pack past the range's end reads the range's last).
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      using Raw = raw_t<sizeof(DTYPE) * kPackElems>;
      const int n = tile * kTileN / kPackElems +
                    static_cast<int>(threadIdx.x) % BLOCK_X + p * BLOCK_X;
      const int pack = n < count / kPackElems ? n : count / kPackElems - 1;
      const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
      const DTYPE* at = input_ptr + e * input_stride_n;
      if (input_stride_m != int64_t{size_n} * input_stride_n) {
        const int64_t row = e / size_n;
        at = input_ptr + row * input_stride_m +
             (e - row * size_n) * input_stride_n;
      }
      const Raw raw = *(const __attribute__((address_space(1))) Raw*)(at);
      __builtin_memcpy(mine[0][p], &raw, sizeof(raw));
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    // A copy at every reader's slot.
#pragma unroll
    for (int reader = 0; reader < WORLD; ++reader) {
      char* const slot = output + int64_t{reader} * slot_bytes;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int col = tid % kThreadsN + p * kThreadsN;
        if (col >= cols / kPackElems) continue;
        W w;
        __builtin_memcpy(&w, mine[0][p], sizeof(w));
        uint32_t at = static_cast<uint32_t>(k) * row_bytes +
                      static_cast<uint32_t>(col) * uint32_t{sizeof(V)};
        asm volatile("" : "+v"(at));
        *(__attribute__((address_space(1))) W*)(slot + at) = w;
      }
    }
  }

  // The phase posted: the block's stores landed, then one more to each peer's
  // tail, a lane a peer. The readers' wait advances the step.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (kWaves > 1) __syncthreads();
  if (tid < WORLD) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int>(blockIdx.x) >= protocol_buffers.counters_size_block ||
         self >= protocol_buffers.counters_size_peer))
      send_all_check_failed();
    uint32_t* const theirs = send_all_lane_ptr_array_at<uint32_t, WORLD>(
        protocol_buffers.counters_ptr_array,
        protocol_buffers.counters_ptr_array_size, tid);
    (void)__scoped_atomic_fetch_add(
        theirs +
            static_cast<int64_t>(Counter::tail) *
                protocol_buffers.counters_stride_kind +
            int64_t{blockIdx.x} * protocol_buffers.counters_stride_block +
            int64_t{self} * protocol_buffers.counters_stride_peer,
        1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

}  // namespace send_all

}  // namespace internal

// A one-shot's send_all, a phase of it: the block's tiles first, first +
// grid, ... (tiles of them, TILE_M x TILE_N of the size_m x size_n input, a
// Simple phase a chunk's rows of them, an LL or Lamport phase one), each
// loaded and sent whole to every rank, by PROTOCOL's leaf. A Simple phase is
// then posted once; LL's and Lamport's data is its own signal. The step is
// advanced by the readers' recv_reduce_copy, not here.
template <auto PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, typename BUFFERS>
DINLINE void send_all(const DTYPE* input_ptr, int64_t input_stride_m,
                      int64_t input_stride_n, int size_m, int size_n,
                      BUFFERS& protocol_buffers, int offset, int count) {
  using Protocol = decltype(PROTOCOL);
  if constexpr (PROTOCOL == Protocol::ll)
    internal::send_all::send_all_ll<QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                                    BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
  else if constexpr (PROTOCOL == Protocol::lamport)
    internal::send_all::send_all_lamport<QUANTIZE_INT4, DTYPE, WORLD, TILE_M,
                                         TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                                         PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    internal::send_all::send_all_simple_push<QUANTIZE_INT4, DTYPE, WORLD,
                                             TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
                                             WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
  else
    internal::send_all::send_all_simple_pull<QUANTIZE_INT4, DTYPE, WORLD,
                                             TILE_M, TILE_N, BLOCK_X, BLOCK_Y,
                                             WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
