#pragma once

// add_rms_norm's last step of the one-shot: every peer's copy of the range
// in, summed; the residual added, the row's norm, the output written.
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
namespace recv_reduce_add_rms_norm_copy {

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
recv_reduce_add_rms_norm_copy_check_failed(const char* file = __builtin_FILE(),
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
recv_reduce_add_rms_norm_copy_ptr_array_at(T* const* x_ptr_array,
                                           int x_ptr_array_size, int r) {
  r = __builtin_amdgcn_readfirstlane(r);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (r < 0 || r >= x_ptr_array_size))
    recv_reduce_add_rms_norm_copy_check_failed();
  typedef T* Entry;
  return reinterpret_cast<std::conditional_t<std::is_void_v<U>, T, U>*>(
      ((const __attribute__((address_space(4))) Entry*)x_ptr_array)[r]);
}

DINLINE void recv_reduce_add_rms_norm_copy_give_up(
    uint32_t* status_ptr, int64_t status_stride_field, int status_size_field,
    Where where, int rank, uint32_t peer, uint32_t count, uint32_t want,
    uint64_t waited) {
  const auto word = [&](StatusField f) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int64_t>(f) < 0 ||
         static_cast<int64_t>(f) >= status_size_field))
      recv_reduce_add_rms_norm_copy_check_failed();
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

// THIS FILE'S OWN (nothing here is shared with another file): a row of a
// tensor of this rank's to and from a thread's registers, and a block's sum.

// This thread's packs of a row, into registers: pack k of the thread is the
// row's pack offs_n / P + thread + k * BLOCK_X; one past the row reads the
// row's last. The row's packs are contiguous.
template <int BLOCK_X, typename T, int K, int P>
DINLINE void recv_reduce_add_rms_norm_copy_load_row(const T* input,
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
DINLINE void recv_reduce_add_rms_norm_copy_store_row(const T (&input)[1][K][P],
                                                     T* output,
                                                     int64_t stride_m, int row,
                                                     int offs_n, int size_n) {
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
DINLINE void recv_reduce_add_rms_norm_copy_block_sum(float (&values)[1][N]) {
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

// THE OP'S STEP on a row in registers (every thread holds its packs of the
// whole row): the residual added and written, the row's norm, the output
// written.
template <bool RESIDUAL, int BLOCK_X, int WAVE_SIZE, typename DTYPE,
          typename WEIGHT_DTYPE, int K, int P>
DINLINE void recv_reduce_add_rms_norm_copy_row_in_registers(
    int row, const DTYPE (&sum)[1][K][P], DTYPE* output_ptr,
    int64_t output_stride_m, int size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, const WEIGHT_DTYPE* weight_ptr,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m, float eps) {
  [[maybe_unused]] DTYPE res[1][K][P];
  if constexpr (RESIDUAL)
    recv_reduce_add_rms_norm_copy_load_row<BLOCK_X>(
        residual_ptr, residual_stride_m, row, 0, size_n, res);
  WEIGHT_DTYPE weight[1][K][P];
  recv_reduce_add_rms_norm_copy_load_row<BLOCK_X>(weight_ptr, 0, 0, 0, size_n,
                                                  weight);
  float s[1][K][P];
  [[maybe_unused]] DTYPE added[1][K][P];
  float ss[1][1] = {{0.0f}};
#pragma unroll
  for (int k = 0; k < K; ++k) {
    float ss_k = 0.0f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      s[0][k][j] = static_cast<float>(sum[0][k][j]);
      if constexpr (RESIDUAL) {
        s[0][k][j] += static_cast<float>(res[0][k][j]);
        added[0][k][j] = static_cast<DTYPE>(s[0][k][j]);
      }
      ss_k = fmaf(s[0][k][j], s[0][k][j], ss_k);
    }
    // A pack past the row is selected out of the sum of squares.
    const int n = static_cast<int>(threadIdx.x) % BLOCK_X + k * BLOCK_X;
    ss[0][0] += n < size_n / P ? ss_k : 0.0f;
  }
  if constexpr (RESIDUAL)
    recv_reduce_add_rms_norm_copy_store_row<BLOCK_X>(
        added, residual_output_ptr, residual_output_stride_m, row, 0, size_n);
  recv_reduce_add_rms_norm_copy_block_sum<BLOCK_X, WAVE_SIZE>(ss);
  // The row scaled by its inverse RMS, rounded to the weight's type as the
  // model's own norm rounds it, times the weight.
  const float scale =
      rsqrtf(ss[0][0] * (1.0f / static_cast<float>(size_n)) + eps);
  DTYPE normed[1][K][P];
#pragma unroll
  for (int k = 0; k < K; ++k)
#pragma unroll
    for (int j = 0; j < P; ++j) {
      float y =
          static_cast<float>(static_cast<WEIGHT_DTYPE>(s[0][k][j] * scale));
      y *= static_cast<float>(weight[0][k][j]);
      normed[0][k][j] = static_cast<DTYPE>(static_cast<WEIGHT_DTYPE>(y));
    }
  recv_reduce_add_rms_norm_copy_store_row<BLOCK_X>(
      normed, output_ptr, output_stride_m, row, 0, size_n);
}

// THE OP'S STEP on a row whose sums are stored in the output: a span of the
// row a trip (as many packs as the block's registers hold). The sum of
// squares over the spans, then the residual added and written, the norm and
// the output written, a span at a time. A row of one span is read once.
template <bool RESIDUAL, bool CHUNKED, typename DTYPE, typename WEIGHT_DTYPE,
          int TILE_N, int BLOCK_X, int WAVE_SIZE, int PACK_BYTES>
DINLINE void recv_reduce_add_rms_norm_copy_row_stored(
    int row, DTYPE* output_ptr, int64_t output_stride_m, int size_n,
    const DTYPE* residual_ptr, int64_t residual_stride_m,
    const WEIGHT_DTYPE* weight_ptr, DTYPE* residual_output_ptr,
    int64_t residual_output_stride_m, float eps) {
  constexpr int P = traits<DTYPE, PACK_BYTES>::N;
  constexpr int K = (TILE_N + P * BLOCK_X - 1) / (P * BLOCK_X);
  constexpr int kSpan = K * P * BLOCK_X;
  const int n = size_n;
  if constexpr (!CHUNKED) {
    DTYPE x[1][K][P];
    recv_reduce_add_rms_norm_copy_load_row<BLOCK_X>(
        static_cast<const DTYPE*>(output_ptr), output_stride_m, row, 0, n, x);
    recv_reduce_add_rms_norm_copy_row_in_registers<RESIDUAL, BLOCK_X,
                                                   WAVE_SIZE>(
        row, x, output_ptr, output_stride_m, n, residual_ptr, residual_stride_m,
        weight_ptr, residual_output_ptr, residual_output_stride_m, eps);
  } else {
    float ss[1][1] = {{0.0f}};
    for (int c = 0; c < n; c += kSpan) {
      DTYPE x[1][K][P];
      [[maybe_unused]] DTYPE res[1][K][P];
      recv_reduce_add_rms_norm_copy_load_row<BLOCK_X>(
          static_cast<const DTYPE*>(output_ptr), output_stride_m, row, c, n, x);
      if constexpr (RESIDUAL)
        recv_reduce_add_rms_norm_copy_load_row<BLOCK_X>(
            residual_ptr, residual_stride_m, row, c, n, res);
#pragma unroll
      for (int k = 0; k < K; ++k) {
        float ss_k = 0.0f;
#pragma unroll
        for (int j = 0; j < P; ++j) {
          float v = static_cast<float>(x[0][k][j]);
          if constexpr (RESIDUAL) v += static_cast<float>(res[0][k][j]);
          ss_k = fmaf(v, v, ss_k);
        }
        const int pack =
            c / P + static_cast<int>(threadIdx.x) % BLOCK_X + k * BLOCK_X;
        ss[0][0] += pack < n / P ? ss_k : 0.0f;
      }
    }
    recv_reduce_add_rms_norm_copy_block_sum<BLOCK_X, WAVE_SIZE>(ss);
    const float scale = rsqrtf(ss[0][0] * (1.0f / static_cast<float>(n)) + eps);
    for (int c = 0; c < n; c += kSpan) {
      DTYPE x[1][K][P];
      [[maybe_unused]] DTYPE res[1][K][P];
      recv_reduce_add_rms_norm_copy_load_row<BLOCK_X>(
          static_cast<const DTYPE*>(output_ptr), output_stride_m, row, c, n, x);
      if constexpr (RESIDUAL)
        recv_reduce_add_rms_norm_copy_load_row<BLOCK_X>(
            residual_ptr, residual_stride_m, row, c, n, res);
      WEIGHT_DTYPE weight[1][K][P];
      recv_reduce_add_rms_norm_copy_load_row<BLOCK_X>(weight_ptr, 0, 0, c, n,
                                                      weight);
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
      if constexpr (RESIDUAL)
        recv_reduce_add_rms_norm_copy_store_row<BLOCK_X>(
            added, residual_output_ptr, residual_output_stride_m, row, c, n);
      recv_reduce_add_rms_norm_copy_store_row<BLOCK_X>(
          normed, output_ptr, output_stride_m, row, c, n);
    }
  }
}

// A simple_push one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in this rank's inbox at the writer's
// slot, at the row of the block's k-th tile of the phase, in the step's bank;
// summed in float, in rank order, rounded once, and stored into the output.
// Nothing is posted (the next phase's send_all posts).
template <bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int ROW_TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, typename BUFFERS>
DINLINE void recv_reduce_add_rms_norm_copy_simple_push(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, float eps, BUFFERS& protocol_buffers,
    int offset, int count) {
  static_assert(ROW_TILE_N == TILE_N, "the one-shot's piece is the row's span");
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
    recv_reduce_add_rms_norm_copy_check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    recv_reduce_add_rms_norm_copy_check_failed();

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
    recv_reduce_add_rms_norm_copy_check_failed();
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
      recv_reduce_add_rms_norm_copy_check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        recv_reduce_add_rms_norm_copy_ptr_array_at(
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
        recv_reduce_add_rms_norm_copy_check_failed();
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
        recv_reduce_add_rms_norm_copy_give_up(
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
              : recv_reduce_add_rms_norm_copy_ptr_array_at(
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
      recv_reduce_add_rms_norm_copy_check_failed();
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
    if constexpr (!CHUNKED) {
      // The range is one whole row, one piece: every thread holds its packs
      // of it, and the op's step is taken there.
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (tiles != 1 || count != size_n || offset % size_n != 0))
        recv_reduce_add_rms_norm_copy_check_failed();
      recv_reduce_add_rms_norm_copy_row_in_registers<RESIDUAL, BLOCK_X,
                                                     WAVE_SIZE>(
          offset / size_n, sum, output_ptr, output_stride_m, size_n,
          residual_ptr, residual_stride_m, weight_ptr, residual_output_ptr,
          residual_output_stride_m, eps);
    } else {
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
  if constexpr (CHUNKED) {
    constexpr int kRowPacks = kPacks;
    (void)kRowPacks;
    // The rows that end in this range have all their sums in the output (each
    // piece stored by its threads): the op's step on each, from there.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    for (int row = offset / size_n; row < (offset + count) / size_n; ++row)
      recv_reduce_add_rms_norm_copy_row_stored<RESIDUAL, CHUNKED, DTYPE,
                                               WEIGHT_DTYPE, ROW_TILE_N,
                                               BLOCK_X, WAVE_SIZE, PACK_BYTES>(
          row, output_ptr, output_stride_m, size_n, residual_ptr,
          residual_stride_m, weight_ptr, residual_output_ptr,
          residual_output_stride_m, eps);
  }
  (void)residual_stride_n;
  (void)weight_stride_n;
  (void)residual_output_stride_n;
}

// A simple_pull one-shot recv_reduce_copy: the phase's wait, then each of the
// phase's tiles, every rank's copy of it in its writer's own inbox at this
// rank's slot, at the row of the block's k-th tile of the phase, in the step's
// bank; summed in float, in rank order, rounded once, and stored into the
// output. Nothing is posted (the next phase's send_all posts).
template <bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int ROW_TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, typename BUFFERS>
DINLINE void recv_reduce_add_rms_norm_copy_simple_pull(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, float eps, BUFFERS& protocol_buffers,
    int offset, int count) {
  static_assert(ROW_TILE_N == TILE_N, "the one-shot's piece is the row's span");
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
    recv_reduce_add_rms_norm_copy_check_failed();
  const int tid = static_cast<int>(threadIdx.x);
  // The range's pieces: kTileN elements each, an inbox row each.
  const int tiles = (count + kTileN - 1) / kTileN;
  const int per_phase = protocol_buffers.inbox_size_m;
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && tiles > per_phase)
    recv_reduce_add_rms_norm_copy_check_failed();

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
    recv_reduce_add_rms_norm_copy_check_failed();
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
      recv_reduce_add_rms_norm_copy_check_failed();
    // Peer tid's step, in this rank's counters.
    const uint32_t* const mine =
        recv_reduce_add_rms_norm_copy_ptr_array_at(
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
        recv_reduce_add_rms_norm_copy_check_failed();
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
        recv_reduce_add_rms_norm_copy_give_up(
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
      recv_reduce_add_rms_norm_copy_check_failed();
    const int cols = min(kTileN, count - tile * kTileN);
    DTYPE copies[WORLD][1][kPacks][kPackElems];
#pragma unroll
    for (int c = 0; c < WORLD; ++c) {
      // Writer c's copy, in its own inbox, at this rank's slot.
      const char* const from = recv_reduce_add_rms_norm_copy_ptr_array_at(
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
    if constexpr (!CHUNKED) {
      // The range is one whole row, one piece: every thread holds its packs
      // of it, and the op's step is taken there.
      if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
          (tiles != 1 || count != size_n || offset % size_n != 0))
        recv_reduce_add_rms_norm_copy_check_failed();
      recv_reduce_add_rms_norm_copy_row_in_registers<RESIDUAL, BLOCK_X,
                                                     WAVE_SIZE>(
          offset / size_n, sum, output_ptr, output_stride_m, size_n,
          residual_ptr, residual_stride_m, weight_ptr, residual_output_ptr,
          residual_output_stride_m, eps);
    } else {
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
  if constexpr (CHUNKED) {
    constexpr int kRowPacks = kPacks;
    (void)kRowPacks;
    // The rows that end in this range have all their sums in the output (each
    // piece stored by its threads): the op's step on each, from there.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    for (int row = offset / size_n; row < (offset + count) / size_n; ++row)
      recv_reduce_add_rms_norm_copy_row_stored<RESIDUAL, CHUNKED, DTYPE,
                                               WEIGHT_DTYPE, ROW_TILE_N,
                                               BLOCK_X, WAVE_SIZE, PACK_BYTES>(
          row, output_ptr, output_stride_m, size_n, residual_ptr,
          residual_stride_m, weight_ptr, residual_output_ptr,
          residual_output_stride_m, eps);
  }
  (void)residual_stride_n;
  (void)weight_stride_n;
  (void)residual_output_stride_n;
}

}  // namespace recv_reduce_add_rms_norm_copy

}  // namespace internal

template <auto PROTOCOL, bool RESIDUAL, typename WEIGHT_DTYPE, bool CHUNKED,
          bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES,
          typename BUFFERS>
DINLINE void recv_reduce_add_rms_norm_copy(
    DTYPE* output_ptr, int64_t output_stride_m, int64_t output_stride_n,
    int size_m, int size_n, const DTYPE* residual_ptr,
    int64_t residual_stride_m, int64_t residual_stride_n,
    const WEIGHT_DTYPE* weight_ptr, int64_t weight_stride_n,
    DTYPE* residual_output_ptr, int64_t residual_output_stride_m,
    int64_t residual_output_stride_n, float eps, BUFFERS& protocol_buffers,
    int offset, int count) {
  using Protocol = decltype(PROTOCOL);
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the fused add_rms_norm is simple_push's or simple_pull's");
  if constexpr (PROTOCOL == Protocol::simple_push)
    internal::recv_reduce_add_rms_norm_copy::
        recv_reduce_add_rms_norm_copy_simple_push<
            RESIDUAL, WEIGHT_DTYPE, CHUNKED, QUANTIZE_INT4, DTYPE, WORLD,
            TILE_M, TILE_N, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
            output_ptr, output_stride_m, output_stride_n, size_m, size_n,
            residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
            weight_stride_n, residual_output_ptr, residual_output_stride_m,
            residual_output_stride_n, eps, protocol_buffers, offset, count);
  else
    internal::recv_reduce_add_rms_norm_copy::
        recv_reduce_add_rms_norm_copy_simple_pull<
            RESIDUAL, WEIGHT_DTYPE, CHUNKED, QUANTIZE_INT4, DTYPE, WORLD,
            TILE_M, TILE_N, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
            output_ptr, output_stride_m, output_stride_n, size_m, size_n,
            residual_ptr, residual_stride_m, residual_stride_n, weight_ptr,
            weight_stride_n, residual_output_ptr, residual_output_stride_m,
            residual_output_stride_n, eps, protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
