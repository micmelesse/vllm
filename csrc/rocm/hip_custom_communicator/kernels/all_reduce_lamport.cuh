#pragma once

// A TIMING ARM, in a file of its own: the Lamport all-reduce as two kernels
// with their own arguments and their own knobs, after AITER's
// (lamportAllReduceWaveSplit, lamportAllReduceTwoShotWaveSplit), which
// measure as vLLM's path does when run from this communicator.
//
// THE DIVISION, level by level:
//   grid         blocks cover the positions (derived by the caller): a
//                position is a pack of the tensor (one-shot) or of a rank's
//                part (two-shot).
//   thread block WORLD SIMD threads: SIMD thread w deals with rank
//                (rank + w) % WORLD, SIMD thread 0 with this rank itself.
//   SIMD thread  64 threads.
//   thread       PACKS positions, one after another, as one value.
// ACCESS is how the inboxes are written and read: 0 non-temporal stores and
// loads (AITER's), 1 plain stores, 2 plain loads, 3 both plain. Measured:
// plain stores are 0.35 to 0.5 us a call faster at every token count; with
// plain loads the bench stopped at its first point (a poll that never sees
// its pack), so the host launches 0 and 1 alone. (The launch bound was a
// knob and changed nothing; it is 1.)
//
// THE PROTOCOL, its own, not the leaves': a bank a round (the block's first
// step slot modulo the banks, read by thread 0 and shared through shared
// memory, advanced by one a launch); a pack is absent while any 16-bit half
// of it is 0xffff, and a sent pack never has one; a position has one writer
// and one reader; the reader re-arms last round's bank at the end. There is
// no time limit and no abort yet.
//
// MEMORY: a bank of the whole inbox is cut into a share a writer; its first
// three quarters hold the one-shot's positions, then an eighth the
// reduce-scatter's and an eighth the all-gather's.

#include "primitives/constants.cuh"
#include "primitives/types.cuh"

namespace hip_custom_communicator::kernels::all_reduce_lamport {

using namespace primitives::types;
using namespace primitives::constants;

template <int WORLD>
struct Args {
  char* inbox[WORLD];  // each rank's
  uint32_t* steps;     // block 0's slots, kStepWaves a block
  int64_t bank_packs;  // packs in a bank of an inbox
  int rank;
  int packs;  // the tensor's
};

// A thread's PACKS packs as one value in registers, as 32-bit words and as
// 16-bit halves. (An array of packs a thread is kept in memory by the
// compiler and measured two to four times slower.)
template <int PACKS>
using Words =
    __attribute__((__vector_size__(4 * PACKS * sizeof(uint32_t)))) uint32_t;
template <int PACKS>
using Halves =
    __attribute__((__vector_size__(8 * PACKS * sizeof(uint16_t)))) uint16_t;

// Whether any 16-bit half is 0xffff: a pack that has not arrived.
template <int PACKS>
__device__ __forceinline__ bool absent(Words<PACKS> v) {
  uint32_t m = 0;
#pragma unroll
  for (int j = 0; j < 4 * PACKS; ++j) {
    const uint32_t w = v[j];
    m |= static_cast<uint32_t>((w & 0xffffu) == 0xffffu) |
         static_cast<uint32_t>((w >> 16) == 0xffffu);
  }
  return m != 0;
}
// The same value with every 0xffff half made 0x7fff, both NaN.
template <int PACKS>
__device__ __forceinline__ Words<PACKS> sendable(Words<PACKS> v) {
#pragma unroll
  for (int j = 0; j < 4 * PACKS; ++j) {
    const uint32_t w = v[j];
    uint32_t m = 0;
    if ((w & 0xffffu) == 0xffffu) m |= 0x8000u;
    if ((w >> 16) == 0xffffu) m |= 0x80000000u;
    v[j] = w ^ m;
  }
  return v;
}
// A thread's packs at `at`, once none is absent.
template <int PACKS, int ACCESS>
__device__ __forceinline__ Words<PACKS> take(const Words<PACKS>* at) {
  Words<PACKS> got;
  bool missing;
  do {
    asm volatile("" ::: "memory");
    if constexpr (ACCESS & 2)
      got = *(const __attribute__((address_space(1))) Words<PACKS>*)(at);
    else
      got = __builtin_nontemporal_load(at);
    missing = absent<PACKS>(got);
  } while (missing);
  return got;
}
// Every rank's packs at a thread's positions, summed in float in rank order
// and rounded once.
template <typename DTYPE, int WORLD, int PACKS>
__device__ __forceinline__ Words<PACKS> sum_ranks(const Words<PACKS> (*met)[64],
                                                  int lane) {
  Halves<PACKS> out;
#pragma unroll
  for (int j = 0; j < 8 * PACKS; ++j) {
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      const uint16_t bits = ((Halves<PACKS>)met[r][lane])[j];
      DTYPE x;
      __builtin_memcpy(&x, &bits, sizeof(x));
      acc = r == 0 ? static_cast<float>(x) : acc + static_cast<float>(x);
    }
    const DTYPE rounded = static_cast<DTYPE>(acc);
    uint16_t bits;
    __builtin_memcpy(&bits, &rounded, sizeof(bits));
    out[j] = bits;
  }
  return (Words<PACKS>)out;
}
template <int PACKS, int ACCESS>
__device__ __forceinline__ void put(Words<PACKS> v, Words<PACKS>* at) {
  if constexpr (ACCESS & 1)
    *(__attribute__((address_space(1))) Words<PACKS>*)(at) = v;
  else
    __builtin_nontemporal_store(v, at);
}
template <int PACKS>
__device__ __forceinline__ Words<PACKS> all_absent() {
  Words<PACKS> v;
#pragma unroll
  for (int j = 0; j < 4 * PACKS; ++j) v[j] = 0xffffffffu;
  return v;
}

// The caller gives positions that are whole threads: a multiple of PACKS.
template <typename DTYPE, int WORLD, int PACKS, int ACCESS>
__global__ void __launch_bounds__(WORLD * 64, 1)
    one_shot(const DTYPE* __restrict__ input_ptr,
             DTYPE* __restrict__ output_ptr, Args<WORLD> args) {
  static_assert(sizeof(DTYPE) == 2);
  using V = Words<PACKS>;
  using Unaligned = V __attribute__((aligned(2)));
  __shared__ uint32_t s_round;
  __shared__ V met[WORLD][64];
  uint32_t* const round_at = args.steps + int64_t{blockIdx.x} * kStepWaves;
  if (threadIdx.x == 0) s_round = *round_at;
  __syncthreads();
  const uint32_t step = s_round;
  const uint32_t round = step % kLamportBanks;
  const uint32_t rearm = (round + 2) % kLamportBanks;

  const int wave =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) / 64);
  const int lane = static_cast<int>(threadIdx.x) % 64;
  const int rank = args.rank;
  const int peer = (rank + wave) % WORLD;
  // The thread's place, in threads' worths of packs.
  const int place = static_cast<int>(blockIdx.x) * 64 + lane;
  const bool active = place < args.packs / PACKS;
  const int64_t share = args.bank_packs / WORLD / PACKS;
  const int64_t bank = args.bank_packs / PACKS;
  V* const self_inbox = reinterpret_cast<V*>(args.inbox[rank]);
  V* const peer_inbox = reinterpret_cast<V*>(args.inbox[peer]);

  if (active) {
    V mine = sendable<PACKS>(
        *(reinterpret_cast<const Unaligned*>(input_ptr) + place));
    if (wave != 0) {
      put<PACKS, ACCESS>(mine,
                         peer_inbox + round * bank + rank * share + place);
      mine =
          take<PACKS, ACCESS>(self_inbox + round * bank + peer * share + place);
    }
    met[peer][lane] = mine;
  }
  __syncthreads();

  if (wave != 0) {
    __builtin_nontemporal_store(
        all_absent<PACKS>(), self_inbox + rearm * bank + peer * share + place);
  } else if (active) {
    *(reinterpret_cast<Unaligned*>(output_ptr) + place) =
        sum_ranks<DTYPE, WORLD, PACKS>(met, lane);
  }
  if (threadIdx.x < kStepWaves)
    round_at[threadIdx.x] = step == kLastStep ? 3u : step + 1u;
}

// The caller gives a tensor of WORLD parts, a part a multiple of PACKS packs.
template <typename DTYPE, int WORLD, int PACKS, int ACCESS>
__global__ void __launch_bounds__(WORLD * 64, 1)
    two_shot(const DTYPE* __restrict__ input_ptr,
             DTYPE* __restrict__ output_ptr, Args<WORLD> args) {
  static_assert(sizeof(DTYPE) == 2);
  using V = Words<PACKS>;
  using Unaligned = V __attribute__((aligned(2)));
  __shared__ uint32_t s_round;
  __shared__ V met[WORLD][64];
  uint32_t* const round_at = args.steps + int64_t{blockIdx.x} * kStepWaves;
  if (threadIdx.x == 0) s_round = *round_at;
  __syncthreads();
  const uint32_t step = s_round;
  const uint32_t round = step % kLamportBanks;
  const uint32_t rearm = (round + 2) % kLamportBanks;

  const int wave =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) / 64);
  const int lane = static_cast<int>(threadIdx.x) % 64;
  const int rank = args.rank;
  const int peer = (rank + wave) % WORLD;
  // A part and the thread's place in it, in threads' worths of packs.
  const int part = args.packs / WORLD / PACKS;
  const int place = static_cast<int>(blockIdx.x) * 64 + lane;
  const bool active = place < part;
  const int64_t bank = args.bank_packs / PACKS;
  const int64_t share = bank / WORLD;
  const int64_t gather = share / 8;
  V* const self_inbox = reinterpret_cast<V*>(args.inbox[rank]) + 6 * gather;
  V* const peer_inbox = reinterpret_cast<V*>(args.inbox[peer]) + 6 * gather;
  const int64_t send_at = round * bank + rank * share + place;
  const int64_t take_at = round * bank + peer * share + place;

  // THE REDUCE-SCATTER
  if (active) {
    V mine = sendable<PACKS>(*(reinterpret_cast<const Unaligned*>(input_ptr) +
                               (int64_t{peer} * part + place)));
    if (wave != 0) {
      put<PACKS, ACCESS>(mine, peer_inbox + send_at);
      mine = take<PACKS, ACCESS>(self_inbox + take_at);
    }
    met[peer][lane] = mine;
  }
  __syncthreads();

  // THE ALL-GATHER
  if (active) {
    V sum = sendable<PACKS>(sum_ranks<DTYPE, WORLD, PACKS>(met, lane));
    if (wave != 0) {
      put<PACKS, ACCESS>(sum, peer_inbox + gather + send_at);
      sum = take<PACKS, ACCESS>(self_inbox + gather + take_at);
    }
    *(reinterpret_cast<Unaligned*>(output_ptr) +
      (int64_t{peer} * part + place)) = sum;
  }

  if (wave != 0) {
    const int64_t rearm_at = rearm * bank + peer * share + place;
    __builtin_nontemporal_store(all_absent<PACKS>(), self_inbox + rearm_at);
    __builtin_nontemporal_store(all_absent<PACKS>(),
                                self_inbox + gather + rearm_at);
  }
  if (threadIdx.x < kStepWaves)
    round_at[threadIdx.x] = step == kLastStep ? 3u : step + 1u;
}

}  // namespace hip_custom_communicator::kernels::all_reduce_lamport
