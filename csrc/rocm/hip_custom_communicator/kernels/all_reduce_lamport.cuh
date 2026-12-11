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
//   thread       PACKS positions, one after another.
// WAVES_PER_EU is the kernel's launch bound.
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

using Pack = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;

// The sign bits of the 16-bit halves that are 0xffff.
__device__ __forceinline__ uint32_t absent(uint32_t w) {
  uint32_t m = 0;
  if ((w & 0xffffu) == 0xffffu) m |= 0x8000u;
  if ((w >> 16) == 0xffffu) m |= 0x80000000u;
  return m;
}
__device__ __forceinline__ Pack sendable(Pack v) {
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] ^= absent(v[j]);
  return v;
}
// A thread's packs at `at`, once none it waits for is absent.
template <int PACKS>
__device__ __forceinline__ void take(const Pack* at, const bool* waits,
                                     Pack* got) {
  uint32_t missing;
  do {
    asm volatile("" ::: "memory");
#pragma unroll
    for (int p = 0; p < PACKS; ++p) got[p] = __builtin_nontemporal_load(at + p);
    missing = 0;
#pragma unroll
    for (int p = 0; p < PACKS; ++p)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (waits[p]) missing |= absent(got[p][j]);
  } while (missing != 0);
}
// The packs of every rank at a thread's positions, summed in float in rank
// order and rounded once.
template <typename DTYPE, int WORLD, int PACKS>
__device__ __forceinline__ void sum_ranks(const Pack (*met)[64 * PACKS],
                                          int lane, Pack* sum) {
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    float acc[kPackElems];
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      DTYPE copy[kPackElems];
      __builtin_memcpy(copy, &met[r][lane * PACKS + p], sizeof(copy));
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        acc[j] = r == 0 ? static_cast<float>(copy[j])
                        : acc[j] + static_cast<float>(copy[j]);
    }
    DTYPE out[kPackElems];
#pragma unroll
    for (int j = 0; j < kPackElems; ++j) out[j] = static_cast<DTYPE>(acc[j]);
    __builtin_memcpy(&sum[p], out, sizeof(out));
  }
}

template <typename DTYPE, int WORLD, int PACKS, int WAVES_PER_EU>
__global__ void __launch_bounds__(WORLD * 64, WAVES_PER_EU)
    one_shot(const DTYPE* __restrict__ input_ptr,
             DTYPE* __restrict__ output_ptr, Args<WORLD> args) {
  static_assert(sizeof(DTYPE) == 2);
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  __shared__ uint32_t s_round;
  __shared__ Pack met[WORLD][64 * PACKS];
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
  const int first = (static_cast<int>(blockIdx.x) * 64 + lane) * PACKS;
  const int64_t share = args.bank_packs / WORLD;
  Pack* const self_inbox = reinterpret_cast<Pack*>(args.inbox[rank]);
  Pack* const peer_inbox = reinterpret_cast<Pack*>(args.inbox[peer]);

  bool active[PACKS];
  Pack mine[PACKS];
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    active[p] = first + p < args.packs;
    const int at = active[p] ? first + p : args.packs - 1;
    __builtin_memcpy(&mine[p], input_ptr + int64_t{at} * kPackElems,
                     sizeof(Pack));
    mine[p] = sendable(mine[p]);
  }
  if (wave != 0) {
#pragma unroll
    for (int p = 0; p < PACKS; ++p)
      if (active[p])
        __builtin_nontemporal_store(
            mine[p],
            peer_inbox + round * args.bank_packs + rank * share + first + p);
    take<PACKS>(self_inbox + round * args.bank_packs + peer * share + first,
                active, mine);
  }
#pragma unroll
  for (int p = 0; p < PACKS; ++p)
    if (active[p]) met[peer][lane * PACKS + p] = mine[p];
  __syncthreads();

  if (wave != 0) {
    const Pack sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
#pragma unroll
    for (int p = 0; p < PACKS; ++p)
      __builtin_nontemporal_store(
          sentinel,
          self_inbox + rearm * args.bank_packs + peer * share + first + p);
  } else {
    Pack sum[PACKS];
    sum_ranks<DTYPE, WORLD, PACKS>(met, lane, sum);
#pragma unroll
    for (int p = 0; p < PACKS; ++p)
      if (active[p])
        __builtin_memcpy(output_ptr + int64_t{first + p} * kPackElems, &sum[p],
                         sizeof(Pack));
  }
  if (threadIdx.x < kStepWaves)
    round_at[threadIdx.x] = step == kLastStep ? 3u : step + 1u;
}

template <typename DTYPE, int WORLD, int PACKS, int WAVES_PER_EU>
__global__ void __launch_bounds__(WORLD * 64, WAVES_PER_EU)
    two_shot(const DTYPE* __restrict__ input_ptr,
             DTYPE* __restrict__ output_ptr, Args<WORLD> args) {
  static_assert(sizeof(DTYPE) == 2);
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  __shared__ uint32_t s_round;
  __shared__ Pack met[WORLD][64 * PACKS];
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
  const int part = args.packs / WORLD;  // the tensor is WORLD whole parts
  const int first = (static_cast<int>(blockIdx.x) * 64 + lane) * PACKS;
  const int64_t share = args.bank_packs / WORLD;
  const int64_t gather = share / 8;
  Pack* const self_inbox =
      reinterpret_cast<Pack*>(args.inbox[rank]) + 6 * gather;
  Pack* const peer_inbox =
      reinterpret_cast<Pack*>(args.inbox[peer]) + 6 * gather;
  const int64_t send_at = round * args.bank_packs + rank * share + first;
  const int64_t take_at = round * args.bank_packs + peer * share + first;

  bool active[PACKS];
  Pack mine[PACKS];
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    active[p] = first + p < part;
    const int at = active[p] ? first + p : part - 1;
    __builtin_memcpy(&mine[p],
                     input_ptr + (int64_t{peer} * part + at) * kPackElems,
                     sizeof(Pack));
    mine[p] = sendable(mine[p]);
  }
  // THE REDUCE-SCATTER
  if (wave != 0) {
#pragma unroll
    for (int p = 0; p < PACKS; ++p)
      if (active[p])
        __builtin_nontemporal_store(mine[p], peer_inbox + send_at + p);
    take<PACKS>(self_inbox + take_at, active, mine);
  }
#pragma unroll
  for (int p = 0; p < PACKS; ++p)
    if (active[p]) met[peer][lane * PACKS + p] = mine[p];
  __syncthreads();

  // THE ALL-GATHER
  Pack sum[PACKS];
  sum_ranks<DTYPE, WORLD, PACKS>(met, lane, sum);
#pragma unroll
  for (int p = 0; p < PACKS; ++p) sum[p] = sendable(sum[p]);
  if (wave != 0) {
#pragma unroll
    for (int p = 0; p < PACKS; ++p)
      if (active[p])
        __builtin_nontemporal_store(sum[p], peer_inbox + gather + send_at + p);
    take<PACKS>(self_inbox + gather + take_at, active, sum);
  }
#pragma unroll
  for (int p = 0; p < PACKS; ++p)
    if (active[p])
      __builtin_memcpy(
          output_ptr + (int64_t{peer} * part + first + p) * kPackElems, &sum[p],
          sizeof(Pack));

  if (wave != 0) {
    const Pack sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    const int64_t rearm_at = rearm * args.bank_packs + peer * share + first;
#pragma unroll
    for (int p = 0; p < PACKS; ++p) {
      __builtin_nontemporal_store(sentinel, self_inbox + rearm_at + p);
      __builtin_nontemporal_store(sentinel, self_inbox + gather + rearm_at + p);
    }
  }
  if (threadIdx.x < kStepWaves)
    round_at[threadIdx.x] = step == kLastStep ? 3u : step + 1u;
}

}  // namespace hip_custom_communicator::kernels::all_reduce_lamport
