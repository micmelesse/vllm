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
// loads (AITER's), 1 plain stores, 2 plain loads, 3 both plain; and 4 more
// for a poll with a limit. Measured:
// plain stores are 0.35 to 0.5 us a call faster at every token count; with
// plain loads the bench stopped at its first point (a poll that never sees
// its pack), so the host launches 0 and 1 alone. (The launch bound was a
// knob and changed nothing; it is 1.)
//
// THE PROTOCOL, its own, not the leaves': a bank a round (a kernel's own
// count a block, this rank's alone, read by thread 0 and shared through
// shared memory, advanced by one a launch; a kernel has its own because it
// re-arms its own regions alone: with one count for both, a one-shot after
// two-shots read the bank its last launch had left written); a pack is absent
// while any 16-bit half of it is 0xffff, and a sent pack never has one; a
// position has one writer and one reader; the reader re-arms last round's bank
// at the end. A poll has a time limit and an abort with ACCESS & 4 (a trap;
// no fault record yet).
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
  uint32_t* rounds;    // this kernel's, a block each, this rank's alone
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
// A thread's packs at `at`, once none is absent. ACCESS & 4: with a limit.
// The poll runs in bursts of 256 turns; after a burst that ends with a pack
// absent the SIMD thread reads the abort flag and the clock, and traps on
// the flag or past the limit. The flag's address and the limit are read
// then, from the two 64-bit values before the kernel's rounds.
//
// ACCESS & 8 or & 16: a limit counted in turns, with no clock and no flag to
// read. Bursts of kTurnsABurst turns; after a burst that leaves a pack absent
// the SIMD thread counts the burst against the limit (the header's ticks: a
// turn is taken for no shorter than a tick, so the limit is late, never
// early) and past it gives up: `gave_up` is set and the pack returned is
// whatever was read. The kernel answers for it at its end.
constexpr uint32_t kTurnsABurst = 1u << 16;
template <int PACKS, int ACCESS>
__device__ __forceinline__ Words<PACKS> take(const Words<PACKS>* at,
                                             const uint32_t* rounds,
                                             bool& gave_up) {
  Words<PACKS> got;
  if constexpr (ACCESS & (8 | 16)) {
    for (uint64_t bursts = 0;;) {
      bool missing;
      uint32_t turns = 0;
      do {
        asm volatile("" ::: "memory");
        if constexpr (ACCESS & 2)
          got = *(const __attribute__((address_space(1))) Words<PACKS>*)(at);
        else
          got = __builtin_nontemporal_load(at);
        missing = absent<PACKS>(got);
        ++turns;
      } while (missing && turns < kTurnsABurst);
      if (__builtin_amdgcn_ballot_w64(missing) == 0) break;
      const uint64_t limit =
          (reinterpret_cast<const uint64_t*>(rounds) - 2)[1] / kTurnsABurst;
      if (++bursts > limit) {
        gave_up = true;
        break;
      }
    }
    return got;
  }
  // ACCESS & 8192: the leaves' poll. Every thread's pack is loaded again each
  // turn until the whole SIMD thread has its packs.
  if constexpr (ACCESS & 8192) {
    for (;;) {
      got = __builtin_nontemporal_load(at);
      asm volatile("" ::: "memory");
      if (__builtin_amdgcn_ballot_w64(absent<PACKS>(got)) == 0) break;
    }
    return got;
  }
  uint64_t t0 = 0;
  for (bool timed = false;;) {
    bool missing;
    uint32_t turns = 0;
    do {
      asm volatile("" ::: "memory");
      if constexpr (ACCESS & 2)
        got = *(const __attribute__((address_space(1))) Words<PACKS>*)(at);
      else
        got = __builtin_nontemporal_load(at);
      missing = absent<PACKS>(got);
      ++turns;
    } while (missing && ((ACCESS & 4) == 0 || turns < 256u));
    if constexpr ((ACCESS & 4) == 0) break;
    if (__builtin_amdgcn_ballot_w64(missing) == 0) break;
    const uint64_t* const header =
        reinterpret_cast<const uint64_t*>(rounds) - 2;
    const uint64_t flag_bits = header[0];
    const uint64_t flag_at =
        uint64_t{static_cast<uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(flag_bits)))} |
        uint64_t{static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<uint32_t>(flag_bits >> 32)))}
            << 32;
    const uint64_t limit = header[1];
    const bool aborted =
        __scoped_atomic_load_n(reinterpret_cast<const uint32_t*>(flag_at) +
                                   static_cast<int>(StatusField::abort),
                               __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0;
    if (!timed) {
      t0 = wall_clock64();
      timed = true;
    }
    if (__builtin_amdgcn_ballot_w64(aborted) != 0 ||
        wall_clock64() - t0 > limit)
      __builtin_trap();
  }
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
// The same sum of WORLD values a thread holds itself.
template <typename DTYPE, int WORLD, int PACKS>
__device__ __forceinline__ Words<PACKS> sum_held(const Words<PACKS>* held) {
  Halves<PACKS> out;
#pragma unroll
  for (int j = 0; j < 8 * PACKS; ++j) {
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      const uint16_t bits = ((Halves<PACKS>)held[r])[j];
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

// What a kernel does at its end for a poll that gave up: with ACCESS & 8 it
// traps; with ACCESS & 16 it sets the abort flag and returns, for the host
// to find.
template <int ACCESS>
__device__ __forceinline__ void answer_for(bool gave_up,
                                           const uint32_t* rounds) {
  if constexpr (ACCESS & 8) {
    if (gave_up) __builtin_trap();
  } else if constexpr (ACCESS & 16) {
    if (gave_up) {
      uint32_t* const status = reinterpret_cast<uint32_t*>(
          (reinterpret_cast<const uint64_t*>(rounds) - 2)[0]);
      __scoped_atomic_store_n(status + static_cast<int>(StatusField::abort), 1u,
                              __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
  }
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
  uint32_t* const round_at = args.rounds + blockIdx.x;
  if (threadIdx.x == 0) s_round = *round_at;
  __syncthreads();
  const uint32_t round = s_round;
  const uint32_t rearm = (round + 2) % kLamportBanks;
  bool gave_up = false;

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

  // ACCESS & 32: THE SENDERS DO NOT TAKE. A SIMD thread's memory operations
  // complete in order, so one that sends and then takes waits for its send
  // to be acknowledged across the link before it sees what it took (traced:
  // with 2 packs a thread a poll's turn waits 3,146 cycles for 1,316 with 1).
  // Here SIMD threads 1 to 7 send and re-arm and end; SIMD thread 0 takes
  // every peer's pack from this rank's own inbox, sums and writes. No shared
  // memory and no barrier after the round's.
  if constexpr (ACCESS & 32) {
    if (active) {
      const V mine = sendable<PACKS>(
          *(reinterpret_cast<const Unaligned*>(input_ptr) + place));
      if (wave != 0) {
        put<PACKS, ACCESS>(mine,
                           peer_inbox + round * bank + rank * share + place);
      } else {
        V held[WORLD];
        bool missing;
        do {
          asm volatile("" ::: "memory");
          missing = false;
#pragma unroll
          for (int from = 0; from < WORLD; ++from) {
            if (from == rank) {
              held[from] = mine;
            } else {
              held[from] = __builtin_nontemporal_load(
                  self_inbox + round * bank + from * share + place);
              missing |= absent<PACKS>(held[from]);
            }
          }
        } while (missing);
        *(reinterpret_cast<Unaligned*>(output_ptr) + place) =
            sum_held<DTYPE, WORLD, PACKS>(held);
      }
    }
    if (wave != 0)
      __builtin_nontemporal_store(
          all_absent<PACKS>(),
          self_inbox + rearm * bank + peer * share + place);
    if (threadIdx.x == 0) *round_at = (round + 1) % kLamportBanks;
    return;
  }

  if (active) {
    V mine = sendable<PACKS>(
        *(reinterpret_cast<const Unaligned*>(input_ptr) + place));
    if (wave != 0) {
      put<PACKS, ACCESS>(mine,
                         peer_inbox + round * bank + rank * share + place);
      mine =
          take<PACKS, ACCESS>(self_inbox + round * bank + peer * share + place,
                              args.rounds, gave_up);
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
  if (threadIdx.x == 0) *round_at = (round + 1) % kLamportBanks;
  answer_for<ACCESS>(gave_up, args.rounds);
}

// The caller gives a tensor of WORLD parts, a part a multiple of PACKS packs.
//
// ACCESS bits that give the two-shot one feature of the primitives' Lamport
// leaves each, to time it alone:
//     64  a rank's own part goes through its own inbox (sent and taken);
//    128  a take's packs are re-armed right after the take, between the
//         kernel's two polls, and not at its end;
//    256  the kernel has 240 more bytes of arguments and reads five of
//         them, spread (two_shot_padded);
//    512  the round is read and written at system scope;
//   1024  SIMD thread w deals with rank w on every rank, not rank + w;
//   2048  a thread's packs lie at every other place of the inbox.
//   4096  the inbox is laid out as the leaves': a row of 2048 bytes a block;
//   8192  the poll is the leaves': every thread's pack loaded again each turn
//         until the SIMD thread has all of its packs.
struct Pad {
  uint64_t v[29];
  int far;
};
template <typename DTYPE, int WORLD, int PACKS, int ACCESS>
__device__ __forceinline__ void two_shot_body(
    const DTYPE* __restrict__ input_ptr, DTYPE* __restrict__ output_ptr,
    const Args<WORLD>& args, int extra) {
  static_assert(sizeof(DTYPE) == 2);
  using V = Words<PACKS>;
  using Unaligned = V __attribute__((aligned(2)));
  __shared__ uint32_t s_round;
  __shared__ V met[WORLD][64];
  uint32_t* const round_at = args.rounds + blockIdx.x;
  if (threadIdx.x == 0) {
    if constexpr (ACCESS & 512)
      s_round = __scoped_atomic_load_n(round_at, __ATOMIC_RELAXED,
                                       __MEMORY_SCOPE_SYSTEM);
    else
      s_round = *round_at;
  }
  __syncthreads();
  const uint32_t round = s_round;
  const uint32_t rearm = (round + 2) % kLamportBanks;
  bool gave_up = false;

  const int wave =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) / 64);
  const int lane = static_cast<int>(threadIdx.x) % 64;
  const int rank = args.rank;
  const int peer = (ACCESS & 1024) ? wave : (rank + wave) % WORLD;
  // Whether this SIMD thread sends and takes: every one but the rank's own,
  // and that one too with ACCESS & 64.
  const bool moves = (ACCESS & 64) != 0 || peer != rank;
  // A part and the thread's place in it, in threads' worths of packs.
  const int part = args.packs / WORLD / PACKS;
  const int place = static_cast<int>(blockIdx.x) * 64 + lane;
  const bool active = place < part + extra;
  const int64_t spread = (ACCESS & 2048) ? 2 : 1;
  const int64_t bank = args.bank_packs / PACKS;
  const int64_t share = bank / WORLD;
  const int64_t gather = share / 8;
  const int64_t region = (ACCESS & 4096) ? 0 : 6 * gather;
  V* const self_inbox = reinterpret_cast<V*>(args.inbox[rank]) + region;
  V* const peer_inbox = reinterpret_cast<V*>(args.inbox[peer]) + region;
  int64_t send_at = round * bank + rank * share + place * spread;
  int64_t take_at = round * bank + peer * share + place * spread;
  int64_t rearm_at = rearm * bank + peer * share + place * spread;
  int64_t second = gather;
  // ACCESS & 4096: the leaves' inbox. A writer's slot holds three banks of
  // 1024 rows of 2048 bytes, a row a block: its first half the
  // reduce-scatter's 64 packs, its second the all-gather's.
  if constexpr (ACCESS & 4096) {
    constexpr int64_t kRow = 2048 / sizeof(V), kBank = 1024 * kRow,
                      kSlot = kLamportBanks * kBank;
    const int64_t in_bank = int64_t{blockIdx.x} * kRow + lane;
    send_at = rank * kSlot + round * kBank + in_bank;
    take_at = peer * kSlot + round * kBank + in_bank;
    rearm_at = peer * kSlot + rearm * kBank + in_bank;
    second = kRow / 2;
  }

  // THE REDUCE-SCATTER
  if (active) {
    V mine = sendable<PACKS>(*(reinterpret_cast<const Unaligned*>(input_ptr) +
                               (int64_t{peer} * part + place)));
    if (moves) {
      put<PACKS, ACCESS>(mine, peer_inbox + send_at);
      mine = take<PACKS, ACCESS>(self_inbox + take_at, args.rounds, gave_up);
      if constexpr (ACCESS & 128)
        __builtin_nontemporal_store(all_absent<PACKS>(), self_inbox + rearm_at);
    }
    met[peer][lane] = mine;
  }
  __syncthreads();

  // THE ALL-GATHER
  if (active) {
    V sum = sendable<PACKS>(sum_ranks<DTYPE, WORLD, PACKS>(met, lane));
    if (moves) {
      put<PACKS, ACCESS>(sum, peer_inbox + second + send_at);
      sum = take<PACKS, ACCESS>(self_inbox + second + take_at, args.rounds,
                                gave_up);
      if constexpr (ACCESS & 128)
        __builtin_nontemporal_store(all_absent<PACKS>(),
                                    self_inbox + second + rearm_at);
    }
    *(reinterpret_cast<Unaligned*>(output_ptr) +
      (int64_t{peer} * part + place)) = sum;
  }

  if constexpr ((ACCESS & 128) == 0) {
    if (moves) {
      __builtin_nontemporal_store(all_absent<PACKS>(), self_inbox + rearm_at);
      __builtin_nontemporal_store(all_absent<PACKS>(),
                                  self_inbox + second + rearm_at);
    }
  }
  if (threadIdx.x == 0) {
    if constexpr (ACCESS & 512)
      __scoped_atomic_store_n(round_at, (round + 1) % kLamportBanks,
                              __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    else
      *round_at = (round + 1) % kLamportBanks;
  }
  answer_for<ACCESS>(gave_up, args.rounds);
}

template <typename DTYPE, int WORLD, int PACKS, int ACCESS>
__global__ void __launch_bounds__(WORLD * 64, 1)
    two_shot(const DTYPE* __restrict__ input_ptr,
             DTYPE* __restrict__ output_ptr, Args<WORLD> args) {
  two_shot_body<DTYPE, WORLD, PACKS, ACCESS>(input_ptr, output_ptr, args, 0);
}

template <typename DTYPE, int WORLD, int PACKS, int ACCESS>
__global__ void __launch_bounds__(WORLD * 64, 1)
    two_shot_padded(const DTYPE* __restrict__ input_ptr,
                    DTYPE* __restrict__ output_ptr, Pad pad, Args<WORLD> args,
                    Pad more) {
  // Five values of the padding, lines apart, all zero.
  const int extra = static_cast<int>(pad.v[0] + pad.v[10] + pad.v[20] +
                                     more.v[8] + more.v[28]) +
                    more.far;
  two_shot_body<DTYPE, WORLD, PACKS, ACCESS>(input_ptr, output_ptr, args,
                                             extra);
}

}  // namespace hip_custom_communicator::kernels::all_reduce_lamport
