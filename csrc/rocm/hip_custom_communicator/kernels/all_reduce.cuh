#pragma once

// All-reduce kernels, one function per algorithm.

#include "primitives/constants.cuh"
#include "primitives/types.cuh"
#include "primitives/recv_copy.cuh"
#include "primitives/recv_reduce_copy.cuh"
#include "primitives/recv_reduce_send.cuh"
#include "primitives/send.cuh"
#include "primitives/send_all.cuh"

#ifndef DINLINE
  #define DINLINE __device__ __forceinline__
#endif

namespace hip_custom_communicator::kernels::all_reduce {

using namespace primitives::types;
using namespace primitives::constants;
using primitives::recv_copy::recv_copy;
using primitives::recv_reduce_copy::recv_reduce_copy;
using primitives::recv_reduce_send::recv_reduce_send;
using primitives::send::send;
using primitives::send_all::send_all;

enum class Algorithm {
  one_shot,
  two_shot,
};

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL>
DINLINE void one_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                      int64_t input_stride_n, int input_size_m,
                      int input_size_n, DTYPE* output_ptr,
                      int64_t output_stride_m, int64_t output_stride_n,
                      ProtocolBuffers& protocol_buffers, int chunk_size_m) {
  // THE CHUNKING. A step carries as many elements as the block's inbox slot
  // holds (its rows of kTileN; LL and Lamport: one row), or fewer so that
  // every block has a range. Block b takes ranges b, b + grid, ... of the
  // tensor, row-major.
  constexpr int kPackElems =
      kTilePackElems<PROTOCOL, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  const int grid = static_cast<int>(gridDim.x);
  const int total = input_size_m * input_size_n;
  const int spread = ((total + kTileN - 1) / kTileN + grid - 1) / grid;
  const int range = max(1, min(chunk_size_m, spread)) * kTileN;
  // Each range: the range to every rank (send_all), then every rank's copy of
  // it summed and stored (recv_reduce_copy). The ranks meet only inside the
  // two.
  for (int offset = static_cast<int>(blockIdx.x) * range; offset < total;
       offset += grid * range) {
    const int count = min(range, total - offset);
    send_all<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X,
             BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, offset, count);
    recv_reduce_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                     BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, offset, count);
  }
}

// A TIMING ARM. The Lamport two-shot with a peer a SIMD thread, as one body:
// a block is WORLD rows of one SIMD thread, row y dealing with rank y alone
// (this rank's own row with no memory but its input and output), a thread a
// pack. The protocol is the leaves' (STEPS, the banks, a reader re-arms what
// it read); the order is: the input and the step loaded together; the part to
// the peer and the peer's copy of this rank's part polled behind it; every
// row's copy met in shared memory behind one barrier and summed by every row;
// the sum to the peer and the peer's sum polled behind it; the output. A poll
// that spins looks at the abort flag and the clock every 256 turns and traps:
// it writes no fault record yet.
// VARIANT: 0 the block's range as the leaves cut it (the caller's offset and
// count, from the grid). 1 to 4 the tensor cut once into WORLD parts and a
// thread's pack its block's and lane's place in each, no grid read, no
// division by it and no stride test (the launch's blocks must cover a part,
// of a contiguous tensor): 1 and 4 that alone; 2 the two inbox addresses read
// from their table by vector loads issued with the input's, so one wait
// covers all; 3 as 2 with the step a plain load.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int WAVE_SIZE,
          int VARIANT>
DINLINE void two_shot_lamport_peer_a_row(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int size_m, int size_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n, LamportBuffers& buffers, int offset, int count) {
  static_assert(sizeof(DTYPE) == 2 && BLOCK_X == WAVE_SIZE,
                "a row is one SIMD thread of 2-byte elements");
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  static_assert(TILE_N <= kPackElems * BLOCK_X, "a thread a pack");
  static_assert(WORLD <= kStepWaves, "a row has its step");
  using W = raw_t<16>;
  __shared__ W met[WORLD][BLOCK_X];

  const int y = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int self = buffers.rank;
  constexpr bool kWhole = VARIANT >= 1;
  constexpr bool kStrided = VARIANT < 1;
  constexpr bool kTableByVector = VARIANT == 2 || VARIANT == 3;
  constexpr bool kPlainStepLoad = VARIANT == 3;
  const int peer = y;
  const int lane = static_cast<int>(threadIdx.x);
  const int packs = count / kPackElems;
  const int part = (packs + WORLD - 1) / WORLD;
  const int cols =
      kWhole ? BLOCK_X : min((TILE_N + kPackElems - 1) / kPackElems, part);
  // The thread's place in a part.
  const int pos = kWhole ? static_cast<int>(blockIdx.x) * BLOCK_X + lane : lane;
  const int reach = kWhole ? part : cols;
  // This row's pack of the peer's part and of this rank's, and whether each
  // is in the range.
  const int n_peer = peer * part + pos;
  const int n_self = self * part + pos;
  const bool in_peer = pos < reach && n_peer < packs;
  const bool in_self = pos < reach && n_self < packs;

  // An entry of the inbox table by a vector load: in flight with the input.
  auto entry = [&](int r) {
    uint32_t off = static_cast<uint32_t>(r) * uint32_t{sizeof(char*)};
    asm volatile("" : "+v"(off));
    return *(const __attribute__((address_space(1)))
             uint64_t*)(reinterpret_cast<const char*>(buffers.inbox.ptr_array) +
                        off);
  };
  uint64_t self_entry = 0, peer_entry = 0;
  if constexpr (kTableByVector) {
    self_entry = entry(self);
    peer_entry = entry(peer);
  }
  // The input's pack of the peer's part, and the row's step: asked for
  // together, before any store.
  const int pack = n_peer < packs ? n_peer : packs - 1;
  const int64_t e = int64_t{offset} + int64_t{pack} * kPackElems;
  const DTYPE* at = input_ptr + e * input_stride_n;
  if (kStrided && input_stride_m != int64_t{size_n} * input_stride_n) {
    const int64_t row = e / size_n;
    at = input_ptr + row * input_stride_m + (e - row * size_n) * input_stride_n;
  }
  W mine = *(const __attribute__((address_space(1))) W*)(at);
  uint32_t* const block_steps =
      buffers.steps.ptr + int64_t{blockIdx.x} * buffers.steps.stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{y} * buffers.steps.stride_wave;
  const uint32_t step_read =
      kPlainStepLoad
          ? *(const __attribute__((address_space(1))) uint32_t*)(step_at)
          : __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED,
                                   __MEMORY_SCOPE_SYSTEM);
  const uint32_t last = __builtin_amdgcn_readfirstlane(step_read);
  const uint32_t first = last == kLastStep ? 3u : last + 1u;
  const uint32_t second = first == kLastStep ? 3u : first + 1u;

  // Where: this rank's inbox at the peer's slot, the peer's at this rank's;
  // the block's row in each step's bank; the thread's pack in the row.
  char* const self_inbox_late =
      ((InboxTable)
           buffers.inbox.ptr_array)[__builtin_amdgcn_readfirstlane(self)] +
      int64_t{peer} * buffers.inbox.stride_slot * int64_t{sizeof(DTYPE)};
  char* const peer_inbox_late =
      ((InboxTable)
           buffers.inbox.ptr_array)[__builtin_amdgcn_readfirstlane(peer)] +
      int64_t{self} * buffers.inbox.stride_slot * int64_t{sizeof(DTYPE)};
  auto uniform = [](uint64_t v) {
    uint32_t half[2];
    __builtin_memcpy(half, &v, sizeof(half));
    half[0] = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(half[0]));
    half[1] = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(half[1]));
    char* at;
    __builtin_memcpy(&at, half, sizeof(at));
    return at;
  };
  char* const self_inbox =
      kTableByVector
          ? uniform(self_entry) + int64_t{peer} * buffers.inbox.stride_slot *
                                      int64_t{sizeof(DTYPE)}
          : self_inbox_late;
  char* const peer_inbox =
      kTableByVector
          ? uniform(peer_entry) + int64_t{self} * buffers.inbox.stride_slot *
                                      int64_t{sizeof(DTYPE)}
          : peer_inbox_late;
  const uint32_t row_bytes =
      static_cast<uint32_t>(buffers.inbox.stride_m * int64_t{sizeof(DTYPE)});
  const uint32_t bank_rows =
      static_cast<uint32_t>(buffers.inbox.size_m / kLamportBanks);
  const uint32_t col = static_cast<uint32_t>(lane < cols ? lane : cols - 1) *
                       uint32_t{sizeof(W)};
  const uint32_t at_first =
      (blockIdx.x + first % kLamportBanks * bank_rows) * row_bytes + col;
  const uint32_t at_second =
      (blockIdx.x + second % kLamportBanks * bank_rows) * row_bytes + col;

  uint32_t* const abort_at =
      buffers.status.ptr +
      static_cast<int64_t>(StatusField::abort) * buffers.status.stride_field;
  const uint64_t timeout_ticks = buffers.timeout_ticks;
  // A pack with no sentinel element (a sent pack must not read as absent).
  auto canonical = [](W w) {
    uint16_t h[kPackElems];
    __builtin_memcpy(h, &w, sizeof(h));
#pragma unroll
    for (int i = 0; i < kPackElems; ++i)
      if (h[i] == kLamportEmpty) h[i] = 0x7fff;
    __builtin_memcpy(&w, h, sizeof(w));
    return w;
  };
  // The pack at `where` of this rank's inbox, once no thread that waits reads
  // the sentinel; then re-armed where it was read.
  auto take = [&](uint32_t where, bool waits, bool rearm) {
    W got;
    uint64_t t0 = 0;
    for (uint32_t n = 1;; ++n) {
      uint32_t a = where;
      asm volatile("" : "+v"(a));
      got = __builtin_nontemporal_load(
          (const __attribute__((address_space(1))) W*)(self_inbox + a));
      asm volatile("" ::: "memory");
      uint16_t h[kPackElems];
      __builtin_memcpy(h, &got, sizeof(h));
      bool empty = false;
#pragma unroll
      for (int i = 0; i < kPackElems; ++i) empty |= h[i] == kLamportEmpty;
      if (__builtin_amdgcn_ballot_w64(waits & empty) == 0) break;
      if ((n & 255u) != 0) continue;
      if (n == 256u) t0 = wall_clock64();
      const bool aborted = __scoped_atomic_load_n(abort_at, __ATOMIC_RELAXED,
                                                  __MEMORY_SCOPE_SYSTEM) != 0;
      if (__builtin_amdgcn_ballot_w64(aborted) != 0 ||
          wall_clock64() - t0 > timeout_ticks)
        __builtin_trap();
    }
    W cleared;
    __builtin_memset(&cleared, 0xff, sizeof(cleared));
    if (waits && rearm)
      __builtin_nontemporal_store(
          cleared, (__attribute__((address_space(1))) W*)(self_inbox + where));
    return got;
  };

  // THE REDUCE-SCATTER: the peer's part to the peer, the peer's copy of this
  // rank's part taken behind it.
  if (peer != self) {
    if (in_peer)
      __builtin_nontemporal_store(
          canonical(mine),
          (__attribute__((address_space(1))) W*)(peer_inbox + at_first));
    mine = take(at_first, in_self, true);
  }
  if (in_self) met[peer][lane] = mine;
  __syncthreads();

  // This rank's part summed in float, in rank order, rounded once: by every
  // row, each for its own peer.
  W sum = mine;
  if (in_self) {
    DTYPE out[kPackElems];
#pragma unroll
    for (int j = 0; j < kPackElems; ++j) {
      float acc = 0.f;
#pragma unroll
      for (int r = 0; r < WORLD; ++r) {
        DTYPE copy[kPackElems];
        __builtin_memcpy(copy, &met[r][lane], sizeof(copy));
        acc = r == 0 ? static_cast<float>(copy[j])
                     : acc + static_cast<float>(copy[j]);
      }
      out[j] = static_cast<DTYPE>(acc);
    }
    __builtin_memcpy(&sum, out, sizeof(sum));
    sum = canonical(sum);
  }

  // THE ALL-GATHER: the sum to the peer, the peer's sum of its own part taken
  // behind it, into the output where that part lies.
  if (peer != self) {
    if (in_self)
      __builtin_nontemporal_store(
          sum, (__attribute__((address_space(1))) W*)(peer_inbox + at_second));
    sum = take(at_second, in_peer, true);
  }
  if (in_peer) {
    const int64_t o = int64_t{offset} + int64_t{n_peer} * kPackElems;
    DTYPE* to = output_ptr + o * output_stride_n;
    if (kStrided && output_stride_m != int64_t{size_n} * output_stride_n) {
      const int64_t row = o / size_n;
      to = output_ptr + row * output_stride_m +
           (o - row * size_n) * output_stride_n;
    }
    *(__attribute__((address_space(1))) W*)(to) = sum;
  }

  // The step advanced two (CONNECTION): this row's slot, and row 0 the slots
  // of the SIMD threads the block does not have.
  __scoped_atomic_store_n(step_at, second, __ATOMIC_RELAXED,
                          __MEMORY_SCOPE_SYSTEM);
  if (y == 0 && lane >= WORLD && lane < kStepWaves)
    __scoped_atomic_store_n(
        block_steps + int64_t{lane} * buffers.steps.stride_wave, second,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

// A TIMING ARM. The Lamport two-shot in rows of threads, as one body: a
// block is BLOCK_Y rows of one SIMD thread, row y dealing with ranks
// y * kRanks ... alone (kRanks = WORLD / BLOCK_Y of them; this rank itself
// with no memory but its input and output), a thread a pack of each. The
// protocol is the leaves' (STEPS, the banks, a reader re-arms what it read).
// The order: the row's step and the inbox addresses asked for first; the
// input's packs; each part to its rank and that rank's copy of this rank's
// part taken behind it; every row's copies met in shared memory behind one
// barrier and summed by every row; the sum to each rank and that rank's sum
// taken behind it; the output. A poll that spins looks at the abort flag and
// the clock every 256 turns and traps: it writes no fault record yet.
template <typename DTYPE, int WORLD, int TILE_N, int BLOCK_X, int BLOCK_Y,
          int WAVE_SIZE, bool CONTIGUOUS>
DINLINE void two_shot_lamport_rows(
    const DTYPE* input_ptr, int64_t input_stride_m, int64_t input_stride_n,
    int size_m, int size_n, DTYPE* output_ptr, int64_t output_stride_m,
    int64_t output_stride_n, LamportBuffers& buffers, int chunk_size_m) {
  static_assert(sizeof(DTYPE) == 2 && BLOCK_X == WAVE_SIZE,
                "a row is one SIMD thread of 2-byte elements");
  static_assert(WORLD % BLOCK_Y == 0 && BLOCK_Y <= kStepWaves,
                "the rows share the ranks, and each has its step");
  constexpr int kRanks = WORLD / BLOCK_Y;
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  static_assert(kTileN <= kPackElems * BLOCK_X, "a thread a pack");
  using W = raw_t<16>;
  __shared__ W met[WORLD][BLOCK_X];

  const int y = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.y));
  const int lane = static_cast<int>(threadIdx.x);
  const int self = buffers.rank;

  // Asked for first: the row's step, this rank's inbox and each rank's.
  uint32_t* const block_steps =
      buffers.steps.ptr + int64_t{blockIdx.x} * buffers.steps.stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{y} * buffers.steps.stride_wave;
  const uint32_t step_read =
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const int64_t slot_bytes = buffers.inbox.stride_slot * int64_t{sizeof(DTYPE)};
  char* self_inbox =
      ((InboxTable)
           buffers.inbox.ptr_array)[__builtin_amdgcn_readfirstlane(self)];
  asm volatile("" : "+s"(self_inbox));
  char* peer_inbox[kRanks];
#pragma unroll
  for (int c = 0; c < kRanks; ++c) {
    peer_inbox[c] =
        ((InboxTable)buffers.inbox
             .ptr_array)[__builtin_amdgcn_readfirstlane(y * kRanks + c)] +
        int64_t{self} * slot_bytes;
    asm volatile("" : "+s"(peer_inbox[c]));
  }
  uint32_t* const abort_at =
      buffers.status.ptr +
      static_cast<int64_t>(StatusField::abort) * buffers.status.stride_field;
  const uint64_t timeout_ticks = buffers.timeout_ticks;
  const uint32_t row_bytes =
      static_cast<uint32_t>(buffers.inbox.stride_m * int64_t{sizeof(DTYPE)});
  const uint32_t bank_rows =
      static_cast<uint32_t>(buffers.inbox.size_m / kLamportBanks);

  // THE CHUNKING, the two-shot's: a range is WORLD parts, block b takes
  // ranges b, b + grid, ...
  const int grid = static_cast<int>(gridDim.x);
  const int total = size_m * size_n;
  const int spread =
      ((total + grid * WORLD - 1) / (grid * WORLD) + kPackElems - 1) /
      kPackElems * kPackElems;
  const int range = WORLD * min(chunk_size_m * kTileN, spread);

  // A pack with no sentinel element (a sent pack must not read as absent).
  auto canonical = [](W w) {
    uint16_t h[kPackElems];
    __builtin_memcpy(h, &w, sizeof(h));
#pragma unroll
    for (int i = 0; i < kPackElems; ++i)
      if (h[i] == kLamportEmpty) h[i] = 0x7fff;
    __builtin_memcpy(&w, h, sizeof(w));
    return w;
  };
  // Each rank's pack at `where` of its slot of this rank's inbox, once no
  // thread that waits for one reads the sentinel; then re-armed where read.
  // This rank's own is not in the inbox.
  auto take = [&](uint32_t where, const bool* waits, W* got) {
    uint64_t t0 = 0;
    for (uint32_t n = 1;; ++n) {
      bool missing = false;
#pragma unroll
      for (int c = 0; c < kRanks; ++c) {
        if (y * kRanks + c == self) continue;
        uint32_t a = where;
        asm volatile("" : "+v"(a));
        got[c] = __builtin_nontemporal_load(
            (const __attribute__((address_space(1)))
             W*)(self_inbox + int64_t{y * kRanks + c} * slot_bytes + a));
      }
      asm volatile("" ::: "memory");
#pragma unroll
      for (int c = 0; c < kRanks; ++c) {
        if (y * kRanks + c == self) continue;
        uint16_t h[kPackElems];
        __builtin_memcpy(h, &got[c], sizeof(h));
        bool empty = false;
#pragma unroll
        for (int i = 0; i < kPackElems; ++i) empty |= h[i] == kLamportEmpty;
        missing |= waits[c] & empty;
      }
      if (__builtin_amdgcn_ballot_w64(missing) == 0) break;
      if ((n & 255u) != 0) continue;
      if (n == 256u) t0 = wall_clock64();
      const bool aborted = __scoped_atomic_load_n(abort_at, __ATOMIC_RELAXED,
                                                  __MEMORY_SCOPE_SYSTEM) != 0;
      if (__builtin_amdgcn_ballot_w64(aborted) != 0 ||
          wall_clock64() - t0 > timeout_ticks)
        __builtin_trap();
    }
    W cleared;
    __builtin_memset(&cleared, 0xff, sizeof(cleared));
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
      if (y * kRanks + c != self && waits[c])
        __builtin_nontemporal_store(
            cleared,
            (__attribute__((address_space(1)))
             W*)(self_inbox + int64_t{y * kRanks + c} * slot_bytes + where));
  };

  uint32_t last = 0;
  bool step_taken = false;
  for (int offset = static_cast<int>(blockIdx.x) * range; offset < total;
       offset += grid * range) {
    const int count = min(range, total - offset);
    const int packs = count / kPackElems;
    const int part = (packs + WORLD - 1) / WORLD;
    const int cols = min(kTileN / kPackElems, part);
    const bool in_self = lane < cols && self * part + lane < packs;

    // The input's pack of each rank's part.
    W mine[kRanks];
    bool in_peer[kRanks];
#pragma unroll
    for (int c = 0; c < kRanks; ++c) {
      const int n = (y * kRanks + c) * part + lane;
      in_peer[c] = lane < cols && n < packs;
      const int64_t e =
          int64_t{offset} + int64_t{n < packs ? n : packs - 1} * kPackElems;
      const DTYPE* at = input_ptr + e * input_stride_n;
      if constexpr (!CONTIGUOUS)
        if (input_stride_m != int64_t{size_n} * input_stride_n) {
          const int64_t row = e / size_n;
          at = input_ptr + row * input_stride_m +
               (e - row * size_n) * input_stride_n;
        }
      mine[c] = *(const __attribute__((address_space(1))) W*)(at);
    }
    // The step: waited for with the input, once a launch.
    if (!step_taken) {
      last = __builtin_amdgcn_readfirstlane(step_read);
      step_taken = true;
    }
    const uint32_t first = last == kLastStep ? 3u : last + 1u;
    const uint32_t second = first == kLastStep ? 3u : first + 1u;
    const uint32_t col = static_cast<uint32_t>(lane < cols ? lane : cols - 1) *
                         uint32_t{sizeof(W)};
    const uint32_t at_first =
        (blockIdx.x + first % kLamportBanks * bank_rows) * row_bytes + col;
    const uint32_t at_second =
        (blockIdx.x + second % kLamportBanks * bank_rows) * row_bytes + col;
    bool waits_self[kRanks];
#pragma unroll
    for (int c = 0; c < kRanks; ++c) waits_self[c] = in_self;

    // THE REDUCE-SCATTER: each rank's part to it, and its copy of this rank's
    // part taken behind the stores.
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
      if (y * kRanks + c != self && in_peer[c])
        __builtin_nontemporal_store(
            canonical(mine[c]),
            (__attribute__((address_space(1))) W*)(peer_inbox[c] + at_first));
    take(at_first, waits_self, mine);
#pragma unroll
    for (int c = 0; c < kRanks; ++c)
      if (in_self) met[y * kRanks + c][lane] = mine[c];
    __syncthreads();

    // This rank's part summed in float, in rank order, rounded once: by
    // every row, each for its own ranks.
    W sum;
    __builtin_memset(&sum, 0, sizeof(sum));
    if (in_self) {
      DTYPE out[kPackElems];
#pragma unroll
      for (int j = 0; j < kPackElems; ++j) {
        float acc = 0.f;
#pragma unroll
        for (int r = 0; r < WORLD; ++r) {
          DTYPE copy[kPackElems];
          __builtin_memcpy(copy, &met[r][lane], sizeof(copy));
          acc = r == 0 ? static_cast<float>(copy[j])
                       : acc + static_cast<float>(copy[j]);
        }
        out[j] = static_cast<DTYPE>(acc);
      }
      __builtin_memcpy(&sum, out, sizeof(sum));
      sum = canonical(sum);
    }

    // THE ALL-GATHER: the sum to each rank, and its sum of its own part taken
    // behind the stores, into the output where that part lies.
    W sums[kRanks];
#pragma unroll
    for (int c = 0; c < kRanks; ++c) {
      sums[c] = sum;
      if (y * kRanks + c != self && in_self)
        __builtin_nontemporal_store(sum, (__attribute__((address_space(1)))
                                          W*)(peer_inbox[c] + at_second));
    }
    take(at_second, in_peer, sums);
#pragma unroll
    for (int c = 0; c < kRanks; ++c) {
      if (!in_peer[c]) continue;
      const int64_t o = int64_t{offset} +
                        int64_t{(y * kRanks + c) * part + lane} * kPackElems;
      DTYPE* to = output_ptr + o * output_stride_n;
      if constexpr (!CONTIGUOUS)
        if (output_stride_m != int64_t{size_n} * output_stride_n) {
          const int64_t row = o / size_n;
          to = output_ptr + row * output_stride_m +
               (o - row * size_n) * output_stride_n;
        }
      *(__attribute__((address_space(1))) W*)(to) = sums[c];
    }
    last = second;
    // The next range's copies are written after every row has summed these.
    if (offset + grid * range < total) __syncthreads();
  }

  // The step advanced two a range (CONNECTION): this row's slot, and row 0
  // the slots of the SIMD threads the block does not have.
  if (step_taken) {
    __scoped_atomic_store_n(step_at, last, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_SYSTEM);
    if (y == 0 && lane >= BLOCK_Y && lane < kStepWaves)
      __scoped_atomic_store_n(
          block_steps + int64_t{lane} * buffers.steps.stride_wave, last,
          __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
DINLINE void two_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                      int64_t input_stride_n, int input_size_m,
                      int input_size_n, DTYPE* output_ptr,
                      int64_t output_stride_m, int64_t output_stride_n,
                      ProtocolBuffers& protocol_buffers,
                      const InputsBuffer& inputs_buffer, int chunk_size_m) {
  static_assert(PROTOCOL != Protocol::ll, "LL has no two-shot");
  static_assert(!ZERO_COPY || !QUANTIZE_INT4, "zero-copy is exact");
  // The arm's variants, told apart by the tile: 512 the first body, 504, 496,
  // 488, 480 its variants 1 to 4; any other tile the body at any rows.
  if constexpr (PROTOCOL == Protocol::lamport && BLOCK_Y == WORLD &&
                BLOCK_X == WAVE_SIZE && !QUANTIZE_INT4 && !ZERO_COPY &&
                TILE_N <= 512 && TILE_N >= 480 && TILE_N % 8 == 0) {
    constexpr int kVariant = (512 - TILE_N) / 8;
    const int total = input_size_m * input_size_n;
    if constexpr (kVariant >= 1) {
      two_shot_lamport_peer_a_row<DTYPE, WORLD, TILE_N, BLOCK_X, WAVE_SIZE,
                                  kVariant>(
          input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
          output_ptr, output_stride_m, output_stride_n,
          protocol_buffers.lamport, 0, total);
      return;
    }
    const int grid = static_cast<int>(gridDim.x);
    const int spread =
        ((total + grid * WORLD - 1) / (grid * WORLD) + 7) / 8 * 8;
    const int range = WORLD * min(chunk_size_m * TILE_N, spread);
    for (int offset = static_cast<int>(blockIdx.x) * range; offset < total;
         offset += grid * range)
      two_shot_lamport_peer_a_row<DTYPE, WORLD, TILE_N, BLOCK_X, WAVE_SIZE,
                                  kVariant>(
          input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
          output_ptr, output_stride_m, output_stride_n,
          protocol_buffers.lamport, offset, min(range, total - offset));
    return;
  }
  if constexpr (PROTOCOL == Protocol::lamport && BLOCK_Y > 1 &&
                BLOCK_X == WAVE_SIZE && !QUANTIZE_INT4 && !ZERO_COPY &&
                TILE_N <= BLOCK_X * 16 / static_cast<int>(sizeof(DTYPE))) {
    two_shot_lamport_rows<DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y, WAVE_SIZE,
                          CONTIGUOUS>(input_ptr, input_stride_m, input_stride_n,
                                      input_size_m, input_size_n, output_ptr,
                                      output_stride_m, output_stride_n,
                                      protocol_buffers.lamport, chunk_size_m);
    return;
  }
  // THE CHUNKING. A step carries one part a peer: as many elements as the
  // block's inbox slot holds (its rows of kTileN), or fewer so that every
  // block has a range. A range is WORLD parts; block b takes ranges b,
  // b + grid, ... of the tensor, row-major.
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN =
      QUANTIZE_INT4 ? BLOCK_X / WORLD * kInt4Group
                    : (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  const int grid = static_cast<int>(gridDim.x);
  const int total = input_size_m * input_size_n;
  const int spread =
      ((total + grid * WORLD - 1) / (grid * WORLD) + kUnit - 1) / kUnit * kUnit;
  const int part = min(chunk_size_m * kTileN, spread);
  const int range = WORLD * part;
  // Each range: every rank its part (send), the parts that came summed and
  // the sum to every rank (recv_reduce_send), the sums stored (recv_copy).
  // The ranks meet only inside the three. ZERO_COPY: the parts are read from
  // each rank's registered input where they lie.
  for (int offset = static_cast<int>(blockIdx.x) * range; offset < total;
       offset += grid * range) {
    const int count = min(range, total - offset);
    send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
         WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        protocol_buffers, offset, count);
    recv_reduce_send<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X,
                     BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL,
                     ZERO_COPY>(input_size_m, input_size_n, protocol_buffers,
                                inputs_buffer, offset, count);
    recv_copy<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X, BLOCK_Y,
              WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL>(
        output_ptr, output_stride_m, output_stride_n, input_size_m,
        input_size_n, protocol_buffers, offset, count);
  }
}

// A TIMING ARM. The Lamport two-shot of a contiguous tensor as a kernel of its
// own, with its own arguments and no other's: the fused body (a block WORLD
// SIMD threads, SIMD thread y dealing with rank y, a thread a pack of each
// part, its block's and lane's place in it), the inboxes' addresses given, no
// table read, one thread index. The protocol is the leaves'.
template <int WORLD>
struct LamportTwoShotArgs {
  char* inbox[WORLD];  // each rank's
  uint32_t* steps;     // block 0's slots
  uint32_t* abort_at;
  uint64_t timeout_ticks;
  uint32_t steps_stride_block, steps_stride_wave;  // in slots
  uint32_t slot_bytes, row_bytes, bank_rows;
  int rank;
  int packs;  // the tensor's
};
// PARTS_TOGETHER: where a pack lies in an inbox. false the leaves' place (a
// block's row of its bank, the writers' slots side by side in it); true a
// writer's packs of a bank one after another (the bank cut into WORLD
// regions, a writer's each, a pack at its place in the part).
template <typename DTYPE, int WORLD, bool PARTS_TOGETHER>
__global__ void __launch_bounds__(WORLD * 64, 1)
    lamport_two_shot(const DTYPE* __restrict__ input_ptr,
                     DTYPE* __restrict__ output_ptr,
                     LamportTwoShotArgs<WORLD> args) {
  static_assert(sizeof(DTYPE) == 2 && WORLD <= kStepWaves);
  constexpr int kWave = 64;
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  using W = raw_t<16>;
  __shared__ W met[WORLD][kWave];

  const int thread = static_cast<int>(threadIdx.x);
  const int peer = __builtin_amdgcn_readfirstlane(thread / kWave);
  const int lane = thread % kWave;
  const int self = args.rank;
  const int packs = args.packs;
  const int part = (packs + WORLD - 1) / WORLD;
  const int pos = static_cast<int>(blockIdx.x) * kWave + lane;
  const int n_peer = peer * part + pos;
  const int n_self = self * part + pos;
  const bool in_peer = pos < part && n_peer < packs;
  const bool in_self = pos < part && n_self < packs;

  // The input's pack of the peer's part and the SIMD thread's step, asked for
  // together.
  W mine = *(const __attribute__((address_space(1)))
             W*)(input_ptr +
                 int64_t{n_peer < packs ? n_peer : packs - 1} * kPackElems);
  uint32_t* const block_steps =
      args.steps + int64_t{blockIdx.x} * args.steps_stride_block;
  uint32_t* const step_at =
      block_steps + int64_t{peer} * args.steps_stride_wave;
  const uint32_t last = __builtin_amdgcn_readfirstlane(
      __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM));
  const uint32_t first = last == kLastStep ? 3u : last + 1u;
  const uint32_t second = first == kLastStep ? 3u : first + 1u;

  const uint32_t bank_bytes = args.bank_rows * args.row_bytes;
  const uint32_t writer_bytes =
      PARTS_TOGETHER ? bank_bytes / WORLD : args.slot_bytes;
  char* const self_inbox = args.inbox[__builtin_amdgcn_readfirstlane(self)] +
                           int64_t{peer} * writer_bytes;
  char* const peer_inbox = args.inbox[peer] + int64_t{self} * writer_bytes;
  const uint32_t in_bank =
      PARTS_TOGETHER ? static_cast<uint32_t>(pos) * uint32_t{sizeof(W)}
                     : blockIdx.x * args.row_bytes +
                           static_cast<uint32_t>(lane) * uint32_t{sizeof(W)};
  const uint32_t at_first = first % kLamportBanks * bank_bytes + in_bank;
  const uint32_t at_second = second % kLamportBanks * bank_bytes + in_bank;
  uint32_t* const abort_at = args.abort_at;
  const uint64_t timeout_ticks = args.timeout_ticks;

  auto canonical = [](W w) {
    uint16_t h[kPackElems];
    __builtin_memcpy(h, &w, sizeof(h));
#pragma unroll
    for (int i = 0; i < kPackElems; ++i)
      if (h[i] == kLamportEmpty) h[i] = 0x7fff;
    __builtin_memcpy(&w, h, sizeof(w));
    return w;
  };
  auto take = [&](uint32_t where, bool waits) {
    W got;
    uint64_t t0 = 0;
    for (uint32_t n = 1;; ++n) {
      uint32_t a = where;
      asm volatile("" : "+v"(a));
      got = __builtin_nontemporal_load(
          (const __attribute__((address_space(1))) W*)(self_inbox + a));
      asm volatile("" ::: "memory");
      uint16_t h[kPackElems];
      __builtin_memcpy(h, &got, sizeof(h));
      bool empty = false;
#pragma unroll
      for (int i = 0; i < kPackElems; ++i) empty |= h[i] == kLamportEmpty;
      if (__builtin_amdgcn_ballot_w64(waits & empty) == 0) break;
      if ((n & 255u) != 0) continue;
      if (n == 256u) t0 = wall_clock64();
      const bool aborted = __scoped_atomic_load_n(abort_at, __ATOMIC_RELAXED,
                                                  __MEMORY_SCOPE_SYSTEM) != 0;
      if (__builtin_amdgcn_ballot_w64(aborted) != 0 ||
          wall_clock64() - t0 > timeout_ticks)
        __builtin_trap();
    }
    W cleared;
    __builtin_memset(&cleared, 0xff, sizeof(cleared));
    if (waits)
      __builtin_nontemporal_store(
          cleared, (__attribute__((address_space(1))) W*)(self_inbox + where));
    return got;
  };

  if (peer != self) {
    if (in_peer)
      __builtin_nontemporal_store(
          canonical(mine),
          (__attribute__((address_space(1))) W*)(peer_inbox + at_first));
    mine = take(at_first, in_self);
  }
  if (in_self) met[peer][lane] = mine;
  __syncthreads();

  W sum = mine;
  if (in_self) {
    DTYPE out[kPackElems];
#pragma unroll
    for (int j = 0; j < kPackElems; ++j) {
      float acc = 0.f;
#pragma unroll
      for (int r = 0; r < WORLD; ++r) {
        DTYPE copy[kPackElems];
        __builtin_memcpy(copy, &met[r][lane], sizeof(copy));
        acc = r == 0 ? static_cast<float>(copy[j])
                     : acc + static_cast<float>(copy[j]);
      }
      out[j] = static_cast<DTYPE>(acc);
    }
    __builtin_memcpy(&sum, out, sizeof(sum));
    sum = canonical(sum);
  }

  if (peer != self) {
    if (in_self)
      __builtin_nontemporal_store(
          sum, (__attribute__((address_space(1))) W*)(peer_inbox + at_second));
    sum = take(at_second, in_peer);
  }
  if (in_peer)
    *(__attribute__((address_space(1)))
      W*)(output_ptr + int64_t{n_peer} * kPackElems) = sum;

  __scoped_atomic_store_n(step_at, second, __ATOMIC_RELAXED,
                          __MEMORY_SCOPE_SYSTEM);
  if (peer == 0 && lane >= WORLD && lane < kStepWaves)
    __scoped_atomic_store_n(
        block_steps + int64_t{lane} * args.steps_stride_wave, second,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

// A TIMING ARM, A REFERENCE: AITER's Lamport two-shot kernel as it is written
// there (lamportAllReduceTwoShotWaveSplit), in this communicator's memory, to
// tell what of the gap to it is the kernel and what is around it. Its own
// protocol, not the leaves': the block's round read by thread 0 and shared
// through shared memory, SIMD thread w dealing with rank (rank + w) % WORLD,
// a bank a round, a bank cut into a reduce-scatter and an all-gather region a
// writer, last round's bank re-armed at the end, no time limit. The round is
// the block's first step slot modulo the banks, advanced by one.
// VARIANT, one step each from it toward the fused body: 1 a poll the SIMD
// thread leaves together (a ballot) that looks at the abort flag and the
// clock every 256 turns; 2 what a poll read re-armed at once, not last
// round's bank at the end; 3 SIMD thread w dealing with rank w; 4 the round
// read by every thread of its SIMD thread's slot at system scope, and stored
// so, with no barrier for it; 5 a poll left together with no limit; 6 the
// reference's poll for up to 256 turns, then the abort flag and the clock; 7
// as 6, left together.
template <typename DTYPE, int WORLD, int VARIANT>
__global__ void __launch_bounds__(WORLD * 64, 1)
    lamport_two_shot_reference(const DTYPE* __restrict__ input_ptr,
                               DTYPE* __restrict__ output_ptr,
                               LamportTwoShotArgs<WORLD> args) {
  constexpr int kWave = 64;
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  using W = raw_t<16>;
  using V = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
  __shared__ uint32_t s_round;
  __shared__ W met[WORLD][kWave];
  uint32_t* const round_at =
      args.steps + int64_t{blockIdx.x} * args.steps_stride_block;
  const int wave =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) / kWave);
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  uint32_t step;
  if constexpr (VARIANT == 4) {
    step = __builtin_amdgcn_readfirstlane(__scoped_atomic_load_n(
        round_at + int64_t{wave} * args.steps_stride_wave, __ATOMIC_RELAXED,
        __MEMORY_SCOPE_SYSTEM));
  } else {
    if (threadIdx.x == 0) s_round = *round_at;
    __syncthreads();
    step = s_round;
  }
  const uint32_t round = step % kLamportBanks;
  const uint32_t rearm = (round + 2) % kLamportBanks;
  const int rank = args.rank;
  const int peer = VARIANT == 3 ? wave : (rank + wave) % WORLD;
  const bool remote = VARIANT == 3 ? peer != rank : wave != 0;
  const int part = (args.packs + WORLD - 1) / WORLD;
  const int pos = static_cast<int>(blockIdx.x) * kWave + lane;
  const bool active = pos < part;

  // A bank of the whole inbox, every writer's slot of it together.
  const int64_t bank_packs =
      int64_t{args.bank_rows} * args.row_bytes / int64_t{sizeof(W)} * WORLD;
  // A writer's share of a bank: its first three quarters the one-shot
  // reference's, then an eighth the reduce-scatter's and an eighth the
  // all-gather's.
  const int64_t region = bank_packs / WORLD;
  const int64_t gather = region / 8;
  V* const self_inbox = reinterpret_cast<V*>(args.inbox[rank]) + 6 * gather;
  V* const peer_inbox = reinterpret_cast<V*>(args.inbox[peer]) + 6 * gather;
  const int64_t send_off = round * bank_packs + rank * region + pos;
  const int64_t recv_off = round * bank_packs + peer * region + pos;

  auto mask = [](uint32_t w) {
    uint32_t m = 0;
    if ((w & 0xffffu) == 0xffffu) m |= 0x8000u;
    if ((w >> 16) == 0xffffu) m |= 0x80000000u;
    return m;
  };
  auto canonical = [&](V v) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] ^= mask(v[j]);
    return v;
  };
  auto poll = [&](V* at) {
    V got;
    if constexpr (VARIANT == 1) {
      uint64_t t0 = 0;
      for (uint32_t n = 1;; ++n) {
        asm volatile("" ::: "memory");
        got = __builtin_nontemporal_load(at);
        uint32_t waits = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) waits |= mask(got[j]);
        if (__builtin_amdgcn_ballot_w64(waits != 0) == 0) break;
        if ((n & 255u) != 0) continue;
        if (n == 256u) t0 = wall_clock64();
        const bool aborted =
            __scoped_atomic_load_n(args.abort_at, __ATOMIC_RELAXED,
                                   __MEMORY_SCOPE_SYSTEM) != 0;
        if (__builtin_amdgcn_ballot_w64(aborted) != 0 ||
            wall_clock64() - t0 > args.timeout_ticks)
          __builtin_trap();
      }
    } else if constexpr (VARIANT == 5) {
      // Left together, no limit.
      for (;;) {
        asm volatile("" ::: "memory");
        got = __builtin_nontemporal_load(at);
        uint32_t waits = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) waits |= mask(got[j]);
        if (__builtin_amdgcn_ballot_w64(waits != 0) == 0) break;
      }
    } else if constexpr (VARIANT == 10 || VARIANT == 11) {
      // The counted loop, and between its bursts of 256 turns the abort flag
      // and a limit. 10: the limit is a count of bursts, no clock. 11: the
      // clock, with the flag's address and the limit read where they are
      // used, not before the loop.
      uint64_t t0 = 0;
      for (uint32_t bursts = 0;; ++bursts) {
        uint32_t waits;
        uint32_t n = 0;
        do {
          asm volatile("" ::: "memory");
          got = __builtin_nontemporal_load(at);
          waits = 0;
#pragma unroll
          for (int j = 0; j < 4; ++j) waits |= mask(got[j]);
          ++n;
        } while (waits != 0 && n < 256u);
        if (__builtin_amdgcn_ballot_w64(waits != 0) == 0) break;
        const bool aborted =
            __scoped_atomic_load_n(args.abort_at, __ATOMIC_RELAXED,
                                   __MEMORY_SCOPE_SYSTEM) != 0;
        bool late;
        if constexpr (VARIANT == 10) {
          late = bursts > (1u << 22);
        } else {
          if (bursts == 0) t0 = wall_clock64();
          late = wall_clock64() - t0 > args.timeout_ticks;
        }
        if (__builtin_amdgcn_ballot_w64(aborted) != 0 || late) __builtin_trap();
      }
    } else if constexpr (VARIANT == 9) {
      // The reference's loop counted, a burst of 256 turns at a time, with
      // nothing between the bursts: what the count alone costs.
      for (;;) {
        uint32_t waits;
        uint32_t n = 0;
        do {
          asm volatile("" ::: "memory");
          got = __builtin_nontemporal_load(at);
          waits = 0;
#pragma unroll
          for (int j = 0; j < 4; ++j) waits |= mask(got[j]);
          ++n;
        } while (waits != 0 && n < 256u);
        if (__builtin_amdgcn_ballot_w64(waits != 0) == 0) break;
      }
    } else if constexpr (VARIANT == 6 || VARIANT == 7) {
      // The reference's loop for up to 256 turns (6: a thread leaves alone;
      // 7: together), and the abort flag and the clock between them.
      uint64_t t0 = 0;
      for (bool timed = false;;) {
        uint32_t waits;
        uint32_t n = 0;
        do {
          asm volatile("" ::: "memory");
          got = __builtin_nontemporal_load(at);
          waits = 0;
#pragma unroll
          for (int j = 0; j < 4; ++j) waits |= mask(got[j]);
          ++n;
        } while ((VARIANT == 7 ? __builtin_amdgcn_ballot_w64(waits != 0) != 0
                               : waits != 0) &&
                 n < 256u);
        if (__builtin_amdgcn_ballot_w64(waits != 0) == 0) break;
        if (!timed) {
          t0 = wall_clock64();
          timed = true;
        }
        const bool aborted =
            __scoped_atomic_load_n(args.abort_at, __ATOMIC_RELAXED,
                                   __MEMORY_SCOPE_SYSTEM) != 0;
        if (__builtin_amdgcn_ballot_w64(aborted) != 0 ||
            wall_clock64() - t0 > args.timeout_ticks)
          __builtin_trap();
      }
    } else {
      uint32_t waits;
      do {
        asm volatile("" ::: "memory");
        got = __builtin_nontemporal_load(at);
        waits = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) waits |= mask(got[j]);
      } while (waits != 0);
    }
    if constexpr (VARIANT == 2) {
      const V sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
      __builtin_nontemporal_store(sentinel, at);
    }
    return got;
  };

  if (active) {
    V mine;
    __builtin_memcpy(&mine,
                     input_ptr + (int64_t{peer} * part + pos) * kPackElems,
                     sizeof(mine));
    mine = canonical(mine);
    if (remote) {
      __builtin_nontemporal_store(mine, peer_inbox + send_off);
      mine = poll(self_inbox + recv_off);
    }
    __builtin_memcpy(&met[peer][lane], &mine, sizeof(mine));
  }
  __syncthreads();

  if (active) {
    DTYPE out[kPackElems];
    float acc[kPackElems];
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      DTYPE copy[kPackElems];
      __builtin_memcpy(copy, &met[r][lane], sizeof(copy));
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        acc[j] = r == 0 ? static_cast<float>(copy[j])
                        : acc[j] + static_cast<float>(copy[j]);
    }
#pragma unroll
    for (int j = 0; j < kPackElems; ++j) out[j] = static_cast<DTYPE>(acc[j]);
    V sum;
    __builtin_memcpy(&sum, out, sizeof(sum));
    sum = canonical(sum);
    if (remote) {
      __builtin_nontemporal_store(sum, peer_inbox + gather + send_off);
      sum = poll(self_inbox + gather + recv_off);
    }
    __builtin_memcpy(output_ptr + (int64_t{peer} * part + pos) * kPackElems,
                     &sum, sizeof(sum));
  }

  if (VARIANT != 2 && remote) {
    const V sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    const int64_t rearm_off = rearm * bank_packs + peer * region + pos;
    __builtin_nontemporal_store(sentinel, self_inbox + rearm_off);
    __builtin_nontemporal_store(sentinel, self_inbox + gather + rearm_off);
  }
  // Every step slot of the block, so the leaves' kernels find one step.
  // 8: the reference's poll, and the abort flag looked at once, here, after
  // the output is written: what a trap in the kernel costs by being there.
  if constexpr (VARIANT == 8) {
    const bool aborted = __scoped_atomic_load_n(args.abort_at, __ATOMIC_RELAXED,
                                                __MEMORY_SCOPE_SYSTEM) != 0;
    if (__builtin_amdgcn_ballot_w64(aborted) != 0) __builtin_trap();
  }
  const uint32_t next = step == kLastStep ? 3u : step + 1u;
  if constexpr (VARIANT == 4) {
    __scoped_atomic_store_n(round_at + int64_t{wave} * args.steps_stride_wave,
                            next, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    if (wave == 0 && lane >= WORLD && lane < kStepWaves)
      __scoped_atomic_store_n(round_at + int64_t{lane} * args.steps_stride_wave,
                              next, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  } else if (threadIdx.x < kStepWaves) {
    round_at[int64_t{threadIdx.x} * args.steps_stride_wave] = next;
  }
}

// A TIMING ARM, A REFERENCE: AITER's Lamport one-shot kernel as it is written
// there (lamportAllReduceWaveSplit), in this communicator's memory, with the
// two-shot reference's round. A block is 64 packs of the tensor; SIMD thread w
// sends them to rank (rank + w) % WORLD and takes that rank's; thread 0's
// SIMD thread sums and writes; the others re-arm last round's bank.
template <typename DTYPE, int WORLD>
__global__ void __launch_bounds__(WORLD * 64, 1)
    lamport_one_shot_reference(const DTYPE* __restrict__ input_ptr,
                               DTYPE* __restrict__ output_ptr,
                               LamportTwoShotArgs<WORLD> args) {
  constexpr int kWave = 64;
  constexpr int kPackElems = 16 / static_cast<int>(sizeof(DTYPE));
  using W = raw_t<16>;
  using V = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
  __shared__ uint32_t s_round;
  __shared__ W met[WORLD][kWave];
  uint32_t* const round_at =
      args.steps + int64_t{blockIdx.x} * args.steps_stride_block;
  if (threadIdx.x == 0) s_round = *round_at;
  __syncthreads();
  const uint32_t step = s_round;
  const uint32_t round = step % kLamportBanks;
  const uint32_t rearm = (round + 2) % kLamportBanks;

  const int wave =
      __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) / kWave);
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int rank = args.rank;
  const int peer = (rank + wave) % WORLD;
  const int pack = static_cast<int>(blockIdx.x) * kWave + lane;
  const bool active = pack < args.packs;
  // A bank of the whole inbox, every writer's slot of it together.
  const int64_t bank_packs =
      int64_t{args.bank_rows} * args.row_bytes / int64_t{sizeof(W)} * WORLD;
  const int64_t region = bank_packs / WORLD;
  V* const self_inbox = reinterpret_cast<V*>(args.inbox[rank]);
  V* const peer_inbox = reinterpret_cast<V*>(args.inbox[peer]);

  auto mask = [](uint32_t w) {
    uint32_t m = 0;
    if ((w & 0xffffu) == 0xffffu) m |= 0x8000u;
    if ((w >> 16) == 0xffffu) m |= 0x80000000u;
    return m;
  };
  if (active) {
    V mine;
    __builtin_memcpy(&mine, input_ptr + int64_t{pack} * kPackElems,
                     sizeof(mine));
#pragma unroll
    for (int j = 0; j < 4; ++j) mine[j] ^= mask(mine[j]);
    if (wave != 0) {
      __builtin_nontemporal_store(
          mine, peer_inbox + round * bank_packs + rank * region + pack);
      const V* const at =
          self_inbox + round * bank_packs + peer * region + pack;
      uint32_t waits;
      do {
        asm volatile("" ::: "memory");
        mine = __builtin_nontemporal_load(at);
        waits = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) waits |= mask(mine[j]);
      } while (waits != 0);
    }
    __builtin_memcpy(&met[peer][lane], &mine, sizeof(mine));
  }
  __syncthreads();

  if (wave != 0) {
    const V sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    __builtin_nontemporal_store(
        sentinel, self_inbox + rearm * bank_packs + peer * region + pack);
  } else if (active) {
    DTYPE out[kPackElems];
    float acc[kPackElems];
#pragma unroll
    for (int r = 0; r < WORLD; ++r) {
      DTYPE copy[kPackElems];
      __builtin_memcpy(copy, &met[r][lane], sizeof(copy));
#pragma unroll
      for (int j = 0; j < kPackElems; ++j)
        acc[j] = r == 0 ? static_cast<float>(copy[j])
                        : acc[j] + static_cast<float>(copy[j]);
    }
#pragma unroll
    for (int j = 0; j < kPackElems; ++j) out[j] = static_cast<DTYPE>(acc[j]);
    __builtin_memcpy(output_ptr + int64_t{pack} * kPackElems, out, sizeof(out));
  }
  if (threadIdx.x < kStepWaves)
    round_at[int64_t{threadIdx.x} * args.steps_stride_wave] =
        step == kLastStep ? 3u : step + 1u;
}

template <Algorithm ALGORITHM, Protocol PROTOCOL, bool QUANTIZE_INT4,
          typename DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, int WAVES_PER_EU,
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y, WAVES_PER_EU)
    all_reduce(const DTYPE* __restrict__ input_ptr, int64_t input_stride_m,
               int64_t input_stride_n, int input_size_m, int input_size_n,
               DTYPE* __restrict__ output_ptr, int64_t output_stride_m,
               int64_t output_stride_n, int output_size_m, int output_size_n,
               ProtocolBuffers protocol_buffers, InputsBuffer inputs_buffer,
               int chunk_size_m) {
  // ZERO_COPY: the launch's input is registered (ProtocolBuffers' inputs), the
  // two-shot's reduce-scatter's source; a one-shot would need a wait before it
  // returns, so it has none yet.
  static_assert(!ZERO_COPY || ALGORITHM == Algorithm::two_shot,
                "zero-copy is the two-shot's");
  if constexpr (ALGORITHM == Algorithm::one_shot)
    one_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X,
             BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, protocol_buffers,
        chunk_size_m);
  else if constexpr (ALGORITHM == Algorithm::two_shot)
    two_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X,
             BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS, TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, protocol_buffers,
        inputs_buffer, chunk_size_m);
}

// The instances the build compiles, each in its build's own file (builds.py):
// declared, so that no file that names one instantiates it.
#include "hip_custom_communicator_all_reduce_instances.inc"

}  // namespace hip_custom_communicator::kernels::all_reduce
