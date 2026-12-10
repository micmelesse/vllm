#pragma once

// A one-shot's first step: every peer the block's whole chunk.
// One function a protocol (namespace internal), each all of its protocol: the
// wait, where the chunk's pieces are, the pieces moved, the post. The public
// function only picks the protocol's.

#include "../types.cuh"

namespace hip_custom_communicator {

namespace internal {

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

// An LL one-shot send_all: the phase's tile (a block's one, `first`), loaded
// from the input (INT4: quantized once), to every rank, at this rank's slot of
// its inbox, at the block's own row, in the bank of the tile's step: the next
// after the one the block's last tile left, read from the wave's slot (STEPS).
// Half of each line is the data, half its row's step: the data is the signal,
// so nothing is posted.
template <bool QUANTIZE_INT4, typename DTYPE, int WORLD, int TILE_M, int TILE_N,
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void send_all_ll(const DTYPE* input_ptr, int64_t input_stride_m,
                         int64_t input_stride_n, int size_m, int size_n,
                         ProtocolBuffers& protocol_buffers, int offset,
                         int count) {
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
  // INT4 encode, this leaf's own (a pack a thread, its group four lanes'): each
  // pack to a word of 8 values and the group's fp16 scale.
  [[maybe_unused]] const auto quantize_pack =
      [](const auto& input,
         uint32_t (&encoded)[1][2]) __attribute__((always_inline)) {
        constexpr int PACKS = 1;
        constexpr int THREAD_PACKS = PACKS;
        constexpr int P = kPackElems;
        constexpr int LOWEST = kInt4Lowest;
        constexpr int HIGHEST = kInt4Highest;
        uint32_t words[PACKS];
        float scale;
        static_assert(P * 4 == 32, "a pack is one word of 8 values");
        static_assert(THREAD_PACKS == 1 || THREAD_PACKS == kInt4GroupPacks,
                      "a pack a thread (its quad's group) or a group a thread");

        float x[THREAD_PACKS][P];
        uint32_t key = 0;
#pragma unroll
        for (int k = 0; k < THREAD_PACKS; ++k)
#pragma unroll
          for (int j = 0; j < P; ++j) {
            x[k][j] = static_cast<float>(input[k][j]);
            const uint32_t bits = __builtin_bit_cast(uint32_t, x[k][j]);
            key = max(key, (bits << 1) | (bits >> 31));
          }
        if constexpr (THREAD_PACKS == 1) {
          key = max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                             static_cast<int>(key), 0xb1, 0xf, 0xf, false)));
          key = max(key, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(
                             static_cast<int>(key), 0x4e, 0xf, 0xf, false)));
        }
        const float extreme =
            __builtin_bit_cast(float, (key >> 1) | (key << 31));

        // The group's signed extreme lands on the lowest level, so it is never
        // clipped.
        scale = static_cast<float>(static_cast<__fp16>(
            fminf(fmaxf(extreme * (1.0f / LOWEST), -65504.0f), 65504.0f)));
        const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;

        const auto word = [&](const float (&v)[P], float inverse) {
          constexpr float kLowest = 12582912.0f;
          constexpr float kBias = -LOWEST;
          constexpr float kLevels = HIGHEST - LOWEST;
          uint32_t q[P];
#pragma unroll
          for (int p = 0; p < P / 2; ++p) {
#pragma clang fp contract(off)
            const f32x2 y =
                f32x2{v[2 * p], v[2 * p + 1]} * f32x2{inverse, inverse} +
                f32x2{kLowest + kBias, kLowest + kBias};
#pragma unroll
            for (int e = 0; e < 2; ++e)
              q[2 * p + e] = __builtin_bit_cast(
                  uint32_t,
                  __builtin_amdgcn_fmed3f(y[e], kLowest, kLowest + kLevels));
          }

          const auto nibbles = [](uint32_t high, uint32_t low) {
            uint32_t byte;

            asm("v_lshl_or_b32 %0, %1, 4, %2"
                : "=v"(byte)
                : "v"(high), "v"(low));
            return byte;
          };
          const uint32_t even_low = nibbles(q[2], q[0]),
                         even_high = nibbles(q[6], q[4]);
          const uint32_t odd_low = nibbles(q[3], q[1]),
                         odd_high = nibbles(q[7], q[5]);
          return __builtin_amdgcn_perm(
              __builtin_amdgcn_perm(odd_high, odd_low, 0x0c0c0400u),
              __builtin_amdgcn_perm(even_high, even_low, 0x0c0c0400u),
              0x05040100u);
        };
#pragma unroll
        for (int k = 0; k < THREAD_PACKS; ++k) words[k] = word(x[k], inv);

        const uint32_t bits =
            __builtin_bit_cast(uint16_t, static_cast<__fp16>(scale));
#pragma unroll
        for (int k = 0; k < PACKS; ++k) {
          encoded[k][0] = words[k];
          encoded[k][1] = bits;
        }
      };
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
        quantize_pack(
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
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void send_all_lamport(const DTYPE* input_ptr, int64_t input_stride_m,
                              int64_t input_stride_n, int size_m, int size_n,
                              ProtocolBuffers& protocol_buffers, int offset,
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
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void send_all_simple_push(const DTYPE* input_ptr,
                                  int64_t input_stride_m,
                                  int64_t input_stride_n, int size_m,
                                  int size_n, ProtocolBuffers& protocol_buffers,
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
          int BLOCK_X, int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES>
DINLINE void send_all_simple_pull(const DTYPE* input_ptr,
                                  int64_t input_stride_m,
                                  int64_t input_stride_n, int size_m,
                                  int size_n, ProtocolBuffers& protocol_buffers,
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

}  // namespace internal

// A one-shot's send_all, a phase of it: the block's tiles first, first +
// grid, ... (tiles of them, TILE_M x TILE_N of the size_m x size_n input, a
// Simple phase a chunk's rows of them, an LL or Lamport phase one), each
// loaded and sent whole to every rank, by PROTOCOL's leaf. A Simple phase is
// then posted once; LL's and Lamport's data is its own signal. The step is
// advanced by the readers' recv_reduce_copy, not here.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES>
DINLINE void send_all(const DTYPE* input_ptr, int64_t input_stride_m,
                      int64_t input_stride_n, int size_m, int size_n,
                      ProtocolBuffers& protocol_buffers, int offset,
                      int count) {
  if constexpr (PROTOCOL == Protocol::ll)
    internal::send_all_ll<QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N, BLOCK_X,
                          BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
  else if constexpr (PROTOCOL == Protocol::lamport)
    internal::send_all_lamport<QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                               BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
  else if constexpr (PROTOCOL == Protocol::simple_push)
    internal::send_all_simple_push<QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                                   BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
  else
    internal::send_all_simple_pull<QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                                   BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES>(
        input_ptr, input_stride_m, input_stride_n, size_m, size_n,
        protocol_buffers, offset, count);
}

}  // namespace hip_custom_communicator
