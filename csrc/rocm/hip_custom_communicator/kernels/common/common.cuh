#pragma once

// The primitives' shared functions, all of them: what more than one of
// common/*.cuh or its callers uses and no one of them owns. The INT4
// contract's (what host and device both compute, public), then, in namespace
// internal, a checked build's failed check, a pointer array's entry, and a
// wait given up. A primitive's leaf calls these and no other function outside
// itself.

#include "types.cuh"

namespace hip_custom_communicator {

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

namespace internal {

// A checked build's failed check: it says where, from the wave's first active
// lane, then ends the wave. A trap halts the GPU on some machines (a hang that
// says nothing); this way the launch finishes, a peer waiting on this rank
// gives up the same way (give_up), and the results the wave did not write
// fail the caller's test.
[[noreturn]] inline __device__ __attribute__((noinline)) void check_failed(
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
DINLINE std::conditional_t<std::is_void_v<U>, T, U>* ptr_array_at(
    T* const* x_ptr_array, int x_ptr_array_size, int r) {
  r = __builtin_amdgcn_readfirstlane(r);
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG && (r < 0 || r >= x_ptr_array_size))
    internal::check_failed();
  typedef T* Entry;
  return reinterpret_cast<std::conditional_t<std::is_void_v<U>, T, U>*>(
      ((const __attribute__((address_space(4))) Entry*)x_ptr_array)[r]);
}

template <typename U, int WORLD, typename T>
DINLINE std::conditional_t<std::is_void_v<U>, T, U>* lane_ptr_array_at(
    T* const* x_ptr_array, int x_ptr_array_size, int r) {
  static_assert(WORLD >= 1, "a world has a rank");
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
      (WORLD - 1 < 0 || WORLD - 1 >= x_ptr_array_size))
    internal::check_failed();
  const auto scalar = [](T* p) {
    const auto u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo =
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi =
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
    return (uint64_t{hi} << 32) | lo;
  };
  uint64_t at = scalar(ptr_array_at(x_ptr_array, x_ptr_array_size, 0));
#pragma unroll
  for (int k = 1; k < WORLD; ++k) {
    const uint64_t p = scalar(ptr_array_at(x_ptr_array, x_ptr_array_size, k));
    at = r == k ? p : at;
  }
  auto* const global =
      reinterpret_cast<__attribute__((address_space(1))) char*>(at);
  return reinterpret_cast<std::conditional_t<std::is_void_v<U>, T, U>*>(
      (char*)global);
}

DINLINE void give_up(uint32_t* status_ptr, int64_t status_stride_field,
                     int status_size_field, Where where, int rank,
                     uint32_t peer, uint32_t count, uint32_t want,
                     uint64_t waited) {
  const auto word = [&](StatusField f) {
    if (HIP_CUSTOM_COMMUNICATOR_DEBUG &&
        (static_cast<int64_t>(f) < 0 ||
         static_cast<int64_t>(f) >= status_size_field))
      internal::check_failed();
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

}  // namespace internal

// WHICH PIECES OF THE TENSOR A BLOCK OWNS. A launch's tiles are numbered, and a
// block's k-th tile of a chunk is first + k * grid either way, ending before
// `tiles`. tiles (the all-reduce's): the tiles are numbered over the tensor (a
// one-shot's row-major, a two-shot's along a rank's share), block b taking b,
// b + grid, ...: one row's tiles spread over the blocks. rows (the fused
// norms'): block b takes whole rows b, b + grid, ..., each row's tiles in
// order, so a row is whole in the block that took it.
enum class Partition { tiles, rows };

// A rows partition's tile, {row, its tile in the row}: the block's q-th.
DINLINE int2 rows_partition_at(int tile, int tiles_n) {
  const int grid = static_cast<int>(gridDim.x), q = tile / grid;
  return make_int2(tile - q * grid + q / tiles_n * grid, q % tiles_n);
}

// A rows partition's end for this block: one past its last tile's number.
DINLINE int rows_partition_tiles(int rows, int tiles_n) {
  const int b = static_cast<int>(blockIdx.x),
            grid = static_cast<int>(gridDim.x);
  const int mine = b < rows ? (rows - b + grid - 1) / grid : 0;
  return b + mine * tiles_n * grid;
}

// A BLOCK'S CHUNK: what it has in flight at once, as many tiles as its inbox
// region has rows. Chunk c's tiles are first, first + grid, ... below `tiles`;
// a two-shot's share of a rank is `slice` elements (of the tensor under
// tiles, of a row under rows). Every primitive of a launch, on every rank,
// takes its pieces from here, so they agree.
struct Pieces {
  int first;
  int tiles;
  int slice;
};

template <Partition PARTITION, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int PACK_BYTES, bool TAIL>
DINLINE Pieces two_shot_pieces(int size_m, int size_n,
                               const ProtocolBuffers& protocol_buffers,
                               int chunk) {
  constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
  constexpr int kLanes = BLOCK_X / WORLD;
  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN =
      QUANTIZE_INT4 ? kLanes * kInt4Group
                    : (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
  Pieces pieces;
  if constexpr (PARTITION == Partition::tiles) {
    const int64_t total = int64_t{size_m} * size_n;
    const int64_t units = TAIL ? (total + kUnit - 1) / kUnit : total / kUnit;
    pieces.slice = static_cast<int>((units + WORLD - 1) / WORLD * kUnit);
    pieces.tiles = (pieces.slice + kTileN - 1) / kTileN;
  } else {
    const int units = QUANTIZE_INT4 ? static_cast<int>(int4_groups(size_n))
                                    : size_n / kPackElems;
    pieces.slice = (units + WORLD - 1) / WORLD * kUnit;
    pieces.tiles =
        rows_partition_tiles(size_m, (pieces.slice + kTileN - 1) / kTileN);
  }
  pieces.first =
      static_cast<int>(blockIdx.x) +
      chunk * protocol_buffers.inbox_size_m * static_cast<int>(gridDim.x);
  return pieces;
}

template <Protocol PROTOCOL, Partition PARTITION, bool QUANTIZE_INT4,
          typename DTYPE, int TILE_M, int TILE_N, int PACK_BYTES>
DINLINE Pieces one_shot_pieces(int size_m, int size_n,
                               const ProtocolBuffers& protocol_buffers,
                               int chunk) {
  constexpr int kPackElems =
      kTilePackElems<PROTOCOL, QUANTIZE_INT4, DTYPE, PACK_BYTES>;
  constexpr bool kSimple =
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull;
  Pieces pieces;
  pieces.slice = 0;
  if constexpr (PARTITION == Partition::tiles) {
    constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
    constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
    pieces.tiles =
        (size_m + TILE_M - 1) / TILE_M * ((size_n + kTileN - 1) / kTileN);
  } else {
    constexpr int kTileN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
    pieces.tiles = rows_partition_tiles(size_m, (size_n + kTileN - 1) / kTileN);
  }
  // A Simple chunk is its region's rows of tiles; LL's and Lamport's is one.
  pieces.first = static_cast<int>(blockIdx.x) +
                 chunk * (kSimple ? protocol_buffers.inbox_size_m : 1) *
                     static_cast<int>(gridDim.x);
  return pieces;
}

// How many chunks this block has: a kernel's loop runs them in order.
template <Partition PARTITION, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_N, int BLOCK_X, int PACK_BYTES, bool TAIL>
DINLINE int two_shot_chunks(int size_m, int size_n,
                            const ProtocolBuffers& protocol_buffers) {
  const Pieces pieces =
      two_shot_pieces<PARTITION, QUANTIZE_INT4, DTYPE, WORLD, TILE_N, BLOCK_X,
                      PACK_BYTES, TAIL>(size_m, size_n, protocol_buffers, 0);
  const int step = protocol_buffers.inbox_size_m * static_cast<int>(gridDim.x);
  return pieces.first < pieces.tiles
             ? (pieces.tiles - pieces.first + step - 1) / step
             : 0;
}

template <Protocol PROTOCOL, Partition PARTITION, bool QUANTIZE_INT4,
          typename DTYPE, int TILE_M, int TILE_N, int PACK_BYTES>
DINLINE int one_shot_chunks(int size_m, int size_n,
                            const ProtocolBuffers& protocol_buffers) {
  constexpr bool kSimple =
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull;
  const Pieces pieces =
      one_shot_pieces<PROTOCOL, PARTITION, QUANTIZE_INT4, DTYPE, TILE_M, TILE_N,
                      PACK_BYTES>(size_m, size_n, protocol_buffers, 0);
  const int step = (kSimple ? protocol_buffers.inbox_size_m : 1) *
                   static_cast<int>(gridDim.x);
  return pieces.first < pieces.tiles
             ? (pieces.tiles - pieces.first + step - 1) / step
             : 0;
}

namespace internal {

// AN INT4 PAYLOAD IN AN INBOX REGION: a chunk's rows of every slot by the
// inbox's row elements (int4_scales_offset's m and n: `scales_offset`), each
// element 4 bits, then a scale a group. A row's group g: its words at
// byte at / 2 + 16 g (`at`, the row's first element: its slot's and row's),
// its scale at scales_offset + (at / kInt4Group + g) scales.

// Group g of the row at `at` stored, of `cols` elements there (TAIL: a last
// group cut short stores its words alone).
template <bool TAIL>
DINLINE void int4_put(char* region, int64_t at, int64_t scales_offset, int g,
                      int cols, const uint32_t (&encoded)[kInt4GroupPacks][2]) {
  if (g >= (TAIL ? static_cast<int>(int4_groups(cols)) : cols / kInt4Group))
    return;
  uint8_t* const values = reinterpret_cast<uint8_t*>(region) + at / 2;
  char* const scales =
      region + scales_offset + at / kInt4Group * kInt4ScaleBytes;
  uint32_t value_at = static_cast<uint32_t>(g) * 16;
  uint32_t scale_at = static_cast<uint32_t>(g) * kInt4ScaleBytes;
  asm volatile("" : "+v"(value_at));
  asm volatile("" : "+v"(scale_at));
  const int words_in =
      cols / (kInt4Group / kInt4GroupPacks) - g * kInt4GroupPacks;
  if (!TAIL || words_in >= kInt4GroupPacks) {
    *(global_u32x4*)(values + value_at) =
        u32x4{encoded[0][0], encoded[1][0], encoded[2][0], encoded[3][0]};
  } else {
#pragma unroll
    for (int k = 0; k < kInt4GroupPacks; ++k)
      if (k < words_in)
        *(global_u32*)(values + value_at + k * kInt4WordBytes) = encoded[k][0];
  }
  *(global_f16*)(scales + scale_at) =
      __builtin_bit_cast(__fp16, static_cast<uint16_t>(encoded[0][1]));
}

// Group g of the row at `at` of an INT4 payload in an inbox region (int4_put),
// of `cols` elements there (at least a group): its words, each with the scale.
// A group past them reads the last; a last group's words past them are zeros.
template <bool TAIL>
DINLINE void int4_get(const char* region, int64_t at, int64_t scales_offset,
                      int g, int cols, uint32_t (&got)[kInt4GroupPacks][2]) {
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

}  // namespace internal

}  // namespace hip_custom_communicator
