#pragma once

// All-reduce kernels, one function per algorithm.

#include "common/dequantize.cuh"
#include "common/load.cuh"
#include "common/quantize.cuh"
#include "common/recv.cuh"
#include "common/reduce.cuh"
#include "common/send.cuh"
#include "common/store.cuh"
#include "common/sync.cuh"
#include "common/types.cuh"

namespace hip_custom_communicator {

enum class AllReduceAlgorithm {
  one_shot,
  two_shot,
};

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL>
DINLINE void all_reduce_one_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                                 int64_t input_stride_n, int input_size_m,
                                 int input_size_n, DTYPE* output_ptr,
                                 int64_t output_stride_m,
                                 int64_t output_stride_n,
                                 const ProtocolBuffers& protocol_buffers) {
  constexpr int kThreadsM = BLOCK_X % TILE_M == 0 ? TILE_M : 1;
  constexpr int kThreadsN = BLOCK_X / kThreadsM;
  constexpr int kRows = TILE_M / kThreadsM;

  constexpr int kPackElems =
      kTilePackElems<PROTOCOL, QUANTIZE_INT4, DTYPE, PACK_BYTES>;

  constexpr int kUnit = QUANTIZE_INT4 ? kInt4Group : kPackElems;
  constexpr int kTileN = (TILE_N + kUnit - 1) / kUnit * kUnit;
  constexpr int kPacks =
      (kTileN + kPackElems * kThreadsN - 1) / (kPackElems * kThreadsN);
  constexpr bool kWhole = kPacks * kPackElems * kThreadsN == kTileN;
  const int tiles_n = (input_size_n + kTileN - 1) / kTileN;
  const int tiles = (input_size_m + TILE_M - 1) / TILE_M * tiles_n;
  // A phase at a time (ProtocolBuffers' tiles_a_phase): each of its tiles to
  // every rank, a sync, then every rank's copy of each, summed.
  const int per_phase = protocol_buffers.tiles_a_phase;
  for (int first = blockIdx.x; first < tiles;
       first += per_phase * static_cast<int>(gridDim.x)) {
    for (int t = first, k = 0; k < per_phase && t < tiles;
         t += gridDim.x, ++k) {
      const int offs_m = t / tiles_n * TILE_M, offs_n = t % tiles_n * kTileN;
      const int clip_m = min(TILE_M, input_size_m - offs_m);
      const int clip_n =
          kWhole ? input_size_n : min(input_size_n, offs_n + kTileN);
      const int lines_n = min(kTileN, input_size_n - offs_n);
      DTYPE mine[kRows][kPacks][kPackElems];
      load<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
          input_ptr, 0, 0, input_stride_m, input_stride_n, 1, input_size_m,
          input_size_n, input_size_m, clip_n, mine, offs_m, offs_n, 1);
      // Quantized once, then sent to every rank.
      if constexpr (QUANTIZE_INT4) {
        uint32_t payload[kRows][kPacks][2];
#pragma unroll
        for (int i = 0; i < kRows; ++i)
#pragma unroll
          for (int p = 0; p < kPacks; ++p)
            quantize(
                reinterpret_cast<const DTYPE(&)[1][kPackElems]>(mine[i][p]),
                reinterpret_cast<uint32_t (&)[1][2]>(payload[i][p]));
        send<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
             Layout::tile>(payload, protocol_buffers, 0, WORLD, clip_m, lines_n,
                           k);
      } else {
        send<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
             Layout::tile>(mine, protocol_buffers, 0, WORLD, clip_m, lines_n,
                           k);
      }
    }
    sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
    for (int t = first, k = 0; k < per_phase && t < tiles;
         t += gridDim.x, ++k) {
      const int offs_m = t / tiles_n * TILE_M, offs_n = t % tiles_n * kTileN;
      const int clip_m = min(TILE_M, input_size_m - offs_m);
      const int clip_n =
          kWhole ? input_size_n : min(input_size_n, offs_n + kTileN);

      DTYPE copies[WORLD][kRows][kPacks][kPackElems];
      recv<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, QUANTIZE_INT4, PROTOCOL,
           Layout::tile>(protocol_buffers, 0, clip_m,
                         min(kTileN, input_size_n - offs_n), k, copies);

      DTYPE rounded[kRows][kPacks][kPackElems];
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
            rounded[i][p][j] = static_cast<DTYPE>(acc);
          }
      store<WORLD, TILE_M, BLOCK_X, WAVE_SIZE, false, Layout::tile>(
          rounded, output_ptr, 0, 0, output_stride_m, output_stride_n, 1,
          input_size_m, input_size_n, input_size_m, clip_n, offs_m, offs_n, 1);
    }
  }
}

template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int WORLD,
          int TILE_M, int TILE_N, int BLOCK_X, int BLOCK_Y, int WAVE_SIZE,
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL>
DINLINE void all_reduce_two_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                                 int64_t input_stride_n, int input_size_m,
                                 int input_size_n, DTYPE* output_ptr,
                                 int64_t output_stride_m,
                                 int64_t output_stride_n,
                                 const ProtocolBuffers& protocol_buffers,
                                 int rank) {
  static_assert(
      PROTOCOL == Protocol::simple_write || PROTOCOL == Protocol::simple_read,
      "the two-shot is simple_write or simple_read");
  // Two phases, each a sync: the reduce-scatter (slice w's chunks to rank w,
  // this rank's chunks from every rank, summed) and the all-gather (the sums
  // to every rank, slice w's chunks from rank w). Each lane group talks to
  // one peer, w; a block's k-th chunk is k in every phase.
  if constexpr (QUANTIZE_INT4) {
    // INT4: a lane holds a group a round (the sum's shared memory holds no
    // more at a 512-thread block); the shares are whole groups.
    // The parts are quantized to send, the sum is taken in float from the
    // dequantized parts, and the sum is quantized again for the all-gather.
    constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
    static_assert(kPackElems * kInt4GroupPacks == kInt4Group,
                  "a group is kInt4GroupPacks packs");
    constexpr int kLanes = BLOCK_X / WORLD;
    static_assert(kLanes * WORLD == BLOCK_X,
                  "a block is a group of threads a rank");
    constexpr int kGroups = 1;
    constexpr int kChunkN = kGroups * kLanes * kInt4Group;
    constexpr int kK = kGroups * kInt4GroupPacks;
    constexpr Layout kTensor =
        CONTIGUOUS ? Layout::group_run : Layout::group_flat;
    const int64_t total = int64_t{input_size_m} * input_size_n;
    const int64_t units =
        TAIL ? (total + kInt4Group - 1) / kInt4Group : total / kInt4Group;
    const int slice =
        static_cast<int>((units + WORLD - 1) / WORLD * kInt4Group);
    const int chunks = (slice + kChunkN - 1) / kChunkN;
    const int w = (rank + static_cast<int>(threadIdx.x) / kLanes) % WORLD;
    const int share_w = static_cast<int>(
        max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
    const int share_me = static_cast<int>(
        max(int64_t{0}, min(int64_t{slice}, total - int64_t{rank} * slice)));
    // The payload's scales follow every slot's and row's values. Each chunk's
    // part to its rank, a sync; each chunk's parts summed and the sum to every
    // rank, a sync; each chunk's sums stored.
    // A phase's worth of chunks at a time (ProtocolBuffers' tiles_a_phase).
    const int per_phase = protocol_buffers.tiles_a_phase;
    for (int first = blockIdx.x; first < chunks;
         first += per_phase * static_cast<int>(gridDim.x)) {
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += gridDim.x, ++k) {
        const int lo = chunk * kChunkN;
        const int end_w = min(share_w, lo + kChunkN);
        // EXPERIMENT A (timing only, wrong results): no copy before the first
        // sync; recv reads whatever the inbox holds.
        if constexpr (false) {
          DTYPE part[1][kK][kPackElems] = {};
          if (end_w > lo)
            load<WORLD, WORLD, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
                input_ptr, w, slice, input_stride_m, input_stride_n, WORLD,
                input_size_m, input_size_n, input_size_m, end_w, part, 0, lo,
                1);
          send<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
               Layout::group_run, TAIL>(part, protocol_buffers, w, 1, 1,
                                        max(end_w - lo, 0), k);
        }
      }
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += gridDim.x, ++k) {
        const int lo = chunk * kChunkN;
        const int end_me = min(share_me, lo + kChunkN);
        // A recv reads at least a group, past the end when the share is
        // empty here: those values go nowhere.
        const int read_me = max(end_me - lo, kInt4Group);
        uint32_t got[1][1][kK][2];
        recv<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
             Layout::group_run, TAIL>(protocol_buffers, w, 1, read_me, k, got);
        DTYPE parts[kK][kPackElems];
#pragma unroll
        for (int p = 0; p < kK; ++p) {
          const uint32_t pack[2] = {
              got[0][0][p][0],
              got[0][0][p / kInt4GroupPacks * kInt4GroupPacks][1]};
          dequantize(pack, parts[p]);
        }
        float sum[1][kK][kPackElems];
        reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(parts, sum[0]);
        send<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
             Layout::group_run, TAIL>(sum, protocol_buffers, w, 1, 1,
                                      max(end_me - lo, 0), k);
      }
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += gridDim.x, ++k) {
        const int lo = chunk * kChunkN;
        const int end_w = min(share_w, lo + kChunkN);
        const int read_w = max(end_w - lo, kInt4Group);
        uint32_t words[1][1][kK][2];
        recv<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
             Layout::group_run, TAIL>(protocol_buffers, w, 1, read_w, k, words);
        DTYPE out[1][kK][kPackElems];
#pragma unroll
        for (int p = 0; p < kK; ++p) {
          const uint32_t pack[2] = {
              words[0][0][p][0],
              words[0][0][p / kInt4GroupPacks * kInt4GroupPacks][1]};
          dequantize(pack, out[0][p]);
        }
        store<WORLD, WORLD, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
            out, output_ptr, w, slice, output_stride_m, output_stride_n, WORLD,
            input_size_m, input_size_n, 1, end_w, 0, lo, 1);
      }
    }
  } else {
    constexpr int kPackElems = traits<DTYPE, PACK_BYTES>::N;
    const int64_t total = int64_t{input_size_m} * input_size_n;
    const int64_t units =
        TAIL ? (total + kPackElems - 1) / kPackElems : total / kPackElems;
    const int slice =
        static_cast<int>((units + WORLD - 1) / WORLD * kPackElems);
    constexpr Layout kTensor = CONTIGUOUS ? Layout::run : Layout::flat;
    constexpr int kLanes = BLOCK_X / WORLD;
    static_assert(kLanes * WORLD == BLOCK_X,
                  "a block is a group of threads a rank");
    constexpr int kChunkN = (TILE_N + kPackElems - 1) / kPackElems * kPackElems;
    constexpr int kPacks =
        (kChunkN + kPackElems * kLanes - 1) / (kPackElems * kLanes);
    const int chunks = (slice + kChunkN - 1) / kChunkN;
    const int w = (rank + static_cast<int>(threadIdx.x) / kLanes) % WORLD;
    // A rank's share of the slices is slice long, the last one cut at the
    // end; a chunk ends at the share's end.
    const int share_w = static_cast<int>(
        max(int64_t{0}, min(int64_t{slice}, total - int64_t{w} * slice)));
    const int share_me = static_cast<int>(
        max(int64_t{0}, min(int64_t{slice}, total - int64_t{rank} * slice)));
    // Each chunk's part to its rank, a sync; each chunk's parts summed and the
    // sum to every rank, a sync; each chunk's sums stored.
    // A phase's worth of chunks at a time (ProtocolBuffers' tiles_a_phase).
    const int per_phase = protocol_buffers.tiles_a_phase;
    for (int first = blockIdx.x; first < chunks;
         first += per_phase * static_cast<int>(gridDim.x)) {
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += gridDim.x, ++k) {
        const int lo = chunk * kChunkN;
        const int end_w = min(share_w, lo + kChunkN);
        // EXPERIMENT A (timing only, wrong results): no copy before the first
        // sync; recv reads whatever the inbox holds.
        if constexpr (false) {
          DTYPE part[1][kPacks][kPackElems] = {};
          if (end_w > lo)
            load<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
                input_ptr, w, slice, input_stride_m, input_stride_n, WORLD,
                input_size_m, input_size_n, input_size_m, end_w, part, 0, lo,
                1);
          send<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
               Layout::run>(part, protocol_buffers, w, 1, 1, max(end_w - lo, 0),
                            k);
        }
      }
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
      if constexpr (PROTOCOL == Protocol::simple_read) {
        // EXPERIMENT F (timing only, wrong results at tails): placement once a
        // phase. Each peer's inbox, the step, the bank and the block's rows
        // are fetched here; a tile adds k rows. The same loads, sum and stores
        // as send and recv's.
        using V = vec<DTYPE, kPackElems>;
        using W = raw_t<sizeof(V)>;
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid % kLanes;
        const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE_SIZE);
        uint32_t* const step_at =
            protocol_buffers.steps_ptr +
            int64_t{blockIdx.x} * protocol_buffers.steps_stride_block +
            int64_t{wave} * protocol_buffers.steps_stride_wave;
        const uint32_t s = __scoped_atomic_load_n(step_at, __ATOMIC_RELAXED,
                                                  __MEMORY_SCOPE_SYSTEM);
        const uint32_t s_next = s == kLastStep ? 3u : s + 1u;
        const int bank_rows = protocol_buffers.inbox_size_m / kSimpleBanks;
        const int rows_a_block = bank_rows / static_cast<int>(gridDim.x);
        const int64_t stride_m = protocol_buffers.inbox_stride_m;
        const int64_t stride_slot = protocol_buffers.inbox_stride_slot;
        const int self = protocol_buffers.rank;
        const int64_t block_row = int64_t{blockIdx.x} * rows_a_block;
        const char* const theirs_base = reinterpret_cast<const char*>(
            internal::lane_ptr_array_at<char, WORLD>(
                protocol_buffers.inbox_ptr_array,
                protocol_buffers.inbox_ptr_array_size, w));
        char* const mine_base = reinterpret_cast<char*>(internal::ptr_array_at(
            protocol_buffers.inbox_ptr_array,
            protocol_buffers.inbox_ptr_array_size, self));
        const auto at = [&](uint32_t step, int slot) {
          return (int64_t{slot} * stride_slot +
                  (int64_t{static_cast<int>(step % kSimpleBanks) * bank_rows} +
                   block_row) *
                      stride_m) *
                 int64_t{sizeof(DTYPE)};
        };
        const char* const theirs = theirs_base + at(s, self);
        char* const mine = mine_base + at(s_next, w);
        const char* const theirs_next = theirs_base + at(s_next, self);
        const int64_t row_bytes = stride_m * int64_t{sizeof(DTYPE)};
        for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
             chunk += gridDim.x, ++k) {
          DTYPE got[1][kPacks][kPackElems];
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int64_t c = int64_t{lane + p * kLanes} * int64_t{sizeof(V)};
            const W v = *(const __attribute__((address_space(1)))
                          W*)(theirs + k * row_bytes + c);
            __builtin_memcpy(got[0][p], &v, sizeof(V));
          }
          DTYPE sum[1][kPacks][kPackElems];
          reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(got[0], sum[0]);
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int64_t c = int64_t{lane + p * kLanes} * int64_t{sizeof(V)};
            W v;
            __builtin_memcpy(&v, sum[0][p], sizeof(V));
            *(__attribute__((address_space(1))) W*)(mine + k * row_bytes + c) =
                v;
          }
        }
        sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
        for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
             chunk += gridDim.x, ++k) {
          const int lo = chunk * kChunkN;
          const int end_w = min(share_w, lo + kChunkN);
          DTYPE out[1][kPacks][kPackElems];
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int64_t c = int64_t{lane + p * kLanes} * int64_t{sizeof(V)};
            const W v = *(const __attribute__((address_space(1)))
                          W*)(theirs_next + k * row_bytes + c);
            __builtin_memcpy(out[0][p], &v, sizeof(V));
          }
          store<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
              out, output_ptr, w, slice, output_stride_m, output_stride_n,
              WORLD, input_size_m, input_size_n, 1, end_w, 0, lo, 1);
        }
        continue;
      }
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += gridDim.x, ++k) {
        const int lo = chunk * kChunkN;
        const int end_me = min(share_me, lo + kChunkN);
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        DTYPE got[1][kPacks][kPackElems];
        recv<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
             Layout::run>(protocol_buffers, w, 1, read_me, k, got);
        DTYPE sum[1][kPacks][kPackElems];
        reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(got[0], sum[0]);
        send<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
             Layout::run>(sum, protocol_buffers, w, 1, 1, max(end_me - lo, 0),
                          k);
      }
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += gridDim.x, ++k) {
        const int lo = chunk * kChunkN;
        const int end_w = min(share_w, lo + kChunkN);
        const int read_w = max(end_w - lo, kPackElems);
        DTYPE out[1][kPacks][kPackElems];
        recv<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
             Layout::run>(protocol_buffers, w, 1, read_w, k, out);
        store<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
            out, output_ptr, w, slice, output_stride_m, output_stride_n, WORLD,
            input_size_m, input_size_n, 1, end_w, 0, lo, 1);
      }
    }
  }
}

template <AllReduceAlgorithm ALGORITHM, Protocol PROTOCOL, bool QUANTIZE_INT4,
          typename DTYPE, int WORLD, int TILE_M, int TILE_N, int BLOCK_X,
          int BLOCK_Y, int WAVE_SIZE, int PACK_BYTES, int WAVES_PER_EU,
          bool CONTIGUOUS, bool TAIL>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y, WAVES_PER_EU)
    all_reduce(const DTYPE* __restrict__ input_ptr, int64_t input_stride_m,
               int64_t input_stride_n, int input_size_m, int input_size_n,
               DTYPE* __restrict__ output_ptr, int64_t output_stride_m,
               int64_t output_stride_n, int output_size_m, int output_size_n,
               const ProtocolBuffers protocol_buffers) {
  if constexpr (ALGORITHM == AllReduceAlgorithm::one_shot)
    all_reduce_one_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                        TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, protocol_buffers);
  else if constexpr (ALGORITHM == AllReduceAlgorithm::two_shot)
    all_reduce_two_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                        TAIL>(input_ptr, input_stride_m, input_stride_n,
                              input_size_m, input_size_n, output_ptr,
                              output_stride_m, output_stride_n,
                              protocol_buffers, protocol_buffers.rank);
}

}  // namespace hip_custom_communicator
