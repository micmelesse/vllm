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
                                 ProtocolBuffers& protocol_buffers) {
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
  const int grid = static_cast<int>(gridDim.x);
  // A phase at a time (ProtocolBuffers' tiles_a_phase): each of its tiles to
  // every rank, a sync, then every rank's copy of each, summed.
  const int per_phase = protocol_buffers.tiles_a_phase;
  for (int first = blockIdx.x; first < tiles; first += per_phase * grid) {
    for (int t = first, k = 0; k < per_phase && t < tiles; t += grid, ++k) {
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
                           int64_t{offs_m} * input_size_n + offs_n, k);
      } else {
        send<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
             Layout::tile>(mine, protocol_buffers, 0, WORLD, clip_m, lines_n,
                           int64_t{offs_m} * input_size_n + offs_n, k);
      }
    }
    sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
    for (int t = first, k = 0; k < per_phase && t < tiles; t += grid, ++k) {
      const int offs_m = t / tiles_n * TILE_M, offs_n = t % tiles_n * kTileN;
      const int clip_m = min(TILE_M, input_size_m - offs_m);
      const int clip_n =
          kWhole ? input_size_n : min(input_size_n, offs_n + kTileN);

      DTYPE copies[WORLD][kRows][kPacks][kPackElems];
      recv<WORLD, TILE_M, BLOCK_X, BLOCK_Y, WAVE_SIZE, QUANTIZE_INT4, PROTOCOL,
           Layout::tile>(protocol_buffers, 0, clip_m,
                         min(kTileN, input_size_n - offs_n),
                         int64_t{offs_m} * input_size_n + offs_n, k, copies);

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
          int PACK_BYTES, bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
DINLINE void all_reduce_two_shot(const DTYPE* input_ptr, int64_t input_stride_m,
                                 int64_t input_stride_n, int input_size_m,
                                 int input_size_n, DTYPE* output_ptr,
                                 int64_t output_stride_m,
                                 int64_t output_stride_n,
                                 ProtocolBuffers& protocol_buffers, int rank) {
  static_assert(
      PROTOCOL == Protocol::simple_push || PROTOCOL == Protocol::simple_pull,
      "the two-shot is simple_push or simple_pull");
  const int grid = static_cast<int>(gridDim.x);
  // Two phases, each a sync: the reduce-scatter (slice w's chunks to rank w,
  // this rank's chunks from every rank, summed) and the all-gather (the sums
  // to every rank, slice w's chunks from rank w). Each lane group talks to
  // one peer, w; a block's k-th chunk is k in every phase, and its place in
  // the tensor slice w's (or this rank's) start and its offset. ZERO_COPY: the
  // reduce-scatter's chunks are the input's, read by each peer where they are
  // (the input is written before the launch, so the first sync says they are
  // there; the second, before the all-gather, that every peer has read them).
  // The all-gather's sums are made in the kernel and sent as ever.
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
    for (int first = blockIdx.x; first < chunks; first += per_phase * grid) {
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += grid, ++k) {
        const int lo = chunk * kChunkN;
        const int end_w = min(share_w, lo + kChunkN);
        DTYPE part[1][kK][kPackElems] = {};
        if (end_w > lo)
          load<WORLD, WORLD, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
              input_ptr, w, slice, input_stride_m, input_stride_n, WORLD,
              input_size_m, input_size_n, input_size_m, end_w, part, 0, lo, 1);
        send<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
             Layout::group_run, TAIL, ZERO_COPY>(part, protocol_buffers, w, 1,
                                                 1, max(end_w - lo, 0),
                                                 int64_t{w} * slice + lo, k);
      }
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
      if constexpr (kInt4SumInRegisters<WORLD>) {
        // Each chunk summed by one lane group, every rank's part of it in each
        // thread (a group a thread, as in the reduce-scatter), summed in
        // registers, quantized once and sent to every rank: lane group q takes
        // the phase's chunks q, q + WORLD, ..., so no shared memory is needed
        // and a sum is quantized once, not once a lane group.
        const int q = static_cast<int>(threadIdx.x) / kLanes;
        for (int k0 = 0; k0 < per_phase; k0 += WORLD) {
          const int k = k0 + q, chunk = first + k * grid;
          if (k >= per_phase || chunk >= chunks) continue;
          const int lo = chunk * kChunkN;
          const int end_me = min(share_me, lo + kChunkN);
          // A recv reads at least a group, past the end when the share is
          // empty here: those values go nowhere.
          const int read_me = max(end_me - lo, kInt4Group);
          uint32_t got[WORLD][1][kK][2];
#pragma unroll
          for (int i = 0; i < WORLD; ++i)
            recv<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
                 Layout::group_run, TAIL, ZERO_COPY>(
                protocol_buffers, (rank + i) % WORLD, 1, read_me,
                int64_t{rank} * slice + lo, k,
                reinterpret_cast<uint32_t (&)[1][1][kK][2]>(got[i]));
          float sum[1][kK][kPackElems];
          dequantize<DTYPE>(got, sum);
          uint32_t payload[1][kK][2];
          quantize(sum, payload);
#pragma unroll
          for (int i = 0; i < WORLD; ++i)
            send<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
                 Layout::group_run, TAIL>(
                payload, protocol_buffers, (rank + i) % WORLD, 1, 1,
                max(end_me - lo, 0), int64_t{rank} * slice + lo, k);
        }
      } else {
        for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
             chunk += grid, ++k) {
          const int lo = chunk * kChunkN;
          const int end_me = min(share_me, lo + kChunkN);
          // A recv reads at least a group, past the end when the share is
          // empty here: those values go nowhere.
          const int read_me = max(end_me - lo, kInt4Group);
          uint32_t got[1][1][kK][2];
          recv<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
               Layout::group_run, TAIL, ZERO_COPY>(
              protocol_buffers, w, 1, read_me, int64_t{rank} * slice + lo, k,
              got);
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
                                        max(end_me - lo, 0),
                                        int64_t{rank} * slice + lo, k);
        }
      }
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += grid, ++k) {
        const int lo = chunk * kChunkN;
        const int end_w = min(share_w, lo + kChunkN);
        const int read_w = max(end_w - lo, kInt4Group);
        uint32_t words[1][1][kK][2];
        recv<WORLD, WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, true, PROTOCOL,
             Layout::group_run, TAIL>(protocol_buffers, w, 1, read_w,
                                      int64_t{w} * slice + lo, k, words);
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
    // The reduce-scatter's chunks: the inbox's run, or with ZERO_COPY the
    // input's own layout, where the peers read them.
    constexpr Layout kScattered = ZERO_COPY ? kTensor : Layout::run;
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
    for (int first = blockIdx.x; first < chunks; first += per_phase * grid) {
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += grid, ++k) {
        const int lo = chunk * kChunkN;
        const int end_w = min(share_w, lo + kChunkN);
        DTYPE part[1][kPacks][kPackElems] = {};
        if (end_w > lo)
          load<WORLD, 1, BLOCK_X, WAVE_SIZE, false, kTensor, TAIL>(
              input_ptr, w, slice, input_stride_m, input_stride_n, WORLD,
              input_size_m, input_size_n, input_size_m, end_w, part, 0, lo, 1);
        send<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL, kScattered,
             false, ZERO_COPY>(part, protocol_buffers, w, 1, 1,
                               max(end_w - lo, 0), int64_t{w} * slice + lo, k);
      }
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL, ZERO_COPY>(
          protocol_buffers);
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += grid, ++k) {
        const int lo = chunk * kChunkN;
        const int end_me = min(share_me, lo + kChunkN);
        // A recv reads at least a pack, past the end when the share is empty
        // here: those values go nowhere.
        const int read_me = max(end_me - lo, kPackElems);
        DTYPE got[1][kPacks][kPackElems];
        recv<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL, kScattered,
             false, ZERO_COPY>(protocol_buffers, w, 1, read_me,
                               int64_t{rank} * slice + lo, k, got);
        DTYPE sum[1][kPacks][kPackElems];
        reduce<WORLD, BLOCK_X, WAVE_SIZE, ReduceAxis::m_all>(got[0], sum[0]);
        // The same sum from every lane group, to every rank (BROADCAST).
        send<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
             Layout::run, false, false, true>(sum, protocol_buffers, w, 1, 1,
                                              max(end_me - lo, 0),
                                              int64_t{rank} * slice + lo, k);
      }
      sync<WORLD, BLOCK_X, BLOCK_Y, WAVE_SIZE, PROTOCOL>(protocol_buffers);
      for (int chunk = first, k = 0; k < per_phase && chunk < chunks;
           chunk += grid, ++k) {
        const int lo = chunk * kChunkN;
        const int end_w = min(share_w, lo + kChunkN);
        const int read_w = max(end_w - lo, kPackElems);
        DTYPE out[1][kPacks][kPackElems];
        recv<WORLD, 1, BLOCK_X, BLOCK_Y, WAVE_SIZE, false, PROTOCOL,
             Layout::run, false, false, true>(protocol_buffers, w, 1, read_w,
                                              int64_t{w} * slice + lo, k, out);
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
          bool CONTIGUOUS, bool TAIL, bool ZERO_COPY>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y, WAVES_PER_EU)
    all_reduce(const DTYPE* __restrict__ input_ptr, int64_t input_stride_m,
               int64_t input_stride_n, int input_size_m, int input_size_n,
               DTYPE* __restrict__ output_ptr, int64_t output_stride_m,
               int64_t output_stride_n, int output_size_m, int output_size_n,
               ProtocolBuffers protocol_buffers) {
  // ZERO_COPY: the launch's input is registered (ProtocolBuffers' inputs), the
  // two-shot's reduce-scatter's source; a one-shot would need a sync before it
  // returns, so it has none yet.
  static_assert(!ZERO_COPY || ALGORITHM == AllReduceAlgorithm::two_shot,
                "zero-copy is the two-shot's");
  if constexpr (ALGORITHM == AllReduceAlgorithm::one_shot)
    all_reduce_one_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                        TAIL>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, protocol_buffers);
  else if constexpr (ALGORITHM == AllReduceAlgorithm::two_shot)
    all_reduce_two_shot<PROTOCOL, QUANTIZE_INT4, DTYPE, WORLD, TILE_M, TILE_N,
                        BLOCK_X, BLOCK_Y, WAVE_SIZE, PACK_BYTES, CONTIGUOUS,
                        TAIL, ZERO_COPY>(
        input_ptr, input_stride_m, input_stride_n, input_size_m, input_size_n,
        output_ptr, output_stride_m, output_stride_n, protocol_buffers,
        protocol_buffers.rank);
}

}  // namespace hip_custom_communicator
