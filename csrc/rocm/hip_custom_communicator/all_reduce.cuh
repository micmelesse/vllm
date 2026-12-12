#pragma once

// Host side of the all-reduce: checks the call, then launches its kernel.

#include "../ops.h"
#include "types.cuh"
#include "common.h"
#include "constants.cuh"
#include "kernels/all_reduce.cuh"

namespace hip_custom_communicator::all_reduce {

using namespace types;
using namespace constants;

// The all-reduce on simple_push: its algorithm, quantization and knobs. A
// block is threads_per_block threads in one row, a tile threads_per_block by
// bytes_per_thread; the grid is blocks_per_grid blocks, each a region of the
// Simple inbox; a phase carries chunk_size bytes to a peer (REGIONS).
ErrorCode all_reduce_simple_push(
    int64_t state, torch::Tensor& input, torch::Tensor& output,
    const std::string& algorithm_name, const std::string& quantization_name,
    int64_t bytes_per_thread, int64_t threads_per_block, int64_t chunk_size,
    int64_t waves_per_eu, int64_t blocks_per_grid) {
  constexpr Protocol protocol = Protocol::simple_push;
  if (state == 0) return common::error_code(Error::not_open);
  CommsState& s = *reinterpret_cast<CommsState*>(state);
  if (!input.is_cuda() || !output.is_cuda())
    return common::error_code(Error::not_on_device);

  if (input.dim() != 2 || input.size(0) < 1 || input.size(1) < 1 ||
      output.sizes() != input.sizes())
    return common::error_code(Error::shape_mismatch);
  if (output.scalar_type() != input.scalar_type())
    return common::error_code(Error::dtype_mismatch);
  for (const int64_t v : {bytes_per_thread, threads_per_block, chunk_size,
                          waves_per_eu, blocks_per_grid})
    if (v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max())
      return common::error_code(Error::field_out_of_range);
  const void* input_ptr = input.data_ptr();
  const int64_t input_stride_m = input.stride(0),
                input_stride_n = input.stride(1);
  const int64_t input_size_m = input.size(0), input_size_n = input.size(1);
  void* output_ptr = output.data_ptr();
  const int64_t output_stride_m = output.stride(0),
                output_stride_n = output.stride(1);
  const int64_t output_size_m = output.size(0), output_size_n = output.size(1);
  const at::ScalarType dtype = input.scalar_type();
  const int64_t e = input.element_size();

  const int64_t m = input_size_m, n = input_size_n;
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  kernels::all_reduce::Algorithm algorithm;
  if (algorithm_name == "one_shot")
    algorithm = kernels::all_reduce::Algorithm::one_shot;
  else if (algorithm_name == "two_shot")
    algorithm = kernels::all_reduce::Algorithm::two_shot;
  else
    return common::error_code(Error::no_such_kernel);
  if (quantization_name != "exact" && quantization_name != "int4")
    return common::error_code(Error::no_such_quantization);
  const bool int4_config = quantization_name == "int4";

  // The block, one row of threads_per_block threads, whole waves; the tile,
  // threads_per_block by bytes_per_thread (tile_n elements); the grid,
  // blocks_per_grid blocks. Packs are kPackBytes.
  const int64_t pack_bytes = kPackBytes;
  if (blocks_per_grid < 1 || blocks_per_grid > s.symmetric.max_blocks)
    return common::error_code(Error::launch_out_of_range);
  if (bytes_per_thread < 1 || threads_per_block < 1)
    return common::error_code(Error::field_not_positive);
  if (threads_per_block % s.device.wave_size != 0 ||
      threads_per_block * bytes_per_thread % e != 0)
    return common::error_code(Error::not_built);
  const int64_t grid_x = blocks_per_grid;
  const int64_t block_x = threads_per_block;
  const int64_t tile_n = threads_per_block * bytes_per_thread / e;
  const dim3 grid(static_cast<unsigned>(grid_x));
  const dim3 block(static_cast<unsigned>(block_x));

  if (std::find(kDtypes.begin(), kDtypes.end(), dtype) == kDtypes.end())
    return common::error_code(Error::dtype_not_built);
  if (n * e % pack_bytes != 0) return common::error_code(Error::row_not_packs);

  if (input_stride_n != 1 || output_stride_n != 1)
    return common::error_code(Error::inner_stride_not_one);
  if (input_stride_m * e % pack_bytes != 0 ||
      output_stride_m * e % pack_bytes != 0)
    return common::error_code(Error::row_stride_not_packs);

  if (m > 0 && n > 0) {
    const char* input_first = static_cast<const char*>(input_ptr);
    const char* output_first = static_cast<const char*>(output_ptr);
    const char* input_last =
        input_first +
        ((m - 1) * input_stride_m + (n - 1) * input_stride_n + 1) * e;
    const char* output_last =
        output_first +
        ((m - 1) * output_stride_m + (n - 1) * output_stride_n + 1) * e;
    if (input_first < output_last && output_first < input_last)
      return common::error_code(Error::inputs_overlap_outputs);
  }

  const bool quantize_int4 = int4_config;

  const int shared_memory_bytes = 0;

  const bool two_shot = algorithm == kernels::all_reduce::Algorithm::two_shot;
  const bool contiguous = two_shot && input_stride_m == n * input_stride_n &&
                          output_stride_m == n * output_stride_n;
  const bool tail = quantize_int4 &&
                    (two_shot ? m * n % kInt4Group != 0 : n % kInt4Group != 0);

  // The message a block sends a round, in elements: the two-shot's tile
  // (exact, the tile; INT4, a group a lane), the one-shot's tile row.
  const int64_t elems = pack_bytes / e;
  const int64_t row_elems =
      two_shot ? (quantize_int4 ? block_x / s.world * kInt4Group
                                : (tile_n + elems - 1) / elems * elems)
               : (tile_n + elems * block_x - 1) / (elems * block_x) * elems *
                     block_x;
  // A row of the inbox: the two-shot's no longer than its share. A phase is
  // as many of a block's tiles as a chunk has rows (REGIONS).
  int64_t layout_row_elems = row_elems;
  if (two_shot) {
    const int64_t unit = quantize_int4 ? kInt4Group : elems;
    const int64_t total = m * n;
    const int64_t units = (total + unit - 1) / unit;
    const int64_t slice = (units + s.world - 1) / s.world * unit;
    layout_row_elems = std::min(row_elems, slice);
  }
  // simple_push copies its input into the inbox, captured or not.
  const InputsBuffer inputs_buffer = common::empty_inputs_buffer();
  const std::optional<ProtocolBuffers> protocol_buffers =
      common::layout_protocol_buffers(s, protocol, grid_x, layout_row_elems, e,
                                      pack_bytes, quantize_int4, chunk_size);
  if (!protocol_buffers) return common::error_code(Error::unfenced_too_small);
  void* kernel = nullptr;

  for (const auto& i : kAllReduceSimplePushInstances)
    if (i.algorithm == algorithm &&
        i.quantization ==
            (int4_config ? Quantization::int4 : Quantization::exact) &&
        i.bytes_per_thread == bytes_per_thread &&
        i.threads_per_block == threads_per_block &&
        i.waves_per_eu == waves_per_eu && i.world == s.world &&
        i.wave_size == s.device.wave_size && i.dtype == dtype &&
        i.contiguous == contiguous && i.tail == tail)
      kernel = i.kernel;
  if (kernel == nullptr) return common::error_code(Error::not_built);

  hipFuncAttributes attributes;
  if (hipFuncGetAttributes(&attributes, kernel) != hipSuccess)
    return common::error_code(Error::hip_failed);
  const int64_t threads = block_x;
  if (threads > attributes.maxThreadsPerBlock)
    return common::error_code(Error::block_too_large);
  if (static_cast<int64_t>(attributes.sharedSizeBytes) + shared_memory_bytes >
      s.device.lds_bytes)
    return common::error_code(Error::lds_too_large);
  if (static_cast<int64_t>(attributes.localSizeBytes) > s.device.scratch_a_lane)
    return common::error_code(Error::scratch_too_large);

  int blocks_a_cu = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_a_cu, kernel, static_cast<int>(threads),
          shared_memory_bytes) != hipSuccess)
    return common::error_code(Error::hip_failed);
  if (grid_x > blocks_a_cu * s.device.compute_units)
    return common::error_code(Error::grid_not_resident);

  // The kernel's last argument: the launch's rows a chunk.
  const int64_t chunk_or_range = common::chunk_size_m(*protocol_buffers);
  const auto launch = [&]<typename T, typename W>() {
    const auto typed = reinterpret_cast<AllReduceKernel<T, W>>(kernel);
    typed<<<grid, block, shared_memory_bytes, stream>>>(
        static_cast<const T*>(input_ptr), input_stride_m, input_stride_n,
        static_cast<int>(input_size_m), static_cast<int>(input_size_n),
        static_cast<T*>(output_ptr), output_stride_m, output_stride_n,
        static_cast<int>(output_size_m), static_cast<int>(output_size_n),
        *protocol_buffers, inputs_buffer, static_cast<int>(chunk_or_range));
  };
  if (dtype == at::ScalarType::BFloat16)
    launch.template operator()<c10::BFloat16, c10::BFloat16>();
  else
    launch.template operator()<c10::Half, c10::Half>();

  if (hipGetLastError() != hipSuccess)
    return common::error_code(Error::hip_failed);
  return std::nullopt;
}

// The all-reduce on simple_pull: simple_push's knobs; a captured exact
// two-shot reads its peers' registered inputs where they are (zero-copy).
ErrorCode all_reduce_simple_pull(
    int64_t state, torch::Tensor& input, torch::Tensor& output,
    const std::string& algorithm_name, const std::string& quantization_name,
    int64_t bytes_per_thread, int64_t threads_per_block, int64_t chunk_size,
    int64_t waves_per_eu, int64_t blocks_per_grid) {
  constexpr Protocol protocol = Protocol::simple_pull;
  if (state == 0) return common::error_code(Error::not_open);
  CommsState& s = *reinterpret_cast<CommsState*>(state);
  if (!input.is_cuda() || !output.is_cuda())
    return common::error_code(Error::not_on_device);

  if (input.dim() != 2 || input.size(0) < 1 || input.size(1) < 1 ||
      output.sizes() != input.sizes())
    return common::error_code(Error::shape_mismatch);
  if (output.scalar_type() != input.scalar_type())
    return common::error_code(Error::dtype_mismatch);
  for (const int64_t v : {bytes_per_thread, threads_per_block, chunk_size,
                          waves_per_eu, blocks_per_grid})
    if (v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max())
      return common::error_code(Error::field_out_of_range);
  const void* input_ptr = input.data_ptr();
  const int64_t input_stride_m = input.stride(0),
                input_stride_n = input.stride(1);
  const int64_t input_size_m = input.size(0), input_size_n = input.size(1);
  void* output_ptr = output.data_ptr();
  const int64_t output_stride_m = output.stride(0),
                output_stride_n = output.stride(1);
  const int64_t output_size_m = output.size(0), output_size_n = output.size(1);
  const at::ScalarType dtype = input.scalar_type();
  const int64_t e = input.element_size();

  const int64_t m = input_size_m, n = input_size_n;
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  kernels::all_reduce::Algorithm algorithm;
  if (algorithm_name == "one_shot")
    algorithm = kernels::all_reduce::Algorithm::one_shot;
  else if (algorithm_name == "two_shot")
    algorithm = kernels::all_reduce::Algorithm::two_shot;
  else
    return common::error_code(Error::no_such_kernel);
  if (quantization_name != "exact" && quantization_name != "int4")
    return common::error_code(Error::no_such_quantization);
  const bool int4_config = quantization_name == "int4";

  // The block, one row of threads_per_block threads, whole waves; the tile,
  // threads_per_block by bytes_per_thread (tile_n elements); the grid,
  // blocks_per_grid blocks. Packs are kPackBytes.
  const int64_t pack_bytes = kPackBytes;
  if (blocks_per_grid < 1 || blocks_per_grid > s.symmetric.max_blocks)
    return common::error_code(Error::launch_out_of_range);
  if (bytes_per_thread < 1 || threads_per_block < 1)
    return common::error_code(Error::field_not_positive);
  if (threads_per_block % s.device.wave_size != 0 ||
      threads_per_block * bytes_per_thread % e != 0)
    return common::error_code(Error::not_built);
  const int64_t grid_x = blocks_per_grid;
  const int64_t block_x = threads_per_block;
  const int64_t tile_n = threads_per_block * bytes_per_thread / e;
  const dim3 grid(static_cast<unsigned>(grid_x));
  const dim3 block(static_cast<unsigned>(block_x));

  if (std::find(kDtypes.begin(), kDtypes.end(), dtype) == kDtypes.end())
    return common::error_code(Error::dtype_not_built);
  if (n * e % pack_bytes != 0) return common::error_code(Error::row_not_packs);

  if (input_stride_n != 1 || output_stride_n != 1)
    return common::error_code(Error::inner_stride_not_one);
  if (input_stride_m * e % pack_bytes != 0 ||
      output_stride_m * e % pack_bytes != 0)
    return common::error_code(Error::row_stride_not_packs);

  if (m > 0 && n > 0) {
    const char* input_first = static_cast<const char*>(input_ptr);
    const char* output_first = static_cast<const char*>(output_ptr);
    const char* input_last =
        input_first +
        ((m - 1) * input_stride_m + (n - 1) * input_stride_n + 1) * e;
    const char* output_last =
        output_first +
        ((m - 1) * output_stride_m + (n - 1) * output_stride_n + 1) * e;
    if (input_first < output_last && output_first < input_last)
      return common::error_code(Error::inputs_overlap_outputs);
  }

  const bool quantize_int4 = int4_config;

  const int shared_memory_bytes = 0;

  const bool two_shot = algorithm == kernels::all_reduce::Algorithm::two_shot;
  const bool contiguous = two_shot && input_stride_m == n * input_stride_n &&
                          output_stride_m == n * output_stride_n;
  const bool tail = quantize_int4 &&
                    (two_shot ? m * n % kInt4Group != 0 : n % kInt4Group != 0);

  // The message a block sends a round, in elements: the two-shot's tile
  // (exact, the tile; INT4, a group a lane), the one-shot's tile row.
  const int64_t elems = pack_bytes / e;
  const int64_t row_elems =
      two_shot ? (quantize_int4 ? block_x / s.world * kInt4Group
                                : (tile_n + elems - 1) / elems * elems)
               : (tile_n + elems * block_x - 1) / (elems * block_x) * elems *
                     block_x;
  // A row of the inbox: the two-shot's no longer than its share. A phase is
  // as many of a block's tiles as a chunk has rows (REGIONS).
  int64_t layout_row_elems = row_elems;
  if (two_shot) {
    const int64_t unit = quantize_int4 ? kInt4Group : elems;
    const int64_t total = m * n;
    const int64_t units = (total + unit - 1) / unit;
    const int64_t slice = (units + s.world - 1) / s.world * unit;
    layout_row_elems = std::min(row_elems, slice);
  }
  // A captured exact two-shot is zero-copy, its build's ZERO_COPY
  // twin: its input takes the next slot of the input tables (InputTables),
  // which the launch reads and register_graph fills after the capture, and the
  // peers read it there. An eager call has no registered input, so it copies
  // it into the inbox.
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &capture) != hipSuccess)
    return common::error_code(Error::hip_failed);
  const bool zero_copy =
      capture == hipStreamCaptureStatusActive && two_shot && !quantize_int4;
  InputTables& tables = s.input_tables;
  const int64_t slot = zero_copy ? common::free_slot(tables) : -1;
  if (zero_copy && slot < 0) return common::error_code(Error::tables_full);
  const InputsBuffer inputs_buffer =
      zero_copy ? common::registered_inputs_buffer(
                      s, tables.device + slot * s.world, input_stride_m,
                      input_stride_n, input_size_m, input_size_n)
                : common::empty_inputs_buffer();
  const std::optional<ProtocolBuffers> protocol_buffers =
      common::layout_protocol_buffers(s, protocol, grid_x, layout_row_elems, e,
                                      pack_bytes, quantize_int4, chunk_size);
  if (!protocol_buffers) return common::error_code(Error::unfenced_too_small);
  void* kernel = nullptr;

  for (const auto& i : kAllReduceSimplePullInstances)
    if (i.algorithm == algorithm &&
        i.quantization ==
            (int4_config ? Quantization::int4 : Quantization::exact) &&
        i.bytes_per_thread == bytes_per_thread &&
        i.threads_per_block == threads_per_block &&
        i.waves_per_eu == waves_per_eu && i.world == s.world &&
        i.wave_size == s.device.wave_size && i.dtype == dtype &&
        i.contiguous == contiguous && i.tail == tail &&
        i.zero_copy == zero_copy)
      kernel = i.kernel;
  if (kernel == nullptr) return common::error_code(Error::not_built);

  hipFuncAttributes attributes;
  if (hipFuncGetAttributes(&attributes, kernel) != hipSuccess)
    return common::error_code(Error::hip_failed);
  const int64_t threads = block_x;
  if (threads > attributes.maxThreadsPerBlock)
    return common::error_code(Error::block_too_large);
  if (static_cast<int64_t>(attributes.sharedSizeBytes) + shared_memory_bytes >
      s.device.lds_bytes)
    return common::error_code(Error::lds_too_large);
  if (static_cast<int64_t>(attributes.localSizeBytes) > s.device.scratch_a_lane)
    return common::error_code(Error::scratch_too_large);

  int blocks_a_cu = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_a_cu, kernel, static_cast<int>(threads),
          shared_memory_bytes) != hipSuccess)
    return common::error_code(Error::hip_failed);
  if (grid_x > blocks_a_cu * s.device.compute_units)
    return common::error_code(Error::grid_not_resident);

  // The slot is the launch's from here: every rank records every zero-copy
  // launch it captures, in order (InputTables).
  if (zero_copy) {
    common::take_slot(tables, input_ptr);
  }
  // The kernel's last argument: the launch's rows a chunk.
  const int64_t chunk_or_range = common::chunk_size_m(*protocol_buffers);
  const auto launch = [&]<typename T, typename W>() {
    const auto typed = reinterpret_cast<AllReduceKernel<T, W>>(kernel);
    typed<<<grid, block, shared_memory_bytes, stream>>>(
        static_cast<const T*>(input_ptr), input_stride_m, input_stride_n,
        static_cast<int>(input_size_m), static_cast<int>(input_size_n),
        static_cast<T*>(output_ptr), output_stride_m, output_stride_n,
        static_cast<int>(output_size_m), static_cast<int>(output_size_n),
        *protocol_buffers, inputs_buffer, static_cast<int>(chunk_or_range));
  };
  if (dtype == at::ScalarType::BFloat16)
    launch.template operator()<c10::BFloat16, c10::BFloat16>();
  else
    launch.template operator()<c10::Half, c10::Half>();

  if (hipGetLastError() != hipSuccess)
    return common::error_code(Error::hip_failed);
  return std::nullopt;
}

// The all-reduce's Lamport case: its algorithm and its knobs, the bytes a
// thread moves of a part and the compiler's waves an EU. Its launch is
// derived: a block is a wave a peer (64 by world threads), and the grid
// covers the tensor with a part a peer a block, at most a block an inbox row
// and as many blocks as are resident (a block waits on its peers, so every
// one of them runs at once); past that, each block takes ranges b, b + grid,
// ... (kernels/all_reduce.cuh). 16-byte packs; its quantization is exact
// (builds.py builds no INT4 Lamport yet, so an INT4 one is not built).
ErrorCode all_reduce_lamport(int64_t state, torch::Tensor& input,
                             torch::Tensor& output,
                             const std::string& algorithm_name,
                             const std::string& quantization_name,
                             int64_t bytes_per_thread, int64_t waves_per_eu,
                             int64_t blocks_per_grid) {
  if (state == 0) return common::error_code(Error::not_open);
  CommsState& s = *reinterpret_cast<CommsState*>(state);
  if (!input.is_cuda() || !output.is_cuda())
    return common::error_code(Error::not_on_device);
  if (input.dim() != 2 || input.size(0) < 1 || input.size(1) < 1 ||
      output.sizes() != input.sizes())
    return common::error_code(Error::shape_mismatch);
  if (output.scalar_type() != input.scalar_type())
    return common::error_code(Error::dtype_mismatch);
  kernels::all_reduce::Algorithm algorithm;
  if (algorithm_name == "one_shot")
    algorithm = kernels::all_reduce::Algorithm::one_shot;
  else if (algorithm_name == "two_shot")
    algorithm = kernels::all_reduce::Algorithm::two_shot;
  else
    return common::error_code(Error::no_such_kernel);
  if (quantization_name != "exact" && quantization_name != "int4")
    return common::error_code(Error::no_such_quantization);
  const Quantization quantization =
      quantization_name == "int4" ? Quantization::int4 : Quantization::exact;
  const bool two_shot = algorithm == kernels::all_reduce::Algorithm::two_shot;
  const at::ScalarType dtype = input.scalar_type();
  if (std::find(kDtypes.begin(), kDtypes.end(), dtype) == kDtypes.end())
    return common::error_code(Error::dtype_not_built);
  const int64_t e = input.element_size();
  const int64_t m = input.size(0), n = input.size(1);
  if (n * e % kPackBytes != 0) return common::error_code(Error::row_not_packs);
  if (input.stride(1) != 1 || output.stride(1) != 1)
    return common::error_code(Error::inner_stride_not_one);
  if (input.stride(0) * e % kPackBytes != 0 ||
      output.stride(0) * e % kPackBytes != 0)
    return common::error_code(Error::row_stride_not_packs);
  {
    const char* input_first = static_cast<const char*>(input.data_ptr());
    const char* output_first = static_cast<const char*>(output.data_ptr());
    const char* input_last = input_first + ((m - 1) * input.stride(0) + n) * e;
    const char* output_last =
        output_first + ((m - 1) * output.stride(0) + n) * e;
    if (input_first < output_last && output_first < input_last)
      return common::error_code(Error::inputs_overlap_outputs);
  }

  // A thread moves whole packs; past an inbox row a part would not fit.
  if (bytes_per_thread < kPackBytes || bytes_per_thread % kPackBytes != 0 ||
      s.device.wave_size * bytes_per_thread > s.symmetric.unfenced_slot_bytes)
    return common::error_code(Error::not_built);
  // The grid, blocks_per_grid blocks: a block covers a range (a part a peer)
  // a step and takes ranges b, b + grid, ...; one with none idles. A block
  // holds an inbox row: no more blocks than rows.
  if (blocks_per_grid < 1) return common::error_code(Error::not_built);
  const int64_t grid_x = blocks_per_grid;
  if (grid_x > s.symmetric.lamport_blocks)
    return common::error_code(Error::unfenced_too_small);
  const bool contiguous =
      two_shot && input.stride(0) == n && output.stride(0) == n;

  void* kernel = nullptr;
  for (const auto& i : kAllReduceLamportInstances)
    if (i.algorithm == algorithm && i.quantization == quantization &&
        i.bytes_per_thread == bytes_per_thread &&
        i.waves_per_eu == waves_per_eu && i.world == s.world &&
        i.wave_size == s.device.wave_size && i.dtype == dtype &&
        i.contiguous == contiguous)
      kernel = i.kernel;
  if (kernel == nullptr) return common::error_code(Error::not_built);

  const int64_t threads = s.device.wave_size * s.world;
  hipFuncAttributes attributes;
  if (hipFuncGetAttributes(&attributes, kernel) != hipSuccess)
    return common::error_code(Error::hip_failed);
  if (threads > attributes.maxThreadsPerBlock)
    return common::error_code(Error::block_too_large);
  if (static_cast<int64_t>(attributes.sharedSizeBytes) > s.device.lds_bytes)
    return common::error_code(Error::lds_too_large);
  if (static_cast<int64_t>(attributes.localSizeBytes) > s.device.scratch_a_lane)
    return common::error_code(Error::scratch_too_large);
  int blocks_a_cu = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_a_cu, kernel, static_cast<int>(threads), 0) != hipSuccess)
    return common::error_code(Error::hip_failed);
  // A block waits on its peers' blocks: every block is resident at once.
  if (grid_x > blocks_a_cu * s.device.compute_units)
    return common::error_code(Error::grid_not_resident);

  // Lamport's buffers: fixed rows, a row a block in each of kLamportBanks
  // banks, so a row keeps its place from launch to launch (the data is the
  // signal); each rank's inbox a slot a writer. A part fits a row and the
  // grid the rows (both checked above).
  const SymmetricMemory& memory = s.symmetric;
  const int64_t row = memory.unfenced_slot_bytes / e;
  ProtocolBuffers protocol_buffers;
  protocol_buffers.protocol = Protocol::lamport;
  LamportBuffers& lamport = protocol_buffers.lamport;
  lamport = LamportBuffers{};
  lamport.rank = s.rank;
  for (int r = 0; r < s.world; ++r)
    lamport.inbox.ptrs[r] = memory.lamport_inboxes[r];
  lamport.inbox.own = memory.lamport_inboxes[s.rank];
  lamport.inbox.stride_slot = kLamportBanks * memory.lamport_blocks * row;
  lamport.inbox.stride_m = row;
  lamport.inbox.stride_n = 1;
  lamport.inbox.size_slot = s.world;
  lamport.inbox.size_m =
      static_cast<int>(kLamportBanks * memory.lamport_blocks);
  lamport.inbox.size_n = static_cast<int>(row);
  lamport.steps = {s.steps + static_cast<int>(Protocol::lamport) *
                                 s.step_blocks * kStepWaves,
                   int64_t{kStepWaves}, int64_t{1},
                   static_cast<int>(s.step_blocks), kStepWaves};

  const dim3 grid(static_cast<unsigned>(grid_x));
  const dim3 block(static_cast<unsigned>(s.device.wave_size),
                   static_cast<unsigned>(s.world));
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto launch = [&]<typename T>() {
    const auto typed = reinterpret_cast<AllReduceKernel<T, T>>(kernel);
    typed<<<grid, block, 0, stream>>>(
        static_cast<const T*>(input.data_ptr()), input.stride(0),
        input.stride(1), static_cast<int>(m), static_cast<int>(n),
        static_cast<T*>(output.data_ptr()), output.stride(0), output.stride(1),
        static_cast<int>(m), static_cast<int>(n), protocol_buffers,
        common::empty_inputs_buffer(), 0);
  };
  if (dtype == at::ScalarType::BFloat16)
    launch.template operator()<c10::BFloat16>();
  else
    launch.template operator()<c10::Half>();
  if (hipGetLastError() != hipSuccess)
    return common::error_code(Error::hip_failed);
  return std::nullopt;
}

// The all-reduce's LL case: its algorithm (the one-shot), quantization and
// knobs. A block is rows_per_block rows of threads, each row a share of the
// peers (WORLD / rows each) and threads_per_block / rows_per_block threads
// that cover a tile, bytes_per_thread of it each. The grid is blocks_per_grid
// blocks (a block takes tiles b, b + grid, ...): a block an inbox row of
// LL's, every block resident.
ErrorCode all_reduce_ll(int64_t state, torch::Tensor& input,
                        torch::Tensor& output,
                        const std::string& algorithm_name,
                        const std::string& quantization_name,
                        int64_t bytes_per_thread, int64_t threads_per_block,
                        int64_t rows_per_block, int64_t waves_per_eu,
                        int64_t blocks_per_grid) {
  if (state == 0) return common::error_code(Error::not_open);
  CommsState& s = *reinterpret_cast<CommsState*>(state);
  if (!input.is_cuda() || !output.is_cuda())
    return common::error_code(Error::not_on_device);
  if (input.dim() != 2 || input.size(0) < 1 || input.size(1) < 1 ||
      output.sizes() != input.sizes())
    return common::error_code(Error::shape_mismatch);
  if (output.scalar_type() != input.scalar_type())
    return common::error_code(Error::dtype_mismatch);
  if (algorithm_name != "one_shot")
    return common::error_code(Error::no_such_kernel);
  if (quantization_name != "exact" && quantization_name != "int4")
    return common::error_code(Error::no_such_quantization);
  const bool int4 = quantization_name == "int4";
  const at::ScalarType dtype = input.scalar_type();
  if (std::find(kDtypes.begin(), kDtypes.end(), dtype) == kDtypes.end())
    return common::error_code(Error::dtype_not_built);
  const int64_t e = input.element_size();
  const int64_t m = input.size(0), n = input.size(1);
  if (n * e % kPackBytes != 0) return common::error_code(Error::row_not_packs);
  if (input.stride(1) != 1 || output.stride(1) != 1)
    return common::error_code(Error::inner_stride_not_one);
  if (input.stride(0) * e % kPackBytes != 0 ||
      output.stride(0) * e % kPackBytes != 0)
    return common::error_code(Error::row_stride_not_packs);
  {
    const char* input_first = static_cast<const char*>(input.data_ptr());
    const char* output_first = static_cast<const char*>(output.data_ptr());
    const char* input_last = input_first + ((m - 1) * input.stride(0) + n) * e;
    const char* output_last =
        output_first + ((m - 1) * output.stride(0) + n) * e;
    if (input_first < output_last && output_first < input_last)
      return common::error_code(Error::inputs_overlap_outputs);
  }

  // The block: rows of threads that share the peers evenly, each row whole
  // waves.
  if (rows_per_block < 1 || s.world % rows_per_block != 0)
    return common::error_code(Error::block_rows_do_not_divide_world);
  if (threads_per_block < 1 || threads_per_block % rows_per_block != 0 ||
      threads_per_block / rows_per_block % s.device.wave_size != 0 ||
      bytes_per_thread < 1 || blocks_per_grid < 1)
    return common::error_code(Error::not_built);
  const int64_t row_threads = threads_per_block / rows_per_block;
  if (row_threads * bytes_per_thread % e != 0)
    return common::error_code(Error::not_built);
  // The tile, a row's threads by bytes_per_thread: the kernel's step
  // (kernels/all_reduce.cuh). The grid, blocks_per_grid blocks, each taking
  // tiles b, b + grid, ...; one with none idles.
  const int64_t tile_n = row_threads * bytes_per_thread / e;
  const int64_t grid_x = blocks_per_grid;
  if (grid_x > s.symmetric.max_blocks)
    return common::error_code(Error::launch_out_of_range);
  const bool tail = int4 && n % kInt4Group != 0;

  void* kernel = nullptr;
  for (const auto& i : kAllReduceLlInstances)
    if (i.quantization == (int4 ? Quantization::int4 : Quantization::exact) &&
        i.bytes_per_thread == bytes_per_thread &&
        i.threads_per_block == threads_per_block &&
        i.rows_per_block == rows_per_block && i.waves_per_eu == waves_per_eu &&
        i.world == s.world && i.wave_size == s.device.wave_size &&
        i.dtype == dtype && i.tail == tail)
      kernel = i.kernel;
  if (kernel == nullptr) return common::error_code(Error::not_built);

  hipFuncAttributes attributes;
  if (hipFuncGetAttributes(&attributes, kernel) != hipSuccess)
    return common::error_code(Error::hip_failed);
  if (threads_per_block > attributes.maxThreadsPerBlock)
    return common::error_code(Error::block_too_large);
  if (static_cast<int64_t>(attributes.sharedSizeBytes) > s.device.lds_bytes)
    return common::error_code(Error::lds_too_large);
  if (static_cast<int64_t>(attributes.localSizeBytes) > s.device.scratch_a_lane)
    return common::error_code(Error::scratch_too_large);
  int blocks_a_cu = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_a_cu, kernel, static_cast<int>(threads_per_block), 0) !=
      hipSuccess)
    return common::error_code(Error::hip_failed);
  if (grid_x > blocks_a_cu * s.device.compute_units)
    return common::error_code(Error::grid_not_resident);

  // LL's buffers: fixed lines, a row a block in each bank (the arrival signal
  // is in the data); none when a tile's lines pass a row or the grid the rows.
  const std::optional<LlBuffers> ll =
      common::layout_ll_buffers(s, grid_x, tile_n, e, kPackBytes, int4);
  if (!ll) return common::error_code(Error::unfenced_too_small);
  ProtocolBuffers protocol_buffers;
  protocol_buffers.protocol = Protocol::ll;
  protocol_buffers.ll = *ll;

  const dim3 grid(static_cast<unsigned>(grid_x));
  const dim3 block(static_cast<unsigned>(row_threads),
                   static_cast<unsigned>(rows_per_block));
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  // The kernel's last argument: LL's rows a chunk, one.
  const auto launch = [&]<typename T>() {
    const auto typed = reinterpret_cast<AllReduceKernel<T, T>>(kernel);
    typed<<<grid, block, 0, stream>>>(
        static_cast<const T*>(input.data_ptr()), input.stride(0),
        input.stride(1), static_cast<int>(m), static_cast<int>(n),
        static_cast<T*>(output.data_ptr()), output.stride(0), output.stride(1),
        static_cast<int>(m), static_cast<int>(n), protocol_buffers,
        common::empty_inputs_buffer(), 1);
  };
  if (dtype == at::ScalarType::BFloat16)
    launch.template operator()<c10::BFloat16>();
  else
    launch.template operator()<c10::Half>();
  if (hipGetLastError() != hipSuccess)
    return common::error_code(Error::hip_failed);
  return std::nullopt;
}

}  // namespace hip_custom_communicator::all_reduce
