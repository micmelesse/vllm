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
// Simple inbox; a step is bytes_per_inbox_tile bytes of input (REGIONS: the
// inbox holds one a bank).
ErrorCode all_reduce_simple_push(
    int64_t state, torch::Tensor& input, torch::Tensor& output,
    const std::string& algorithm_name, const std::string& quantization_name,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t bytes_per_inbox_tile, int64_t waves_per_eu,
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
  for (const int64_t v : {bytes_per_thread, threads_per_block,
                          bytes_per_inbox_tile, waves_per_eu, blocks_per_grid})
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

  // The block, one row of threads_per_block threads, whole waves; a pass,
  // threads_per_block by bytes_per_thread; the grid, blocks_per_grid blocks.
  // Packs are kPackBytes.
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
  const bool tail = quantize_int4 && two_shot && m * n % kInt4Group != 0;

  // THE STEP (kernels/primitives/common.cuh, THE SPLIT): passes_per_inbox_tile
  // whole passes of the block. The inbox holds a step's part a bank
  // (REGIONS), a pass a row: the two-shot's a lane group's, no longer than
  // the call's part.
  const int64_t bytes_per_block = kernels::primitives::common::bytes_per_block(
      threads_per_block, bytes_per_thread);
  if (bytes_per_inbox_tile < bytes_per_block ||
      bytes_per_inbox_tile % bytes_per_block != 0)
    return common::error_code(Error::field_out_of_range);
  const int elems_per_unit =
      static_cast<int>(quantize_int4 ? kInt4Group : pack_bytes / e);
  const int parts = two_shot ? s.world : 1;
  const int elems_per_pass =
      static_cast<int>(kernels::primitives::common::elems_per_pass(
          two_shot, s.world, block_x, bytes_per_thread, e));
  const int64_t passes_per_part =
      kernels::primitives::common::part(
          0, static_cast<int>(bytes_per_inbox_tile / e), elems_per_unit, parts,
          elems_per_pass)
          .passes_per_part;
  const int64_t elems_per_row =
      two_shot ? std::min<int64_t>(elems_per_pass,
                                   kernels::primitives::common::part(
                                       0, static_cast<int>(m * n),
                                       elems_per_unit, parts, elems_per_pass)
                                       .elems_per_part)
               : elems_per_pass;
  // simple_push copies its input into the inbox, captured or not.
  const ZeroCopyInputs zero_copy_inputs = common::no_zero_copy_inputs();
  const std::optional<SimplePushBuffers> buffers =
      common::layout_simple_push_buffers(s, grid_x, elems_per_row, e,
                                         quantize_int4, passes_per_part);
  if (!buffers) return common::error_code(Error::inbox_too_small);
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

  const auto launch = [&]<typename T>() {
    const auto typed = reinterpret_cast<AllReduceSimplePushKernel<T>>(kernel);
    typed<<<grid, block, shared_memory_bytes, stream>>>(
        static_cast<const T*>(input_ptr), input_stride_m, input_stride_n,
        static_cast<int>(input_size_m), static_cast<int>(input_size_n),
        static_cast<T*>(output_ptr), output_stride_m, output_stride_n,
        static_cast<int>(output_size_m), static_cast<int>(output_size_n),
        *buffers, zero_copy_inputs);
  };
  if (dtype == at::ScalarType::BFloat16)
    launch.template operator()<c10::BFloat16>();
  else
    launch.template operator()<c10::Half>();

  if (hipGetLastError() != hipSuccess)
    return common::error_code(Error::hip_failed);
  return std::nullopt;
}

// The all-reduce on simple_pull: simple_push's knobs; a captured exact
// two-shot reads its peers' registered inputs where they are (zero-copy).
ErrorCode all_reduce_simple_pull(
    int64_t state, torch::Tensor& input, torch::Tensor& output,
    const std::string& algorithm_name, const std::string& quantization_name,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t bytes_per_inbox_tile, int64_t waves_per_eu,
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
  for (const int64_t v : {bytes_per_thread, threads_per_block,
                          bytes_per_inbox_tile, waves_per_eu, blocks_per_grid})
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

  // The block, one row of threads_per_block threads, whole waves; a pass,
  // threads_per_block by bytes_per_thread; the grid, blocks_per_grid blocks.
  // Packs are kPackBytes.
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
  const bool tail = quantize_int4 && two_shot && m * n % kInt4Group != 0;

  // THE STEP (kernels/primitives/common.cuh, THE SPLIT): passes_per_inbox_tile
  // whole passes of the block. The inbox holds a step's part a bank
  // (REGIONS), a pass a row: the two-shot's a lane group's, no longer than
  // the call's part.
  const int64_t bytes_per_block = kernels::primitives::common::bytes_per_block(
      threads_per_block, bytes_per_thread);
  if (bytes_per_inbox_tile < bytes_per_block ||
      bytes_per_inbox_tile % bytes_per_block != 0)
    return common::error_code(Error::field_out_of_range);
  const int elems_per_unit =
      static_cast<int>(quantize_int4 ? kInt4Group : pack_bytes / e);
  const int parts = two_shot ? s.world : 1;
  const int elems_per_pass =
      static_cast<int>(kernels::primitives::common::elems_per_pass(
          two_shot, s.world, block_x, bytes_per_thread, e));
  const int64_t passes_per_part =
      kernels::primitives::common::part(
          0, static_cast<int>(bytes_per_inbox_tile / e), elems_per_unit, parts,
          elems_per_pass)
          .passes_per_part;
  const int64_t elems_per_row =
      two_shot ? std::min<int64_t>(elems_per_pass,
                                   kernels::primitives::common::part(
                                       0, static_cast<int>(m * n),
                                       elems_per_unit, parts, elems_per_pass)
                                       .elems_per_part)
               : elems_per_pass;
  // A captured exact two-shot is zero-copy, its build's ZERO_COPY
  // twin: its input takes the next slot of the input tables
  // (ZeroCopyInputTables), which the launch reads and register_graph fills
  // after the capture, and the peers read it there. An eager call has no
  // registered input, so it copies it into the inbox.
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &capture) != hipSuccess)
    return common::error_code(Error::hip_failed);
  const bool zero_copy =
      capture == hipStreamCaptureStatusActive && two_shot && !quantize_int4;
  ZeroCopyInputTables& tables = s.zero_copy_input_tables;
  const int64_t slot = zero_copy ? common::free_slot(tables) : -1;
  if (zero_copy && slot < 0) return common::error_code(Error::tables_full);
  const ZeroCopyInputs zero_copy_inputs =
      zero_copy ? common::layout_zero_copy_inputs(
                      s, tables.device + slot * s.world, input_stride_m,
                      input_stride_n, input_size_m, input_size_n)
                : common::no_zero_copy_inputs();
  const std::optional<SimplePullBuffers> buffers =
      common::layout_simple_pull_buffers(s, grid_x, elems_per_row, e,
                                         quantize_int4, passes_per_part);
  if (!buffers) return common::error_code(Error::inbox_too_small);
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
  // launch it captures, in order (ZeroCopyInputTables).
  if (zero_copy) {
    common::take_slot(tables, input_ptr);
  }
  const auto launch = [&]<typename T>() {
    const auto typed = reinterpret_cast<AllReduceSimplePullKernel<T>>(kernel);
    typed<<<grid, block, shared_memory_bytes, stream>>>(
        static_cast<const T*>(input_ptr), input_stride_m, input_stride_n,
        static_cast<int>(input_size_m), static_cast<int>(input_size_n),
        static_cast<T*>(output_ptr), output_stride_m, output_stride_n,
        static_cast<int>(output_size_m), static_cast<int>(output_size_n),
        *buffers, zero_copy_inputs);
  };
  if (dtype == at::ScalarType::BFloat16)
    launch.template operator()<c10::BFloat16>();
  else
    launch.template operator()<c10::Half>();

  if (hipGetLastError() != hipSuccess)
    return common::error_code(Error::hip_failed);
  return std::nullopt;
}

// The all-reduce's Lamport case: its algorithm and its knobs, the bytes a
// thread moves of a part, the block's threads (whole waves a peer), the
// compiler's waves an EU and the grid's blocks. The grid
// covers the tensor with a part a peer a block, at most a block an inbox row
// and as many blocks as are resident (a block waits on its peers, so every
// one of them runs at once); past that, each block takes ranges b, b + grid,
// ... (kernels/all_reduce.cuh). Exact, 16-byte packs, or INT4, a
// group a thread.
ErrorCode all_reduce_lamport(int64_t state, torch::Tensor& input,
                             torch::Tensor& output,
                             const std::string& algorithm_name,
                             const std::string& quantization_name,
                             int64_t bytes_per_thread,
                             int64_t threads_per_block, int64_t waves_per_eu,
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

  // A thread moves whole units and a peer's threads are whole waves; past an
  // inbox row a part would not fit.
  if (!common::lamport_block_fits(s, bytes_per_thread, threads_per_block,
                                  quantization == Quantization::int4))
    return common::error_code(Error::not_built);
  // The grid, blocks_per_grid blocks: a block covers a range (a part a peer)
  // a step and takes ranges b, b + grid, ...; one with none idles. A block
  // holds an inbox row: no more blocks than rows.
  if (blocks_per_grid < 1) return common::error_code(Error::not_built);
  const int64_t grid_x = blocks_per_grid;
  if (grid_x > s.symmetric.lamport.blocks)
    return common::error_code(Error::inbox_too_small);
  void* kernel = nullptr;
  for (const auto& i : kAllReduceLamportInstances)
    if (i.algorithm == algorithm && i.quantization == quantization &&
        i.bytes_per_thread == bytes_per_thread &&
        i.threads_per_block == threads_per_block &&
        i.waves_per_eu == waves_per_eu && i.world == s.world &&
        i.wave_size == s.device.wave_size && i.dtype == dtype)
      kernel = i.kernel;
  if (kernel == nullptr) return common::error_code(Error::not_built);

  const int64_t threads = threads_per_block;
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
  const LamportBuffers buffers = common::layout_lamport_buffers(s, e);

  const dim3 grid(static_cast<unsigned>(grid_x));
  const dim3 block(static_cast<unsigned>(threads / s.world),
                   static_cast<unsigned>(s.world));
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto launch = [&]<typename T>() {
    const auto typed = reinterpret_cast<AllReduceLamportKernel<T>>(kernel);
    typed<<<grid, block, 0, stream>>>(
        static_cast<const T*>(input.data_ptr()), input.stride(0),
        input.stride(1), static_cast<int>(m), static_cast<int>(n),
        static_cast<T*>(output.data_ptr()), output.stride(0), output.stride(1),
        static_cast<int>(m), static_cast<int>(n), buffers);
  };
  if (dtype == at::ScalarType::BFloat16)
    launch.template operator()<c10::BFloat16>();
  else
    launch.template operator()<c10::Half>();
  if (hipGetLastError() != hipSuccess)
    return common::error_code(Error::hip_failed);
  return std::nullopt;
}

// The all-reduce's LL case: its algorithm (the two-shot at peers_per_group 1),
// quantization and knobs. A block is groups of threads, each group
// peers_per_group peers' (WORLD / peers_per_group groups) and threads_per_block
// / groups threads that move a pass, bytes_per_thread of it each. The grid is
// blocks_per_grid blocks (a block takes exchanges b, b + grid, ...): a block an
// inbox row of LL's, every block resident.
ErrorCode all_reduce_ll(int64_t state, torch::Tensor& input,
                        torch::Tensor& output,
                        const std::string& algorithm_name,
                        const std::string& quantization_name,
                        int64_t bytes_per_thread, int64_t threads_per_block,
                        int64_t peers_per_group, int64_t waves_per_eu,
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
  else if (algorithm_name == "two_shot" && peers_per_group == 1)
    algorithm = kernels::all_reduce::Algorithm::two_shot;
  else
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

  // The block: groups of threads, each peers_per_group peers', each group
  // whole waves.
  if (peers_per_group < 1 || s.world % peers_per_group != 0)
    return common::error_code(Error::peers_per_group_do_not_divide_world);
  const int64_t groups_per_block = s.world / peers_per_group;
  if (threads_per_block < 1 || threads_per_block % groups_per_block != 0 ||
      threads_per_block / groups_per_block % s.device.wave_size != 0 ||
      bytes_per_thread < 1 || blocks_per_grid < 1)
    return common::error_code(Error::not_built);
  const int64_t threads_per_group = threads_per_block / groups_per_block;
  if (threads_per_group * bytes_per_thread % e != 0)
    return common::error_code(Error::not_built);
  // A group's pass, its threads by bytes_per_thread: the kernel's exchange
  // (kernels/all_reduce.cuh). The grid, blocks_per_grid blocks, each taking
  // exchanges b, b + grid, ...; one with none idles.
  const int64_t elems_per_group = threads_per_group * bytes_per_thread / e;
  const int64_t grid_x = blocks_per_grid;
  if (grid_x > s.symmetric.max_blocks)
    return common::error_code(Error::launch_out_of_range);
  void* kernel = nullptr;
  for (const auto& i : kAllReduceLlInstances)
    if (i.algorithm == algorithm &&
        i.quantization == (int4 ? Quantization::int4 : Quantization::exact) &&
        i.bytes_per_thread == bytes_per_thread &&
        i.threads_per_block == threads_per_block &&
        i.peers_per_group == peers_per_group &&
        i.waves_per_eu == waves_per_eu && i.world == s.world &&
        i.wave_size == s.device.wave_size && i.dtype == dtype)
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
  const std::optional<LlBuffers> ll = common::layout_ll_buffers(
      s, grid_x, elems_per_group, e, kPackBytes, int4);
  if (!ll) return common::error_code(Error::inbox_too_small);

  const dim3 grid(static_cast<unsigned>(grid_x));
  const dim3 block(static_cast<unsigned>(threads_per_group),
                   static_cast<unsigned>(groups_per_block));
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto launch = [&]<typename T>() {
    const auto typed = reinterpret_cast<AllReduceLlKernel<T>>(kernel);
    typed<<<grid, block, 0, stream>>>(
        static_cast<const T*>(input.data_ptr()), input.stride(0),
        input.stride(1), static_cast<int>(m), static_cast<int>(n),
        static_cast<T*>(output.data_ptr()), output.stride(0), output.stride(1),
        static_cast<int>(m), static_cast<int>(n), *ll);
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
