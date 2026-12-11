#pragma once

// Host side of the all-reduce: checks the call, then launches its kernel.

#include "../ops.h"
#include "types.cuh"
#include "common.h"
#include "constants.cuh"
#include "kernels/all_reduce.cuh"
#include "kernels/all_reduce_lamport.cuh"

namespace hip_custom_communicator::all_reduce {

using namespace types;
using namespace constants;

ErrorCode all_reduce(int64_t state, torch::Tensor& input, torch::Tensor& output,
                     const std::string& algorithm_name,
                     const std::string& protocol_name, int64_t grid_x,
                     int64_t grid_y, int64_t grid_z, int64_t block_x,
                     int64_t block_y, int64_t block_z, int64_t waves_per_eu,
                     int64_t tile_m, int64_t tile_n,
                     const std::string& quantization_name, int64_t pack_bytes,
                     int64_t chunk_size) {
  if (state == 0) return common::error_code(Error::not_open);
  CommsState& s = *reinterpret_cast<CommsState*>(state);
  if (!input.is_cuda() || !output.is_cuda())
    return common::error_code(Error::not_on_device);

  if (input.dim() != 2 || input.size(0) < 1 || input.size(1) < 1 ||
      output.sizes() != input.sizes())
    return common::error_code(Error::shape_mismatch);
  if (output.scalar_type() != input.scalar_type())
    return common::error_code(Error::dtype_mismatch);
  for (const int64_t v : {waves_per_eu, tile_m, tile_n, pack_bytes, grid_x,
                          grid_y, grid_z, block_x, block_y, block_z})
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
  const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y),
                  static_cast<unsigned>(grid_z));
  const dim3 block(static_cast<unsigned>(block_x),
                   static_cast<unsigned>(block_y),
                   static_cast<unsigned>(block_z));
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  kernels::all_reduce::Algorithm algorithm;
  if (algorithm_name == "one_shot")
    algorithm = kernels::all_reduce::Algorithm::one_shot;
  else if (algorithm_name == "two_shot")
    algorithm = kernels::all_reduce::Algorithm::two_shot;
  else
    return common::error_code(Error::no_such_kernel);
  Protocol protocol;
  if (protocol_name == "ll")
    protocol = Protocol::ll;
  else if (protocol_name == "lamport")
    protocol = Protocol::lamport;
  else if (protocol_name == "simple_push")
    protocol = Protocol::simple_push;
  else if (protocol_name == "simple_pull")
    protocol = Protocol::simple_pull;
  else
    return common::error_code(Error::no_such_protocol);
  if (quantization_name != "exact" && quantization_name != "int4")
    return common::error_code(Error::no_such_quantization);
  const bool int4_config = quantization_name == "int4";

  if (grid_y != 1 || grid_z != 1 || grid_x < 1 ||
      grid_x > s.symmetric.max_blocks)
    return common::error_code(Error::launch_out_of_range);
  if (tile_m < 1 || tile_n < 1)
    return common::error_code(Error::field_not_positive);
  // A block's rows of threads share the peers evenly (the one-shot on LL and
  // Lamport): a kernel is built for the worlds its rows divide, and no other.
  if (block_y > 0 && s.world % block_y != 0)
    return common::error_code(Error::block_rows_do_not_divide_world);

  if (pack_bytes < 2 || pack_bytes > kPackBytes ||
      (pack_bytes & (pack_bytes - 1)) != 0)
    return common::error_code(Error::pack_out_of_range);
  if (int4_config && pack_bytes != kPackBytes)
    return common::error_code(Error::quantization_not_supported);

  if (std::find(kDtypes.begin(), kDtypes.end(), dtype) == kDtypes.end())
    return common::error_code(Error::dtype_not_built);
  if (pack_bytes < e) return common::error_code(Error::pack_out_of_range);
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

  // A TIMING ARM: tile_m 2 names the Lamport kernels with their own knobs
  // (kernels/all_reduce_lamport.cuh): a block 8 SIMD threads of 64, tile_n /
  // 512 packs a thread, waves_per_eu the launch bound, the grid covering the
  // positions. bf16, 8 ranks, a contiguous tensor of whole parts.
  if (protocol == Protocol::lamport && tile_m == 2) {
    namespace arm = kernels::all_reduce_lamport;
    const int64_t total = m * n;
    const int64_t packs = total / 8;
    const int64_t per_thread = tile_n / 512;
    if (s.world != 8 || dtype != at::ScalarType::BFloat16 || int4_config ||
        input_stride_m != n || output_stride_m != n ||
        total % (64 * per_thread) != 0 || block_x != 64 || block_y != 8 ||
        tile_n % 512 != 0 || grid_x > s.step_blocks ||
        grid_x * 64 * per_thread < (two_shot ? packs / 8 : packs) ||
        (two_shot ? 2 * (packs / 8) > s.symmetric.lamport_bytes / 48 / 8 / 8
                  : packs > s.symmetric.lamport_bytes / 48 / 8 / 4 * 3))
      return common::error_code(Error::not_built);
    arm::Args<8> args{};
    for (int r = 0; r < 8; ++r) args.inbox[r] = s.symmetric.lamport_inboxes[r];
    args.rounds =
        s.symmetric.lamport_rounds + SymmetricMemory::kLamportRoundsHeader +
        (two_shot ? SymmetricMemory::kLamportRoundsHeader + s.step_blocks : 0);
    args.bank_packs = s.symmetric.lamport_bytes / 48;
    args.rank = s.rank;
    args.packs = static_cast<int>(packs);
    const dim3 arm_grid(static_cast<unsigned>(grid_x), 1, 1);
    const dim3 arm_block(512, 1, 1);
    const auto in = static_cast<const c10::BFloat16*>(input_ptr);
    const auto out = static_cast<c10::BFloat16*>(output_ptr);
    bool launched = false;
    // waves_per_eu carries the arm's ACCESS knob, less one.
    const auto launch_arm = [&]<int PACKS, int ACCESS>() {
      if (per_thread != PACKS || waves_per_eu != ACCESS + 1) return;
      if (two_shot && (ACCESS & 256))
        arm::two_shot_padded<c10::BFloat16, 8, PACKS, ACCESS>
            <<<arm_grid, arm_block, 0, stream>>>(in, out, arm::Pad{}, args,
                                                 arm::Pad{});
      else if (two_shot)
        arm::two_shot<c10::BFloat16, 8, PACKS, ACCESS>
            <<<arm_grid, arm_block, 0, stream>>>(in, out, args);
      else
        arm::one_shot<c10::BFloat16, 8, PACKS, ACCESS>
            <<<arm_grid, arm_block, 0, stream>>>(in, out, args);
      launched = true;
    };
    // The two-shot with one feature of the primitives' leaves each, and all.
    if (two_shot) {
      launch_arm.template operator()<1, 1 + 64>();
      launch_arm.template operator()<1, 1 + 128>();
      launch_arm.template operator()<1, 1 + 256>();
      launch_arm.template operator()<1, 1 + 512>();
      launch_arm.template operator()<1, 1 + 1024>();
      launch_arm.template operator()<1, 1 + 2048>();
      launch_arm.template operator()<1, 1 + 4096>();
      launch_arm.template operator()<1, 1 + 8192>();
      launch_arm.template operator()<1, 1 + 64 + 4096 + 8192>();
      launch_arm.template operator()<1, 1 + 64 + 128>();
      launch_arm
          .template operator()<1, 1 + 64 + 128 + 256 + 512 + 1024 + 2048>();
    }
    launch_arm.template operator()<1, 0>();
    launch_arm.template operator()<1, 1>();
    launch_arm.template operator()<1, 4>();
    launch_arm.template operator()<1, 5>();
    launch_arm.template operator()<1, 9>();
    launch_arm.template operator()<1, 17>();
    launch_arm.template operator()<1, 33>();
    launch_arm.template operator()<2, 0>();
    launch_arm.template operator()<4, 0>();
    launch_arm.template operator()<2, 1>();
    launch_arm.template operator()<4, 1>();
    if (!launched) return common::error_code(Error::not_built);
    if (hipGetLastError() != hipSuccess)
      return common::error_code(Error::hip_failed);
    return std::nullopt;
  }

  // The message a block sends a round, in elements: the two-shot's tile
  // (exact, the tile; INT4, a group a lane), the one-shot's tile row.
  if (two_shot && protocol == Protocol::ll)
    return common::error_code(Error::not_built);
  const int64_t elems = pack_bytes / e;
  const bool simple_protocol =
      protocol == Protocol::simple_push || protocol == Protocol::simple_pull;
  const int64_t row_elems =
      two_shot ? (quantize_int4 ? block_x / s.world * kInt4Group
                                : (tile_n + elems - 1) / elems * elems)
      : simple_protocol
          ? (tile_n + elems * block_x - 1) / (elems * block_x) * elems * block_x
          : tile_n;
  // A row of the inbox: the two-shot's no longer than its share. A Simple
  // phase is as many of a block's tiles as a chunk has rows (REGIONS); ll's
  // and lamport's, a tile a block.
  int64_t layout_row_elems = row_elems;
  if (two_shot) {
    const int64_t unit = quantize_int4 ? kInt4Group : elems;
    const int64_t total = m * n;
    const int64_t units = (total + unit - 1) / unit;
    const int64_t slice = (units + s.world - 1) / s.world * unit;
    layout_row_elems = std::min(row_elems, slice);
  }
  // A captured simple_pull exact two-shot is zero-copy, its build's ZERO_COPY
  // twin: its input takes the next slot of the input tables (InputTables),
  // which the launch reads and register_graph fills after the capture, and the
  // peers read it there. An eager call has no registered input, so it copies
  // it into the inbox.
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &capture) != hipSuccess)
    return common::error_code(Error::hip_failed);
  const bool zero_copy = capture == hipStreamCaptureStatusActive && two_shot &&
                         protocol == Protocol::simple_pull && !quantize_int4;
  InputTables& tables = s.input_tables;
  const int64_t slot = zero_copy ? common::free_slot(tables) : -1;
  if (zero_copy && slot < 0) return common::error_code(Error::tables_full);
  const InputsBuffer inputs_buffer =
      zero_copy ? common::registered_inputs_buffer(
                      s, tables.device + slot * s.world, input_stride_m,
                      input_stride_n, input_size_m, input_size_n)
                : common::empty_inputs_buffer();
  const std::optional<ProtocolBuffers> protocol_buffers =
      common::layout_protocol_buffers(
          s, protocol, two_shot || simple_protocol ? grid_x : grid_x * tile_m,
          layout_row_elems, e, pack_bytes, quantize_int4, chunk_size);
  if (!protocol_buffers) return common::error_code(Error::unfenced_too_small);
  void* kernel = nullptr;

  for (const auto& i : kAllReduceInstances)
    if (i.algorithm == algorithm && i.protocol == protocol &&
        i.block_x == block_x && i.block_y == block_y && i.block_z == block_z &&
        i.waves_per_eu == waves_per_eu && i.tile_m == tile_m &&
        i.tile_n == tile_n &&
        i.quantization ==
            (int4_config ? Quantization::int4 : Quantization::exact) &&
        i.pack_bytes == pack_bytes && i.world == s.world &&
        i.wave_size == s.device.wave_size && i.dtype == dtype &&
        i.contiguous == contiguous && i.tail == tail &&
        i.quantize_int4 == quantize_int4 && i.zero_copy == zero_copy)
      kernel = i.kernel;
  if (kernel == nullptr) return common::error_code(Error::not_built);

  hipFuncAttributes attributes;
  if (hipFuncGetAttributes(&attributes, kernel) != hipSuccess)
    return common::error_code(Error::hip_failed);
  const int64_t threads = block_x * block_y * block_z;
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
  // A TIMING ARM: tile 472 of the Lamport two-shot at 8 rows of 64 is the
  // kernel with its own arguments (kernels' lamport_two_shot).
  if (two_shot && protocol == Protocol::lamport && tile_n <= 472 &&
      tile_n >= 416 && tile_n % 8 == 0 && block_x == 64 && block_y == 8 &&
      s.world == 8 && contiguous && !quantize_int4) {
    const auto& b = protocol_buffers->lamport;
    const int64_t total = input_size_m * input_size_n;
    kernels::all_reduce::LamportTwoShotArgs<8> args{};
    for (int r = 0; r < 8; ++r) args.inbox[r] = s.symmetric.lamport_inboxes[r];
    args.steps = b.steps.ptr;
    args.abort_at =
        b.status.ptr +
        static_cast<int64_t>(kernels::primitives::types::StatusField::abort) *
            b.status.stride_field;
    args.timeout_ticks = b.timeout_ticks;
    args.steps_stride_block = static_cast<uint32_t>(b.steps.stride_block);
    args.steps_stride_wave = static_cast<uint32_t>(b.steps.stride_wave);
    args.slot_bytes = static_cast<uint32_t>(b.inbox.stride_slot * 2);
    args.row_bytes = static_cast<uint32_t>(b.inbox.stride_m * 2);
    args.bank_rows = static_cast<uint32_t>(b.inbox.size_m / kLamportBanks);
    args.rank = b.rank;
    args.packs = static_cast<int>(total / 8);
    const int64_t part = (args.packs + 7) / 8;
    if (total % 8 != 0 || grid_x * 64 < part ||
        (tile_n <= 456 && total % 64 != 0))
      return common::error_code(Error::not_built);
    const dim3 lean_grid(static_cast<unsigned>(grid_x), 1, 1);
    const dim3 lean_block(512, 1, 1);
    const auto launch_own = [&]<typename T, bool TOGETHER>() {
      kernels::all_reduce::lamport_two_shot<T, 8, TOGETHER>
          <<<lean_grid, lean_block, 0, stream>>>(
              static_cast<const T*>(input_ptr), static_cast<T*>(output_ptr),
              args);
    };
    const bool bf16 = dtype == at::ScalarType::BFloat16;
    const auto launch_reference = [&]<typename T, int V>() {
      kernels::all_reduce::lamport_two_shot_reference<T, 8, V>
          <<<lean_grid, lean_block, 0, stream>>>(
              static_cast<const T*>(input_ptr), static_cast<T*>(output_ptr),
              args);
    };
    if (tile_n <= 456 && !bf16) return common::error_code(Error::not_built);
    if (tile_n == 416) {
      if (grid_x * 64 < args.packs) return common::error_code(Error::not_built);
      kernels::all_reduce::lamport_one_shot_reference<c10::BFloat16, 8>
          <<<lean_grid, lean_block, 0, stream>>>(
              static_cast<const c10::BFloat16*>(input_ptr),
              static_cast<c10::BFloat16*>(output_ptr), args);
    } else if (tile_n == 456)
      launch_reference.template operator()<c10::BFloat16, 0>();
    else if (tile_n == 448)
      launch_reference.template operator()<c10::BFloat16, 1>();
    else if (tile_n == 440)
      launch_reference.template operator()<c10::BFloat16, 5>();
    else if (tile_n == 432)
      launch_reference.template operator()<c10::BFloat16, 10>();
    else if (tile_n == 424)
      launch_reference.template operator()<c10::BFloat16, 11>();
    else if (tile_n == 464 && bf16)
      launch_own.template operator()<c10::BFloat16, true>();
    else if (tile_n == 464)
      launch_own.template operator()<c10::Half, true>();
    else if (bf16)
      launch_own.template operator()<c10::BFloat16, false>();
    else
      launch_own.template operator()<c10::Half, false>();
    if (hipGetLastError() != hipSuccess)
      return common::error_code(Error::hip_failed);
    return std::nullopt;
  }
  const auto launch = [&]<typename T, typename W>() {
    const auto typed = reinterpret_cast<AllReduceKernel<T, W>>(kernel);
    typed<<<grid, block, shared_memory_bytes, stream>>>(
        static_cast<const T*>(input_ptr), input_stride_m, input_stride_n,
        static_cast<int>(input_size_m), static_cast<int>(input_size_n),
        static_cast<T*>(output_ptr), output_stride_m, output_stride_n,
        static_cast<int>(output_size_m), static_cast<int>(output_size_n),
        *protocol_buffers, inputs_buffer,
        common::chunk_size_m(*protocol_buffers));
  };
  if (dtype == at::ScalarType::BFloat16)
    launch.template operator()<c10::BFloat16, c10::BFloat16>();
  else
    launch.template operator()<c10::Half, c10::Half>();

  if (hipGetLastError() != hipSuccess)
    return common::error_code(Error::hip_failed);
  return std::nullopt;
}

}  // namespace hip_custom_communicator::all_reduce
