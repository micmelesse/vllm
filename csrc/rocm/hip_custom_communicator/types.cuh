#pragma once

// Error codes and the state the host API shares.

#include <ATen/hip/HIPContext.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "kernels/all_reduce.cuh"
#include "kernels/all_reduce_add_attn_res_rms_norm.cuh"
#include "kernels/all_reduce_add_rms_norm.cuh"
#include "kernels/common/common.cuh"
#include "kernels/common/types.cuh"

namespace hip_custom_communicator {

namespace Quantization {
constexpr int exact = 0;
constexpr int int4 = 1;
}  // namespace Quantization

constexpr int kPackBytes = 16;
constexpr std::array<at::ScalarType, 2> kDtypes = {at::ScalarType::Half,
                                                   at::ScalarType::BFloat16};
constexpr std::array<int, 3> kWorlds = {2, 4, 8};

enum class Error : int {
  not_contiguous = 0,
  dtype_not_built = 1,
  world_not_built = 2,
  row_not_packs = 3,
  grid_not_resident = 5,
  device_not_built = 7,
  weight_not_built = 9,
  no_such_kernel = 10,
  not_built = 12,
  launch_out_of_range = 13,
  field_not_positive = 14,
  field_not_this_templates = 15,
  inner_stride_not_one = 17,
  row_stride_not_packs = 18,
  no_such_quantization = 19,
  quantization_not_supported = 20,
  block_too_large = 21,
  lds_too_large = 22,
  scratch_too_large = 23,
  unfenced_too_small = 24,
  pack_out_of_range = 25,
  hip_failed = 26,
  not_on_device = 27,
  shape_mismatch = 28,
  dtype_mismatch = 29,
  not_aligned = 30,
  inputs_overlap_outputs = 31,
  field_out_of_range = 32,
  view_past_region = 33,
  tables_full = 34,
  ranks_disagree = 35,
  not_open = 36,
  field_missing = 37,
  no_such_group = 38,
  exchange_failed = 39,
  peer_not_accessible = 40,
  peers_not_opened = 41,
  no_such_protocol = 42,
};

template <typename ALGORITHM>
struct Instance {
  ALGORITHM algorithm;
  Protocol protocol;
  int block_x, block_y, block_z, waves_per_eu, tile_m, tile_n, tile_k;
  int quantization, pack_bytes;
  int world, wave_size;
  at::ScalarType dtype, weight_dtype;
  bool contiguous, chunked, tail, quantize_int4, residual;
  // Reads its peers' registered inputs where they are (ZERO_COPY): a twin of
  // an exact two-shot (the plain one's simple_pull, a fused one's first
  // shot), picked for a captured launch, not tuned.
  bool zero_copy;
  void* kernel;
};

template <typename T, typename W>
using AllReduceKernel =
    decltype(&all_reduce<AllReduceAlgorithm{}, Protocol{}, false, T, 2, 1, 1,
                         64, 1, 64, 16, 1, false, false, false>);
template <typename T, typename W>
using AllReduceAddRmsNormKernel =
    decltype(&all_reduce_add_rms_norm<AllReduceAddRmsNormKernelAlgorithm{},
                                      Protocol{}, false, false, T, W, 2, 1, 1,
                                      64, 1, 64, 16, 1, false, false, false>);
template <typename T, typename W>
using AllReduceAddAttnResRmsNormKernel =
    decltype(&all_reduce_add_attn_res_rms_norm<
             AllReduceAddAttnResRmsNormAlgorithm{}, Protocol{}, false, T, 2, 1,
             1, 1, 64, 1, 64, 16, 1, false, false, false>);

#include "hip_custom_communicator_instances.inc"
#include "hip_custom_communicator_builds.inc"

// The captured inputs' tables (register_graph): a slot a captured zero-copy
// launch, every rank's address of that launch's input, which the kernel reads
// at the address the capture recorded. A launch's input is known on its own
// rank when it is captured, its peers' only after the capture ends: one
// exchange of every pending input's IPC handle and offset then fills the
// slots, before any replay.
struct InputTables {
  // `slots` slots of world pointers, fixed at open: a slot's address is baked
  // into the graph that captured it, and torch captures in global mode, where
  // nothing may be allocated, so the slab cannot grow during a capture.
  void** device = nullptr;
  int64_t slots = 0;
  // The next slot a capture reserves. A slot is never reused: the graph that
  // recorded it keeps reading it.
  int64_t next_slot = 0;
  // The inputs the capture recorded since the last exchange, in launch order,
  // the i-th in slot next_slot - pending.size() + i. Every captured zero-copy
  // launch records its input, a repeated address too: the exchange is a
  // collective, so every rank must record the same count in the same order,
  // which deduplicating by address breaks when the caching allocator hands
  // the ranks' graphs addresses differently (2026-08-19).
  std::vector<const void*> pending;
  // Each peer allocation the exchanges opened, by its IPC handle, once (a
  // handle opened twice is not a second mapping), closed at close.
  std::map<std::vector<char>, char*> opened;
};

struct SymmetricMemory {
  int64_t max_blocks = 0, unfenced_blocks = 0, unfenced_slot_bytes = 0,
          lamport_blocks = 0;
  // A Simple inbox's regions (REGIONS, kernels/common/types.cuh): a block's
  // own for simple_blocks blocks, chunk_bytes a writer in each bank.
  int64_t simple_blocks = 0, chunk_bytes = 0;

  int64_t unfenced_bytes = 0, lamport_bytes = 0, inbox_bytes = 0,
          counters_bytes = 0;

  char* unfenced = nullptr;
  // Lamport's inbox, LL's rows but lamport_blocks of them a bank, all data;
  // its every position is the sentinel until its data arrives.
  char* lamport = nullptr;
  // simple_push's buffer and simple_pull's, one each: its inbox (REGIONS,
  // inbox_bytes) then its counters (COUNTERS,
  // kernels/common/types.cuh; [tail, head][block][peer], counters_bytes).
  // A protocol owns its buffer and its steps and touches no other
  // protocol's, so any order of calls across protocols is safe.
  char* simple_push = nullptr;
  char* simple_pull = nullptr;

  // Each rank's simple_push counters and its simple_pull counters, in its
  // buffer of that protocol.
  uint32_t* const* simple_push_counters_ptr_array = nullptr;
  uint32_t* const* simple_pull_counters_ptr_array = nullptr;
  char* const* unfenced_ptr_array = nullptr;
  char* const* lamport_ptr_array = nullptr;
  char* const* simple_push_inbox_ptr_array = nullptr;
  char* const* simple_pull_inbox_ptr_array = nullptr;

  std::vector<char*> peers;
};

struct DeviceProperties {
  int index = 0;
  std::string arch;
  int wave_size = 0;
  int64_t clock_khz = 0;
  int64_t lds_bytes = 0, compute_units = 0, threads_a_cu = 0,
          scratch_a_lane = 0;
};

struct CommsState {
  c10::intrusive_ptr<c10d::ProcessGroup> group;
  double timeout_seconds = 0;
  int rank = 0;
  int world = 0;
  int64_t max_rows = 0;
  uint64_t timeout_ticks = 0;
  DeviceProperties device;
  SymmetricMemory symmetric;

  // The protocols' steps (STEPS, kernels/common/constants.cuh): a region a
  // protocol, at its Protocol value (LL, Lamport, simple_push, simple_pull),
  // step_blocks blocks of kStepWaves waves each.
  uint32_t* steps = nullptr;
  int64_t step_blocks = 0;
  uint32_t* status_device = nullptr;
  InputTables input_tables;
};

}  // namespace hip_custom_communicator

using OpenWire = std::tuple<std::optional<int64_t>, int64_t, std::string>;

using ErrorCode = std::optional<int64_t>;
