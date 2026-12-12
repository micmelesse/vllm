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
#include "kernels/primitives/constants.cuh"
#include "kernels/primitives/types.cuh"

namespace hip_custom_communicator::types {

// The modules below the host: their types and constants are the host's to name.
using namespace kernels::primitives::types;
using namespace kernels::primitives::constants;

enum class Quantization { exact, int4 };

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
  graph_unknown = 43,
  block_rows_do_not_divide_world = 44,
};

// The all-reduce with AttnRes and RMSNorm's instances, a struct a protocol:
// its knobs, and what its host picks an instance by (builds.py writes a table
// of each).

// The all-reduce with AttnRes and RMSNorm on simple_push. Its weights are the
// input's dtype. An exact two-shot has a zero-copy twin (ZERO_COPY), picked
// for a captured launch.
struct AllReduceAddAttnResRmsNormSimplePushInstance {
  kernels::all_reduce_add_attn_res_rms_norm::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, threads_per_block, attn_res_blocks_per_step,
      waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype;
  bool chunked, tail, zero_copy;
  void* kernel;
};

// The all-reduce with AttnRes and RMSNorm on simple_pull. Its weights are the
// input's dtype. An exact two-shot has a zero-copy twin (ZERO_COPY), picked
// for a captured launch.
struct AllReduceAddAttnResRmsNormSimplePullInstance {
  kernels::all_reduce_add_attn_res_rms_norm::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, threads_per_block, attn_res_blocks_per_step,
      waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype;
  bool chunked, tail, zero_copy;
  void* kernel;
};

// The all-reduce with AttnRes and RMSNorm on Lamport: a wave a peer, exact.
struct AllReduceAddAttnResRmsNormLamportInstance {
  kernels::all_reduce_add_attn_res_rms_norm::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, attn_res_blocks_per_step, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype;
  bool chunked;
  void* kernel;
};

// The all-reduce with AttnRes and RMSNorm on LL: its one-shot, exact.
struct AllReduceAddAttnResRmsNormLlInstance {
  Quantization quantization;
  int bytes_per_thread, threads_per_block, rows_per_block,
      attn_res_blocks_per_step, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype;
  bool chunked;
  void* kernel;
};

// The all-reduce with RMSNorm's instances, a struct a protocol: its knobs,
// and what its host picks an instance by (builds.py writes a table of each).

// The all-reduce with RMSNorm on simple_push. An exact two-shot has a
// zero-copy twin (ZERO_COPY), picked for a captured launch.
struct AllReduceAddRmsNormSimplePushInstance {
  kernels::all_reduce_add_rms_norm::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, threads_per_block, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype, weight_dtype;
  bool chunked, tail, residual, zero_copy;
  void* kernel;
};

// The all-reduce with RMSNorm on simple_pull. An exact two-shot has a
// zero-copy twin (ZERO_COPY), picked for a captured launch.
struct AllReduceAddRmsNormSimplePullInstance {
  kernels::all_reduce_add_rms_norm::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, threads_per_block, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype, weight_dtype;
  bool chunked, tail, residual, zero_copy;
  void* kernel;
};

// The all-reduce with RMSNorm on Lamport: a wave a peer, exact.
struct AllReduceAddRmsNormLamportInstance {
  kernels::all_reduce_add_rms_norm::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype, weight_dtype;
  bool chunked, residual;
  void* kernel;
};

// The all-reduce with RMSNorm on LL: its one-shot, exact.
struct AllReduceAddRmsNormLlInstance {
  Quantization quantization;
  int bytes_per_thread, threads_per_block, rows_per_block, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype, weight_dtype;
  bool chunked, residual;
  void* kernel;
};

// The all-reduce's instances, a struct a protocol: its knobs, and what its
// host picks an instance by (builds.py writes a table of each).

// The all-reduce on simple_push.
struct AllReduceSimplePushInstance {
  kernels::all_reduce::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, threads_per_block, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype;
  bool contiguous, tail;
  void* kernel;
};

// The all-reduce on simple_pull: simple_push's, and an exact two-shot's
// ZERO_COPY twin, picked for a captured launch, not tuned.
struct AllReduceSimplePullInstance {
  kernels::all_reduce::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, threads_per_block, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype;
  bool contiguous, tail, zero_copy;
  void* kernel;
};

// The all-reduce on LL: the one-shot.
struct AllReduceLlInstance {
  Quantization quantization;
  int bytes_per_thread, threads_per_block, rows_per_block, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype;
  void* kernel;
};

// The all-reduce on Lamport.
struct AllReduceLamportInstance {
  kernels::all_reduce::Algorithm algorithm;
  Quantization quantization;
  int bytes_per_thread, waves_per_eu;
  int world, wave_size;
  at::ScalarType dtype;
  void* kernel;
};

// The kernels' types, a type an op: every protocol's kernel of an op takes
// the same arguments. An instance's row (builds.py) is cast to its op's type,
// so a kernel whose arguments differ from it does not compile.
template <typename T>
using AllReduceKernel = void (*)(const T*, int64_t, int64_t, int, int, T*,
                                 int64_t, int64_t, int, int, ProtocolBuffers,
                                 InputsBuffer, int);
template <typename T, typename W>
using AllReduceAddRmsNormKernel = void (*)(const T*, int64_t, int64_t, int, int,
                                           const T*, int64_t, int64_t, int, int,
                                           const W*, int64_t, int, T*, int64_t,
                                           int64_t, int, int, T*, int64_t,
                                           int64_t, int, int, ProtocolBuffers,
                                           InputsBuffer, int, float);
template <typename T>
using AllReduceAddAttnResRmsNormKernel = void (*)(
    const T*, int64_t, int64_t, int, int, const T*, int64_t, int64_t, int, int,
    const T*, int64_t, int64_t, int64_t, int, int, int, const T*, int64_t, int,
    const T*, int64_t, int, const T*, int64_t, int, T*, int64_t, int64_t, int,
    int, T*, int64_t, int64_t, int, int, T*, int64_t, int64_t, int, int,
    ProtocolBuffers, InputsBuffer, int, int, float, float);

// The captured inputs' tables (register_graph): a slot a captured zero-copy
// launch, every rank's address of that launch's input, which the kernel reads
// at the address the capture recorded. A launch's input is known on its own
// rank when it is captured, its peers' only after the capture ends: one
// exchange of every pending input's IPC handle and offset then fills the
// slots, before any replay.
struct InputTables {
  // `slots` slots of world pointers, fixed at open (its input_table_slots): a
  // slot's address is baked into the graph that captured it, and torch captures
  // in global mode, where nothing may be allocated, so the slab cannot grow
  // during a capture.
  void** device = nullptr;
  int64_t slots = 0;
  // A SLOT'S OWNER IS ITS GRAPH. A capture takes a slot a zero-copy launch;
  // register_graph files the capture's slots under the graph's id, and
  // release_graph, called when that graph is gone, gives them back. So the
  // tables hold what the live graphs read, however many graphs a process has
  // captured, and tables_full means that many launches are live at once.
  // The first slot never taken; `released` holds the slots given back, taken
  // again before a new one.
  int64_t next_slot = 0;
  std::vector<int64_t> released;
  // The slots of each registered graph, by the id its capture gave.
  std::map<int64_t, std::vector<int64_t>> graphs;
  // The inputs the capture recorded since the last exchange, in launch order,
  // the i-th in slot pending_slots[i]. Every captured zero-copy
  // launch records its input, a repeated address too: the exchange is a
  // collective, so every rank must record the same count in the same order,
  // which deduplicating by address breaks when the caching allocator hands
  // the ranks' graphs addresses differently (2026-08-19).
  std::vector<const void*> pending;
  std::vector<int64_t> pending_slots;
  // Each peer allocation the exchanges opened, by its IPC handle, once (a
  // handle opened twice is not a second mapping), closed at close.
  std::map<std::vector<char>, char*> opened;
};

struct SymmetricMemory {
  int64_t max_blocks = 0, unfenced_blocks = 0, unfenced_slot_bytes = 0,
          lamport_blocks = 0;
  // A Simple inbox's regions (REGIONS, kernels/primitives/types.cuh): a block's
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
  // kernels/primitives/types.cuh; [tail, head][block][peer], counters_bytes).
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
  // Every rank's Lamport inbox, on the host as well: a launch's buffers carry
  // the addresses by value (LamportBuffers).
  char* lamport_inboxes[kernels::primitives::types::kMaxWorld] = {};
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

  // The protocols' steps (STEPS, kernels/primitives/types.cuh): a region a
  // protocol, at its Protocol value (LL, Lamport, simple_push, simple_pull),
  // step_blocks blocks of kStepWaves waves each.
  uint32_t* steps = nullptr;
  int64_t step_blocks = 0;
  uint32_t* status_device = nullptr;
  InputTables input_tables;
};

using OpenWire = std::tuple<std::optional<int64_t>, int64_t, std::string>;

using ErrorCode = std::optional<int64_t>;

}  // namespace hip_custom_communicator::types
