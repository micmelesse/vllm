#pragma once

// The state the protocols keep from launch to launch, as views, for the tests.

#include "../ops.h"
#include "types.cuh"

namespace hip_custom_communicator::inspect {

using namespace types;

// For the tests: views of the state the protocols keep from launch to launch,
// this rank's Lamport inbox (bytes), the steps ([protocol][block][wave],
// STEPS), simple_push's counters and simple_pull's (each [tail, head][block]
// [peer], COUNTERS) and the status record (StatusField), so a test
// can check what every launch must leave: the inbox all the sentinel, every
// slot of a block at one step and the steps equal on every rank, every counter
// of a block at its step (every round posted was read), and no wait given up.
// No copy; the views live as long as the communicator.
std::vector<torch::Tensor> inspect(int64_t state) {
  TORCH_CHECK(state != 0, "hip_custom_communicator_inspect: not open");
  CommsState& s = *reinterpret_cast<CommsState*>(state);
  const auto on = torch::TensorOptions().device(torch::kCUDA, s.device.index);
  return {
      torch::from_blob(s.symmetric.lamport, {s.symmetric.lamport_bytes},
                       on.dtype(torch::kUInt8)),
      torch::from_blob(s.steps, {4, s.step_blocks, int64_t{kStepWaves}},
                       on.dtype(torch::kInt32)),
      torch::from_blob(s.symmetric.simple_push + s.symmetric.inbox_bytes,
                       {2, s.symmetric.max_blocks, int64_t{s.world}},
                       on.dtype(torch::kInt32)),
      torch::from_blob(s.symmetric.simple_pull + s.symmetric.inbox_bytes,
                       {2, s.symmetric.max_blocks, int64_t{s.world}},
                       on.dtype(torch::kInt32)),
      torch::from_blob(s.status_device, {int64_t{kStatusFields}},
                       on.dtype(torch::kInt32)),
  };
}

}  // namespace hip_custom_communicator::inspect
