#pragma once

#include <torch/all.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "types.cuh"

namespace hip_custom_communicator::common {

using namespace types;

// AN INT4 PAYLOAD'S SIZES and THE INBOX's bytes a peer: the leaves' own
// (kernels/primitives/common.cuh), so the host and the kernels agree.
using kernels::primitives::common::inbox_bytes_per_peer;
using kernels::primitives::common::int4_groups;
using kernels::primitives::common::int4_payload_bytes;
using kernels::primitives::common::int4_scales_offset;

template <typename ERROR>
std::optional<int64_t> error_code(ERROR error) {
  return static_cast<int64_t>(error);
}

inline std::optional<std::vector<std::string>> all_gathered(
    c10d::ProcessGroup& group, const std::string& mine,
    double timeout_seconds) {
  try {
    const auto bytes = torch::TensorOptions().dtype(torch::kUInt8);
    std::vector<at::Tensor> in{
        torch::empty({static_cast<int64_t>(mine.size())}, bytes)};
    std::memcpy(in[0].data_ptr(), mine.data(), mine.size());
    std::vector<std::vector<at::Tensor>> out(1);
    for (int r = 0; r < group.getSize(); ++r)
      out[0].push_back(torch::empty_like(in[0]));
    if (!group.allgather(out, in)->wait(std::chrono::milliseconds(
            static_cast<int64_t>(timeout_seconds * 1000.0))))
      return std::nullopt;
    std::vector<std::string> everyone;
    for (const at::Tensor& t : out[0])
      everyone.emplace_back(static_cast<const char*>(t.data_ptr()),
                            static_cast<size_t>(t.numel()));
    return everyone;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

// The slot of the input tables the next captured launch takes, or -1 when
// every slot is live (ZeroCopyInputTables).
inline int64_t free_slot(const ZeroCopyInputTables& tables) {
  return !tables.released.empty()          ? tables.released.back()
         : tables.next_slot < tables.slots ? tables.next_slot
                                           : -1;
}

// A captured launch takes the free slot for its input.
inline void take_slot(ZeroCopyInputTables& tables, const void* input) {
  tables.pending_slots.push_back(free_slot(tables));
  if (!tables.released.empty())
    tables.released.pop_back();
  else
    ++tables.next_slot;
  tables.pending.push_back(input);
}

// A LAUNCH'S PROTOCOL BUFFERS (kernels/primitives/types.cuh), a function a
// protocol, each laying its own buffers out of its own memory
// (SymmetricMemory) for `blocks` blocks and rows of `row_elems` elements of
// `elem_bytes` each, with its own refusals; none when its inbox cannot hold a
// row.

// LL's: fixed lines, a row a block in each of kLlBanks banks, so a row keeps
// its place from launch to launch (the arrival signal is in the data). A line
// is half data.
inline std::optional<LlBuffers> layout_ll_buffers(
    const CommsState& s, int64_t blocks, int64_t row_elems, int64_t elem_bytes,
    int64_t pack_bytes, bool quantize_int4) {
  const LlMemory& m = s.symmetric.ll;
  const int64_t e = elem_bytes;
  const int64_t line_pack = std::min<int64_t>(pack_bytes, kLinePayloadBytes);
  const int64_t row_lines =
      quantize_int4
          ? (row_elems + kInt4Group - 1) / kInt4Group * kInt4GroupPacks
          : (row_elems * e + line_pack - 1) / line_pack;
  if (row_lines > m.slot_bytes / kLinePayloadBytes || blocks > m.blocks)
    return std::nullopt;
  const int64_t row = m.slot_bytes / e;
  return LlBuffers{
      s.rank,
      {m.ptr_array, s.world, kLlBanks * m.blocks * row, row, int64_t{1},
       s.world, static_cast<int>(kLlBanks * m.blocks), static_cast<int>(row)},
      {m.steps, int64_t{kStepWaves}, int64_t{1}, static_cast<int>(m.blocks),
       kStepWaves},
      {s.status_device, int64_t{1}, kStatusFields},
      s.timeout_ticks};
}

// simple_push's: fixed regions (REGIONS), a block's own in each of
// kSimpleBanks banks (a step a bank), each the region's slot a writer. A
// launch's step fills passes_per_part rows of its slot, a pass a row, what
// they take a peer (inbox_bytes_per_peer: exact, or the INT4 payload) at most
// the region's slot.
inline std::optional<SimplePushBuffers> layout_simple_push_buffers(
    const CommsState& s, int64_t blocks, int64_t elems_per_row,
    int64_t elem_bytes, bool quantize_int4, int64_t passes_per_part) {
  const SimplePushMemory& m = s.symmetric.simple_push;
  if (passes_per_part < 1 ||
      inbox_bytes_per_peer(s.world, passes_per_part, elems_per_row, elem_bytes,
                           quantize_int4) > m.slot_bytes ||
      blocks > m.blocks || blocks > s.symmetric.max_blocks)
    return std::nullopt;
  const int64_t stride_bank = s.world * m.slot_bytes;
  return SimplePushBuffers{
      s.rank,
      {m.inbox_ptr_array, s.world, passes_per_part * elems_per_row,
       elems_per_row, int64_t{1}, s.world, static_cast<int>(passes_per_part),
       static_cast<int>(elems_per_row), kSimpleBanks * stride_bank,
       stride_bank},
      {m.counters_ptr_array, s.world, s.symmetric.max_blocks * s.world,
       int64_t{s.world}, int64_t{1}, static_cast<int>(s.symmetric.max_blocks),
       s.world},
      {m.steps, int64_t{kStepWaves}, int64_t{1}, static_cast<int>(m.blocks),
       kStepWaves},
      {s.status_device, int64_t{1}, kStatusFields},
      s.timeout_ticks,
      // The phase's step: none until the kernel reads it.
      0u};
}

// simple_pull's: as simple_push's, of its own inbox and counters.
inline std::optional<SimplePullBuffers> layout_simple_pull_buffers(
    const CommsState& s, int64_t blocks, int64_t elems_per_row,
    int64_t elem_bytes, bool quantize_int4, int64_t passes_per_part) {
  const SimplePullMemory& m = s.symmetric.simple_pull;
  if (passes_per_part < 1 ||
      inbox_bytes_per_peer(s.world, passes_per_part, elems_per_row, elem_bytes,
                           quantize_int4) > m.slot_bytes ||
      blocks > m.blocks || blocks > s.symmetric.max_blocks)
    return std::nullopt;
  const int64_t stride_bank = s.world * m.slot_bytes;
  return SimplePullBuffers{
      s.rank,
      {m.inbox_ptr_array, s.world, passes_per_part * elems_per_row,
       elems_per_row, int64_t{1}, s.world, static_cast<int>(passes_per_part),
       static_cast<int>(elems_per_row), kSimpleBanks * stride_bank,
       stride_bank},
      {m.counters_ptr_array, s.world, s.symmetric.max_blocks * s.world,
       int64_t{s.world}, int64_t{1}, static_cast<int>(s.symmetric.max_blocks),
       s.world},
      {m.steps, int64_t{kStepWaves}, int64_t{1}, static_cast<int>(m.blocks),
       kStepWaves},
      {s.status_device, int64_t{1}, kStatusFields},
      s.timeout_ticks,
      // The phase's step: none until the kernel reads it.
      0u};
}

// Lamport's: fixed rows, a row a block in each of kLamportBanks banks, so a
// row keeps its place from launch to launch (the data is the signal); each
// rank's inbox a slot a writer, every rank's address carried by value. The
// launch checks that a part fits a row and the grid the rows.
// Whether a Lamport launch's knobs are what its leaves move: whole units a
// thread, whole waves a peer, and a peer's threads' units within an inbox row.
inline bool lamport_block_fits(const CommsState& s, int64_t bytes_per_thread,
                               int64_t threads_per_block, bool quantize_int4) {
  constexpr int64_t kMost = std::numeric_limits<int>::max();
  if (bytes_per_thread > kMost || threads_per_block > kMost) return false;
  const int bytes = static_cast<int>(bytes_per_thread);
  const int threads = static_cast<int>(threads_per_block);
  namespace shape = kernels::primitives::common;
  return shape::lamport_bytes_per_thread_fits(quantize_int4, bytes) &&
         shape::lamport_threads_per_block_fits(threads, s.world) &&
         shape::lamport_row_bytes(quantize_int4, bytes, threads / s.world) <=
             s.symmetric.lamport.slot_bytes;
}

inline LamportBuffers layout_lamport_buffers(const CommsState& s,
                                             int64_t elem_bytes) {
  const LamportMemory& m = s.symmetric.lamport;
  const int64_t row = m.slot_bytes / elem_bytes;
  LamportBuffers lamport{};
  lamport.rank = s.rank;
  for (int r = 0; r < s.world; ++r) lamport.inbox.ptrs[r] = m.inboxes[r];
  lamport.inbox.own = m.inboxes[s.rank];
  lamport.inbox.stride_slot = kLamportBanks * m.blocks * row;
  lamport.inbox.stride_m = row;
  lamport.inbox.stride_n = 1;
  lamport.inbox.size_slot = s.world;
  lamport.inbox.size_m = static_cast<int>(kLamportBanks * m.blocks);
  lamport.inbox.size_n = static_cast<int>(row);
  lamport.steps = {m.steps, int64_t{kStepWaves}, int64_t{1},
                   static_cast<int>(m.blocks), kStepWaves};
  return lamport;
}

// A zero-copy launch's registered input (ZeroCopyInputs): its slot of the input
// tables and the input's layout.
inline ZeroCopyInputs layout_zero_copy_inputs(
    const CommsState& s, const void* const* inputs_ptr_array, int64_t stride_m,
    int64_t stride_n, int64_t size_m, int64_t size_n) {
  return ZeroCopyInputs{inputs_ptr_array,
                        s.world,
                        stride_m,
                        stride_n,
                        static_cast<int>(size_m),
                        static_cast<int>(size_n)};
}

// A launch that copies its parts registers no input: the empty buffer.
inline ZeroCopyInputs no_zero_copy_inputs() {
  return ZeroCopyInputs{nullptr, 0, 0, 0, 0, 0};
}

}  // namespace hip_custom_communicator::common
