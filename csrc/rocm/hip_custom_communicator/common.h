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

// AN INT4 PAYLOAD'S SIZES, the host's own: its groups, where its scales start
// after its values, and its bytes. The primitives that read or write a
// payload compute the same from the same constants.
constexpr int64_t int4_groups(int64_t n) {
  return (n + kInt4Group - 1) / kInt4Group;
}
constexpr int64_t int4_scales_offset(int64_t m, int64_t n) {
  return (m * n / 2 + kInt4ScalesAlign - 1) / kInt4ScalesAlign *
         kInt4ScalesAlign;
}
constexpr int64_t int4_payload_bytes(int64_t m, int64_t n) {
  return int4_scales_offset(m, n) + m * int4_groups(n) * kInt4ScaleBytes;
}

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
// every slot is live (InputTables).
inline int64_t free_slot(const InputTables& tables) {
  return !tables.released.empty()          ? tables.released.back()
         : tables.next_slot < tables.slots ? tables.next_slot
                                           : -1;
}

// A captured launch takes the free slot for its input.
inline void take_slot(InputTables& tables, const void* input) {
  tables.pending_slots.push_back(free_slot(tables));
  if (!tables.released.empty())
    tables.released.pop_back();
  else
    ++tables.next_slot;
  tables.pending.push_back(input);
}

// A LAUNCH'S PROTOCOL BUFFERS (ProtocolBuffers, kernels/primitives/types.cuh):
// the launch's protocol's case, laid out for `blocks` blocks and rows of
// `row_elems` elements of `elem_bytes` each; none when the protocol's inbox
// cannot hold a row. A function a case, each with its own layout and its own
// refusals; layout_protocol_buffers picks the case from the config's protocol.

// LL's: fixed lines, a row a block in each of kLlBanks banks, so a row keeps
// its place from launch to launch (the arrival signal is in the data). A line
// is half data.
inline std::optional<LlBuffers> layout_ll_buffers(
    const CommsState& s, int64_t blocks, int64_t row_elems, int64_t elem_bytes,
    int64_t pack_bytes, bool quantize_int4) {
  const SymmetricMemory& m = s.symmetric;
  const int64_t e = elem_bytes;
  const int64_t line_pack = std::min<int64_t>(pack_bytes, kLinePayloadBytes);
  const int64_t row_lines =
      quantize_int4
          ? (row_elems + kInt4Group - 1) / kInt4Group * kInt4GroupPacks
          : (row_elems * e + line_pack - 1) / line_pack;
  if (row_lines > m.unfenced_slot_bytes / kLinePayloadBytes ||
      blocks > m.unfenced_blocks)
    return std::nullopt;
  const int64_t row = m.unfenced_slot_bytes / e;
  return LlBuffers{
      s.rank,
      {m.unfenced_ptr_array, s.world, kLlBanks * m.unfenced_blocks * row, row,
       int64_t{1}, s.world, static_cast<int>(kLlBanks * m.unfenced_blocks),
       static_cast<int>(row)},
      {s.steps + static_cast<int>(Protocol::ll) * s.step_blocks * kStepWaves,
       int64_t{kStepWaves}, int64_t{1}, static_cast<int>(s.step_blocks),
       kStepWaves},
      {s.status_device, int64_t{1}, kStatusFields},
      s.timeout_ticks};
}

// Lamport's: fixed rows, a row a block in each of kLamportBanks banks, so a
// row keeps its place from launch to launch (the data is the signal).
inline std::optional<LamportBuffers> layout_lamport_buffers(
    const CommsState& s, int64_t blocks, int64_t row_elems, int64_t elem_bytes,
    int64_t pack_bytes) {
  const SymmetricMemory& m = s.symmetric;
  const int64_t e = elem_bytes;
  if ((row_elems * e + pack_bytes - 1) / pack_bytes * pack_bytes >
          m.unfenced_slot_bytes ||
      blocks > m.lamport_blocks)
    return std::nullopt;
  const int64_t row = m.unfenced_slot_bytes / e;
  LamportBuffers buffers{};
  buffers.rank = s.rank;
  for (int r = 0; r < s.world; ++r)
    buffers.inbox.ptrs[r] = m.lamport_inboxes[r];
  buffers.inbox.own = m.lamport_inboxes[s.rank];
  buffers.inbox.stride_slot = kLamportBanks * m.lamport_blocks * row;
  buffers.inbox.stride_m = row;
  buffers.inbox.stride_n = 1;
  buffers.inbox.size_slot = s.world;
  buffers.inbox.size_m = static_cast<int>(kLamportBanks * m.lamport_blocks);
  buffers.inbox.size_n = static_cast<int>(row);
  buffers.steps = {s.steps + static_cast<int>(Protocol::lamport) *
                                 s.step_blocks * kStepWaves,
                   int64_t{kStepWaves}, int64_t{1},
                   static_cast<int>(s.step_blocks), kStepWaves};
  // The block's step: none until the launch's first leaf reads it.
  buffers.step = kStepNotRead;
  return buffers;
}

// simple_push's: fixed regions (REGIONS), a block's own in each of
// kSimpleBanks banks (a phase a bank), each the region's chunk a writer. A
// launch's rows fill its own chunk (`chunk_bytes`, its config's chunk_size, at
// most the region's; a row counted at its exact width), as many of a block's
// tiles a phase as it has rows (a tile a row). An INT4 payload's values and
// scales for every slot fit the chunks its exact rows would fill.
inline std::optional<SimplePushBuffers> layout_simple_push_buffers(
    const CommsState& s, int64_t blocks, int64_t row_elems, int64_t elem_bytes,
    bool quantize_int4, int64_t chunk_bytes) {
  const SymmetricMemory& m = s.symmetric;
  if (chunk_bytes < 1 || chunk_bytes > m.chunk_bytes) return std::nullopt;
  const int64_t rows_a_chunk = chunk_bytes / (row_elems * elem_bytes);
  if (rows_a_chunk < 1 || blocks > m.simple_blocks || blocks > s.step_blocks ||
      blocks > m.max_blocks ||
      (quantize_int4 && int4_payload_bytes(s.world * rows_a_chunk, row_elems) >
                            s.world * chunk_bytes))
    return std::nullopt;
  const int64_t stride_bank = s.world * m.chunk_bytes;
  return SimplePushBuffers{
      s.rank,
      {m.simple_push_inbox_ptr_array, s.world, rows_a_chunk * row_elems,
       row_elems, int64_t{1}, s.world, static_cast<int>(rows_a_chunk),
       static_cast<int>(row_elems), kSimpleBanks * stride_bank, stride_bank},
      {m.simple_push_counters_ptr_array, s.world, m.max_blocks * s.world,
       int64_t{s.world}, int64_t{1}, static_cast<int>(m.max_blocks), s.world},
      {s.steps +
           static_cast<int>(Protocol::simple_push) * s.step_blocks * kStepWaves,
       int64_t{kStepWaves}, int64_t{1}, static_cast<int>(s.step_blocks),
       kStepWaves},
      {s.status_device, int64_t{1}, kStatusFields},
      s.timeout_ticks,
      // The phase's step: none until the kernel reads it.
      0u};
}

// simple_pull's: as simple_push's, of its own inbox and counters.
inline std::optional<SimplePullBuffers> layout_simple_pull_buffers(
    const CommsState& s, int64_t blocks, int64_t row_elems, int64_t elem_bytes,
    bool quantize_int4, int64_t chunk_bytes) {
  const SymmetricMemory& m = s.symmetric;
  if (chunk_bytes < 1 || chunk_bytes > m.chunk_bytes) return std::nullopt;
  const int64_t rows_a_chunk = chunk_bytes / (row_elems * elem_bytes);
  if (rows_a_chunk < 1 || blocks > m.simple_blocks || blocks > s.step_blocks ||
      blocks > m.max_blocks ||
      (quantize_int4 && int4_payload_bytes(s.world * rows_a_chunk, row_elems) >
                            s.world * chunk_bytes))
    return std::nullopt;
  const int64_t stride_bank = s.world * m.chunk_bytes;
  return SimplePullBuffers{
      s.rank,
      {m.simple_pull_inbox_ptr_array, s.world, rows_a_chunk * row_elems,
       row_elems, int64_t{1}, s.world, static_cast<int>(rows_a_chunk),
       static_cast<int>(row_elems), kSimpleBanks * stride_bank, stride_bank},
      {m.simple_pull_counters_ptr_array, s.world, m.max_blocks * s.world,
       int64_t{s.world}, int64_t{1}, static_cast<int>(m.max_blocks), s.world},
      {s.steps +
           static_cast<int>(Protocol::simple_pull) * s.step_blocks * kStepWaves,
       int64_t{kStepWaves}, int64_t{1}, static_cast<int>(s.step_blocks),
       kStepWaves},
      {s.status_device, int64_t{1}, kStatusFields},
      s.timeout_ticks,
      // The phase's step: none until the kernel reads it.
      0u};
}

// The launch's case, by its config's protocol. LL and Lamport take no chunk
// (`chunk_bytes` 0): a config that gives them one is refused.
inline std::optional<ProtocolBuffers> layout_protocol_buffers(
    const CommsState& s, Protocol protocol, int64_t blocks, int64_t row_elems,
    int64_t elem_bytes, int64_t pack_bytes, bool quantize_int4,
    int64_t chunk_bytes) {
  ProtocolBuffers protocol_buffers;
  protocol_buffers.protocol = protocol;
  switch (protocol) {
    case Protocol::ll: {
      if (chunk_bytes != 0) return std::nullopt;
      const std::optional<LlBuffers> ll = layout_ll_buffers(
          s, blocks, row_elems, elem_bytes, pack_bytes, quantize_int4);
      if (!ll) return std::nullopt;
      protocol_buffers.ll = *ll;
      return protocol_buffers;
    }
    case Protocol::lamport: {
      if (chunk_bytes != 0) return std::nullopt;
      const std::optional<LamportBuffers> lamport =
          layout_lamport_buffers(s, blocks, row_elems, elem_bytes, pack_bytes);
      if (!lamport) return std::nullopt;
      protocol_buffers.lamport = *lamport;
      return protocol_buffers;
    }
    case Protocol::simple_push: {
      const std::optional<SimplePushBuffers> simple_push =
          layout_simple_push_buffers(s, blocks, row_elems, elem_bytes,
                                     quantize_int4, chunk_bytes);
      if (!simple_push) return std::nullopt;
      protocol_buffers.simple_push = *simple_push;
      return protocol_buffers;
    }
    case Protocol::simple_pull: {
      const std::optional<SimplePullBuffers> simple_pull =
          layout_simple_pull_buffers(s, blocks, row_elems, elem_bytes,
                                     quantize_int4, chunk_bytes);
      if (!simple_pull) return std::nullopt;
      protocol_buffers.simple_pull = *simple_pull;
      return protocol_buffers;
    }
  }
  return std::nullopt;
}

// The rows a step of the launch's op carries (its chunk's rows), a kernel
// argument: a Simple protocol's chunk's rows; LL's and Lamport's one row.
inline int chunk_size_m(const ProtocolBuffers& protocol_buffers) {
  switch (protocol_buffers.protocol) {
    case Protocol::ll:
      return 1;
    case Protocol::lamport:
      return 1;
    case Protocol::simple_push:
      return protocol_buffers.simple_push.inbox.size_m;
    case Protocol::simple_pull:
      return protocol_buffers.simple_pull.inbox.size_m;
  }
  return 0;
}

// A zero-copy launch's registered input (InputsBuffer): its slot of the input
// tables and the input's layout.
inline InputsBuffer registered_inputs_buffer(
    const CommsState& s, const void* const* inputs_ptr_array, int64_t stride_m,
    int64_t stride_n, int64_t size_m, int64_t size_n) {
  return InputsBuffer{inputs_ptr_array,
                      s.world,
                      stride_m,
                      stride_n,
                      static_cast<int>(size_m),
                      static_cast<int>(size_n)};
}

// A launch that copies its parts registers no input: the empty buffer.
inline InputsBuffer empty_inputs_buffer() {
  return InputsBuffer{nullptr, 0, 0, 0, 0, 0};
}

}  // namespace hip_custom_communicator::common
