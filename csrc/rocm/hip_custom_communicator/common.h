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

// A Simple chunk's rows: as many as chunk_bytes holds, a row counted at what
// crosses: exact, its elements; INT4, its payload (values and scales, every
// writer's slot together, as the inbox lays them out).
constexpr int64_t simple_rows_a_chunk(int64_t world, int64_t row_elems,
                                      int64_t elem_bytes, bool quantize_int4,
                                      int64_t chunk_bytes) {
  if (!quantize_int4) return chunk_bytes / (row_elems * elem_bytes);
  int64_t rows =
      chunk_bytes / (row_elems / 2 + int4_groups(row_elems) * kInt4ScaleBytes);
  while (rows > 0 &&
         int4_payload_bytes(world * rows, row_elems) > world * chunk_bytes)
    --rows;
  return rows;
}

// The chunk_bytes of `rows` Simple chunk rows (simple_rows_a_chunk's
// inverse: it gives `rows` back, or fewer).
constexpr int64_t simple_chunk_bytes(int64_t rows, int64_t row_elems,
                                     int64_t elem_bytes, bool quantize_int4) {
  return quantize_int4
             ? rows * (row_elems / 2 + int4_groups(row_elems) * kInt4ScaleBytes)
             : rows * row_elems * elem_bytes;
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
// kSimpleBanks banks (a phase a bank), each the region's chunk a writer. A
// launch's rows fill its own chunk (`chunk_bytes`, its config's chunk_size, at
// most the region's; a row counted at its exact width), as many of a block's
// tiles a phase as it has rows (a tile a row). An INT4 payload's values and
// scales for every slot fit the chunks its exact rows would fill.
inline std::optional<SimplePushBuffers> layout_simple_push_buffers(
    const CommsState& s, int64_t blocks, int64_t row_elems, int64_t elem_bytes,
    bool quantize_int4, int64_t chunk_bytes) {
  const SimplePushMemory& m = s.symmetric.simple_push;
  if (chunk_bytes < 1 || chunk_bytes > m.chunk_bytes) return std::nullopt;
  const int64_t rows_a_chunk = simple_rows_a_chunk(
      s.world, row_elems, elem_bytes, quantize_int4, chunk_bytes);
  if (rows_a_chunk < 1 || blocks > m.blocks || blocks > s.symmetric.max_blocks)
    return std::nullopt;
  const int64_t stride_bank = s.world * m.chunk_bytes;
  return SimplePushBuffers{
      s.rank,
      {m.inbox_ptr_array, s.world, rows_a_chunk * row_elems, row_elems,
       int64_t{1}, s.world, static_cast<int>(rows_a_chunk),
       static_cast<int>(row_elems), kSimpleBanks * stride_bank, stride_bank},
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
    const CommsState& s, int64_t blocks, int64_t row_elems, int64_t elem_bytes,
    bool quantize_int4, int64_t chunk_bytes) {
  const SimplePullMemory& m = s.symmetric.simple_pull;
  if (chunk_bytes < 1 || chunk_bytes > m.chunk_bytes) return std::nullopt;
  const int64_t rows_a_chunk = simple_rows_a_chunk(
      s.world, row_elems, elem_bytes, quantize_int4, chunk_bytes);
  if (rows_a_chunk < 1 || blocks > m.blocks || blocks > s.symmetric.max_blocks)
    return std::nullopt;
  const int64_t stride_bank = s.world * m.chunk_bytes;
  return SimplePullBuffers{
      s.rank,
      {m.inbox_ptr_array, s.world, rows_a_chunk * row_elems, row_elems,
       int64_t{1}, s.world, static_cast<int>(rows_a_chunk),
       static_cast<int>(row_elems), kSimpleBanks * stride_bank, stride_bank},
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
