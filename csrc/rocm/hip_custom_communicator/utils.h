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

namespace hip_custom_communicator::internal {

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

// A launch's protocol buffers (ProtocolBuffers, kernels/primitives/types.cuh):
// the protocol's inbox laid out for `blocks` blocks and rows of `row_elems`
// elements of `elem_bytes` each, its counters and its steps; none when the
// inbox cannot hold a row. Each protocol has one layout. LL's and Lamport's
// are fixed lines, a row a block, so a row keeps its place from launch to
// launch (their arrival signal is in the data); the Simple protocols' are
// fixed regions (REGIONS), a block's own in each of kSimpleBanks banks (a
// phase a bank, sync), each the region's chunk a writer: a launch's rows fill
// its own chunk (`chunk_bytes`, its config's chunk_size, at most the
// region's; a row counted at its exact width), as many of a block's tiles a
// phase as it has rows (a tile a row); LL and Lamport take none (0). A
// zero-copy launch's registered inputs (`inputs_ptr_array`, a slot of the
// input tables, and the input's layout) go beside the inbox; null when the
// launch is not zero-copy.
inline std::optional<ProtocolBuffers> layout_protocol_buffers(
    const CommsState& s, Protocol protocol, int64_t blocks, int64_t row_elems,
    int64_t elem_bytes, int64_t pack_bytes, bool quantize_int4,
    int64_t chunk_bytes, const void* const* inputs_ptr_array,
    int64_t inputs_stride_m, int64_t inputs_stride_n, int64_t inputs_size_m,
    int64_t inputs_size_n) {
  const SymmetricMemory& m = s.symmetric;
  const int64_t e = elem_bytes;
  int64_t stride_slot = 0, stride_m = 0, size_m = 0, size_n = 0,
          stride_block = 0, stride_bank = 0;
  if (protocol == Protocol::ll || protocol == Protocol::lamport) {
    const bool ll = protocol == Protocol::ll;
    if (ll) {
      // An LL line is half data.
      const int64_t line_pack =
          std::min<int64_t>(pack_bytes, kLinePayloadBytes);
      const int64_t row_lines =
          quantize_int4
              ? (row_elems + kInt4Group - 1) / kInt4Group * kInt4GroupPacks
              : (row_elems * e + line_pack - 1) / line_pack;
      if (chunk_bytes != 0 ||
          row_lines > m.unfenced_slot_bytes / kLinePayloadBytes ||
          blocks > m.unfenced_blocks)
        return std::nullopt;
    } else if (chunk_bytes != 0 ||
               (row_elems * e + pack_bytes - 1) / pack_bytes * pack_bytes >
                   m.unfenced_slot_bytes ||
               blocks > m.lamport_blocks) {
      return std::nullopt;
    }
    const int64_t blocks = ll ? m.unfenced_blocks : m.lamport_blocks;
    const int64_t banks = ll ? kLlBanks : kLamportBanks;
    stride_slot = banks * blocks * (m.unfenced_slot_bytes / e);
    stride_m = m.unfenced_slot_bytes / e;
    size_m = banks * blocks, size_n = m.unfenced_slot_bytes / e;
  } else {
    // The launch's chunk's rows: an INT4 payload's values and scales for
    // every slot fit the chunks its exact rows would fill.
    if (chunk_bytes < 1 || chunk_bytes > m.chunk_bytes) return std::nullopt;
    const int64_t rows_a_chunk = chunk_bytes / (row_elems * e);
    if (rows_a_chunk < 1 || blocks > m.simple_blocks ||
        blocks > s.step_blocks || blocks > m.max_blocks ||
        (quantize_int4 &&
         int4_payload_bytes(s.world * rows_a_chunk, row_elems) >
             s.world * chunk_bytes))
      return std::nullopt;
    stride_slot = rows_a_chunk * row_elems, stride_m = row_elems;
    size_m = rows_a_chunk, size_n = row_elems;
    stride_bank = s.world * m.chunk_bytes;
    stride_block = kSimpleBanks * stride_bank;
  }
  char* const* const inbox_ptr_array =
      protocol == Protocol::ll            ? m.unfenced_ptr_array
      : protocol == Protocol::lamport     ? m.lamport_ptr_array
      : protocol == Protocol::simple_push ? m.simple_push_inbox_ptr_array
                                          : m.simple_pull_inbox_ptr_array;
  uint32_t* const* const counters_ptr_array =
      protocol == Protocol::simple_pull ? m.simple_pull_counters_ptr_array
                                        : m.simple_push_counters_ptr_array;
  uint32_t* const steps =
      s.steps + static_cast<int>(protocol) * s.step_blocks * kStepWaves;
  return ProtocolBuffers{
      s.rank, inbox_ptr_array, s.world, stride_slot, stride_m, int64_t{1},
      s.world, static_cast<int>(size_m), static_cast<int>(size_n), stride_block,
      stride_bank, inputs_ptr_array, inputs_ptr_array == nullptr ? 0 : s.world,
      inputs_stride_m, inputs_stride_n, static_cast<int>(inputs_size_m),
      static_cast<int>(inputs_size_n), counters_ptr_array, s.world,
      m.max_blocks * s.world, int64_t{s.world}, int64_t{1},
      static_cast<int>(m.max_blocks), s.world, steps, int64_t{kStepWaves},
      int64_t{1}, static_cast<int>(s.step_blocks), kStepWaves, s.status_device,
      int64_t{1}, kStatusFields, s.timeout_ticks,
      // The phase's step: none until the kernel reads it.
      0u};
}

}  // namespace hip_custom_communicator::internal
