#pragma once

// Registers the inputs a CUDA graph captured with every peer
// (ZeroCopyInputTables).

#include "../ops.h"
#include "types.cuh"
#include "common.h"

namespace hip_custom_communicator::register_graph {

using namespace types;

// The exchange of the pending inputs and the tables' fill, apart from
// register_graph so register_graph releases the capture's slots in one place
// on every error.
inline ErrorCode register_pending(CommsState& s) {
  constexpr size_t kHandleBytes = sizeof(hipIpcMemHandle_t);
  constexpr size_t kEntryBytes = kHandleBytes + sizeof(int64_t);
  const std::vector<const void*>& pending = s.zero_copy_input_tables.pending;
  bool made = true;
  // Each input as its allocation's handle and its offset in it.
  std::string mine;
  for (const void* input : pending) {
    void* base = nullptr;
    hipIpcMemHandle_t h{};
    made = made &&
           hipPointerGetAttribute(
               &base, HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
               reinterpret_cast<hipDeviceptr_t>(const_cast<void*>(input))) ==
               hipSuccess &&
           hipIpcGetMemHandle(&h, base) == hipSuccess;
    const int64_t offset =
        static_cast<const char*>(input) - static_cast<const char*>(base);
    mine.append(reinterpret_cast<const char*>(&h), kHandleBytes);
    mine.append(reinterpret_cast<const char*>(&offset), sizeof(offset));
  }
  (void)hipGetLastError();

  // Every rank says whether it made its entries and how many it recorded, so
  // ranks that recorded different launches refuse rather than pair the wrong
  // handles.
  const int64_t count = static_cast<int64_t>(pending.size());
  std::string header(1, made ? '1' : '0');
  header.append(reinterpret_cast<const char*>(&count), sizeof(count));
  const std::optional<std::vector<std::string>> headers =
      common::all_gathered(*s.group, header, s.timeout_seconds);
  if (!headers) return common::error_code(Error::exchange_failed);
  if (!made) return common::error_code(Error::hip_failed);
  for (const std::string& h : *headers)
    if (h != header) return common::error_code(Error::ranks_disagree);
  if (count == 0) return std::nullopt;
  const std::optional<std::vector<std::string>> everyone =
      common::all_gathered(*s.group, mine, s.timeout_seconds);
  if (!everyone) return common::error_code(Error::exchange_failed);

  std::vector<const void*> tables(static_cast<size_t>(count * s.world),
                                  nullptr);
  for (int64_t i = 0; i < count; ++i)
    for (int r = 0; r < s.world; ++r) {
      if (r == s.rank) {
        tables[i * s.world + r] = pending[i];
        continue;
      }
      const char* entry = (*everyone)[r].data() + i * kEntryBytes;
      const std::vector<char> key(entry, entry + kHandleBytes);
      int64_t offset = 0;
      std::memcpy(&offset, entry + kHandleBytes, sizeof(offset));
      auto it = s.zero_copy_input_tables.opened.find(key);
      if (it == s.zero_copy_input_tables.opened.end()) {
        hipIpcMemHandle_t h;
        std::memcpy(&h, key.data(), sizeof(h));
        void* base = nullptr;
        if (hipIpcOpenMemHandle(&base, h, hipIpcMemLazyEnablePeerAccess) !=
            hipSuccess) {
          (void)hipGetLastError();
          return common::error_code(Error::hip_failed);
        }
        it = s.zero_copy_input_tables.opened
                 .emplace(key, static_cast<char*>(base))
                 .first;
      }
      tables[i * s.world + r] = it->second + offset;
    }
  // Each pending input's table into its own slot: a released slot taken
  // again sits anywhere, so the slots are not one run.
  for (int64_t i = 0; i < count; ++i)
    if (hipMemcpy(s.zero_copy_input_tables.device +
                      s.zero_copy_input_tables.pending_slots[i] * s.world,
                  tables.data() + i * s.world, s.world * sizeof(void*),
                  hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipGetLastError();
      return common::error_code(Error::hip_failed);
    }
  return std::nullopt;
}

// After a capture, before any replay: every rank's captured inputs exchanged
// and their slots filled, and the slots filed under `graph`, the id the
// caller gives the captured graph, which owns them until release_graph. A
// collective: every rank calls it after the same capture.
ErrorCode register_graph(int64_t state, int64_t graph) {
  if (state == 0) return common::error_code(Error::not_open);
  CommsState& s = *reinterpret_cast<CommsState*>(state);
  ZeroCopyInputTables& tables = s.zero_copy_input_tables;
  const ErrorCode error = tables.graphs.count(graph)
                              ? common::error_code(Error::field_out_of_range)
                              : register_pending(s);
  // On an error, the capture's slots go back unregistered: no graph replays
  // them.
  if (error)
    tables.released.insert(tables.released.end(), tables.pending_slots.begin(),
                           tables.pending_slots.end());
  else
    tables.graphs.emplace(graph, tables.pending_slots);
  tables.pending.clear();
  tables.pending_slots.clear();
  return error;
}

}  // namespace hip_custom_communicator::register_graph
