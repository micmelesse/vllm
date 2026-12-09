#pragma once

// Gives back the input table slots of a captured graph that is gone
// (InputTables).

#include "../../ops.h"
#include "../types.cuh"
#include "../utils.h"

// When a registered graph is gone: its slots go back to the tables, to be
// taken by a later capture. The caller's promise is that the graph is never
// replayed again. Local: each rank releases its own graph's slots.
ErrorCode hip_custom_communicator_release_graph(int64_t state, int64_t graph) {
  using namespace hip_custom_communicator;
  using namespace hip_custom_communicator::internal;
  if (state == 0) return error_code(Error::not_open);
  CommsState& s = *reinterpret_cast<CommsState*>(state);
  InputTables& tables = s.input_tables;
  const auto it = tables.graphs.find(graph);
  if (it == tables.graphs.end()) return error_code(Error::graph_unknown);
  tables.released.insert(tables.released.end(), it->second.begin(),
                         it->second.end());
  tables.graphs.erase(it);
  return std::nullopt;
}
