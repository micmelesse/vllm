#pragma once

// Closes the communicator and frees its buffers.

#include "../ops.h"
#include "types.cuh"
#include "common.h"

namespace hip_custom_communicator::close {

using namespace types;

ErrorCode close(int64_t state, bool alone) {
  if (state == 0) return common::error_code(Error::not_open);
  auto* s = reinterpret_cast<CommsState*>(state);
  ErrorCode first;
  if (!alone && !common::all_gathered(*s->group, "1", s->timeout_seconds)) {
    first = common::error_code(Error::exchange_failed);
    alone = true;
  }
  std::vector<char*> borrowed = s->symmetric.peers;
  for (const auto& [handle, base] : s->zero_copy_input_tables.opened)
    borrowed.push_back(base);
  for (char* base : borrowed)
    if (hipIpcCloseMemHandle(base) != hipSuccess) {
      (void)hipGetLastError();
      if (!first) first = common::error_code(Error::hip_failed);
    }
  if (!alone && !common::all_gathered(*s->group, "1", s->timeout_seconds) &&
      !first)
    first = common::error_code(Error::exchange_failed);
  for (const void* p :
       {static_cast<const void*>(s->symmetric.ll.buffer),
        static_cast<const void*>(s->symmetric.ll.ptr_array),
        static_cast<const void*>(s->symmetric.ll.steps),
        static_cast<const void*>(s->symmetric.lamport.buffer),
        static_cast<const void*>(s->symmetric.lamport.steps),
        static_cast<const void*>(s->symmetric.simple_push.buffer),
        static_cast<const void*>(s->symmetric.simple_push.inbox_ptr_array),
        static_cast<const void*>(s->symmetric.simple_push.counters_ptr_array),
        static_cast<const void*>(s->symmetric.simple_push.steps),
        static_cast<const void*>(s->symmetric.simple_pull.buffer),
        static_cast<const void*>(s->symmetric.simple_pull.inbox_ptr_array),
        static_cast<const void*>(s->symmetric.simple_pull.counters_ptr_array),
        static_cast<const void*>(s->symmetric.simple_pull.steps),
        static_cast<const void*>(s->status_device),
        static_cast<const void*>(s->zero_copy_input_tables.device)})
    if (p != nullptr && hipFree(const_cast<void*>(p)) != hipSuccess) {
      (void)hipGetLastError();
      if (!first) first = common::error_code(Error::hip_failed);
    }
  delete s;
  return first;
}

}  // namespace hip_custom_communicator::close
