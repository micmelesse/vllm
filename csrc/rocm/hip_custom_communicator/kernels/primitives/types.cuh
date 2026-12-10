#pragma once

// THE TYPES host, kernels and primitives agree on: pack types, the protocols,
// the status and counter fields, and a launch's protocol buffers. Types only:
// the values are constants.cuh's, and no function is defined here.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace hip_custom_communicator {

template <typename DTYPE, int VEC_SIZE>
struct __align__(sizeof(DTYPE) * VEC_SIZE) vec {
  DTYPE d[VEC_SIZE];
};

template <typename DTYPE, int PACK_BYTES>
struct traits {
  static constexpr int N = PACK_BYTES / sizeof(DTYPE);
};

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) u32x4 global_u32x4;
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

// A pack's raw bytes, moved in one access.
template <int BYTES>
using raw_t = std::conditional_t<
    BYTES == 16, u32x4,
    std::conditional_t<BYTES == 8, u32x2,
                       std::conditional_t<BYTES == 4, uint32_t, uint16_t>>>;

enum class Where : uint32_t {
  start = 1,
  peer_barrier,
};

enum class FlagState : uint32_t {
  clear = 0,
  arrived = 1,
};

enum class FaultState : uint32_t {
  none = 0,
  writing = 1,
  written = 2,
};

enum class StatusField : int {
  abort,
  state,
  where,
  rank,
  block,
  peer,
  count,
  want,
  elapsed_low,

  elapsed_high,
};

typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

typedef __attribute__((address_space(1))) uint32_t global_u32;
typedef __attribute__((address_space(1))) __fp16 global_f16;

// How a receiver knows a peer's data has arrived. ll: a flag in every line,
// half the line payload. lamport: the data, its sentinel gone. simple_push:
// the data in the receiver's inbox, then a counter (COUNTERS). simple_pull:
// the data in the sender's own inbox, then a counter; the receiver loads it.
enum class Protocol { ll, lamport, simple_push, simple_pull };

// COUNTERS: a Simple protocol's head and tail, a pair a block and peer, in
// each rank's buffer of that protocol after its inbox, polled where they live.
// A block's tail[peer] is the last round peer sent it; its head[peer] the last
// round peer read from it. A round is a tile, named by the block's step.
// simple_push and simple_pull each have their own; no protocol touches
// another's.
enum class Counter : int { tail, head };

// A POINTER TABLE READ ON THE DEVICE: a rank's pointer an entry, in constant
// memory (address space 4). A launch's tables are ProtocolBuffers' *_ptr_array;
// a leaf reads an entry as ((InboxTable)inbox_ptr_array)[rank].
typedef char* InboxPtr;
typedef const void* InputsPtr;
typedef uint32_t* CountersPtr;
typedef const __attribute__((address_space(4))) InboxPtr* InboxTable;
typedef const __attribute__((address_space(4))) InputsPtr* InputsTable;
typedef const __attribute__((address_space(4))) CountersPtr* CountersTable;

// REGIONS, a Simple inbox's layout, fixed at open: [block][bank][slot][chunk],
// a chunk chunk_size bytes, the most a block moves to one peer in one phase.
// Block b writes and reads only its own regions, b's in each bank, so its
// counters and banks (COUNTERS, a primitive's wait) order every access to them,
// whatever the grid and rows of the launches before and after; a launch lays
// only its rows out within a region (a chunk a slot, rows of row_elems; an INT4
// payload's values for every slot, then their scales).

// A LAUNCH'S PROTOCOL BUFFERS: the memory its protocol works in. A sum
// (ProtocolBuffers): a case a protocol, each its own struct holding every
// field its leaves read and no other; no case knows another. The host lays the
// launch's case out and passes the sum as one kernel argument; an op hands it
// to the primitives, whose dispatch gives each leaf its own case.

// LL's: this rank (its slot in every inbox), every rank's inbox and its lines'
// layout (fixed: a row a block, a bank a step), the block's steps (STEPS), and
// the status record and wait limit a recv polls by.
struct LlBuffers {
  int rank;
  char* const* inbox_ptr_array;
  int inbox_ptr_array_size;
  int64_t inbox_stride_slot, inbox_stride_m, inbox_stride_n;
  int inbox_size_slot, inbox_size_m, inbox_size_n;
  uint32_t* steps_ptr;
  int64_t steps_stride_block, steps_stride_wave;
  int steps_size_block, steps_size_wave;
  uint32_t* status_ptr;
  int64_t status_stride_field;
  int status_size_field;
  uint64_t timeout_ticks;
};

// Lamport's: this rank, every rank's inbox and its rows' layout (fixed: a row
// a block, a bank a step, armed with the sentinel), the block's steps (STEPS),
// and the status record and wait limit a recv polls by.
struct LamportBuffers {
  int rank;
  char* const* inbox_ptr_array;
  int inbox_ptr_array_size;
  int64_t inbox_stride_slot, inbox_stride_m, inbox_stride_n;
  int inbox_size_slot, inbox_size_m, inbox_size_n;
  uint32_t* steps_ptr;
  int64_t steps_stride_block, steps_stride_wave;
  int steps_size_block, steps_size_wave;
  uint32_t* status_ptr;
  int64_t status_stride_field;
  int status_size_field;
  uint64_t timeout_ticks;
};

// simple_push's: this rank, every rank's inbox with its regions (REGIONS:
// block b's region in bank j is at b * inbox_stride_block +
// j * inbox_stride_bank bytes, its slots and rows within it), every rank's
// counters (COUNTERS), the block's steps (STEPS), the status record and wait
// limit a wait polls by, and the phase: this wave's step, held in a register
// from the launch's first primitive, which reads it from the wave's slot, and
// advanced by each wait, which writes the slot as well; the host leaves it 0.
struct SimplePushBuffers {
  int rank;
  char* const* inbox_ptr_array;
  int inbox_ptr_array_size;
  int64_t inbox_stride_slot, inbox_stride_m, inbox_stride_n;
  int inbox_size_slot, inbox_size_m, inbox_size_n;
  int64_t inbox_stride_block, inbox_stride_bank;
  uint32_t* const* counters_ptr_array;
  int counters_ptr_array_size;
  int64_t counters_stride_kind, counters_stride_block, counters_stride_peer;
  int counters_size_block, counters_size_peer;
  uint32_t* steps_ptr;
  int64_t steps_stride_block, steps_stride_wave;
  int steps_size_block, steps_size_wave;
  uint32_t* status_ptr;
  int64_t status_stride_field;
  int status_size_field;
  uint64_t timeout_ticks;
  uint32_t step;
};

// simple_pull's: as simple_push's, of its own inbox and counters: a sender
// writes its own inbox and a receiver loads from it.
struct SimplePullBuffers {
  int rank;
  char* const* inbox_ptr_array;
  int inbox_ptr_array_size;
  int64_t inbox_stride_slot, inbox_stride_m, inbox_stride_n;
  int inbox_size_slot, inbox_size_m, inbox_size_n;
  int64_t inbox_stride_block, inbox_stride_bank;
  uint32_t* const* counters_ptr_array;
  int counters_ptr_array_size;
  int64_t counters_stride_kind, counters_stride_block, counters_stride_peer;
  int counters_size_block, counters_size_peer;
  uint32_t* steps_ptr;
  int64_t steps_stride_block, steps_stride_wave;
  int steps_size_block, steps_size_wave;
  uint32_t* status_ptr;
  int64_t status_stride_field;
  int status_size_field;
  uint64_t timeout_ticks;
  uint32_t step;
};

struct ProtocolBuffers {
  Protocol protocol;
  union {
    LlBuffers ll;
    LamportBuffers lamport;
    SimplePushBuffers simple_push;
    SimplePullBuffers simple_pull;
  };
};

// WHERE A LAUNCH'S PARTS ARE READ FROM, a sum (InputsBuffers), a choice of
// the launch and not of its protocol. copied: each rank copies its parts into
// an inbox, so there is nothing more to know. registered (a ZERO_COPY
// launch): every rank's address of the launch's input (its slot of the input
// tables, filled after the capture, before any replay) and the input's
// layout, in elements, every rank's the same; a recv reads a peer's tile
// there.
enum class Inputs { copied, registered };

struct CopiedInputsBuffer {};

struct RegisteredInputsBuffer {
  const void* const* ptr_array;
  int ptr_array_size;
  int64_t stride_m, stride_n;
  int size_m, size_n;
};

struct InputsBuffers {
  Inputs inputs;
  union {
    CopiedInputsBuffer copied;
    RegisteredInputsBuffer registered;
  };
};

}  // namespace hip_custom_communicator
