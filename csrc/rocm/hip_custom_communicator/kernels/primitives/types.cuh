#pragma once

// THE TYPES host, kernels and primitives agree on: pack types, the protocols,
// the status and counter fields, and a launch's protocol buffers. Types only:
// the values are constants.cuh's, and no function is defined here.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

// THE WAIT TIMER, a measurement build only (0 everywhere else): each Simple
// wait's spin timed (wall clock ticks, 100 MHz) into the launch's buffers, and
// the kernel prints a few blocks' totals at its end.
#ifndef HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER
  #define HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER 0
#endif

namespace hip_custom_communicator::kernels::primitives::types {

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

// THE PROTOCOLS, how a receiver knows a peer's data has arrived, each its own
// buffers, leaves and kernels. ll: a flag in every line, half the line
// payload. lamport: the data, its sentinel gone. simple_push: the data in the
// receiver's inbox, then a counter (COUNTERS). simple_pull: the data in the
// sender's own inbox, then a counter; the receiver loads it.

// COUNTERS: a Simple protocol's head and tail, a pair a block and peer, in
// each rank's buffer of that protocol after its inbox, polled where they live.
// A block's tail[peer] is the last round peer sent it; its head[peer] the last
// round peer read from it. A round is a tile, named by the block's step.
// simple_push and simple_pull each have their own; no protocol touches
// another's.
enum class Counter : int { tail, head };

// A POINTER TABLE READ ON THE DEVICE: a rank's pointer an entry, in constant
// memory (address space 4). A launch's tables are its buffers' *_ptr_array;
// a leaf reads an entry as ((InboxTable)inbox_ptr_array)[rank].
typedef char* InboxPtr;
typedef const void* ZeroCopyInputPtr;
typedef uint32_t* CountersPtr;
typedef const __attribute__((address_space(4))) InboxPtr* InboxTable;
typedef const __attribute__((address_space(4)))
ZeroCopyInputPtr* ZeroCopyInputsTable;
typedef const __attribute__((address_space(4))) CountersPtr* CountersTable;

// REGIONS, a Simple inbox's layout, fixed at open: [block][bank][slot], a
// slot the most a block's step moves to one peer (the table's widest,
// inbox_bytes_per_peer, common.cuh).
// Block b writes and reads only its own regions, b's in each bank, so its
// counters and banks (COUNTERS, a primitive's wait) order every access to them,
// whatever the grid and rows of the launches before and after; a launch lays
// only its rows out within a region (a step's passes a slot, a pass a row; an
// INT4 payload's values for every slot, then their scales).

// A LAUNCH'S PROTOCOL BUFFERS: the memory its protocol works in, a struct a
// protocol, each holding every buffer its leaves read and no other; no
// protocol's knows another's. A buffer is its address with its own strides and
// sizes (every rank's: ptr_array). The host lays the launch's out and passes it
// as one argument to its protocol's kernel, which hands it to its leaves.

// The most ranks a launch has: what a buffer that holds a value a rank is
// sized for.
inline constexpr int kMaxWorld = 8;

// LL's: this rank (its slot in every inbox), every rank's inbox and its lines'
// layout (fixed: a row a block, a bank a step), the block's steps (STEPS), and
// the status record and wait limit a recv polls by.
struct LlBuffers {
  int rank;
  struct {
    char* const* ptr_array;
    int ptr_array_size;
    int64_t stride_slot, stride_m, stride_n;
    int size_slot, size_m, size_n;
  } inbox;
  struct {
    uint32_t* ptr;
    int64_t stride_block, stride_wave;
    int size_block, size_wave;
  } steps;
  struct {
    uint32_t* ptr;
    int64_t stride_field;
    int size_field;
  } status;
  uint64_t timeout_ticks;
};

// Lamport's: this rank, every rank's inbox and its rows' layout (fixed: a row
// a block, a bank a step, armed with the sentinel) and the block's steps
// (STEPS). The leaves only read it: the step a launch's leaves hand each
// other is the op's. A recv's poll has no limit, so there is no status
// record and no wait limit here.
struct LamportBuffers {
  int rank;
  struct {
    // Every rank's inbox, by value: a leaf that read an address from the
    // table in memory waited 770 to 1,530 cycles for it before its first
    // store. `own` is this rank's.
    char* ptrs[kMaxWorld];
    char* own;
    int64_t stride_slot, stride_m, stride_n;
    int size_slot, size_m, size_n;
  } inbox;
  struct {
    uint32_t* ptr;
    int64_t stride_block, stride_wave;
    int size_block, size_wave;
  } steps;
};

// simple_push's: this rank, every rank's inbox with its regions (REGIONS:
// block b's region in bank j is at b * stride_block + j * stride_bank bytes,
// its slots and rows within it), every rank's counters (COUNTERS), the block's
// steps (STEPS), the status record and wait limit a wait polls by, and the
// phase: this wave's step, held in a register from the launch's first
// primitive, which reads it from the wave's slot, and advanced by each wait,
// which writes the slot as well; the host leaves it 0.
struct SimplePushBuffers {
  int rank;
  struct {
    char* const* ptr_array;
    int ptr_array_size;
    int64_t stride_slot, stride_m, stride_n;
    int size_slot, size_m, size_n;
    int64_t stride_block, stride_bank;
  } inbox;
  struct {
    uint32_t* const* ptr_array;
    int ptr_array_size;
    int64_t stride_kind, stride_block, stride_peer;
    int size_block, size_peer;
  } counters;
  struct {
    uint32_t* ptr;
    int64_t stride_block, stride_wave;
    int size_block, size_wave;
  } steps;
  struct {
    uint32_t* ptr;
    int64_t stride_field;
    int size_field;
  } status;
  uint64_t timeout_ticks;
  uint32_t step;
#if HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER
  // recv_reduce_send's waits, then recv_copy's.
  uint64_t waited_reduce = 0, waited_copy = 0;
#endif
};

// simple_pull's: as simple_push's, of its own inbox and counters: a sender
// writes its own inbox and a receiver loads from it.
struct SimplePullBuffers {
  int rank;
  struct {
    char* const* ptr_array;
    int ptr_array_size;
    int64_t stride_slot, stride_m, stride_n;
    int size_slot, size_m, size_n;
    int64_t stride_block, stride_bank;
  } inbox;
  struct {
    uint32_t* const* ptr_array;
    int ptr_array_size;
    int64_t stride_kind, stride_block, stride_peer;
    int size_block, size_peer;
  } counters;
  struct {
    uint32_t* ptr;
    int64_t stride_block, stride_wave;
    int size_block, size_wave;
  } steps;
  struct {
    uint32_t* ptr;
    int64_t stride_field;
    int size_field;
  } status;
  uint64_t timeout_ticks;
  uint32_t step;
#if HIP_CUSTOM_COMMUNICATOR_WAIT_TIMER
  // recv_reduce_send's waits, then recv_copy's.
  uint64_t waited_reduce = 0, waited_copy = 0;
#endif
};

// A ZERO_COPY LAUNCH'S INPUTS, a choice of the launch and not of its
// protocol: not this rank's input tensor but every rank's address of its input
// (the launch's slot of the zero-copy input tables, filled after the capture,
// before any replay) and the input's layout, in elements, every rank's the
// same; a recv reads a peer's tile there, not from an inbox. A launch that
// copies its parts has none (size 0), and no kernel of it reads it.
struct ZeroCopyInputs {
  const void* const* ptr_array;
  int ptr_array_size;
  int64_t stride_m, stride_n;
  int size_m, size_n;
};

}  // namespace hip_custom_communicator::kernels::primitives::types
