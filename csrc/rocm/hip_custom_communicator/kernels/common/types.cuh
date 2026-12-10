#pragma once

// The types the primitives (common/*.cuh) and their callers share: register and
// memory types, the INT4 and line formats, the status record, the layouts and
// protocols. No function is here: the shared functions are common.cuh's.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>
#include <type_traits>

#include "constants.cuh"

namespace hip_custom_communicator {

#define DINLINE __device__ __forceinline__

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

// A block's connection: its step, then what a protocol keeps with it (STEPS,
// constants.cuh).
using Connection = int32_t[1][1][kConnectionWords];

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

constexpr int kStatusFields = static_cast<int>(StatusField::elapsed_high) + 1;

typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

template <typename U>
constexpr bool kBf16 = sizeof(U) == 2 && std::numeric_limits<U>::digits == 8;

typedef __attribute__((address_space(1))) uint32_t global_u32;
typedef __attribute__((address_space(1))) __fp16 global_f16;

// block: the block's one line (a row of one pack), every thread the same copy,
// at an address uniform over the block, so it is read with scalar loads, which
// wait behind no vector store (a block's connection, CONNECTION).
enum class Layout { tile, run, flat, group_run, group_flat, block };

// How a receiver knows a peer's data has arrived. ll: a flag in every line,
// half the line payload. lamport: the data, its sentinel gone. simple_push:
// the data in the receiver's inbox, then a counter (COUNTERS). simple_pull:
// the data in the sender's own inbox, then a counter; the receiver loads it.
enum class Protocol { ll, lamport, simple_push, simple_pull };

// The elements a thread packs per access in the one-shot's tile. An LL line is
// half data, so exact LL packs no wider than a line's payload; Lamport's is all
// data.
template <Protocol PROTOCOL, bool QUANTIZE_INT4, typename DTYPE, int PACK_BYTES>
constexpr int kTilePackElems =
    QUANTIZE_INT4 || PROTOCOL != Protocol::ll
        ? traits<DTYPE, PACK_BYTES>::N
        : (PACK_BYTES < kLinePayloadBytes ? PACK_BYTES : kLinePayloadBytes) /
              static_cast<int>(sizeof(DTYPE));

// COUNTERS: a Simple protocol's head and tail, a pair a block and peer, in
// each rank's buffer of that protocol after its inbox, polled where they live.
// A block's tail[peer] is the last round peer sent it; its head[peer] the last
// round peer read from it. A round is a tile, named by the block's step.
// simple_push and simple_pull each have their own; no protocol touches
// another's.
enum class Counter : int { tail, head };

// REGIONS, a Simple inbox's layout, fixed at open: [block][bank][slot][chunk],
// a chunk chunk_size bytes, the most a block moves to one peer in one phase.
// Block b writes and reads only its own regions, b's in each bank, so its
// counters and banks (COUNTERS, a primitive's wait) order every access to them,
// whatever the grid and rows of the launches before and after; a launch lays
// only its rows out within a region (a chunk a slot, rows of row_elems; an INT4
// payload's values for every slot, then their scales).
//
// A launch's protocol buffers, read-only: this rank (its slot in every inbox),
// the protocol's inbox (every rank's address, and its layout), the registered
// inputs (ZERO_COPY's), its counters, its steps (STEPS), and the status record
// and wait limit a send or recv waits by. The host lays it out and passes it
// as one kernel argument; stages hand it to send and recv unread.
struct ProtocolBuffers {
  int rank;
  char* const* inbox_ptr_array;
  int inbox_ptr_array_size;
  int64_t inbox_stride_slot, inbox_stride_m, inbox_stride_n;
  int inbox_size_slot, inbox_size_m, inbox_size_n;
  // A Simple inbox's region strides (bytes, REGIONS): block b's region in
  // bank j is at b * inbox_stride_block + j * inbox_stride_bank, its slots
  // and rows (inbox_size_m of them, a chunk's) within it. LL and Lamport,
  // 0: their lines are fixed.
  int64_t inbox_stride_block, inbox_stride_bank;
  // A zero-copy launch's source: every rank's address of the launch's input
  // (its slot of the input tables, filled after the capture, before any
  // replay) and the input's layout, in elements, every rank's the same; a
  // ZERO_COPY recv reads a peer's tile there. Null (and size 0) when the launch
  // is not zero-copy.
  const void* const* inputs_ptr_array;
  int inputs_ptr_array_size;
  int64_t inputs_stride_m, inputs_stride_n;
  int inputs_size_m, inputs_size_n;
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
  // THE PHASE, the Simple protocols' own (the host leaves it 0): this wave's
  // step, held in a register from the launch's first primitive,
  // which reads it from the wave's slot (STEPS), and advanced by each wait,
  // which writes the slot as well; so a send or recv places its tile from a
  // register, and nothing it places from changes within a phase. The
  // kernel's argument is the block's copy, which the primitives keep; the
  // stages hand it on unread.
  uint32_t step;
};

}  // namespace hip_custom_communicator
