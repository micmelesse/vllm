#pragma once

// TIMING ONLY (exp/ablate-core): ABLATE_CODEC, the INT4 encode and decode are a
// word copied, no arithmetic; ABLATE_MEETING, recv_reduce_send's INT4 two-shot
// takes its own part for every writer's, no shared memory, no barrier.
#ifndef HIP_CUSTOM_COMMUNICATOR_ABLATE_CODEC
  #define HIP_CUSTOM_COMMUNICATOR_ABLATE_CODEC 0
#endif
#ifndef HIP_CUSTOM_COMMUNICATOR_ABLATE_MEETING
  #define HIP_CUSTOM_COMMUNICATOR_ABLATE_MEETING 1
#endif

// THE CONSTANTS host, kernels and primitives agree on: the layout's values.
// Values only: no function is defined here.

#include <cstdint>
#include <limits>

#include "types.cuh"

namespace hip_custom_communicator::kernels::primitives::constants {

// A wave's threads (gfx9: every kernel is built for 64-lane waves), and the
// widest access a thread makes, a pack's bytes.
constexpr int kWaveSize = 64;
constexpr int kPackBytes = 16;

// Lamport's sentinel: an inbox position holds it until its data arrives. It is
// a NaN in bf16 and fp16, and a sent 0xffff becomes 0x7fff, also a NaN, so
// data never carries it.
constexpr uint16_t kLamportEmpty = 0xffff;

// STEPS: a block's step names its rounds, a round a tile: the next after the
// last (0 is none). LL writes it in every line and waits for it; Lamport takes
// its bank from it; the Simple protocols post it to their counters. It is the
// protocol's memory, kept between calls and launches: a slot a block and wave,
// kStepWaves a block, each written by its wave alone (a store need not land
// before its wave goes on, so two waves storing one slot could leave the
// older step last). send reads its wave's slot; recv reads it, advances it
// and writes it back, and wave 0 writes the same step to the slots of the
// waves the launch's block does not have, so every slot of a block holds the
// block's step when a launch ends, whatever the next launch's block size. The
// Simple protocols' step is a phase's, held in a register (its buffers'
// step): each wave reads its slot at the launch's first primitive,
// and each wait advances the register and has wave 0 write the block's step
// to all of the block's slots, a lane a slot (one writer, so no older step
// lands last). A leaf takes the step as a Connection (types.cuh), its first
// word.
// LL alternates two banks; Lamport three, so a bank it re-armed is written
// again only after this rank's sends two tiles later, and the next tile's recv
// polls before those: a poll that returns has the wave's earlier stores, the
// re-arm, behind it (recv_lamport), so nothing waits for the re-arm. The wrap
// skips 0 and keeps consecutive steps in different banks of two and of three
// (0xfffffffe, then 3).
constexpr int kConnectionWords = 4;
constexpr int kStepWaves = 16;
constexpr int kLlBanks = 2;
constexpr int kLamportBanks = 3;
constexpr int kSimpleBanks = 2;
constexpr uint32_t kLastStep = 0xfffffffeu;
// No step: a launch's Lamport leaves have not read the block's yet.
constexpr uint32_t kStepNotRead = 0xffffffffu;

#ifndef HIP_CUSTOM_COMMUNICATOR_DEBUG
  #define HIP_CUSTOM_COMMUNICATOR_DEBUG 0
#endif

constexpr int kInt4Group = 32;
constexpr int kInt4Lowest = -8;
constexpr int kInt4Highest = 7;
constexpr int kInt4WordBytes = 4;
constexpr int kInt4ScaleBytes = 2;
constexpr uint32_t kInt4ZeroWord = 0x88888888u;

constexpr int kInt4GroupPacks = kInt4Group / (2 * kInt4WordBytes);

// A Simple two-shot's part: a rank's share of a tile, its lanes
// (threads_per_block / world) by bytes_per_thread. The ops cut their ranges in
// parts; the leaves lay a part out (INT4: whole groups a lane).
template <typename DTYPE, int WORLD, int BYTES_PER_THREAD,
          int THREADS_PER_BLOCK>
inline constexpr int kSimplePartN =
    THREADS_PER_BLOCK / WORLD * BYTES_PER_THREAD /
    static_cast<int>(sizeof(DTYPE));
// The unit a Simple range is cut in: a pack (exact) or a group (INT4).
template <typename DTYPE, bool QUANTIZE_INT4>
inline constexpr int kSimpleUnitN =
    QUANTIZE_INT4 ? kInt4Group : kPackBytes / static_cast<int>(sizeof(DTYPE));

// Whether an INT4 two-shot sums a tile in one lane group's registers, every
// rank's part of it in each thread, quantized once and sent to every rank
// (true), or a lane group a rank, reduced across them (false). Measured on
// gfx950 against release: the register sum is 1 to 6 us faster at TP 4 and
// 3.5 to 5 us slower at TP 8, where each thread holds 8 ranks' parts.
template <int WORLD>
inline constexpr bool kInt4SumInRegisters = WORLD <= 4;

constexpr int64_t kInt4ScalesAlign = 256;
constexpr int kLineBytes = 16;
constexpr int kLinePayloadBytes = kLineBytes / 2;

// The status region's fields.
constexpr int kStatusFields =
    static_cast<int>(types::StatusField::elapsed_high) + 1;

// A 16-bit type with 8 significand digits is bf16.
template <typename U>
constexpr bool kBf16 = sizeof(U) == 2 && std::numeric_limits<U>::digits == 8;

// The elements an LL thread packs per access in the one-shot's tile. An LL
// line is half data, so exact LL packs no wider than a line's payload; an INT4
// payload packs whole packs.
template <bool QUANTIZE_INT4, typename DTYPE, int PACK_BYTES>
constexpr int kLlPackElems =
    QUANTIZE_INT4
        ? types::traits<DTYPE, PACK_BYTES>::N
        : (PACK_BYTES < kLinePayloadBytes ? PACK_BYTES : kLinePayloadBytes) /
              static_cast<int>(sizeof(DTYPE));

}  // namespace hip_custom_communicator::kernels::primitives::constants
