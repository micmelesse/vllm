#pragma once

// Opens the communicator: allocates its buffers and maps every peer's over IPC.
// The Simple inboxes' regions (REGIONS, kernels/primitives/types.cuh) are the
// caller's: simple_blocks blocks', simple_slot_bytes a writer in each bank.

#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>

#include "../ops.h"
#include "types.cuh"
#include "common.h"
#include "constants.cuh"
#include "close.cuh"

namespace hip_custom_communicator::open {

using namespace types;
using namespace constants;

OpenWire open(const std::string& group, int64_t device, int64_t max_rows,
              int64_t max_cols, int64_t simple_blocks,
              int64_t simple_slot_bytes, int64_t input_table_slots,
              double timeout_seconds) {
  c10::intrusive_ptr<c10d::ProcessGroup> process_group;
  try {
    process_group = c10d::resolve_process_group(group);
  } catch (const std::exception&) {
    return {common::error_code(Error::no_such_group), 0, ""};
  }
  const int64_t rank = process_group->getRank();
  const int64_t world = process_group->getSize();
  for (const int64_t v : {rank, world, device})
    if (v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max())
      return {common::error_code(Error::field_out_of_range), 0, ""};
  if (rank < 0 || rank >= world ||
      std::find(kWorlds.begin(), kWorlds.end(), world) == kWorlds.end())
    return {common::error_code(Error::world_not_built), 0, ""};
  if (max_rows < 1 || max_cols < 1 || simple_blocks < 1 ||
      simple_slot_bytes < 1 || input_table_slots < 1)
    return {common::error_code(Error::field_not_positive), 0, ""};
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, static_cast<int>(device)) != hipSuccess) {
    (void)hipGetLastError();
    return {common::error_code(Error::device_not_built), 0, ""};
  }
  const std::string name = prop.gcnArchName;
  const std::string arch = name.substr(0, name.find(':'));
  if (hipSetDevice(static_cast<int>(device)) != hipSuccess)
    return {common::error_code(Error::hip_failed), 0, ""};

  hipFuncAttributes attrs;
  const hipError_t found =
      hipFuncGetAttributes(&attrs, any_all_reduce_kernel());
  (void)hipGetLastError();
  if (found != hipSuccess)
    return {common::error_code(Error::device_not_built), 0, ""};
  int khz = 0, lds = 0, cus = 0, threads_a_cu = 0, wave = 0;
  size_t scratch = 0;
  if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate,
                            static_cast<int>(device)) != hipSuccess ||
      hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize,
                            static_cast<int>(device)) != hipSuccess ||
      hipDeviceGetAttribute(&lds, hipDeviceAttributeMaxSharedMemoryPerBlock,
                            static_cast<int>(device)) != hipSuccess ||
      hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount,
                            static_cast<int>(device)) != hipSuccess ||
      hipDeviceGetAttribute(&threads_a_cu,
                            hipDeviceAttributeMaxThreadsPerMultiProcessor,
                            static_cast<int>(device)) != hipSuccess ||
      hipDeviceGetLimit(&scratch, hipExtLimitScratchMax) != hipSuccess)
    return {common::error_code(Error::hip_failed), 0, ""};
  hipUUID uuid{};
  if (hipDeviceGetUuid(&uuid, static_cast<int>(device)) != hipSuccess)
    return {common::error_code(Error::hip_failed), 0, ""};

  const int64_t max_blocks = int64_t{cus} * (threads_a_cu / wave);
  // A Simple protocol's counters, after its inbox in its buffer.
  const int64_t counters_bytes =
      2 * max_blocks * world * int64_t{sizeof(uint32_t)};

  // LL's rows: 2048 bytes of data a row, a row a block in each bank, a slot a
  // writer. An LL line is half data, so its buffer is twice
  // its data.
  const int64_t slot_bytes = 2048;
  const int64_t ll_blocks = 128;
  const int64_t ll_bytes = kLlBanks * ll_blocks * world * slot_bytes *
                           (kLineBytes / kLinePayloadBytes);
  // Lamport's lines are all data, so its inbox affords longer rows and more: a
  // row holds 1024 threads of 32 bytes at 8 ranks, and there is one for each
  // block of a grid that covers 64 tokens of 7168 at a tile of 1024.
  const int64_t lamport_slot_bytes = 4096;
  const int64_t lamport_blocks = 1024;
  const int64_t lamport_bytes =
      kLamportBanks * lamport_blocks * world * lamport_slot_bytes;
  // The Simple inboxes' regions (REGIONS): no more blocks than the counters
  // hold, and each region where an INT4 payload's scales align.
  if (simple_blocks > max_blocks || simple_slot_bytes % kInt4ScalesAlign != 0)
    return {common::error_code(Error::field_out_of_range), 0, ""};

  const int64_t scratch_shares = 16;

  // The input tables' slots (ZeroCopyInputTables): input_table_slots, the
  // caller's, the most zero-copy launches live graphs hold at once. world
  // pointers a slot.

  auto* s = new CommsState();
  s->group = process_group;
  s->timeout_seconds = timeout_seconds;
  s->rank = static_cast<int>(rank);
  s->world = static_cast<int>(world);
  s->device.index = static_cast<int>(device);
  s->device.arch = arch;
  s->device.wave_size = wave;
  s->device.clock_khz = khz;
  s->max_rows = max_rows;
  s->timeout_ticks =
      static_cast<uint64_t>(timeout_seconds * s->device.clock_khz * 1000);
  // A checked build gives up within seconds, so a hang is a crash that says
  // where it waited, not a stall until the process is killed.
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG)
    s->timeout_ticks = std::min<uint64_t>(
        s->timeout_ticks,
        static_cast<uint64_t>(5.0 * s->device.clock_khz * 1000));
  s->device.lds_bytes = lds;
  s->device.compute_units = cus;
  s->device.threads_a_cu = threads_a_cu;
  s->device.scratch_a_lane = static_cast<int64_t>(scratch) /
                             (int64_t{cus} * threads_a_cu) / scratch_shares;
  SymmetricMemory& symmetric = s->symmetric;
  symmetric.max_blocks = max_blocks;
  LlMemory& ll = symmetric.ll;
  ll.blocks = ll_blocks;
  ll.slot_bytes = slot_bytes;
  ll.bytes = ll_bytes;
  LamportMemory& lamport = symmetric.lamport;
  lamport.blocks = lamport_blocks;
  lamport.slot_bytes = lamport_slot_bytes;
  lamport.bytes = lamport_bytes;
  // A Simple inbox (REGIONS): a block's own region in each of its banks (a
  // step a bank, sync), a slot a writer; its counters after it.
  SimplePushMemory& simple_push = symmetric.simple_push;
  simple_push.blocks = simple_blocks;
  simple_push.slot_bytes = simple_slot_bytes;
  simple_push.inbox_bytes =
      simple_blocks * kSimpleBanks * world * simple_slot_bytes;
  simple_push.counters_bytes = counters_bytes;
  SimplePullMemory& simple_pull = symmetric.simple_pull;
  simple_pull.blocks = simple_blocks;
  simple_pull.slot_bytes = simple_slot_bytes;
  simple_pull.inbox_bytes =
      simple_blocks * kSimpleBanks * world * simple_slot_bytes;
  simple_pull.counters_bytes = counters_bytes;
  s->zero_copy_input_tables.slots = input_table_slots;

  bool made = true;
  const auto allocate = [&](auto*& buffer, int64_t bytes, bool exchanged) {
    void* p = nullptr;
    made =
        made &&
        (exchanged ? hipExtMallocWithFlags(&p, static_cast<size_t>(bytes),
                                           hipDeviceMallocUncached)
                   : hipMalloc(&p, static_cast<size_t>(bytes))) == hipSuccess &&
        hipMemset(p, 0, static_cast<size_t>(bytes)) == hipSuccess;
    buffer = static_cast<std::remove_reference_t<decltype(buffer)>>(p);
  };
  const int64_t ptr_array_bytes = world * int64_t{sizeof(char*)};
  allocate(ll.buffer, ll.bytes, true);
  allocate(lamport.buffer, lamport.bytes, true);
  allocate(simple_push.buffer,
           simple_push.inbox_bytes + simple_push.counters_bytes, true);
  allocate(simple_pull.buffer,
           simple_pull.inbox_bytes + simple_pull.counters_bytes, true);
  made = made && hipMemset(lamport.buffer, kLamportEmpty & 0xff,
                           static_cast<size_t>(lamport.bytes)) == hipSuccess;
  // A checked build fills the Simple protocols' inboxes with 0xff, a NaN in
  // bf16 and fp16 and in an INT4 group's scale, where zeros would read as
  // finite data: a read of what no rank wrote fails a check or a test on its
  // first call. The counters after them, the steps and the other inboxes keep
  // the start their protocols need.
  if (HIP_CUSTOM_COMMUNICATOR_DEBUG)
    made =
        made &&
        hipMemset(simple_push.buffer, 0xff,
                  static_cast<size_t>(simple_push.inbox_bytes)) == hipSuccess &&
        hipMemset(simple_pull.buffer, 0xff,
                  static_cast<size_t>(simple_pull.inbox_bytes)) == hipSuccess;
  allocate(ll.ptr_array, ptr_array_bytes, false);
  allocate(simple_push.inbox_ptr_array, ptr_array_bytes, false);
  allocate(simple_push.counters_ptr_array, ptr_array_bytes, false);
  allocate(simple_pull.inbox_ptr_array, ptr_array_bytes, false);
  allocate(simple_pull.counters_ptr_array, ptr_array_bytes, false);
  // Each protocol's steps (STEPS): a block's waves' slots, its blocks'.
  const auto allocate_steps = [&](uint32_t*& steps, int64_t blocks) {
    allocate(steps, blocks * kStepWaves * int64_t{sizeof(uint32_t)}, false);
  };
  allocate_steps(ll.steps, ll.blocks);
  allocate_steps(lamport.steps, lamport.blocks);
  allocate_steps(simple_push.steps, simple_push.blocks);
  allocate_steps(simple_pull.steps, simple_pull.blocks);
  allocate(s->status_device, kStatusFields * int64_t{sizeof(uint32_t)}, false);
  allocate(s->zero_copy_input_tables.device,
           input_table_slots * world * int64_t{sizeof(void*)}, false);

  // Every buffer's handle, in one message: this device's uuid, then LL's,
  // Lamport's, simple_push's and simple_pull's handles, in that order.
  constexpr size_t kHandleBytes = sizeof(hipIpcMemHandle_t);
  std::string mine(reinterpret_cast<const char*>(&uuid), sizeof(uuid));
  for (char* buffer :
       {ll.buffer, lamport.buffer, simple_push.buffer, simple_pull.buffer}) {
    hipIpcMemHandle_t h{};
    made = made && hipIpcGetMemHandle(&h, buffer) == hipSuccess;
    mine.append(reinterpret_cast<const char*>(&h), kHandleBytes);
  }
  if (!made || hipDeviceSynchronize() != hipSuccess) {
    (void)hipGetLastError();
    (void)close::close(reinterpret_cast<int64_t>(s), true);
    return {common::error_code(Error::hip_failed), 0, ""};
  }

  const std::optional<std::vector<std::string>> everyone =
      common::all_gathered(*process_group, mine, timeout_seconds);
  if (!everyone) {
    (void)close::close(reinterpret_cast<int64_t>(s), true);
    return {common::error_code(Error::exchange_failed), 0, ""};
  }

  std::optional<Error> failed;
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess) failed = Error::hip_failed;
  for (int r = 0; r < world && !failed; ++r)
    for (int d = 0; d < devices && r != rank && !failed; ++d) {
      hipUUID theirs{};
      int reachable = 0;
      if (d == device || hipDeviceGetUuid(&theirs, d) != hipSuccess ||
          std::memcmp(&theirs, (*everyone)[r].data(), sizeof(theirs)) != 0)
        continue;
      if (hipDeviceCanAccessPeer(&reachable, static_cast<int>(device), d) !=
              hipSuccess ||
          reachable == 0)
        failed = Error::peer_not_accessible;
    }
  // Every rank's buffer: this rank's own, and each peer's opened from its
  // handle, the `handle`th of its message.
  const auto open_peers = [&](int handle, char* own) {
    std::vector<char*> addresses(world);
    for (int r = 0; r < world && !failed; ++r) {
      if (r == rank) {
        addresses[r] = own;
        continue;
      }
      hipIpcMemHandle_t h;
      std::memcpy(&h,
                  (*everyone)[r].data() + sizeof(uuid) + handle * kHandleBytes,
                  kHandleBytes);
      void* base = nullptr;
      if (hipIpcOpenMemHandle(&base, h, hipIpcMemLazyEnablePeerAccess) !=
          hipSuccess) {
        failed = Error::peers_not_opened;
        continue;
      }
      addresses[r] = static_cast<char*>(base);
      symmetric.peers.push_back(addresses[r]);
    }
    return addresses;
  };
  // A table of every rank's entry, copied to the device.
  const auto to_device = [&](const void* table, const void* entries,
                             size_t entry_bytes) {
    if (!failed &&
        hipMemcpy(const_cast<void*>(table), entries, world * entry_bytes,
                  hipMemcpyHostToDevice) != hipSuccess)
      failed = Error::hip_failed;
  };
  // A Simple protocol's every rank's counters, after its inbox in each rank's
  // buffer.
  const auto counters_of = [&](const std::vector<char*>& addresses,
                               int64_t inbox_bytes) {
    std::vector<uint32_t*> counters(world);
    for (int r = 0; r < world; ++r)
      counters[r] = reinterpret_cast<uint32_t*>(addresses[r] + inbox_bytes);
    return counters;
  };
  // LL's: a table on the device.
  if (!failed) {
    const std::vector<char*> peers = open_peers(0, ll.buffer);
    to_device(ll.ptr_array, peers.data(), sizeof(char*));
  }
  // Lamport's: on the host, its buffers carry the addresses by value.
  if (!failed) {
    const std::vector<char*> peers = open_peers(1, lamport.buffer);
    for (int r = 0; r < world && !failed; ++r) lamport.inboxes[r] = peers[r];
  }
  // simple_push's: its inboxes' table and its counters', on the device.
  if (!failed) {
    const std::vector<char*> peers = open_peers(2, simple_push.buffer);
    to_device(simple_push.inbox_ptr_array, peers.data(), sizeof(char*));
    if (!failed)
      to_device(simple_push.counters_ptr_array,
                counters_of(peers, simple_push.inbox_bytes).data(),
                sizeof(uint32_t*));
  }
  // simple_pull's: simple_push's, its own.
  if (!failed) {
    const std::vector<char*> peers = open_peers(3, simple_pull.buffer);
    to_device(simple_pull.inbox_ptr_array, peers.data(), sizeof(char*));
    if (!failed)
      to_device(simple_pull.counters_ptr_array,
                counters_of(peers, simple_pull.inbox_bytes).data(),
                sizeof(uint32_t*));
  }
  (void)hipGetLastError();

  const std::optional<std::vector<std::string>> opened = common::all_gathered(
      *process_group, std::string(1, failed ? '0' : '1'), timeout_seconds);
  const bool everyone_opened =
      opened && std::count(opened->begin(), opened->end(), "1") == world;
  if (!everyone_opened) {
    (void)close::close(reinterpret_cast<int64_t>(s), !opened);
    return {common::error_code(failed    ? *failed
                               : !opened ? Error::exchange_failed
                                         : Error::ranks_disagree),
            0, ""};
  }

  return {std::nullopt, reinterpret_cast<int64_t>(s), s->device.arch};
}

}  // namespace hip_custom_communicator::open
