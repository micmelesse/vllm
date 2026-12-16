# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import atexit
import functools
import json
import os
import signal
import threading
import warnings
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import IntEnum
from pathlib import Path
from types import FrameType
from typing import Any, Literal, cast, final, get_args

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

__all__ = [
    "HipCustomCommunicator",
    "AllReduceConfig",
    "AllReduceSimplePushConfig",
    "AllReduceSimplePullConfig",
    "AllReduceLLConfig",
    "AllReduceLamportConfig",
    "AllReduceAddRmsNormConfig",
    "AllReduceAddRmsNormSimplePushConfig",
    "AllReduceAddRmsNormSimplePullConfig",
    "AllReduceAddRmsNormLamportConfig",
    "AllReduceAddRmsNormLLConfig",
    "AllReduceAddAttnResRmsNormConfig",
    "AllReduceAddAttnResRmsNormSimplePushConfig",
    "AllReduceAddAttnResRmsNormSimplePullConfig",
    "AllReduceAddAttnResRmsNormLamportConfig",
    "AllReduceAddAttnResRmsNormLLConfig",
    "get_hip_custom_communicator",
]

Op = Literal[
    "all_reduce",
    "all_reduce_add_rms_norm",
    "all_reduce_add_attn_res_rms_norm",
]

Quantization = Literal["exact", "int4"]


AllReduceAlgorithm = Literal[
    "one_shot",
    "two_shot",
]

AllReduceAddRmsNormAlgorithm = Literal[
    "one_shot",
    "two_shot",
]

AllReduceAddAttnResRmsNormAlgorithm = Literal[
    "one_shot",
    "two_shot",
]

ABANDON_WAIT_S = 2.0

_EXIT_SIGNALS = (signal.SIGTERM, signal.SIGINT)

_exit_hooks_installed = False

SignalHandler = Callable[[int, FrameType | None], None] | int | None

_DTYPES: Mapping[str, torch.dtype] = {
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f32": torch.float32,
}

_INPUT_DTYPES = (torch.float16, torch.bfloat16)

_WEIGHT_DTYPES = (torch.float32,)

_PACK_BYTES = 16

_TABLE = Path(__file__).with_name("hip_custom_communicator.json")

_TABLE_KEYS = ("inputs", "configs", "picks")

_QUALIFIED = "hip_custom_communicator."

_MODES: Mapping[Quantization, str] = {"exact": "exact", "int4": "quantized"}

_DTYPE_BYTES: Mapping[str, int] = {"bf16": 2, "f16": 2, "fp16": 2, "f32": 4}

# kInt4ScalesAlign: an INT4 payload's scales start at a multiple of it, and a
# Simple inbox's slot is whole multiples of it.
_INT4_SCALES_ALIGN = 256

# AN INT4 PAYLOAD: kInt4Group values a group, a kInt4ScaleBytes scale each
# (kernels/primitives/constants.cuh).
_INT4_GROUP = 32
_INT4_SCALE_BYTES = 2

# AN LL ROW: a block's in each bank, slot_bytes (open.cuh) of data a writer, in
# lines of kLinePayloadBytes; an INT4 group takes kInt4GroupPacks lines
# (kernels/primitives/constants.cuh).
_LL_ROW_BYTES = 2048
# A wave: the gfx9 wave the builds compile for (builds.py's WAVE_SIZE).
_WAVE_SIZE = 64
# The blocks that share a row at most (RowPart::kMaxParts).
_ROW_PARTS = 4
_LINE_PAYLOAD_BYTES = 8
_INT4_GROUP_LINES = 4


def _ll_groups_fit(
    world: int,
    peers_per_group: int,
    threads_per_block: int,
    bytes_per_thread: int,
    int4: bool,
) -> bool:
    """LL's groups at `world`: peers_per_group divides the world, its
    world / peers_per_group groups divide the block's threads into whole
    waves, and a group's pass fits an LL row (the host's layout_ll_buffers,
    common.h; 2-byte elements)."""
    if world % peers_per_group:
        return False
    groups_per_block = world // peers_per_group
    if threads_per_block % groups_per_block:
        return False
    threads_per_group = threads_per_block // groups_per_block
    if threads_per_group % _WAVE_SIZE:
        return False
    elems_per_group = threads_per_group * bytes_per_thread // 2
    lines = (
        -(-elems_per_group // _INT4_GROUP) * _INT4_GROUP_LINES
        if int4
        else -(-elems_per_group * 2 // _LINE_PAYLOAD_BYTES)
    )
    return lines <= _LL_ROW_BYTES // _LINE_PAYLOAD_BYTES


# A LAMPORT ROW: a block's in each bank, lamport_slot_bytes (open.cuh) a writer,
# all data.
_LAMPORT_ROW_BYTES = 4096


def _lamport_block_fits(
    world: int, bytes_per_thread: int, threads_per_block: int, int4: bool
) -> bool:
    """Lamport's block at `world`: whole waves a peer, each thread moving whole
    units (a pack, or INT4 a group), a peer's threads' units within an inbox
    row (the host's lamport_block_fits, common.h)."""
    unit = 2 * _INT4_GROUP if int4 else _PACK_BYTES
    if bytes_per_thread % unit or threads_per_block % (_WAVE_SIZE * world):
        return False
    row_bytes_per_thread = (
        bytes_per_thread // 4 + bytes_per_thread // unit * _INT4_SCALE_BYTES
        if int4
        else bytes_per_thread
    )
    return threads_per_block // world * row_bytes_per_thread <= _LAMPORT_ROW_BYTES


TORCH_COLLECTIVE_TIMEOUT_SECONDS = 600.0

Status = Literal["disabled", "open", "capturing", "broken", "abandoned", "closed"]

_open_communicators: "weakref.WeakSet[HipCustomCommunicator]" = weakref.WeakSet()


class Error(IntEnum):
    not_contiguous = 0
    dtype_not_built = 1
    world_not_built = 2
    row_not_packs = 3
    grid_not_resident = 5
    device_not_built = 7
    weight_not_built = 9
    no_such_kernel = 10
    not_built = 12
    launch_out_of_range = 13
    field_not_positive = 14
    field_not_this_templates = 15
    inner_stride_not_one = 17
    row_stride_not_packs = 18
    no_such_quantization = 19
    quantization_not_supported = 20
    block_too_large = 21
    lds_too_large = 22
    scratch_too_large = 23
    inbox_too_small = 24
    pack_out_of_range = 25
    hip_failed = 26
    not_on_device = 27
    shape_mismatch = 28
    dtype_mismatch = 29
    not_aligned = 30
    inputs_overlap_outputs = 31
    field_out_of_range = 32
    view_past_region = 33
    tables_full = 34
    ranks_disagree = 35
    not_open = 36
    field_missing = 37
    no_such_group = 38
    exchange_failed = 39
    peer_not_accessible = 40
    peers_not_opened = 41
    no_such_protocol = 42
    graph_unknown = 43
    peers_per_group_do_not_divide_world = 44
    row_past_step = 45

    no_problem_size = 100
    no_tuned_table = 101
    groups_disagree = 102
    disabled = 103
    broken = 104
    not_two_d = 105
    forced_incomplete = 106
    capture_not_open = 107
    close_while_capturing = 108
    wrong_device = 109
    tuned_table_unsound = 113
    capture_raised = 119


# THE ALL-REDUCE'S CONFIGS, a type a protocol: the type is the protocol (the
# tuned table's tag), its fields its knobs, in the table's order. Each runs on
# its own op (all_reduce.cuh).
#
# THE CHAIN, thread to call (kernels/primitives/common.cuh, THE SPLIT): the
# knobs are bytes_per_thread, threads_per_block, the tile's bytes and
# blocks_per_grid; every other level is derived. Bytes are input bytes at
# every level, INT4 included.
# THE TILES. A tile is a piece of a loop sized to fit a memory, and is named
# for it, <memory>_tile. Its size is the control; the count is derived.
#   register tile        one pass, bytes_per_block = bytes_per_thread x
#                        threads_per_block; of the AttnRes blocks,
#                        attn_res_blocks_per_register_tile
#   shared memory tile   rows_per_shared_memory_tile by cols_per_ (the fused
#                        ops'): whole rows, or a part of one that its blocks
#                        share (Lamport)
#   inbox tile           bytes_per_inbox_tile (plain Simple's): whole passes
# and, derived:
#   passes_per_inbox_tile = bytes_per_inbox_tile / bytes_per_block
#   bytes_per_round = bytes_per_inbox_tile x blocks_per_grid
#   rows_per_band = ceil(rows_per_call / blocks_per_grid)
#   two-shot: bytes_per_part = bytes_per_inbox_tile / world, a rank's part;
#       bytes_per_lane_group = bytes_per_block / world, a pass of a part
# Plain LL and Lamport have no tile knob: their exchange is their inbox's.


# The all-reduce on simple_push: one-shot or two-shot, exact or INT4.
# A block is one row of threads_per_block threads, a pass of
# bytes_per_thread each; a step is an inbox tile, bytes_per_inbox_tile of input,
# whole passes; the grid is blocks_per_grid blocks, each a region of the Simple
# inbox and taking steps b, b + grid, ...
@dataclass(frozen=True)
class AllReduceSimplePushConfig:
    algorithm: AllReduceAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    bytes_per_inbox_tile: int
    waves_per_eu: int
    blocks_per_grid: int


# The all-reduce on simple_pull: simple_push's knobs. A captured exact
# two-shot reads its peers' inputs where they are (zero-copy).
@dataclass(frozen=True)
class AllReduceSimplePullConfig:
    algorithm: AllReduceAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    bytes_per_inbox_tile: int
    waves_per_eu: int
    blocks_per_grid: int


# The all-reduce with RMSNorm on simple_push: one-shot or two-shot, exact or
# INT4. A block is one row of threads_per_block threads, a pass
# threads_per_block by bytes_per_thread; the grid is blocks_per_grid blocks,
# each a region of the Simple inbox and a band of whole rows; a step is
# rows_per_shared_memory_tile rows of cols_per_shared_memory_tile, the stage,
# one sync round (all_reduce_add_rms_norm_simple_push).
@dataclass(frozen=True)
class AllReduceAddRmsNormSimplePushConfig:
    algorithm: AllReduceAddRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    rows_per_shared_memory_tile: int
    cols_per_shared_memory_tile: int
    waves_per_eu: int
    blocks_per_grid: int


# The all-reduce with RMSNorm on simple_pull: simple_push's knobs. A captured
# exact two-shot's first shot reads its peers' inputs where they are
# (zero-copy; all_reduce_add_rms_norm_simple_pull).
@dataclass(frozen=True)
class AllReduceAddRmsNormSimplePullConfig:
    algorithm: AllReduceAddRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    rows_per_shared_memory_tile: int
    cols_per_shared_memory_tile: int
    waves_per_eu: int
    blocks_per_grid: int


# The all-reduce with AttnRes and RMSNorm on simple_push: one-shot or
# two-shot, exact or INT4. A block is one row of
# threads_per_block threads, a pass threads_per_block by bytes_per_thread; its
# softmax takes attn_res_blocks_per_register_tile AttnRes blocks a step
# (add_attn_res_rms_norm.cuh); the grid is blocks_per_grid blocks, each a
# region of the Simple inbox and a band of whole rows; a step is
# rows_per_shared_memory_tile rows of cols_per_shared_memory_tile, the stage,
# one sync round (all_reduce_add_attn_res_rms_norm_simple_push).
@dataclass(frozen=True)
class AllReduceAddAttnResRmsNormSimplePushConfig:
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    attn_res_blocks_per_register_tile: int
    rows_per_shared_memory_tile: int
    cols_per_shared_memory_tile: int
    waves_per_eu: int
    blocks_per_grid: int


# The all-reduce with AttnRes and RMSNorm on simple_pull: simple_push's
# knobs. A captured exact two-shot's first shot reads its peers' inputs where
# they are (zero-copy; all_reduce_add_attn_res_rms_norm_simple_pull).
@dataclass(frozen=True)
class AllReduceAddAttnResRmsNormSimplePullConfig:
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    attn_res_blocks_per_register_tile: int
    rows_per_shared_memory_tile: int
    cols_per_shared_memory_tile: int
    waves_per_eu: int
    blocks_per_grid: int


# The all-reduce with RMSNorm on Lamport: one-shot or two-shot, exact or
# INT4. The knobs are the all-reduce's Lamport's, the grid's blocks a band of
# whole rows each; the op's threads move bytes_per_thread each too.
# A step is rows_per_shared_memory_tile rows of cols_per_shared_memory_tile,
# the stage, several of the protocol's exchanges.
@dataclass(frozen=True)
class AllReduceAddRmsNormLamportConfig:
    algorithm: AllReduceAddRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    rows_per_shared_memory_tile: int
    cols_per_shared_memory_tile: int
    waves_per_eu: int
    blocks_per_grid: int

    def runs_at(self, world: int) -> bool:
        """Built and launched at the worlds its block fits (_lamport_block_fits)."""
        return _lamport_block_fits(
            world,
            self.bytes_per_thread,
            self.threads_per_block,
            self.quantization == "int4",
        )


# The all-reduce with RMSNorm on LL: the one-shot, or the two-shot
# (peers_per_group 1), exact or INT4. A block is
# world / peers_per_group groups (rows) of threads, each group
# peers_per_group peers', its threads moving a pass of bytes_per_thread
# each; the grid is blocks_per_grid blocks, a band of whole
# rows each.
# A step is rows_per_shared_memory_tile rows of cols_per_shared_memory_tile,
# the stage, several of the protocol's exchanges.
@dataclass(frozen=True)
class AllReduceAddRmsNormLLConfig:
    algorithm: AllReduceAddRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    peers_per_group: int
    rows_per_shared_memory_tile: int
    cols_per_shared_memory_tile: int
    waves_per_eu: int
    blocks_per_grid: int

    def runs_at(self, world: int) -> bool:
        """Built and launched at the worlds its groups fit (_ll_groups_fit)."""
        return _ll_groups_fit(
            world,
            self.peers_per_group,
            self.threads_per_block,
            self.bytes_per_thread,
            self.quantization == "int4",
        )


# The all-reduce with AttnRes and RMSNorm on Lamport: RMSNorm on Lamport's
# knobs, and its softmax's AttnRes blocks a step.
# On Lamport alone, a cols_per_shared_memory_tile shorter than a row shares the
# row: its blocks, ceil(cols_per_row / cols_per_shared_memory_tile) of them
# (at most 4), take a part each, exchange their parts' sums for the softmax and
# the norm, and one exchange is saved where attn_res_blocks_per_register_tile is
# past num_blocks.
@dataclass(frozen=True)
class AllReduceAddAttnResRmsNormLamportConfig:
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    attn_res_blocks_per_register_tile: int
    rows_per_shared_memory_tile: int
    cols_per_shared_memory_tile: int
    waves_per_eu: int
    blocks_per_grid: int

    def runs_at(self, world: int) -> bool:
        """Built and launched at the worlds its block fits (_lamport_block_fits)."""
        return _lamport_block_fits(
            world,
            self.bytes_per_thread,
            self.threads_per_block,
            self.quantization == "int4",
        )


# The all-reduce with AttnRes and RMSNorm on LL: RMSNorm on LL's knobs, and
# its softmax's AttnRes blocks a step.
@dataclass(frozen=True)
class AllReduceAddAttnResRmsNormLLConfig:
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    peers_per_group: int
    attn_res_blocks_per_register_tile: int
    rows_per_shared_memory_tile: int
    cols_per_shared_memory_tile: int
    waves_per_eu: int
    blocks_per_grid: int

    def runs_at(self, world: int) -> bool:
        """Built and launched at the worlds its groups fit (_ll_groups_fit)."""
        return _ll_groups_fit(
            world,
            self.peers_per_group,
            self.threads_per_block,
            self.bytes_per_thread,
            self.quantization == "int4",
        )


# The all-reduce on Lamport: 16-byte packs, exact or INT4. The knobs: the bytes
# a thread moves of a part (whole packs; INT4 whole groups, 64 bytes), the
# block's threads (whole waves a peer: a multiple of 64 by world; a peer's
# threads' part fits an inbox row, _lamport_block_fits), the compiler's waves
# an EU, and the grid's blocks, any whole number from 1, each taking ranges b,
# b + grid, ... (a grid past the inbox's rows or the resident blocks is
# refused).
@dataclass(frozen=True)
class AllReduceLamportConfig:
    algorithm: AllReduceAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    waves_per_eu: int
    blocks_per_grid: int

    def runs_at(self, world: int) -> bool:
        """Built and launched at the worlds its block fits (_lamport_block_fits)."""
        return _lamport_block_fits(
            world,
            self.bytes_per_thread,
            self.threads_per_block,
            self.quantization == "int4",
        )


# The all-reduce on LL: the one-shot, or the two-shot (peers_per_group 1, a group
# a peer's), exact or INT4. A block is
# world / peers_per_group groups (rows) of threads, each group
# peers_per_group peers', its threads moving a pass of bytes_per_thread each;
# the grid is blocks_per_grid blocks, each taking exchanges b, b + grid, ...
# Each knob a whole number from 1, checked by the host and by builds.py.
@dataclass(frozen=True)
class AllReduceLLConfig:
    algorithm: AllReduceAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    peers_per_group: int
    waves_per_eu: int
    blocks_per_grid: int

    def runs_at(self, world: int) -> bool:
        """Built and launched at the worlds its groups fit (_ll_groups_fit)."""
        return _ll_groups_fit(
            world,
            self.peers_per_group,
            self.threads_per_block,
            self.bytes_per_thread,
            self.quantization == "int4",
        )


AllReduceConfig = (
    AllReduceSimplePushConfig
    | AllReduceSimplePullConfig
    | AllReduceLLConfig
    | AllReduceLamportConfig
)
AllReduceAddRmsNormConfig = (
    AllReduceAddRmsNormSimplePushConfig
    | AllReduceAddRmsNormSimplePullConfig
    | AllReduceAddRmsNormLamportConfig
    | AllReduceAddRmsNormLLConfig
)
AllReduceAddAttnResRmsNormConfig = (
    AllReduceAddAttnResRmsNormSimplePushConfig
    | AllReduceAddAttnResRmsNormSimplePullConfig
    | AllReduceAddAttnResRmsNormLamportConfig
    | AllReduceAddAttnResRmsNormLLConfig
)
Config = AllReduceConfig | AllReduceAddRmsNormConfig | AllReduceAddAttnResRmsNormConfig


def _holds_row(config: Config, cols: int) -> bool:
    """Its shared memory tile holds a row of `cols`, or its blocks share one
    (AttnRes on Lamport, at most _ROW_PARTS of them). A plain all-reduce has no
    such tile."""
    match config:
        case AllReduceAddAttnResRmsNormLamportConfig():
            return cols <= _ROW_PARTS * config.cols_per_shared_memory_tile
        case (
            AllReduceAddRmsNormSimplePushConfig()
            | AllReduceAddRmsNormSimplePullConfig()
            | AllReduceAddRmsNormLamportConfig()
            | AllReduceAddRmsNormLLConfig()
            | AllReduceAddAttnResRmsNormSimplePushConfig()
            | AllReduceAddAttnResRmsNormSimplePullConfig()
            | AllReduceAddAttnResRmsNormLLConfig()
        ):
            return cols <= config.cols_per_shared_memory_tile
        case _:
            return True


@dataclass(frozen=True)
class TunedInput:
    op: Op
    residual: bool | None
    mode: str
    world: int
    hidden: int
    tokens: int
    dtype: str


@dataclass(frozen=True)
class TunedTable:
    picks: dict[TunedInput, Config]
    configs: tuple[Config, ...]
    answers: dict[tuple, tuple[TunedInput, Config] | None] = field(
        default_factory=dict, compare=False, repr=False
    )

    def nearest(
        self,
        op: Op,
        residual: bool | None,
        quantization: Quantization,
        world: int,
        rows: int,
        cols: int,
    ) -> tuple[TunedInput, Config] | None:
        """The config tuned for the input nearest to this call, of those that
        hold its rows. None: none does."""
        question = (op, residual, quantization, world, rows, cols)
        if question in self.answers:
            return self.answers[question]
        tuned = [
            (i, c)
            for i, c in self.picks.items()
            if i.op == op
            and i.residual == residual
            and i.mode == _MODES[quantization]
            and i.world == world
            and _holds_row(c, cols)
        ]
        if not tuned:
            self.answers[question] = None
            return None
        width = min((i.hidden for i, _ in tuned), key=lambda h: abs(h - cols))
        answer = min(
            ((i, c) for i, c in tuned if i.hidden == width),
            key=lambda ic: (abs(ic[0].tokens * width - rows * cols), ic[0].tokens),
        )
        self.answers[question] = answer
        return answer

    def all_reduce_kernel_config(
        self,
        kind: type[AllReduceConfig],
        algorithm: AllReduceAlgorithm,
        rows: int,
        cols: int,
        quantization: Quantization,
        world: int,
    ) -> AllReduceConfig | None:
        """The all-reduce config of type `kind` and `algorithm` that runs a
        call of `rows` by `cols` moving `quantization`: the one picked nearest
        the call, or the table's first if none is picked, its quantization the
        call's where it has a build of it. An INT4 call takes an exact config
        made INT4 where no INT4 one of the kind is tuned. None: the table has
        no build of it."""

        # A config's build: the config with its launch's knobs (its grid, its
        # step) zeroed, so configs that differ only in them are one build.
        def strip_launch(c: AllReduceConfig) -> AllReduceConfig:
            match c:
                case AllReduceLamportConfig() | AllReduceLLConfig():
                    return replace(c, blocks_per_grid=0)
                case AllReduceSimplePushConfig() | AllReduceSimplePullConfig():
                    return replace(c, blocks_per_grid=0, bytes_per_inbox_tile=0)

        configs: list[AllReduceConfig] = []
        for c in self.configs:
            match c:
                case (
                    AllReduceSimplePushConfig()
                    | AllReduceSimplePullConfig()
                    | AllReduceLLConfig()
                    | AllReduceLamportConfig()
                ):
                    configs.append(c)
        builds = {strip_launch(c) for c in configs}

        def takes(c: AllReduceConfig, moving: Quantization) -> bool:
            match c:
                case AllReduceLLConfig() | AllReduceLamportConfig():
                    runs = c.runs_at(world)
                case _:
                    runs = True
            return (
                type(c) is kind
                and c.algorithm == algorithm
                and c.quantization == moving
                and runs
                and _holds_row(c, cols)
                and strip_launch(replace(c, quantization=quantization)) in builds
            )

        for moving in (quantization, "exact") if quantization == "int4" else ("exact",):
            found: list[tuple[TunedInput, AllReduceConfig]] = []
            for i, pick in self.picks.items():
                match pick:
                    case (
                        AllReduceSimplePushConfig()
                        | AllReduceSimplePullConfig()
                        | AllReduceLLConfig()
                        | AllReduceLamportConfig()
                    ) if i.world == world and takes(pick, moving):
                        found.append((i, pick))
            config: AllReduceConfig | None
            if found:
                width = min((i.hidden for i, _ in found), key=lambda h: abs(h - cols))
                _, config = min(
                    ((i, c) for i, c in found if i.hidden == width),
                    key=lambda ic: (
                        abs(ic[0].tokens * ic[0].hidden - rows * cols),
                        ic[0].tokens,
                    ),
                )
            else:
                config = next((c for c in configs if takes(c, moving)), None)
            if config is not None:
                return replace(config, quantization=quantization)
        return None

    def add_rms_norm_kernel_config(
        self,
        kind: type[AllReduceAddRmsNormConfig],
        algorithm: AllReduceAddRmsNormAlgorithm,
        rows: int,
        cols: int,
        quantization: Quantization,
        world: int,
    ) -> AllReduceAddRmsNormConfig | None:
        """The all-reduce with RMSNorm's config of type `kind` and `algorithm`
        that runs a call of `rows` by `cols` moving `quantization`: the one
        picked nearest the call, or the table's first if none is picked, its
        quantization the call's where it has a build of it. An INT4 call takes
        an exact config made INT4 where no INT4 one of the kind is tuned.
        None: the table has no build of it."""
        configs: list[AllReduceAddRmsNormConfig] = []
        for c in self.configs:
            match c:
                case (
                    AllReduceAddRmsNormSimplePushConfig()
                    | AllReduceAddRmsNormSimplePullConfig()
                    | AllReduceAddRmsNormLamportConfig()
                    | AllReduceAddRmsNormLLConfig()
                ):
                    configs.append(c)

        def strip_launch(c: AllReduceAddRmsNormConfig) -> AllReduceAddRmsNormConfig:
            """A config's build: the config with its launch's knobs zeroed."""
            match c:
                case AllReduceAddRmsNormLamportConfig() | AllReduceAddRmsNormLLConfig():
                    return replace(c, blocks_per_grid=0)
                case (
                    AllReduceAddRmsNormSimplePushConfig()
                    | AllReduceAddRmsNormSimplePullConfig()
                ):
                    return replace(c, blocks_per_grid=0)

        builds = {strip_launch(c) for c in configs}

        def takes(c: AllReduceAddRmsNormConfig, moving: Quantization) -> bool:
            match c:
                case AllReduceAddRmsNormLLConfig() | AllReduceAddRmsNormLamportConfig():
                    runs = c.runs_at(world)
                case _:
                    runs = True
            return (
                type(c) is kind
                and c.algorithm == algorithm
                and c.quantization == moving
                and runs
                and _holds_row(c, cols)
                and strip_launch(replace(c, quantization=quantization)) in builds
            )

        for moving in (quantization, "exact") if quantization == "int4" else ("exact",):
            found: list[tuple[TunedInput, AllReduceAddRmsNormConfig]] = []
            for i, pick in self.picks.items():
                match pick:
                    case (
                        AllReduceAddRmsNormSimplePushConfig()
                        | AllReduceAddRmsNormSimplePullConfig()
                        | AllReduceAddRmsNormLamportConfig()
                        | AllReduceAddRmsNormLLConfig()
                    ) if i.world == world and takes(pick, moving):
                        found.append((i, pick))
            config: AllReduceAddRmsNormConfig | None
            if found:
                width = min((i.hidden for i, _ in found), key=lambda h: abs(h - cols))
                _, config = min(
                    ((i, c) for i, c in found if i.hidden == width),
                    key=lambda ic: (
                        abs(ic[0].tokens * ic[0].hidden - rows * cols),
                        ic[0].tokens,
                    ),
                )
            else:
                config = next((c for c in configs if takes(c, moving)), None)
            if config is not None:
                return replace(config, quantization=quantization)
        return None

    def add_attn_res_rms_norm_kernel_config(
        self,
        kind: type[AllReduceAddAttnResRmsNormConfig],
        algorithm: AllReduceAddAttnResRmsNormAlgorithm,
        rows: int,
        cols: int,
        quantization: Quantization,
        world: int,
    ) -> AllReduceAddAttnResRmsNormConfig | None:
        """The all-reduce with AttnRes and RMSNorm's config of type `kind` and
        `algorithm` that runs a call of `rows` by `cols` moving
        `quantization`: the one picked nearest the call, or the table's first
        if none is picked, its quantization the call's where it has a build of
        it. An INT4 call takes an exact config made INT4 where no INT4 one of
        the kind is tuned. None: the table has no build of it."""
        configs: list[AllReduceAddAttnResRmsNormConfig] = []
        for c in self.configs:
            match c:
                case (
                    AllReduceAddAttnResRmsNormSimplePushConfig()
                    | AllReduceAddAttnResRmsNormSimplePullConfig()
                    | AllReduceAddAttnResRmsNormLamportConfig()
                    | AllReduceAddAttnResRmsNormLLConfig()
                ):
                    configs.append(c)

        def strip_launch(
            c: AllReduceAddAttnResRmsNormConfig,
        ) -> AllReduceAddAttnResRmsNormConfig:
            """A config's build: the config with its launch's knobs zeroed."""
            match c:
                case (
                    AllReduceAddAttnResRmsNormLamportConfig()
                    | AllReduceAddAttnResRmsNormLLConfig()
                ):
                    return replace(c, blocks_per_grid=0)
                case (
                    AllReduceAddAttnResRmsNormSimplePushConfig()
                    | AllReduceAddAttnResRmsNormSimplePullConfig()
                ):
                    return replace(c, blocks_per_grid=0)

        builds = {strip_launch(c) for c in configs}

        def takes(c: AllReduceAddAttnResRmsNormConfig, moving: Quantization) -> bool:
            match c:
                case (
                    AllReduceAddAttnResRmsNormLLConfig()
                    | AllReduceAddAttnResRmsNormLamportConfig()
                ):
                    runs = c.runs_at(world)
                case _:
                    runs = True
            return (
                type(c) is kind
                and c.algorithm == algorithm
                and c.quantization == moving
                and runs
                and _holds_row(c, cols)
                and strip_launch(replace(c, quantization=quantization)) in builds
            )

        for moving in (quantization, "exact") if quantization == "int4" else ("exact",):
            found: list[tuple[TunedInput, AllReduceAddAttnResRmsNormConfig]] = []
            for i, pick in self.picks.items():
                match pick:
                    case (
                        AllReduceAddAttnResRmsNormSimplePushConfig()
                        | AllReduceAddAttnResRmsNormSimplePullConfig()
                        | AllReduceAddAttnResRmsNormLamportConfig()
                        | AllReduceAddAttnResRmsNormLLConfig()
                    ) if i.world == world and takes(pick, moving):
                        found.append((i, pick))
            config: AllReduceAddAttnResRmsNormConfig | None
            if found:
                width = min((i.hidden for i, _ in found), key=lambda h: abs(h - cols))
                _, config = min(
                    ((i, c) for i, c in found if i.hidden == width),
                    key=lambda ic: (
                        abs(ic[0].tokens * ic[0].hidden - rows * cols),
                        ic[0].tokens,
                    ),
                )
            else:
                config = next((c for c in configs if takes(c, moving)), None)
            if config is not None:
                return replace(config, quantization=quantization)
        return None


@dataclass
class Lifecycle:
    status: Status = "closed"
    error: Error | None = None
    detail: str = ""
    # What a capture recorded, a line a launch: every rank must record the
    # same, or a replay's rounds do not meet.
    captured: list[str] = field(default_factory=list)
    # The captures made so far: the next captured graph's id.
    graphs: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    teardown: threading.Lock = field(default_factory=threading.Lock)

    def holds(self) -> bool:
        return self.status in ("open", "capturing", "broken")


@dataclass(frozen=True)
class CommsState:
    handle: int
    arch: str
    tuned_table: TunedTable


@dataclass(frozen=True, eq=False)
class Arguments:
    cpu_group: ProcessGroup
    device_group: ProcessGroup
    device: torch.device
    timeout_seconds: float
    max_rows: int
    max_cols: int
    quantization: Quantization
    tuned_path: Path

    @functools.cached_property
    def world(self) -> int:
        return self.device_group.size()

    @functools.cached_property
    def rank(self) -> int:
        return self.device_group.rank()


def read_tuned_table(path: Path, arch: str) -> TunedTable | Error:
    """The tuned table of `arch` in the file at `path`: read, parsed as JSON
    and decoded (_decode_tuned_table); or the error, logged."""
    try:
        tables = json.loads(path.read_text())
    except OSError as e:
        logger.error(
            "HipCustomCommunicator open: %s: %s",
            Error.no_tuned_table.name,
            f"{path} cannot be read ({e})",
        )
        return Error.no_tuned_table
    except ValueError as e:
        logger.error(
            "HipCustomCommunicator open: %s: %s",
            Error.tuned_table_unsound.name,
            f"{path} is not JSON ({e})",
        )
        return Error.tuned_table_unsound
    try:
        return _decode_tuned_table(tables, path, arch)
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        logger.error(
            "HipCustomCommunicator open: %s: %s",
            Error.tuned_table_unsound.name,
            f"{path}: {type(e).__name__}: {e}",
        )
        return Error.tuned_table_unsound


def _decode_tuned_table(tables: Any, path: Path, arch: str) -> TunedTable | Error:
    """The tuned table of `arch` from the parsed file `tables`: its configs,
    each decoded into its type by its kernel and protocol, and its tuned
    inputs, each with the config it picks, every op, residual, world and mode
    picked for; or the error, logged."""
    if arch not in tables:
        logger.error(
            "HipCustomCommunicator open: %s: %s",
            Error.no_tuned_table.name,
            f"{path} has no table for {arch}",
        )
        return Error.no_tuned_table
    raw = tables[arch]
    if list(raw) != list(_TABLE_KEYS):
        logger.error(
            "HipCustomCommunicator open: %s: %s",
            Error.tuned_table_unsound.name,
            f"the tuned table's keys are {list(raw)}, not {list(_TABLE_KEYS)}",
        )
        return Error.tuned_table_unsound
    configs: list[Config] = []
    for i, c in enumerate(raw["configs"]):
        where = f"the tuned table: configs[{i}]"
        # A config's type by its kernel and protocol (the tuned table's tag).
        decoded: Config | str
        match c.get("kernel"), c.get("protocol"):
            case "all_reduce", "simple_push":
                decoded = _decode_all_reduce_simple_push(c)
            case "all_reduce", "simple_pull":
                decoded = _decode_all_reduce_simple_pull(c)
            case "all_reduce", "ll":
                decoded = _decode_all_reduce_ll(c)
            case "all_reduce", "lamport":
                decoded = _decode_all_reduce_lamport(c)
            case "all_reduce_add_rms_norm", "simple_push":
                decoded = _decode_all_reduce_add_rms_norm_simple_push(c)
            case "all_reduce_add_rms_norm", "simple_pull":
                decoded = _decode_all_reduce_add_rms_norm_simple_pull(c)
            case "all_reduce_add_attn_res_rms_norm", "simple_push":
                decoded = _decode_all_reduce_add_attn_res_rms_norm_simple_push(c)
            case "all_reduce_add_attn_res_rms_norm", "simple_pull":
                decoded = _decode_all_reduce_add_attn_res_rms_norm_simple_pull(c)
            case "all_reduce_add_rms_norm", "lamport":
                decoded = _decode_all_reduce_add_rms_norm_lamport(c)
            case "all_reduce_add_rms_norm", "ll":
                decoded = _decode_all_reduce_add_rms_norm_ll(c)
            case "all_reduce_add_attn_res_rms_norm", "lamport":
                decoded = _decode_all_reduce_add_attn_res_rms_norm_lamport(c)
            case "all_reduce_add_attn_res_rms_norm", "ll":
                decoded = _decode_all_reduce_add_attn_res_rms_norm_ll(c)
            case kernel, protocol:
                decoded = f"no {kernel} on {protocol}"
        if isinstance(decoded, str):
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: {decoded}",
            )
            return Error.tuned_table_unsound
        configs.append(decoded)
    picks: dict[TunedInput, Config] = {}
    for i, k in enumerate(raw["picks"]):
        where = f"the tuned table: picks[{i}]"
        ats = k.get("configs")
        if not (
            list(k) == ["input", "configs"]
            and isinstance(k["input"], int)
            and 0 <= k["input"] < len(raw["inputs"])
            and isinstance(ats, list)
            and all(isinstance(at, int) and 0 <= at < len(configs) for at in ats)
        ):
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: {k} names no one input and its configs",
            )
            return Error.tuned_table_unsound
        e = raw["inputs"][k["input"]]
        tokens = e.get("tokens")
        if not (
            isinstance(tokens, list)
            and len(tokens) == len(ats)
            and all(isinstance(t, int) for t in tokens)
        ):
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: a config for each of its input's tokens, not {ats}",
            )
            return Error.tuned_table_unsound
        name = str(e.get("op", "")).removeprefix(_QUALIFIED)
        if not str(e.get("op", "")).startswith(_QUALIFIED) or name not in get_args(Op):
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: {e.get('op')} is no tuned op of the communicator's",
            )
            return Error.tuned_table_unsound
        if e.get("mode") not in _MODES.values() or not isinstance(e.get("world"), int):
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: no such mode, or no world: {e}",
            )
            return Error.tuned_table_unsound
        if ("residual" in e) != (name == "all_reduce_add_rms_norm") or (
            "residual" in e and not isinstance(e["residual"], bool)
        ):
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: a residual (a bool) is all_reduce_add_rms_norm's alone: {e}",
            )
            return Error.tuned_table_unsound
        if e.get("hidden", 0) < 1 or not tokens or min(tokens) < 1:
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: no width or no tokens",
            )
            return Error.tuned_table_unsound
        for token, at in zip(tokens, ats):
            tuned = TunedInput(
                op=cast(Op, name),
                residual=e.get("residual"),
                mode=e["mode"],
                world=e["world"],
                hidden=e["hidden"],
                tokens=token,
                dtype=e["dtype"],
            )
            if tuned in picks:
                logger.error(
                    "HipCustomCommunicator open: %s: %s",
                    Error.tuned_table_unsound.name,
                    f"{where}: {tuned} is tuned twice",
                )
                return Error.tuned_table_unsound
            config = configs[at]
            match name, config:
                case "all_reduce", (
                    AllReduceSimplePushConfig()
                    | AllReduceSimplePullConfig()
                    | AllReduceLLConfig()
                    | AllReduceLamportConfig()
                ):
                    belongs = True
                case "all_reduce_add_rms_norm", (
                    AllReduceAddRmsNormSimplePushConfig()
                    | AllReduceAddRmsNormSimplePullConfig()
                    | AllReduceAddRmsNormLamportConfig()
                    | AllReduceAddRmsNormLLConfig()
                ):
                    belongs = True
                case "all_reduce_add_attn_res_rms_norm", (
                    AllReduceAddAttnResRmsNormSimplePushConfig()
                    | AllReduceAddAttnResRmsNormSimplePullConfig()
                    | AllReduceAddAttnResRmsNormLamportConfig()
                    | AllReduceAddAttnResRmsNormLLConfig()
                ):
                    belongs = True
                case _:
                    belongs = False
            if not belongs:
                logger.error(
                    "HipCustomCommunicator open: %s: %s",
                    Error.tuned_table_unsound.name,
                    f"{where}: its config, {config}, is not {name}'s",
                )
                return Error.tuned_table_unsound
            if tuned.mode == "exact" and config.quantization != "exact":
                logger.error(
                    "HipCustomCommunicator open: %s: %s",
                    Error.tuned_table_unsound.name,
                    f"{where}: an exact input moves INT4",
                )
                return Error.tuned_table_unsound
            picks[tuned] = config
    for name in get_args(Op):
        for residual in (False, True) if name == "all_reduce_add_rms_norm" else (None,):
            for world in sorted({i.world for i in picks}):
                for mode in _MODES.values():
                    if not any(
                        i.op == name
                        and i.residual == residual
                        and i.world == world
                        and i.mode == mode
                        for i in picks
                    ):
                        logger.error(
                            "HipCustomCommunicator open: %s: %s",
                            Error.tuned_table_unsound.name,
                            f"the tuned table: {name} (residual {residual}): no pick "
                            f"at world {world}, {mode}",
                        )
                        return Error.tuned_table_unsound
    return TunedTable(picks, tuple(configs))


def _decode_all_reduce_simple_push(
    c: Mapping[str, int | str],
) -> AllReduceSimplePushConfig | str:
    """An all-reduce config on simple_push: its op, kernel, protocol, algorithm,
    quantization and knobs, in order, each knob a whole number from 1, its
    step whole passes of the block; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "bytes_per_inbox_tile", "waves_per_eu",
        "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce":
        return f"an all_reduce config, not {c['op']}'s"
    algorithm: AllReduceAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"simple_push has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"], c["threads_per_block"], c["bytes_per_inbox_tile"],
        c["waves_per_eu"], c["blocks_per_grid"],
    ]  # fmt: skip
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"simple_push's knobs are whole numbers from 1, not {knobs}"
    bytes_per_thread, threads_per_block, bytes_per_inbox_tile, waves_per_eu, blocks = (
        ints
    )
    if bytes_per_inbox_tile % (bytes_per_thread * threads_per_block):
        return (
            f"bytes_per_inbox_tile {bytes_per_inbox_tile}: whole passes of "
            f"{bytes_per_thread * threads_per_block} bytes (bytes_per_block)"
        )
    return AllReduceSimplePushConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        bytes_per_inbox_tile=bytes_per_inbox_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _decode_all_reduce_simple_pull(
    c: Mapping[str, int | str],
) -> AllReduceSimplePullConfig | str:
    """An all-reduce config on simple_pull: its op, kernel, protocol, algorithm,
    quantization and knobs, in order, each knob a whole number from 1, its
    step whole passes of the block; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "bytes_per_inbox_tile", "waves_per_eu",
        "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce":
        return f"an all_reduce config, not {c['op']}'s"
    algorithm: AllReduceAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"simple_pull has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"], c["threads_per_block"], c["bytes_per_inbox_tile"],
        c["waves_per_eu"], c["blocks_per_grid"],
    ]  # fmt: skip
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"simple_pull's knobs are whole numbers from 1, not {knobs}"
    bytes_per_thread, threads_per_block, bytes_per_inbox_tile, waves_per_eu, blocks = (
        ints
    )
    if bytes_per_inbox_tile % (bytes_per_thread * threads_per_block):
        return (
            f"bytes_per_inbox_tile {bytes_per_inbox_tile}: whole passes of "
            f"{bytes_per_thread * threads_per_block} bytes (bytes_per_block)"
        )
    return AllReduceSimplePullConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        bytes_per_inbox_tile=bytes_per_inbox_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _decode_all_reduce_ll(c: Mapping[str, int | str]) -> AllReduceLLConfig | str:
    """An all-reduce config on LL: its op, kernel, protocol, algorithm,
    quantization and knobs, in order, each knob a whole number from
    1; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "peers_per_group",
        "waves_per_eu", "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce":
        return f"an all_reduce config, not {c['op']}'s"
    algorithm: AllReduceAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"LL has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"], c["threads_per_block"], c["peers_per_group"],
        c["waves_per_eu"], c["blocks_per_grid"],
    ]  # fmt: skip
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"LL's knobs are whole numbers from 1, not {knobs}"
    bytes_per_thread, threads_per_block, peers_per_group, waves_per_eu, blocks = ints
    if algorithm == "two_shot" and peers_per_group != 1:
        return f"LL's two-shot has peers_per_group 1, not {peers_per_group}"
    return AllReduceLLConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        peers_per_group=peers_per_group,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _decode_all_reduce_lamport(
    c: Mapping[str, int | str],
) -> AllReduceLamportConfig | str:
    """An all-reduce config on Lamport: its op, kernel, protocol, algorithm,
    quantization and knobs, in order, each knob a
    whole number from 1 and the block one some world fits; or what is wrong
    with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "waves_per_eu", "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce":
        return f"an all_reduce config, not {c['op']}'s"
    algorithm: AllReduceAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"Lamport has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"],
        c["threads_per_block"],
        c["waves_per_eu"],
        c["blocks_per_grid"],
    ]
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"Lamport's knobs are whole numbers from 1, not {knobs}"
    bytes_per_thread, threads_per_block, waves_per_eu, blocks = ints
    config = AllReduceLamportConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )
    if not any(config.runs_at(world) for world in (2, 4, 8)):
        return (
            "Lamport's block is whole waves a peer, its threads' whole units within "
            f"an inbox row: no world fits {config}"
        )
    return config


def _decode_all_reduce_add_rms_norm_simple_push(
    c: Mapping[str, int | str],
) -> AllReduceAddRmsNormSimplePushConfig | str:
    """An all_reduce_add_rms_norm config on simple_push: its op, kernel,
    protocol, algorithm, quantization and knobs, in order, each knob a whole
    number from 1; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block",
        "rows_per_shared_memory_tile", "cols_per_shared_memory_tile",
        "waves_per_eu",
        "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce_add_rms_norm":
        return f"an all_reduce_add_rms_norm config, not {c['op']}'s"
    algorithm: AllReduceAddRmsNormAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"all_reduce_add_rms_norm on simple_push has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"], c["threads_per_block"],
        c["rows_per_shared_memory_tile"],
        c["cols_per_shared_memory_tile"],
        c["waves_per_eu"], c["blocks_per_grid"],
    ]  # fmt: skip
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"simple_push's knobs are whole numbers from 1, not {knobs}"
    (
        bytes_per_thread,
        threads_per_block,
        rows_per_shared_memory_tile,
        cols_per_shared_memory_tile,
        waves_per_eu,
        blocks,
    ) = ints
    return AllReduceAddRmsNormSimplePushConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        rows_per_shared_memory_tile=rows_per_shared_memory_tile,
        cols_per_shared_memory_tile=cols_per_shared_memory_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _decode_all_reduce_add_rms_norm_simple_pull(
    c: Mapping[str, int | str],
) -> AllReduceAddRmsNormSimplePullConfig | str:
    """An all_reduce_add_rms_norm config on simple_pull: its op, kernel,
    protocol, algorithm, quantization and knobs, in order, each knob a whole
    number from 1; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block",
        "rows_per_shared_memory_tile", "cols_per_shared_memory_tile",
        "waves_per_eu",
        "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce_add_rms_norm":
        return f"an all_reduce_add_rms_norm config, not {c['op']}'s"
    algorithm: AllReduceAddRmsNormAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"all_reduce_add_rms_norm on simple_pull has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"], c["threads_per_block"],
        c["rows_per_shared_memory_tile"],
        c["cols_per_shared_memory_tile"],
        c["waves_per_eu"], c["blocks_per_grid"],
    ]  # fmt: skip
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"simple_pull's knobs are whole numbers from 1, not {knobs}"
    (
        bytes_per_thread,
        threads_per_block,
        rows_per_shared_memory_tile,
        cols_per_shared_memory_tile,
        waves_per_eu,
        blocks,
    ) = ints
    return AllReduceAddRmsNormSimplePullConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        rows_per_shared_memory_tile=rows_per_shared_memory_tile,
        cols_per_shared_memory_tile=cols_per_shared_memory_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _decode_all_reduce_add_attn_res_rms_norm_simple_push(
    c: Mapping[str, int | str],
) -> AllReduceAddAttnResRmsNormSimplePushConfig | str:
    """An all_reduce_add_attn_res_rms_norm config on simple_push: its op,
    kernel, protocol, algorithm, quantization and knobs, in order, each knob a
    whole number from 1; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "attn_res_blocks_per_register_tile",

        "rows_per_shared_memory_tile", "cols_per_shared_memory_tile",
        "waves_per_eu", "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce_add_attn_res_rms_norm":
        return f"an all_reduce_add_attn_res_rms_norm config, not {c['op']}'s"
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"AttnRes on simple_push has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"], c["threads_per_block"],
        c["attn_res_blocks_per_register_tile"], c["rows_per_shared_memory_tile"],
        c["cols_per_shared_memory_tile"],
        c["waves_per_eu"],
        c["blocks_per_grid"],
    ]  # fmt: skip
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"simple_push's knobs are whole numbers from 1, not {knobs}"
    (
        bytes_per_thread, threads_per_block, attn_res_blocks_per_register_tile,

        rows_per_shared_memory_tile, cols_per_shared_memory_tile, waves_per_eu, blocks,
    ) = ints  # fmt: skip
    return AllReduceAddAttnResRmsNormSimplePushConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        attn_res_blocks_per_register_tile=attn_res_blocks_per_register_tile,
        rows_per_shared_memory_tile=rows_per_shared_memory_tile,
        cols_per_shared_memory_tile=cols_per_shared_memory_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _decode_all_reduce_add_attn_res_rms_norm_simple_pull(
    c: Mapping[str, int | str],
) -> AllReduceAddAttnResRmsNormSimplePullConfig | str:
    """An all_reduce_add_attn_res_rms_norm config on simple_pull: its op,
    kernel, protocol, algorithm, quantization and knobs, in order, each knob a
    whole number from 1; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "attn_res_blocks_per_register_tile",

        "rows_per_shared_memory_tile", "cols_per_shared_memory_tile",
        "waves_per_eu", "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce_add_attn_res_rms_norm":
        return f"an all_reduce_add_attn_res_rms_norm config, not {c['op']}'s"
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"AttnRes on simple_pull has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"], c["threads_per_block"],
        c["attn_res_blocks_per_register_tile"], c["rows_per_shared_memory_tile"],
        c["cols_per_shared_memory_tile"],
        c["waves_per_eu"],
        c["blocks_per_grid"],
    ]  # fmt: skip
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"simple_pull's knobs are whole numbers from 1, not {knobs}"
    (
        bytes_per_thread, threads_per_block, attn_res_blocks_per_register_tile,

        rows_per_shared_memory_tile, cols_per_shared_memory_tile, waves_per_eu, blocks,
    ) = ints  # fmt: skip
    return AllReduceAddAttnResRmsNormSimplePullConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        attn_res_blocks_per_register_tile=attn_res_blocks_per_register_tile,
        rows_per_shared_memory_tile=rows_per_shared_memory_tile,
        cols_per_shared_memory_tile=cols_per_shared_memory_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _decode_all_reduce_add_rms_norm_lamport(
    c: Mapping[str, int | str],
) -> AllReduceAddRmsNormLamportConfig | str:
    """An all_reduce_add_rms_norm config on Lamport: its op, kernel, protocol,
    algorithm, quantization and knobs, in order, each knob a
    whole number from 1 and the block one some world fits; or what is wrong
    with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block",
        "rows_per_shared_memory_tile", "cols_per_shared_memory_tile",
        "waves_per_eu", "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce_add_rms_norm":
        return f"an all_reduce_add_rms_norm config, not {c['op']}'s"
    algorithm: AllReduceAddRmsNormAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"all_reduce_add_rms_norm on Lamport has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"],
        c["threads_per_block"],
        c["rows_per_shared_memory_tile"],
        c["cols_per_shared_memory_tile"],
        c["waves_per_eu"],
        c["blocks_per_grid"],
    ]
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"Lamport's knobs are whole numbers from 1, not {knobs}"
    (
        bytes_per_thread,
        threads_per_block,
        rows_per_shared_memory_tile,
        cols_per_shared_memory_tile,
        waves_per_eu,
        blocks,
    ) = ints
    config = AllReduceAddRmsNormLamportConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        rows_per_shared_memory_tile=rows_per_shared_memory_tile,
        cols_per_shared_memory_tile=cols_per_shared_memory_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )
    if not any(config.runs_at(world) for world in (2, 4, 8)):
        return (
            "Lamport's block is whole waves a peer, its threads' whole units within "
            f"an inbox row: no world fits {config}"
        )
    return config


def _decode_all_reduce_add_rms_norm_ll(
    c: Mapping[str, int | str],
) -> AllReduceAddRmsNormLLConfig | str:
    """An all_reduce_add_rms_norm config on LL: its op, kernel, protocol,
    algorithm, quantization and knobs, in order, each knob a
    whole number from 1; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "peers_per_group",

        "rows_per_shared_memory_tile", "cols_per_shared_memory_tile",
        "waves_per_eu", "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce_add_rms_norm":
        return f"an all_reduce_add_rms_norm config, not {c['op']}'s"
    algorithm: AllReduceAddRmsNormAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"LL has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"],
        c["threads_per_block"],
        c["peers_per_group"],
        c["rows_per_shared_memory_tile"],
        c["cols_per_shared_memory_tile"],
        c["waves_per_eu"],
        c["blocks_per_grid"],
    ]
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"LL's knobs are whole numbers from 1, not {knobs}"
    (
        bytes_per_thread,
        threads_per_block,
        peers_per_group,
        rows_per_shared_memory_tile,
        cols_per_shared_memory_tile,
        waves_per_eu,
        blocks,
    ) = ints
    if algorithm == "two_shot" and peers_per_group != 1:
        return f"LL's two-shot has peers_per_group 1, not {peers_per_group}"
    return AllReduceAddRmsNormLLConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        peers_per_group=peers_per_group,
        rows_per_shared_memory_tile=rows_per_shared_memory_tile,
        cols_per_shared_memory_tile=cols_per_shared_memory_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _decode_all_reduce_add_attn_res_rms_norm_lamport(
    c: Mapping[str, int | str],
) -> AllReduceAddAttnResRmsNormLamportConfig | str:
    """An all_reduce_add_attn_res_rms_norm config on Lamport: its op, kernel,
    protocol, algorithm, quantization and knobs, in order, each knob a
    whole number from 1 and the block one some world fits; or what is wrong
    with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "attn_res_blocks_per_register_tile",
        "rows_per_shared_memory_tile",
        "cols_per_shared_memory_tile",
        "waves_per_eu", "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce_add_attn_res_rms_norm":
        return f"an all_reduce_add_attn_res_rms_norm config, not {c['op']}'s"
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return (
                f"all_reduce_add_attn_res_rms_norm on Lamport has no algorithm {other}"
            )
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"],
        c["threads_per_block"],
        c["attn_res_blocks_per_register_tile"],
        c["rows_per_shared_memory_tile"],
        c["cols_per_shared_memory_tile"],
        c["waves_per_eu"],
        c["blocks_per_grid"],
    ]
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"Lamport's knobs are whole numbers from 1, not {knobs}"
    (
        bytes_per_thread,
        threads_per_block,
        attn_res_blocks_per_register_tile,
        rows_per_shared_memory_tile,
        cols_per_shared_memory_tile,
        waves_per_eu,
        blocks,
    ) = ints
    config = AllReduceAddAttnResRmsNormLamportConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        attn_res_blocks_per_register_tile=attn_res_blocks_per_register_tile,
        rows_per_shared_memory_tile=rows_per_shared_memory_tile,
        cols_per_shared_memory_tile=cols_per_shared_memory_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )
    if not any(config.runs_at(world) for world in (2, 4, 8)):
        return (
            "Lamport's block is whole waves a peer, its threads' whole units within "
            f"an inbox row: no world fits {config}"
        )
    return config


def _decode_all_reduce_add_attn_res_rms_norm_ll(
    c: Mapping[str, int | str],
) -> AllReduceAddAttnResRmsNormLLConfig | str:
    """An all_reduce_add_attn_res_rms_norm config on LL: its op, kernel,
    protocol, algorithm, quantization and knobs, in order, each
    knob a whole number from 1; or what is wrong with it."""
    keys = [
        "op", "kernel", "protocol", "algorithm", "quantization",
        "bytes_per_thread", "threads_per_block", "peers_per_group",
        "attn_res_blocks_per_register_tile",
        "rows_per_shared_memory_tile", "cols_per_shared_memory_tile",
        "waves_per_eu", "blocks_per_grid",
    ]  # fmt: skip
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + "all_reduce_add_attn_res_rms_norm":
        return f"an all_reduce_add_attn_res_rms_norm config, not {c['op']}'s"
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    match c["algorithm"]:
        case "one_shot" | "two_shot" as algorithm:
            pass
        case other:
            return f"LL has no algorithm {other}"
    quantization: Quantization
    match c["quantization"]:
        case "exact" | "int4" as quantization:
            pass
        case other:
            return f"no quantization {other}"
    knobs = [
        c["bytes_per_thread"],
        c["threads_per_block"],
        c["peers_per_group"],
        c["attn_res_blocks_per_register_tile"],
        c["rows_per_shared_memory_tile"],
        c["cols_per_shared_memory_tile"],
        c["waves_per_eu"],
        c["blocks_per_grid"],
    ]
    ints = [k for k in knobs if isinstance(k, int) and not isinstance(k, bool)]
    if len(ints) != len(knobs) or min(ints) < 1:
        return f"LL's knobs are whole numbers from 1, not {knobs}"
    (
        bytes_per_thread,
        threads_per_block,
        peers_per_group,
        attn_res_blocks_per_register_tile,
        rows_per_shared_memory_tile,
        cols_per_shared_memory_tile,
        waves_per_eu,
        blocks,
    ) = ints
    if algorithm == "two_shot" and peers_per_group != 1:
        return f"LL's two-shot has peers_per_group 1, not {peers_per_group}"
    return AllReduceAddAttnResRmsNormLLConfig(
        algorithm=algorithm,
        quantization=quantization,
        bytes_per_thread=bytes_per_thread,
        threads_per_block=threads_per_block,
        peers_per_group=peers_per_group,
        attn_res_blocks_per_register_tile=attn_res_blocks_per_register_tile,
        rows_per_shared_memory_tile=rows_per_shared_memory_tile,
        cols_per_shared_memory_tile=cols_per_shared_memory_tile,
        waves_per_eu=waves_per_eu,
        blocks_per_grid=blocks,
    )


def _part_passes(
    elems_per_tile: int, elems_per_unit: int, parts: int, elems_per_pass: int
) -> int:
    """A whole step's part's passes: part() in kernels/primitives/common.cuh
    (its passes_per_part), mirrored."""
    elems_per_part = (
        ((elems_per_tile + elems_per_unit - 1) // elems_per_unit + parts - 1)
        // parts
        * elems_per_unit
    )
    return (elems_per_part + elems_per_pass - 1) // elems_per_pass


def _inbox_bytes_per_peer(
    world: int, passes_per_part: int, elems_per_row: int, elem_bytes: int, int4: bool
) -> int:
    """What a peer of a Simple step takes a bank: inbox_bytes_per_peer in
    kernels/primitives/common.cuh, mirrored (exact, its elements; INT4, its
    payload, every writer's values then their scales)."""
    if not int4:
        return passes_per_part * elems_per_row * elem_bytes
    groups = (elems_per_row + _INT4_GROUP - 1) // _INT4_GROUP
    rows = world * passes_per_part
    scales_offset = (
        (rows * elems_per_row // 2 + _INT4_SCALES_ALIGN - 1)
        // _INT4_SCALES_ALIGN
        * _INT4_SCALES_ALIGN
    )
    payload = scales_offset + rows * groups * _INT4_SCALE_BYTES
    return max(
        passes_per_part * (elems_per_row // 2 + groups * _INT4_SCALE_BYTES),
        (payload + world - 1) // world,
    )


def simple_regions(table: TunedTable, world: int) -> tuple[int, int]:
    """The Simple inboxes' regions (REGIONS, kernels/primitives/types.cuh):
    the blocks that own one, the widest Simple grid among the table's configs,
    and a region's slot, the most a step of any of them takes a peer at this
    world (_inbox_bytes_per_peer of a whole step's part's passes, exact or
    INT4, for the narrowest input dtype), in whole _INT4_SCALES_ALIGN units,
    so every config's launch fits its region."""
    elem_bytes = min(dtype.itemsize for dtype in _INPUT_DTYPES)
    blocks, slot = 1, _INT4_SCALES_ALIGN
    for c in table.configs:
        match c:
            case (
                AllReduceSimplePushConfig()
                | AllReduceSimplePullConfig()
                | AllReduceAddRmsNormSimplePushConfig()
                | AllReduceAddRmsNormSimplePullConfig()
                | AllReduceAddAttnResRmsNormSimplePushConfig()
                | AllReduceAddAttnResRmsNormSimplePullConfig()
            ):
                blocks = max(blocks, c.blocks_per_grid)
                bytes_per_tile = (
                    c.bytes_per_inbox_tile
                    if isinstance(
                        c, AllReduceSimplePushConfig | AllReduceSimplePullConfig
                    )
                    else c.rows_per_shared_memory_tile
                    * c.cols_per_shared_memory_tile
                    * elem_bytes
                )
                two_shot = c.algorithm == "two_shot"
                parts = world if two_shot else 1
                elems_per_pass = (
                    c.bytes_per_thread * c.threads_per_block // parts // elem_bytes
                )
                # An INT4 call may run an exact two-shot config made INT4
                # (TunedTable's kernel configs); an exact call runs exact ones.
                moves = {c.quantization} | ({"int4"} if two_shot else set())
                for int4 in (q == "int4" for q in sorted(moves)):
                    elems_per_unit = _INT4_GROUP if int4 else _PACK_BYTES // elem_bytes
                    passes_per_part = _part_passes(
                        bytes_per_tile // elem_bytes,
                        elems_per_unit,
                        parts,
                        elems_per_pass,
                    )
                    slot = max(
                        slot,
                        _inbox_bytes_per_peer(
                            world, passes_per_part, elems_per_pass, elem_bytes, int4
                        ),
                    )
            case (
                AllReduceLLConfig()
                | AllReduceLamportConfig()
                | AllReduceAddRmsNormLamportConfig()
                | AllReduceAddRmsNormLLConfig()
                | AllReduceAddAttnResRmsNormLamportConfig()
                | AllReduceAddAttnResRmsNormLLConfig()
            ):
                # Fixed lines of their own, not regions of the Simple inbox.
                pass
    return blocks, (
        slot + _INT4_SCALES_ALIGN - 1
    ) // _INT4_SCALES_ALIGN * _INT4_SCALES_ALIGN


def _release_graph(comm: "weakref.ref[HipCustomCommunicator]", graph_id: int) -> None:
    """A captured graph was freed: what it held of the input tables goes back.
    Nothing to give back once the communicator is closed or gone."""
    self = comm()
    if self is None:
        return
    with self.lifecycle.lock:
        if not self.lifecycle.holds() or self.state is None:
            return
        error = torch.ops._rocm_C.hip_custom_communicator_release_graph(
            state=self.state.handle, graph=graph_id
        )
    if error is not None:
        logger.error(
            "%s: %s releasing graph %d",
            type(self).__name__,
            Error(error).name,
            graph_id,
        )


def open_state(
    cpu_group: ProcessGroup,
    device_group: ProcessGroup,
    device: torch.device,
    max_rows: int,
    max_cols: int,
    input_table_slots: int,
    timeout_seconds: float,
    tuned_path: Path,
) -> CommsState | Error:
    if (
        cpu_group.size() != device_group.size()
        or cpu_group.rank() != device_group.rank()
    ):
        logger.error(
            "HipCustomCommunicator open: %s: %s",
            Error.groups_disagree.name,
            "the CPU and device groups differ",
        )
        return Error.groups_disagree
    if torch.accelerator.current_device_index() != device.index:
        logger.error(
            "HipCustomCommunicator open: %s: %s",
            Error.wrong_device.name,
            f"the current device is {torch.accelerator.current_device_index()}, "
            f"not the communicator's {device.index}",
        )
        return Error.wrong_device
    # The table first: the inboxes' regions are its (simple_regions).
    tuned_table = read_tuned_table(
        tuned_path, torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    )
    if not isinstance(tuned_table, TunedTable):
        return tuned_table
    simple_blocks, simple_slot_bytes = simple_regions(tuned_table, cpu_group.size())
    error, handle, arch = torch.ops._rocm_C.hip_custom_communicator_open(
        group=cpu_group.group_name,
        device=device.index,
        max_rows=max_rows,
        max_cols=max_cols,
        simple_blocks=simple_blocks,
        simple_slot_bytes=simple_slot_bytes,
        input_table_slots=input_table_slots,
        timeout_seconds=timeout_seconds,
    )
    if error is not None:
        logger.error("HipCustomCommunicator open: C++'s open: %s", Error(error).name)
        return Error(error)
    global _exit_hooks_installed
    if not _exit_hooks_installed:
        _exit_hooks_installed = True
        atexit.register(abandon_open)
        if threading.current_thread() is not threading.main_thread():
            logger.warning(
                "HipCustomCommunicator opened off the main thread: no SIGTERM/SIGINT "
                "teardown (process exit still runs it)"
            )
        else:

            def on_exit_signal(
                previous: SignalHandler, signum: int, frame: FrameType | None
            ) -> None:
                abandon_open()
                if callable(previous):
                    previous(signum, frame)
                elif previous != signal.SIG_IGN:
                    signal.signal(signum, signal.SIG_DFL)
                    os.kill(os.getpid(), signum)

            for sig in _EXIT_SIGNALS:
                signal.signal(
                    sig, functools.partial(on_exit_signal, signal.getsignal(sig))
                )
    return CommsState(handle=handle, arch=arch, tuned_table=tuned_table)


def get_hip_custom_communicator() -> "HipCustomCommunicator | None":
    """The TP group's HipCustomCommunicator, or None."""
    from vllm.distributed.parallel_state import (
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )

    if get_tensor_model_parallel_world_size() <= 1:
        return None
    communicator = getattr(
        get_tp_group().device_communicator, "hip_custom_communicator", None
    )
    return None if communicator is None or communicator.disabled else communicator


def close_state(handle: int, alone: bool) -> None:
    error = torch.ops._rocm_C.hip_custom_communicator_close(state=handle, alone=alone)
    if error is not None:
        logger.error("HipCustomCommunicator close: %s", Error(error).name)


def abandon_open(wait_s: float = ABANDON_WAIT_S) -> None:
    for communicator in list(_open_communicators):
        communicator.abandon(wait_s)


class HipCustomCommunicator:
    """A TP all-reduce on HIP kernels that can fuse the op after it."""

    arguments: Arguments
    lifecycle: Lifecycle
    state: CommsState | None = None

    @final
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device_group: ProcessGroup,
        device: int | str | torch.device,
        *,
        timeout_seconds: float | None = None,
        max_rows: int | None = None,
        max_cols: int | None = None,
        quantization: Quantization | None = None,
        tuned_path: Path = _TABLE,
        input_table_slots: int | None = None,
    ) -> None:
        self.lifecycle = Lifecycle()
        self.state = None
        device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        if max_rows is None or max_cols is None:
            from vllm.config import get_current_vllm_config_or_none

            config = get_current_vllm_config_or_none()
            served = None
            if config is not None and config.model_config is not None:
                widest = config.model_config.get_hidden_size()
                spec = config.speculative_config
                draft = getattr(spec, "draft_model_config", None) if spec else None
                if draft is not None:
                    widest = max(widest, draft.get_hidden_size())
                served = config.scheduler_config.max_num_batched_tokens, widest
            if served is None:
                self.lifecycle.status = "disabled"
                self.lifecycle.error = Error.no_problem_size
                logger.info("%s disabled: no_problem_size", type(self).__name__)
                return
            served_rows, served_cols = served
            max_rows = served_rows if max_rows is None else max_rows
            max_cols = served_cols if max_cols is None else max_cols
        if timeout_seconds is None:
            try:
                timeout_seconds = device_group._get_backend(
                    device
                ).options._timeout.total_seconds()
            except (AttributeError, RuntimeError):
                timeout_seconds = TORCH_COLLECTIVE_TIMEOUT_SECONDS
        if input_table_slots is None:
            # The most zero-copy launches the live captured graphs hold at
            # once, a slot a captured launch. 16384 was too few for Kimi-K3 at
            # InferenceX's c48 point (capture sizes to 48 and a speculative
            # drafter's layers); 262144 served it. world pointers a slot:
            # 16 MiB at TP 8.
            input_table_slots = 1 << 18
        if quantization is None:
            import vllm.envs as envs

            asked = envs.VLLM_ROCM_HIP_CUSTOM_COMMUNICATOR_QUANTIZATION
            quantization = "int4" if asked == "INT4" else "exact"
        self.arguments = Arguments(
            cpu_group=cpu_group,
            device_group=device_group,
            device=device,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
            max_cols=max_cols,
            quantization=quantization,
            tuned_path=tuned_path,
        )
        opened = open_state(
            cpu_group,
            device_group,
            device,
            max_rows,
            max_cols,
            input_table_slots,
            timeout_seconds,
            tuned_path,
        )
        if not isinstance(opened, CommsState):
            error = opened
            if error in (
                Error.wrong_device,
                Error.no_such_group,
                Error.exchange_failed,
                Error.ranks_disagree,
                Error.peer_not_accessible,
                Error.peers_not_opened,
                Error.tuned_table_unsound,
            ):
                raise RuntimeError(f"{error.name}: opening the communicator (logged)")
            self.lifecycle.status, self.lifecycle.error = "disabled", error
            logger.info("%s disabled: %s", type(self).__name__, error.name)
            return
        self.state = opened
        self.lifecycle.status = "open"
        _open_communicators.add(self)
        logger.info(
            "HipCustomCommunicator ready: exchange sized for %d rows of %d, "
            "quantization=%s",
            self.arguments.max_rows,
            self.arguments.max_cols,
            self.arguments.quantization,
        )

    @final
    @property
    def disabled(self) -> bool:
        """Never usable. A broken communicator is not disabled: its calls raise."""
        return self.lifecycle.status not in ("open", "capturing", "broken")

    @final
    def should_allreduce(self, input: torch.Tensor) -> bool:
        """Whether this communicator takes the all-reduce of `input`."""
        if self.lifecycle.status == "broken":
            raise RuntimeError(
                f"broken: {self.lifecycle.detail}. Close it and build a new one on "
                "every rank."
            )
        return (
            not self.disabled
            and self.state is not None
            and input.dtype in _INPUT_DTYPES
            and input.is_contiguous()
            and input.dim() == 2
            and input.numel() > 0
            and input.shape[1] * input.element_size() % _PACK_BYTES == 0
            and input.shape[0] <= self.arguments.max_rows
            and input.shape[1] <= self.arguments.max_cols
        )

    @final
    def all_reduce(
        self,
        input: torch.Tensor,
        *,
        config: AllReduceConfig | None = None,
    ) -> torch.Tensor:
        """Sum `input` over the TP group."""
        if self.lifecycle.status == "broken":
            raise RuntimeError(
                f"broken: {self.lifecycle.detail}. Close it and build a new one on "
                "every rank."
            )
        if self.disabled:
            raise RuntimeError(f"disabled: {type(self).__name__} runs no call")
        assert self.state is not None, "an open communicator has its state"
        if input.dim() != 2:
            raise RuntimeError(f"not_two_d: not {tuple(input.shape)}")

        output = torch.empty_like(input)
        capturing = torch.cuda.is_current_stream_capturing()
        if self.lifecycle.status == "capturing" and not capturing:
            return output
        # A captured all-reduce may read its peers' inputs where they are,
        # which capture() registers on exit: a graph captured outside it would
        # replay reading inputs no one registered.
        if capturing and self.lifecycle.status != "capturing":
            raise RuntimeError(
                f"{Error.capture_not_open.name}: an all_reduce captured outside "
                "capture()"
            )

        if config is None:
            rows, cols = input.shape
            nearest = self.state.tuned_table.nearest(
                "all_reduce",
                None,
                self.arguments.quantization,
                self.arguments.world,
                rows,
                cols,
            )
            if nearest is None:
                raise RuntimeError(
                    f"{Error.row_past_step.name}: no config holds {input.shape}"
                )
            _, picked = nearest
            assert isinstance(picked, AllReduceConfig), picked
            config = picked
        if self.arguments.quantization == "exact" and config.quantization != "exact":
            raise AssertionError(
                f"an exact communicator given an INT4 config: {config}"
            )

        if capturing:
            self.lifecycle.captured.append(f"all_reduce {config}")
        match config:
            case AllReduceSimplePushConfig():
                error = (
                    torch.ops._rocm_C.hip_custom_communicator_all_reduce_simple_push(
                        state=self.state.handle,
                        input=input,
                        output=output,
                        algorithm=config.algorithm,
                        quantization=config.quantization,
                        bytes_per_thread=config.bytes_per_thread,
                        threads_per_block=config.threads_per_block,
                        bytes_per_inbox_tile=config.bytes_per_inbox_tile,
                        waves_per_eu=config.waves_per_eu,
                        blocks_per_grid=config.blocks_per_grid,
                    )
                )
            case AllReduceSimplePullConfig():
                error = (
                    torch.ops._rocm_C.hip_custom_communicator_all_reduce_simple_pull(
                        state=self.state.handle,
                        input=input,
                        output=output,
                        algorithm=config.algorithm,
                        quantization=config.quantization,
                        bytes_per_thread=config.bytes_per_thread,
                        threads_per_block=config.threads_per_block,
                        bytes_per_inbox_tile=config.bytes_per_inbox_tile,
                        waves_per_eu=config.waves_per_eu,
                        blocks_per_grid=config.blocks_per_grid,
                    )
                )
            case AllReduceLLConfig():
                error = torch.ops._rocm_C.hip_custom_communicator_all_reduce_ll(
                    state=self.state.handle,
                    input=input,
                    output=output,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    peers_per_group=config.peers_per_group,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
            case AllReduceLamportConfig():
                error = torch.ops._rocm_C.hip_custom_communicator_all_reduce_lamport(
                    state=self.state.handle,
                    input=input,
                    output=output,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
        if error is not None:
            raise RuntimeError(f"{Error(error).name}: {config} on {input.shape}")
        return output

    @final
    def should_allreduce_add_rms_norm(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> bool:
        """Whether this communicator takes the fused all-reduce and RMSNorm."""
        if self.lifecycle.status == "broken":
            raise RuntimeError(
                f"broken: {self.lifecycle.detail}. Close it and build a new one on "
                "every rank."
            )
        return (
            not self.disabled
            and self.state is not None
            and input.dtype in _INPUT_DTYPES
            and input.is_contiguous()
            and input.dim() == 2
            and input.numel() > 0
            and weight.dtype in (input.dtype, *_WEIGHT_DTYPES)
            and weight.dim() == 1
            and weight.shape[0] == input.shape[1]
            and weight.is_contiguous()
            and weight.device == input.device
            and weight.data_ptr()
            % (_PACK_BYTES // input.element_size() * weight.element_size())
            == 0
            and (
                residual is None
                or (
                    residual.shape == input.shape
                    and residual.dtype == input.dtype
                    and residual.is_contiguous()
                    and residual.device == input.device
                )
            )
            and input.shape[1] * input.element_size() % _PACK_BYTES == 0
            and input.shape[0] <= self.arguments.max_rows
            and input.shape[1] <= self.arguments.max_cols
            and self.state.tuned_table.nearest(
                "all_reduce_add_rms_norm",
                residual is not None,
                self.arguments.quantization,
                self.arguments.world,
                *input.shape,
            )
            is not None
        )

    @final
    def all_reduce_add_rms_norm(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        residual: torch.Tensor | None = None,
        config: AllReduceAddRmsNormConfig | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """All-reduce `input`, then RMSNorm it, with an optional residual add."""
        if self.lifecycle.status == "broken":
            raise RuntimeError(
                f"broken: {self.lifecycle.detail}. Close it and build a new one on "
                "every rank."
            )
        if self.disabled:
            raise RuntimeError(f"disabled: {type(self).__name__} runs no call")
        assert self.state is not None, "an open communicator has its state"
        if input.dim() != 2:
            raise RuntimeError(f"not_two_d: not {tuple(input.shape)}")

        add = residual is not None
        output = torch.empty_like(input)
        residual_output = torch.empty_like(input) if add else None
        if (
            self.lifecycle.status == "capturing"
            and not torch.cuda.is_current_stream_capturing()
        ):
            return (output, residual_output) if add else output

        if config is None:
            rows, cols = input.shape
            nearest = self.state.tuned_table.nearest(
                "all_reduce_add_rms_norm",
                add,
                self.arguments.quantization,
                self.arguments.world,
                rows,
                cols,
            )
            if nearest is None:
                raise RuntimeError(
                    f"{Error.row_past_step.name}: no config holds {input.shape}"
                )
            _, picked = nearest
            assert isinstance(picked, AllReduceAddRmsNormConfig), picked
            config = picked
        if self.arguments.quantization == "exact" and config.quantization != "exact":
            raise AssertionError(
                f"an exact communicator given an INT4 config: {config}"
            )

        if torch.cuda.is_current_stream_capturing():
            self.lifecycle.captured.append(f"all_reduce_add_rms_norm {add} {config}")
        error: int | None
        ops = torch.ops._rocm_C
        match config:
            case AllReduceAddRmsNormSimplePushConfig():
                error = ops.hip_custom_communicator_all_reduce_add_rms_norm_simple_push(
                    state=self.state.handle,
                    input=input,
                    residual=residual,
                    weight=weight,
                    output=output,
                    residual_output=residual_output,
                    eps=eps,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    rows_per_shared_memory_tile=config.rows_per_shared_memory_tile,
                    cols_per_shared_memory_tile=config.cols_per_shared_memory_tile,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
            case AllReduceAddRmsNormSimplePullConfig():
                error = ops.hip_custom_communicator_all_reduce_add_rms_norm_simple_pull(
                    state=self.state.handle,
                    input=input,
                    residual=residual,
                    weight=weight,
                    output=output,
                    residual_output=residual_output,
                    eps=eps,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    rows_per_shared_memory_tile=config.rows_per_shared_memory_tile,
                    cols_per_shared_memory_tile=config.cols_per_shared_memory_tile,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
            case AllReduceAddRmsNormLamportConfig():
                error = ops.hip_custom_communicator_all_reduce_add_rms_norm_lamport(
                    state=self.state.handle,
                    input=input,
                    residual=residual,
                    weight=weight,
                    output=output,
                    residual_output=residual_output,
                    eps=eps,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    rows_per_shared_memory_tile=config.rows_per_shared_memory_tile,
                    cols_per_shared_memory_tile=config.cols_per_shared_memory_tile,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
            case AllReduceAddRmsNormLLConfig():
                error = ops.hip_custom_communicator_all_reduce_add_rms_norm_ll(
                    state=self.state.handle,
                    input=input,
                    residual=residual,
                    weight=weight,
                    output=output,
                    residual_output=residual_output,
                    eps=eps,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    peers_per_group=config.peers_per_group,
                    rows_per_shared_memory_tile=config.rows_per_shared_memory_tile,
                    cols_per_shared_memory_tile=config.cols_per_shared_memory_tile,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
        if error is not None:
            raise RuntimeError(f"{Error(error).name}: {config} on {input.shape}")
        return (output, residual_output) if add else output

    @final
    def should_allreduce_add_attn_res_rms_norm(
        self,
        input: torch.Tensor,
        prefix: torch.Tensor | None,
        blocks: torch.Tensor,
        norm_weight: torch.Tensor,
        qk_weight: torch.Tensor,
        output_norm_weight: torch.Tensor | None,
        num_blocks: int,
        write_index: int,
    ) -> bool:
        """Whether this communicator takes the fused all-reduce and AttnRes."""
        e = input.element_size()
        weights = [norm_weight, qk_weight]
        if output_norm_weight is not None:
            weights.append(output_norm_weight)
        overlaps = (
            prefix is not None
            and write_index >= 0
            and prefix.device.type != "meta"
            and prefix.untyped_storage().data_ptr()
            == blocks.untyped_storage().data_ptr()
        )
        if self.lifecycle.status == "broken":
            raise RuntimeError(
                f"broken: {self.lifecycle.detail}. Close it and build a new one on "
                "every rank."
            )
        return (
            not self.disabled
            and self.state is not None
            and input.dtype in _INPUT_DTYPES
            and input.is_contiguous()
            and input.dim() == 2
            and input.numel() > 0
            and input.shape[1] * e % _PACK_BYTES == 0
            and input.shape[0] <= self.arguments.max_rows
            and input.shape[1] <= self.arguments.max_cols
            and blocks.dim() == 3
            and blocks.shape[0] == input.shape[0]
            and blocks.shape[2] == input.shape[1]
            and blocks.dtype == input.dtype
            and blocks.device == input.device
            and blocks.stride(2) == 1
            and blocks.stride(0) * e % _PACK_BYTES == 0
            and blocks.stride(1) * e % _PACK_BYTES == 0
            and blocks.data_ptr() % _PACK_BYTES == 0
            and 0 <= num_blocks <= blocks.shape[1]
            and (write_index < 0 or num_blocks <= write_index < blocks.shape[1])
            and all(
                w.dim() == 1
                and w.shape[0] == input.shape[1]
                and w.dtype == input.dtype
                and w.device == input.device
                and w.is_contiguous()
                for w in weights
            )
            and (
                prefix is None
                or (
                    prefix.shape == input.shape
                    and prefix.dtype == input.dtype
                    and prefix.device == input.device
                    and prefix.stride(1) == 1
                    and prefix.stride(0) * e % _PACK_BYTES == 0
                )
            )
            and not overlaps
            and self.state.tuned_table.nearest(
                "all_reduce_add_attn_res_rms_norm",
                None,
                self.arguments.quantization,
                self.arguments.world,
                *input.shape,
            )
            is not None
        )

    @final
    def all_reduce_add_attn_res_rms_norm(
        self,
        input: torch.Tensor,
        prefix: torch.Tensor | None,
        blocks: torch.Tensor,
        norm_weight: torch.Tensor,
        qk_weight: torch.Tensor,
        output_norm_weight: torch.Tensor | None,
        num_blocks: int,
        write_index: int,
        eps: float,
        output_eps: float,
        *,
        config: AllReduceAddAttnResRmsNormConfig | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-reduce `input`, then AttnRes. Returns the new prefix and the output."""
        if self.lifecycle.status == "broken":
            raise RuntimeError(
                f"broken: {self.lifecycle.detail}. Close it and build a new one on "
                "every rank."
            )
        if self.disabled:
            raise RuntimeError(f"disabled: {type(self).__name__} runs no call")
        assert self.state is not None, "an open communicator has its state"
        if input.dim() != 2:
            raise RuntimeError(f"not_two_d: not {tuple(input.shape)}")

        prefix_output, output = torch.empty_like(input), torch.empty_like(input)
        if (
            self.lifecycle.status == "capturing"
            and not torch.cuda.is_current_stream_capturing()
        ):
            return prefix_output, output

        if config is None:
            rows, cols = input.shape
            nearest = self.state.tuned_table.nearest(
                "all_reduce_add_attn_res_rms_norm",
                None,
                self.arguments.quantization,
                self.arguments.world,
                rows,
                cols,
            )
            if nearest is None:
                raise RuntimeError(
                    f"{Error.row_past_step.name}: no config holds {input.shape}"
                )
            _, picked = nearest
            assert isinstance(picked, AllReduceAddAttnResRmsNormConfig), picked
            config = picked
        if self.arguments.quantization == "exact" and config.quantization != "exact":
            raise AssertionError(
                f"an exact communicator given an INT4 config: {config}"
            )

        block_output = blocks[:, write_index] if write_index >= 0 else None
        if torch.cuda.is_current_stream_capturing():
            self.lifecycle.captured.append(
                f"all_reduce_add_attn_res_rms_norm {write_index} {config}"
            )
        error: int | None
        ops = torch.ops._rocm_C
        match config:
            case AllReduceAddAttnResRmsNormSimplePushConfig():
                error = ops.hip_custom_communicator_all_reduce_add_attn_res_rms_norm_simple_push(  # noqa: E501
                    state=self.state.handle,
                    input=input,
                    prefix=prefix,
                    blocks=blocks,
                    norm_weight=norm_weight,
                    qk_weight=qk_weight,
                    output_norm_weight=output_norm_weight,
                    prefix_output=prefix_output,
                    output=output,
                    block_output=block_output,
                    num_blocks=num_blocks,
                    eps=eps,
                    output_eps=output_eps,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    attn_res_blocks_per_register_tile=config.attn_res_blocks_per_register_tile,
                    rows_per_shared_memory_tile=config.rows_per_shared_memory_tile,
                    cols_per_shared_memory_tile=config.cols_per_shared_memory_tile,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
            case AllReduceAddAttnResRmsNormSimplePullConfig():
                error = ops.hip_custom_communicator_all_reduce_add_attn_res_rms_norm_simple_pull(  # noqa: E501
                    state=self.state.handle,
                    input=input,
                    prefix=prefix,
                    blocks=blocks,
                    norm_weight=norm_weight,
                    qk_weight=qk_weight,
                    output_norm_weight=output_norm_weight,
                    prefix_output=prefix_output,
                    output=output,
                    block_output=block_output,
                    num_blocks=num_blocks,
                    eps=eps,
                    output_eps=output_eps,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    attn_res_blocks_per_register_tile=config.attn_res_blocks_per_register_tile,
                    rows_per_shared_memory_tile=config.rows_per_shared_memory_tile,
                    cols_per_shared_memory_tile=config.cols_per_shared_memory_tile,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
            case AllReduceAddAttnResRmsNormLamportConfig():
                error = ops.hip_custom_communicator_all_reduce_add_attn_res_rms_norm_lamport(  # noqa: E501
                    state=self.state.handle,
                    input=input,
                    prefix=prefix,
                    blocks=blocks,
                    norm_weight=norm_weight,
                    qk_weight=qk_weight,
                    output_norm_weight=output_norm_weight,
                    prefix_output=prefix_output,
                    output=output,
                    block_output=block_output,
                    num_blocks=num_blocks,
                    eps=eps,
                    output_eps=output_eps,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    attn_res_blocks_per_register_tile=config.attn_res_blocks_per_register_tile,
                    rows_per_shared_memory_tile=config.rows_per_shared_memory_tile,
                    cols_per_shared_memory_tile=config.cols_per_shared_memory_tile,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
            case AllReduceAddAttnResRmsNormLLConfig():
                error = ops.hip_custom_communicator_all_reduce_add_attn_res_rms_norm_ll(
                    state=self.state.handle,
                    input=input,
                    prefix=prefix,
                    blocks=blocks,
                    norm_weight=norm_weight,
                    qk_weight=qk_weight,
                    output_norm_weight=output_norm_weight,
                    prefix_output=prefix_output,
                    output=output,
                    block_output=block_output,
                    num_blocks=num_blocks,
                    eps=eps,
                    output_eps=output_eps,
                    algorithm=config.algorithm,
                    quantization=config.quantization,
                    bytes_per_thread=config.bytes_per_thread,
                    threads_per_block=config.threads_per_block,
                    peers_per_group=config.peers_per_group,
                    attn_res_blocks_per_register_tile=config.attn_res_blocks_per_register_tile,
                    rows_per_shared_memory_tile=config.rows_per_shared_memory_tile,
                    cols_per_shared_memory_tile=config.cols_per_shared_memory_tile,
                    waves_per_eu=config.waves_per_eu,
                    blocks_per_grid=config.blocks_per_grid,
                )
        if error is not None:
            raise RuntimeError(f"{Error(error).name}: {config} on {input.shape}")
        return prefix_output, output

    @final
    @contextmanager
    def capture(self, graph: torch.cuda.CUDAGraph | None = None) -> Iterator[None]:
        """Wrap a CUDA graph capture. Registers its inputs with the peers on
        exit. What the capture holds of the input tables lives as long as
        `graph`, the graph being captured, and goes back when it is freed;
        with no graph given it lives as long as the communicator, which suits a
        graph kept for the process's life."""
        with self.lifecycle.lock:
            if self.lifecycle.status != "open":
                raise RuntimeError(
                    f"capture_not_open: capture() while {self.lifecycle.status}"
                )
            self.lifecycle.status = "capturing"
            self.lifecycle.captured = []
            graph_id = self.lifecycle.graphs
            self.lifecycle.graphs += 1
        raised: BaseException | None = None
        try:
            yield
        except BaseException as e:
            raised = e
        # Every rank recorded the same launches, or the graph's replays would
        # wait on rounds a peer never runs.
        everyone: list[list[str] | None] = [None] * self.arguments.world
        dist.all_gather_object(
            everyone, self.lifecycle.captured, group=self.arguments.cpu_group
        )
        disagree = any(theirs != everyone[0] for theirs in everyone)
        # The captured launches' inputs exchanged and their tables filled
        # before any replay, a collective every rank makes whatever its
        # capture did; on an error their slots go back.
        assert self.state is not None
        error = torch.ops._rocm_C.hip_custom_communicator_register_graph(
            state=self.state.handle, graph=graph_id
        )
        if error is None and graph is not None:
            # The graph owns its slots: they go back when it is freed.
            weakref.finalize(graph, _release_graph, weakref.ref(self), graph_id)
        refused = (
            isinstance(raised, RuntimeError)
            and str(raised).split(":")[0] in Error.__members__
            and not str(raised).startswith(Error.hip_failed.name)
        )
        why = (
            f"{Error.ranks_disagree.name}: the captured calls"
            if disagree
            else f"{Error(error).name}: the captured inputs"
            if error is not None
            else None
            if raised is None or refused
            else f"{type(raised).__name__}: {raised}"
        )
        life = self.lifecycle
        with life.lock:
            if why is not None:
                if life.status not in ("broken", "abandoned", "closed"):
                    life.status, life.error = "broken", Error.capture_raised
                    life.detail = why
                    logger.error("%s broken: %s", type(self).__name__, why)
            elif life.status == "capturing":
                life.status = "open"
        if raised is not None:
            raise raised
        if disagree:
            raise RuntimeError(f"{Error.ranks_disagree.name}: the captured calls")
        if error is not None:
            raise RuntimeError(f"{Error(error).name}: the captured inputs")

    @final
    def tuned(
        self, op: Op, rows: int, cols: int, residual: bool | None = None
    ) -> Config:
        assert self.state is not None, "an open communicator has its state"
        nearest = self.state.tuned_table.nearest(
            op, residual, self.arguments.quantization, self.arguments.world, rows, cols
        )
        assert nearest is not None, f"{op}: no config holds {cols} columns"
        return nearest[1]

    @final
    def all_reduce_kernel_config(
        self,
        kind: type[AllReduceConfig],
        algorithm: AllReduceAlgorithm,
        rows: int,
        cols: int,
        quantization: Quantization = "exact",
    ) -> AllReduceConfig | None:
        """The all-reduce config of type `kind` and `algorithm` for a call of
        `rows` by `cols` (TunedTable.all_reduce_kernel_config)."""
        assert self.state is not None, "an open communicator has its state"
        return self.state.tuned_table.all_reduce_kernel_config(
            kind, algorithm, rows, cols, quantization, self.arguments.world
        )

    @final
    def add_rms_norm_kernel_config(
        self,
        kind: type[AllReduceAddRmsNormConfig],
        algorithm: AllReduceAddRmsNormAlgorithm,
        rows: int,
        cols: int,
        quantization: Quantization = "exact",
    ) -> AllReduceAddRmsNormConfig | None:
        """The all-reduce with RMSNorm's config of type `kind` and `algorithm`
        for a call of `rows` by `cols` (TunedTable.add_rms_norm_kernel_config)."""
        assert self.state is not None, "an open communicator has its state"
        return self.state.tuned_table.add_rms_norm_kernel_config(
            kind, algorithm, rows, cols, quantization, self.arguments.world
        )

    @final
    def add_attn_res_rms_norm_kernel_config(
        self,
        kind: type[AllReduceAddAttnResRmsNormConfig],
        algorithm: AllReduceAddAttnResRmsNormAlgorithm,
        rows: int,
        cols: int,
        quantization: Quantization = "exact",
    ) -> AllReduceAddAttnResRmsNormConfig | None:
        """The all-reduce with AttnRes and RMSNorm's config of type `kind` and
        `algorithm` for a call of `rows` by `cols`
        (TunedTable.add_attn_res_rms_norm_kernel_config)."""
        assert self.state is not None, "an open communicator has its state"
        return self.state.tuned_table.add_attn_res_rms_norm_kernel_config(
            kind, algorithm, rows, cols, quantization, self.arguments.world
        )

    @final
    def close(self) -> None:
        """Close the communicator. Every rank must call it."""
        if self.lifecycle.status == "closed":
            return
        if self.lifecycle.status == "capturing":
            raise RuntimeError(
                "close_while_capturing: the graph being recorded would replay "
                "against released buffers; leave the capture first"
            )
        with self.lifecycle.lock:
            self.lifecycle.status = "closed"
        with self.lifecycle.teardown:
            if self.state is None:
                return
            try:
                torch.accelerator.synchronize(self.arguments.device)
            except RuntimeError as e:
                logger.error(
                    "HipCustomCommunicator close: the device did not finish: %s", e
                )
            close_state(self.state.handle, alone=False)
            self.state = None

    @final
    def abandon(self, wait_s: float = ABANDON_WAIT_S) -> None:
        with self.lifecycle.lock:
            if not self.lifecycle.holds():
                return
            self.lifecycle.status = "abandoned"
        if self.state is None:
            return
        if not self.lifecycle.teardown.acquire(blocking=False):
            return
        try:
            failed: list[BaseException] = []

            def synchronize() -> None:
                try:
                    torch.accelerator.synchronize(self.arguments.device)
                except BaseException as e:  # noqa: BLE001 -- reported as not finished
                    failed.append(e)

            waiter = threading.Thread(target=synchronize, daemon=True)
            waiter.start()
            waiter.join(wait_s)
            if not waiter.is_alive() and not failed:
                close_state(self.state.handle, alone=True)
                self.state = None
        finally:
            self.lifecycle.teardown.release()

    @final
    def __enter__(self) -> "HipCustomCommunicator":
        return self

    @final
    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        if self.lifecycle.holds():
            warnings.warn(
                f"{type(self).__name__} was never closed; its peer handles and buffers "
                f"were left to garbage collection. Use `with make_communicator(...) as "
                f"comm:` "
                f"or call `close()`.",
                ResourceWarning,
                stacklevel=2,
            )
