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
from dataclasses import dataclass, field, fields, replace
from enum import IntEnum
from pathlib import Path
from types import FrameType
from typing import Any, ClassVar, Literal, cast, final, get_args

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

__all__ = [
    "HipCustomCommunicator",
    "AllReduceConfig",
    "AllReduceSimpleConfig",
    "AllReduceLLConfig",
    "AllReduceLamportConfig",
    "AllReduceAddRmsNormConfig",
    "AllReduceAddRmsNormSimpleConfig",
    "AllReduceAddAttnResRmsNormConfig",
    "get_hip_custom_communicator",
]

Op = Literal[
    "all_reduce",
    "all_reduce_add_rms_norm",
    "all_reduce_add_attn_res_rms_norm",
]

Quantization = Literal["exact", "int4"]

_QUANTIZATIONS: tuple[Quantization, ...] = ("exact", "int4")

Protocol = Literal["ll", "lamport", "simple_push", "simple_pull"]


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

Algorithm = Literal[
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

_CONFIG_KEYS = (
    "kernel",
    "algorithm",
    "protocol",
    "grid_x",
    "grid_y",
    "grid_z",
    "block_x",
    "block_y",
    "block_z",
    "waves_per_eu",
    "tile_m",
    "tile_n",
    "tile_k",
    "quantization",
    "pack_bytes",
    "chunk_size",
)

# The protocols whose inboxes are chunked (a block's region, a chunk a writer:
# REGIONS, kernels/common/types.cuh); LL's and Lamport's are fixed lines.
_CHUNKED: tuple[Protocol, ...] = ("simple_push", "simple_pull")

# A chunk is whole INT4 scale alignments (kInt4ScalesAlign).
_CHUNK_ALIGN = 256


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
    unfenced_too_small = 24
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
    block_rows_do_not_divide_world = 44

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


@dataclass(frozen=True)
class Build:
    algorithm: str
    protocol: Protocol
    block_x: int
    block_y: int
    block_z: int
    waves_per_eu: int
    tile_m: int
    tile_n: int
    tile_k: int
    quantization: Quantization
    pack_bytes: int

    @classmethod
    def of(cls, config: "FlatConfig") -> "Build":
        return cls(
            algorithm=config.algorithm,
            protocol=config.protocol,
            block_x=config.block_x,
            block_y=config.block_y,
            block_z=config.block_z,
            waves_per_eu=config.waves_per_eu,
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            tile_k=config.tile_k,
            quantization=config.quantization,
            pack_bytes=config.pack_bytes,
        )

    def runs_at(self, world: int) -> bool:
        """Whether the build is built and launched at this world: its rows of
        threads divide the ranks (builds.py)."""
        return world % self.block_y == 0


# The all-reduce on Simple, a case of its own: simple_push or simple_pull,
# one-shot or two-shot, exact or INT4 (the two-shot). A block is one row of
# threads_per_block threads covering a tile of bytes_per_thread each; the grid
# is blocks_per_grid blocks, each a region of the Simple inbox and taking
# tiles b, b + grid, ...; a phase carries chunk_size bytes to a peer, a row
# counted at its exact width (NCCL's chunkSize). (all_reduce_simple,
# all_reduce.cuh.)
_SIMPLE_KNOBS = (
    "bytes_per_thread",
    "threads_per_block",
    "chunk_size",
    "waves_per_eu",
    "blocks_per_grid",
)


@dataclass(frozen=True)
class AllReduceSimpleConfig:
    kernel: ClassVar[str] = "all_reduce"
    algorithms: ClassVar[tuple[str, ...]] = get_args(AllReduceAlgorithm)
    pack_bytes: ClassVar[int] = 16
    protocol: Protocol
    algorithm: AllReduceAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    chunk_size: int
    waves_per_eu: int
    blocks_per_grid: int


# The all-reduce with RMSNorm on Simple, a case of its own: the all-reduce's
# Simple fields (a block one row of threads, a tile a piece of a row, the grid
# blocks_per_grid blocks; all_reduce_add_rms_norm_simple).
@dataclass(frozen=True)
class AllReduceAddRmsNormSimpleConfig:
    kernel: ClassVar[str] = "all_reduce_add_rms_norm"
    algorithms: ClassVar[tuple[str, ...]] = get_args(AllReduceAddRmsNormAlgorithm)
    pack_bytes: ClassVar[int] = 16
    protocol: Protocol
    algorithm: AllReduceAddRmsNormAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    chunk_size: int
    waves_per_eu: int
    blocks_per_grid: int


@dataclass(frozen=True)
class AllReduceAddAttnResRmsNormConfig:
    kernel: ClassVar[str] = "all_reduce_add_attn_res_rms_norm"
    algorithms: ClassVar[tuple[str, ...]] = get_args(
        AllReduceAddAttnResRmsNormAlgorithm
    )
    algorithm: AllReduceAddAttnResRmsNormAlgorithm
    protocol: Protocol
    grid_x: int
    grid_y: int
    grid_z: int
    block_x: int
    block_y: int
    block_z: int
    waves_per_eu: int
    tile_m: int
    tile_n: int
    tile_k: int
    quantization: Quantization
    pack_bytes: int
    chunk_size: int


# The all-reduce on Lamport, a case of the config of its own: its algorithm
# and its knobs. A block is a wave a peer (64 by world threads) and the grid
# covers the input, both derived at launch (all_reduce_lamport,
# all_reduce.cuh); Lamport moves exact values in 16-byte packs. The knobs: the
# bytes a thread moves of a part (a part, 64 threads of it, fits an inbox row)
# and the compiler's waves an EU.
_LAMPORT_KNOBS: Mapping[str, tuple[int, ...]] = {
    "bytes_per_thread": (16, 32),
    "waves_per_eu": (1,),
}
# Its grid's knob: the blocks, any whole number from 1, each taking ranges b,
# b + grid, ... (one with none idles). A launch's, not a build's: a grid past
# the inbox's rows or the resident blocks is refused.
_LAMPORT_LAUNCH_KNOBS = ("blocks_per_grid",)


@dataclass(frozen=True)
class AllReduceLamportConfig:
    kernel: ClassVar[str] = "all_reduce"
    protocol: ClassVar[Protocol] = "lamport"
    algorithms: ClassVar[tuple[str, ...]] = get_args(AllReduceAlgorithm)
    quantization: ClassVar[Quantization] = "exact"
    pack_bytes: ClassVar[int] = 16
    algorithm: AllReduceAlgorithm
    bytes_per_thread: int
    waves_per_eu: int
    blocks_per_grid: int


# The all-reduce on LL, a case of its own: the one-shot, exact or INT4. A
# block is rows_per_block rows of threads, each a share of the peers (world /
# rows each), its threads_per_block / rows_per_block threads covering a tile
# of bytes_per_thread each; the grid is blocks_per_grid blocks, each taking
# tiles b, b + grid, ... (all_reduce_ll, all_reduce.cuh). Each knob a whole
# number from 1, checked by the host and by builds.py.
_LL_KNOBS = (
    "bytes_per_thread",
    "threads_per_block",
    "rows_per_block",
    "waves_per_eu",
    "blocks_per_grid",
)


@dataclass(frozen=True)
class AllReduceLLConfig:
    kernel: ClassVar[str] = "all_reduce"
    protocol: ClassVar[Protocol] = "ll"
    algorithms: ClassVar[tuple[str, ...]] = ("one_shot",)
    pack_bytes: ClassVar[int] = 16
    algorithm: AllReduceAlgorithm
    quantization: Quantization
    bytes_per_thread: int
    threads_per_block: int
    rows_per_block: int
    waves_per_eu: int
    blocks_per_grid: int

    def runs_at(self, world: int) -> bool:
        """Its rows of threads share the peers evenly: built and launched at
        the worlds they divide."""
        return world % self.rows_per_block == 0


# The fused ops' flat record; the all-reduce's configs are its cases.
FlatConfig = AllReduceAddAttnResRmsNormConfig
AllReduceConfig = AllReduceSimpleConfig | AllReduceLLConfig | AllReduceLamportConfig
AllReduceAddRmsNormConfig = AllReduceAddRmsNormSimpleConfig
# The Simple cases, of every op: their fields alike (_SIMPLE_KNOBS).
SimpleConfig = AllReduceSimpleConfig | AllReduceAddRmsNormSimpleConfig
Config = FlatConfig | AllReduceConfig | AllReduceAddRmsNormConfig
_KERNELS = ("all_reduce", "all_reduce_add_rms_norm", FlatConfig.kernel)

_CONFIGS: Mapping[str, type[FlatConfig]] = {
    c.kernel: c for c in (AllReduceAddAttnResRmsNormConfig,)
}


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
    answers: dict[tuple, tuple[TunedInput, Config]] = field(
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
    ) -> tuple[TunedInput, Config]:
        """The config tuned for the input nearest to this call."""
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
        ]
        fitting = [
            (i, c)
            for i, c in tuned
            if all(cols * _DTYPE_BYTES[i.dtype] % pack == 0 for pack in (c.pack_bytes,))
        ]
        tuned = fitting or tuned
        width = min((i.hidden for i, _ in tuned), key=lambda h: abs(h - cols))
        answer = min(
            ((i, c) for i, c in tuned if i.hidden == width),
            key=lambda ic: (abs(ic[0].tokens * width - rows * cols), ic[0].tokens),
        )
        self.answers[question] = answer
        return answer

    def kernel_config(
        self,
        kernel: str,
        algorithm: Algorithm,
        protocol: Protocol,
        rows: int,
        cols: int,
        quantization: Quantization,
        world: int,
    ) -> Config | None:
        assert kernel in _KERNELS, f"no op's kernel is {kernel}"
        builds = {
            Build.of(c)
            for c in self.configs
            if c.kernel == kernel and isinstance(c, FlatConfig)
        }
        # An LL or Simple config's build: its knobs but the launch's, and its
        # quantization.
        case_builds = {
            replace(c, blocks_per_grid=1, chunk_size=0)
            if isinstance(c, SimpleConfig)
            else replace(c, blocks_per_grid=1)
            for c in self.configs
            if isinstance(c, AllReduceLLConfig | SimpleConfig)
        }

        def takes(c: Config, moving: Quantization) -> bool:
            if not (
                c.kernel == kernel
                and c.algorithm == algorithm
                and c.protocol == protocol
                and c.quantization == moving
            ):
                return False
            # A Lamport config is built at every world, and exact.
            if isinstance(c, AllReduceLamportConfig):
                return quantization == "exact"
            # An LL config at the worlds its rows divide, its build in the
            # quantization asked for.
            if isinstance(c, AllReduceLLConfig):
                return c.runs_at(world) and (
                    replace(c, blocks_per_grid=1, quantization=quantization)
                    in case_builds
                )
            if isinstance(c, SimpleConfig):
                return (
                    replace(
                        c, blocks_per_grid=1, chunk_size=0, quantization=quantization
                    )
                    in case_builds
                )
            return Build.of(c).runs_at(world) and (
                replace(Build.of(c), quantization=quantization) in builds
            )

        for moving in (
            (quantization, "exact") if quantization == "int4" else (quantization,)
        ):
            found = []
            for i, pick in self.picks.items():
                if i.world == world and takes(pick, moving):
                    found.append((i, pick))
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
                first = next((c for c in self.configs if takes(c, moving)), None)
                if first is None:
                    continue
                config = first
            if isinstance(config, AllReduceLamportConfig):
                return config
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


def parse_tuned_table(path: Path, arch: str) -> TunedTable | Error:
    """Read and check the tuned table for this arch."""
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
        return _table_of(tables, path, arch)
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        logger.error(
            "HipCustomCommunicator open: %s: %s",
            Error.tuned_table_unsound.name,
            f"{path}: {type(e).__name__}: {e}",
        )
        return Error.tuned_table_unsound


def _table_of(tables: Any, path: Path, arch: str) -> TunedTable | Error:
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
        # The all-reduce's configs are its cases, decoded by protocol.
        if c.get("kernel") == "all_reduce_add_rms_norm":
            fused = _decode_simple(c, AllReduceAddRmsNormSimpleConfig)
            if isinstance(fused, str):
                logger.error(
                    "HipCustomCommunicator open: %s: %s",
                    Error.tuned_table_unsound.name,
                    f"{where}: {fused}",
                )
                return Error.tuned_table_unsound
            configs.append(fused)
            continue
        if c.get("kernel") == "all_reduce":
            case = (
                _decode_lamport(c)
                if c.get("protocol") == "lamport"
                else _decode_ll(c)
                if c.get("protocol") == "ll"
                else _decode_simple(c)
            )
            if isinstance(case, str):
                logger.error(
                    "HipCustomCommunicator open: %s: %s",
                    Error.tuned_table_unsound.name,
                    f"{where}: {case}",
                )
                return Error.tuned_table_unsound
            configs.append(case)
            continue
        kernel = c.get("kernel")
        if kernel not in _CONFIGS or c.get("op") != _QUALIFIED + kernel:
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: {kernel} is no kernel of {c.get('op')}",
            )
            return Error.tuned_table_unsound
        cls = _CONFIGS[c["kernel"]]
        own = {f.name for f in fields(cls)}
        keys = ["op", *_CONFIG_KEYS]
        if list(c) != keys:
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where} has keys {list(c)}, not {keys}",
            )
            return Error.tuned_table_unsound
        if c["algorithm"] not in cls.algorithms:
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: {c['kernel']} has no algorithm {c['algorithm']}",
            )
            return Error.tuned_table_unsound
        if c["protocol"] not in get_args(Protocol):
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: no protocol {c['protocol']}",
            )
            return Error.tuned_table_unsound
        chunk = c["chunk_size"]
        if not isinstance(chunk, int) or (
            chunk < _CHUNK_ALIGN or chunk % _CHUNK_ALIGN
            if c["protocol"] in _CHUNKED
            else chunk != 0
        ):
            logger.error(
                "HipCustomCommunicator open: %s: %s",
                Error.tuned_table_unsound.name,
                f"{where}: chunk_size {chunk}: a Simple config's is whole "
                f"{_CHUNK_ALIGN}-byte units, LL's and Lamport's 0",
            )
            return Error.tuned_table_unsound
        for k in ("algorithm", "tile_k"):
            if k not in own and c[k] != getattr(cls, k):
                logger.error(
                    "HipCustomCommunicator open: %s: %s",
                    Error.tuned_table_unsound.name,
                    f"{where}: {c['kernel']}'s {k} is {getattr(cls, k)}, not {c[k]}",
                )
                return Error.tuned_table_unsound
        config = cls(**{k: c[k] for k in keys if k in own})
        configs.append(config)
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
            if config.kernel != name:
                logger.error(
                    "HipCustomCommunicator open: %s: %s",
                    Error.tuned_table_unsound.name,
                    f"{where}: its config is {config.kernel}'s, not {name}'s",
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


def _decode_lamport(c: Mapping[str, Any]) -> AllReduceLamportConfig | str:
    """An all-reduce config on Lamport: its op, kernel, protocol, algorithm
    and knobs, in order, each knob one of its allowed values; or what is wrong
    with it."""
    cls = AllReduceLamportConfig
    keys = [
        "op",
        "kernel",
        "protocol",
        "algorithm",
        *_LAMPORT_KNOBS,
        *_LAMPORT_LAUNCH_KNOBS,
    ]
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["kernel"] != cls.kernel or c["op"] != _QUALIFIED + cls.kernel:
        return f"Lamport is {cls.kernel}'s, not {c['kernel']} of {c['op']}"
    if c["algorithm"] not in cls.algorithms:
        return f"{cls.kernel} has no algorithm {c['algorithm']}"
    for knob, allowed in _LAMPORT_KNOBS.items():
        if c[knob] not in allowed:
            return f"Lamport's {knob} is one of {allowed}, not {c[knob]}"
    for knob in _LAMPORT_LAUNCH_KNOBS:
        if not isinstance(c[knob], int) or isinstance(c[knob], bool) or c[knob] < 1:
            return f"Lamport's {knob} is a whole number from 1, not {c[knob]}"
    return cls(
        c["algorithm"],
        *(c[k] for k in _LAMPORT_KNOBS),
        *(c[k] for k in _LAMPORT_LAUNCH_KNOBS),
    )


def _decode_ll(c: Mapping[str, Any]) -> AllReduceLLConfig | str:
    """An all-reduce config on LL: its op, kernel, protocol, algorithm,
    quantization and knobs, in order, each knob a whole number from 1; or what
    is wrong with it."""
    cls = AllReduceLLConfig
    keys = ["op", "kernel", "protocol", "algorithm", "quantization", *_LL_KNOBS]
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + cls.kernel:
        return f"LL is {cls.kernel}'s, not {c['op']}'s"
    if c["algorithm"] not in cls.algorithms:
        return f"LL's {cls.kernel} has no algorithm {c['algorithm']}"
    if c["quantization"] not in get_args(Quantization):
        return f"no quantization {c['quantization']}"
    for knob in _LL_KNOBS:
        if not isinstance(c[knob], int) or isinstance(c[knob], bool) or c[knob] < 1:
            return f"LL's {knob} is a whole number from 1, not {c[knob]}"
    return cls(c["algorithm"], c["quantization"], *(c[k] for k in _LL_KNOBS))


def _decode_simple(
    c: Mapping[str, Any], cls: type[SimpleConfig] = AllReduceSimpleConfig
) -> SimpleConfig | str:
    """An all-reduce config on Simple: its op, kernel, protocol, algorithm,
    quantization and knobs, in order, each knob a whole number from 1; or what
    is wrong with it."""
    keys = ["op", "kernel", "protocol", "algorithm", "quantization", *_SIMPLE_KNOBS]
    if list(c) != keys:
        return f"has keys {list(c)}, not {keys}"
    if c["op"] != _QUALIFIED + cls.kernel:
        return f"{cls.kernel} is not {c['op']}'s"
    if c["protocol"] not in _CHUNKED:
        return f"{cls.kernel} has no protocol {c['protocol']}"
    if c["algorithm"] not in cls.algorithms:
        return f"{cls.kernel} has no algorithm {c['algorithm']}"
    if c["quantization"] not in get_args(Quantization):
        return f"no quantization {c['quantization']}"
    for knob in _SIMPLE_KNOBS:
        if not isinstance(c[knob], int) or isinstance(c[knob], bool) or c[knob] < 1:
            return f"Simple's {knob} is a whole number from 1, not {c[knob]}"
    return cls(
        c["protocol"],
        c["algorithm"],
        c["quantization"],
        *(c[k] for k in _SIMPLE_KNOBS),
    )


def simple_regions(table: TunedTable) -> tuple[int, int]:
    """The Simple inboxes' regions (REGIONS, kernels/common/types.cuh): the
    blocks that own one, the widest Simple grid among the table's configs, and
    a region's chunk, the largest chunk_size among them, so every config's
    launch fits its region."""
    chunked = [
        c
        for c in table.configs
        if isinstance(c, SimpleConfig | FlatConfig) and c.protocol in _CHUNKED
    ]
    return (
        max(
            (
                c.blocks_per_grid if isinstance(c, SimpleConfig) else c.grid_x
                for c in chunked
            ),
            default=1,
        ),
        max((c.chunk_size for c in chunked), default=_CHUNK_ALIGN),
    )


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
    tuned_table = parse_tuned_table(
        tuned_path, torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    )
    if not isinstance(tuned_table, TunedTable):
        return tuned_table
    simple_blocks, chunk_bytes = simple_regions(tuned_table)
    error, handle, arch = torch.ops._rocm_C.hip_custom_communicator_open(
        group=cpu_group.group_name,
        device=device.index,
        max_rows=max_rows,
        max_cols=max_cols,
        simple_blocks=simple_blocks,
        chunk_bytes=chunk_bytes,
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
            _, picked = self.state.tuned_table.nearest(
                "all_reduce",
                None,
                self.arguments.quantization,
                self.arguments.world,
                rows,
                cols,
            )
            assert isinstance(picked, AllReduceConfig), picked
            config = picked
        if self.arguments.quantization == "exact" and config.quantization != "exact":
            raise AssertionError(
                f"an exact communicator given an INT4 config: {config}"
            )

        if capturing:
            self.lifecycle.captured.append(f"all_reduce {config}")
        if isinstance(config, AllReduceLLConfig):
            error = torch.ops._rocm_C.hip_custom_communicator_all_reduce_ll(
                state=self.state.handle,
                input=input,
                output=output,
                algorithm=config.algorithm,
                quantization=config.quantization,
                bytes_per_thread=config.bytes_per_thread,
                threads_per_block=config.threads_per_block,
                rows_per_block=config.rows_per_block,
                waves_per_eu=config.waves_per_eu,
                blocks_per_grid=config.blocks_per_grid,
            )
            if error is not None:
                raise RuntimeError(f"{Error(error).name}: {config} on {input.shape}")
            return output
        if isinstance(config, AllReduceLamportConfig):
            error = torch.ops._rocm_C.hip_custom_communicator_all_reduce_lamport(
                state=self.state.handle,
                input=input,
                output=output,
                algorithm=config.algorithm,
                bytes_per_thread=config.bytes_per_thread,
                waves_per_eu=config.waves_per_eu,
                blocks_per_grid=config.blocks_per_grid,
            )
            if error is not None:
                raise RuntimeError(f"{Error(error).name}: {config} on {input.shape}")
            return output
        error = torch.ops._rocm_C.hip_custom_communicator_all_reduce_simple(
            state=self.state.handle,
            input=input,
            output=output,
            algorithm=config.algorithm,
            protocol=config.protocol,
            quantization=config.quantization,
            bytes_per_thread=config.bytes_per_thread,
            threads_per_block=config.threads_per_block,
            chunk_size=config.chunk_size,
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
            _, picked = self.state.tuned_table.nearest(
                "all_reduce_add_rms_norm",
                add,
                self.arguments.quantization,
                self.arguments.world,
                rows,
                cols,
            )
            assert isinstance(picked, AllReduceAddRmsNormConfig), picked
            config = picked
        if self.arguments.quantization == "exact" and config.quantization != "exact":
            raise AssertionError(
                f"an exact communicator given an INT4 config: {config}"
            )

        if torch.cuda.is_current_stream_capturing():
            self.lifecycle.captured.append(f"all_reduce_add_rms_norm {add} {config}")
        error = (
            torch.ops._rocm_C.hip_custom_communicator_all_reduce_add_rms_norm_simple(
                state=self.state.handle,
                input=input,
                residual=residual,
                weight=weight,
                output=output,
                residual_output=residual_output,
                eps=eps,
                algorithm=config.algorithm,
                protocol=config.protocol,
                quantization=config.quantization,
                bytes_per_thread=config.bytes_per_thread,
                threads_per_block=config.threads_per_block,
                chunk_size=config.chunk_size,
                waves_per_eu=config.waves_per_eu,
                blocks_per_grid=config.blocks_per_grid,
            )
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
            _, picked = self.state.tuned_table.nearest(
                "all_reduce_add_attn_res_rms_norm",
                None,
                self.arguments.quantization,
                self.arguments.world,
                rows,
                cols,
            )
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
        error = (
            torch.ops._rocm_C.hip_custom_communicator_all_reduce_add_attn_res_rms_norm(  # noqa: E501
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
                protocol=config.protocol,
                grid_x=config.grid_x,
                grid_y=config.grid_y,
                grid_z=config.grid_z,
                block_x=config.block_x,
                block_y=config.block_y,
                block_z=config.block_z,
                waves_per_eu=config.waves_per_eu,
                tile_m=config.tile_m,
                tile_n=config.tile_n,
                tile_k=config.tile_k,
                quantization=config.quantization,
                pack_bytes=config.pack_bytes,
                chunk_size=config.chunk_size,
            )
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
        _, config = self.state.tuned_table.nearest(
            op, residual, self.arguments.quantization, self.arguments.world, rows, cols
        )
        return config

    @final
    def kernel_config(
        self,
        kernel: str,
        algorithm: Algorithm,
        protocol: Protocol,
        rows: int,
        cols: int,
        quantization: Quantization = "exact",
    ) -> Config | None:
        assert self.state is not None, "an open communicator has its state"
        return self.state.tuned_table.kernel_config(
            kernel,
            algorithm,
            protocol,
            rows,
            cols,
            quantization,
            self.arguments.world,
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
