# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A count of what a run asks of the TP communicator, for sizing benchmarks.

Off unless `VLLM_LOG_TP_CALLS_PATH` names a directory. Each process then
counts every FULL CUDA graph replay by its tokens, and every call of
`HipCustomCommunicator` by its op, whether the stream was capturing, the
tokens of the forward's batch descriptor, the input's rows and columns,
whether a residual was given and `num_blocks`. A replay runs a graph's
collectives without Python, so what a replay calls is its capture's calls.

Each process writes `<directory>/<process name>.<pid>.json` at most once a
second and at exit, whole and renamed into place. It only counts and
writes: nothing is synchronized.
"""

import atexit
import json
import multiprocessing
import os
import time
from pathlib import Path

import torch

import vllm.envs as envs

_directory: str | None = envs.VLLM_LOG_TP_CALLS_PATH
enabled: bool = bool(_directory)

_replays: dict[int, int] = {}
_calls: dict[tuple[str, bool, int, int, int, bool, int], int] = {}
_written = 0.0
_registered = False


def _write() -> None:
    assert _directory is not None
    try:
        directory = Path(_directory)
        directory.mkdir(parents=True, exist_ok=True)
        name, pid = multiprocessing.current_process().name, os.getpid()
        record = {
            "process": name,
            "pid": pid,
            "replays": [
                {"num_tokens": tokens, "count": count}
                for tokens, count in sorted(_replays.items())
            ],
            "calls": [
                {
                    "op": op,
                    "capturing": capturing,
                    "graph_tokens": graph_tokens,
                    "rows": rows,
                    "cols": cols,
                    "residual": residual,
                    "num_blocks": num_blocks,
                    "count": count,
                }
                for (
                    op,
                    capturing,
                    graph_tokens,
                    rows,
                    cols,
                    residual,
                    num_blocks,
                ), count in sorted(_calls.items())
            ],
        }
        path = directory / f"{name}.{pid}.json"
        scratch = path.with_suffix(".tmp")
        scratch.write_text(json.dumps(record) + "\n")
        os.replace(scratch, path)
    except OSError:
        return


def _counted() -> None:
    global _written, _registered
    if not _registered:
        _registered = True
        atexit.register(_write)
    now = time.monotonic()
    if now - _written >= 1.0:
        _written = now
        _write()


def log_replay(num_tokens: int) -> None:
    """Count one replay of the FULL graph captured at `num_tokens`."""
    _replays[num_tokens] = _replays.get(num_tokens, 0) + 1
    _counted()


def log_call(
    op: str, input: torch.Tensor, residual: bool = False, num_blocks: int = -1
) -> None:
    """Count one call of the communicator's `op` on `input`."""
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    graph_tokens = -1
    if is_forward_context_available():
        descriptor = get_forward_context().batch_descriptor
        if descriptor is not None:
            graph_tokens = descriptor.num_tokens
    rows, cols = input.shape
    key = (
        op,
        torch.cuda.is_current_stream_capturing(),
        graph_tokens,
        rows,
        cols,
        residual,
        num_blocks,
    )
    _calls[key] = _calls.get(key, 0) + 1
    _counted()
