# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from typing import get_args

import pytest
import ray
import torch
import torch.distributed as dist

from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.distributed.device_communicators.hip_custom_communicator import (
    AllReduceAddAttnResRmsNormAlgorithm,
    AllReduceAddAttnResRmsNormConfig,
    AllReduceAddAttnResRmsNormLamportConfig,
    AllReduceAddRmsNormAlgorithm,
    AllReduceAddRmsNormConfig,
    AllReduceAddRmsNormLamportConfig,
    AllReduceAlgorithm,
    AllReduceConfig,
    AllReduceLamportConfig,
    AllReduceLLConfig,
    AllReduceSimplePullConfig,
    AllReduceSimplePushConfig,
    HipCustomCommunicator,
)
from vllm.distributed.parallel_state import get_tp_group, graph_capture
from vllm.platforms import current_platform

from ..utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="HipCustomCommunicator is built for gfx950 only",
)

HIDDEN = 7168
NUM_TOKENS = [1, 2, 4, 6, 8, 16, 24, 32, 48, 64, 128, 512, 2048]
MAX_TOKENS = 2048
DTYPES = [torch.bfloat16, torch.float16]
EPS = 1e-5
ATTN_RES_EPS = 1e-6
NUM_BLOCKS = 4
INT4_RELATIVE_RMS = 0.02
INT4_ROW_RELATIVE_RMS = 0.1
TP_SIZES = [2, 4, 8]
QUANTIZATIONS = ["exact", "int4"]


def _on_ranks(monkeypatch, tp_size, quantization, body, input_table_slots=None):
    """Run `body(comm, group, device, rank)` on every rank of a TP group, the
    communicator opened with that many input table slots."""
    if tp_size > torch.accelerator.device_count():
        pytest.skip("Not enough GPUs to run the test.")

    @ray.remote(num_gpus=1, max_calls=1)
    def ranks(monkeypatch, tp_size, pp_size, rank, port):
        with monkeypatch.context() as m:
            for var in [
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
            ]:
                m.delenv(var, raising=False)
            device = torch.device(f"cuda:{rank}")
            torch.accelerator.set_device_index(device)
            init_test_distributed_environment(tp_size, pp_size, rank, port)
            ensure_model_parallel_initialized(tp_size, pp_size)
            group = get_tp_group()
            dist.all_reduce(torch.zeros(1, device=device), group=group.device_group)
            torch.accelerator.synchronize()
            comm = HipCustomCommunicator(
                group.cpu_group,
                group.device_group,
                device,
                max_rows=MAX_TOKENS,
                max_cols=HIDDEN,
                quantization=quantization,
                input_table_slots=input_table_slots,
            )
            assert not comm.disabled, comm.lifecycle
            try:
                body(comm, group, device, rank)
            finally:
                comm.close()

    multi_process_parallel(monkeypatch, tp_size, 1, ranks)


def _int4_sum(xs, config):
    """The sum an INT4 config computes: each rank's input through the format,
    summed in fp32, and the sum through it again where a two-shot gathers it."""

    def through_int4(x):
        groups = x.float().reshape(x.shape[0], -1, 32)
        largest = groups.abs().amax(dim=-1, keepdim=True)
        negative = (groups == -largest).any(dim=-1, keepdim=True)
        extreme = torch.where(negative, -largest, largest)
        scale = (extreme / -8).clamp(-65504, 65504).half().float()
        inverse = torch.where(scale != 0, 1 / scale, torch.zeros_like(scale))
        levels = torch.round(groups * inverse + 8).clamp(0, 15)
        return (scale * (levels - 8)).reshape(x.shape)

    summed = sum(through_int4(x) for x in xs)
    if config.algorithm.startswith("two_shot"):
        summed = through_int4(summed)
    return summed


def _inspect(comm):
    """This rank's Lamport inbox, each protocol's steps (LL's, Lamport's,
    simple_push's, simple_pull's), simple_push's and simple_pull's counters and
    the status record, as views. Module-level, so ray ships the test's body
    without torch.ops."""
    return torch.ops._rocm_C.hip_custom_communicator_inspect(comm.state.handle)


def _check_state(comm, group, where):
    """What every launch must leave, once every rank's has ended: this rank's
    Lamport inbox all the sentinel (whatever was written was read and
    re-armed); each protocol's steps, a slot a block and wave, at one step a
    block (whatever the launch's block size) and equal on every rank; and each
    Simple protocol's counters, tail and head for every block and peer, at that
    block's step (every round posted was read); and no wait given up (a block
    that gives up ends without its stores). Read between two barriers, so no
    rank's next launch posts into what is read."""
    torch.accelerator.synchronize()
    dist.barrier(group=group.cpu_group)
    (
        inbox,
        ll_steps,
        lamport_steps,
        simple_push_steps,
        simple_pull_steps,
        simple_push_counters,
        simple_pull_counters,
        status,
    ) = (t.clone() for t in _inspect(comm))
    torch.accelerator.synchronize()
    dist.barrier(group=group.cpu_group)
    fields = ("abort", "state", "where", "rank", "block", "peer", "count", "want")
    assert int(status[1]) == 0, (
        where,
        "a wait given up",
        dict(zip(fields, status.tolist())),
    )
    assert bool((inbox == 0xFF).all()), (where, "inbox armed")
    every_steps = {
        "ll": ll_steps,
        "lamport": lamport_steps,
        "simple_push": simple_push_steps,
        "simple_pull": simple_pull_steps,
    }
    for protocol, steps in every_steps.items():
        assert torch.equal(steps, steps[:, :1].expand_as(steps)), (
            where,
            protocol,
            "a block's waves at different steps",
        )
        got = [torch.empty_like(steps) for _ in range(comm.arguments.world)]
        dist.all_gather(got, steps.contiguous(), group=group.device_group)
        for r, other in enumerate(got):
            assert torch.equal(other, got[0]), (
                where,
                protocol,
                "steps differ on rank",
                r,
            )
    for protocol, steps, counters in (
        ("simple_push", simple_push_steps, simple_push_counters),
        ("simple_pull", simple_pull_steps, simple_pull_counters),
    ):
        blocks = steps.shape[0]
        step = steps[:, :1].expand(blocks, counters.shape[2])
        # sync posts the step to tail; head is unused.
        for k, kind in enumerate(("tail",)):
            assert torch.equal(counters[k][:blocks], step), (
                where,
                protocol,
                kind,
                "counters off their block's step",
            )


def _compare(got, want, config, where, exact=False):
    """For an INT4 config, close to the format's own answer, overall and in each
    row; otherwise equal, or close."""
    if config.quantization == "int4":
        diff = (got.float() - want.float()).reshape(got.shape[0], -1)
        ref = want.float().reshape(got.shape[0], -1)
        rms = diff.square().mean().sqrt() / ref.square().mean().sqrt()
        row_rms = diff.square().mean(-1).sqrt() / ref.square().mean(-1).sqrt()
        assert rms <= INT4_RELATIVE_RMS, (where, config, rms.item())
        worst = row_rms.nan_to_num(0.0).max()
        assert worst <= INT4_ROW_RELATIVE_RMS, (where, config, worst.item())
    elif exact:
        assert torch.equal(got, want), (where, config)
    else:
        torch.testing.assert_close(
            got, want, atol=2e-2, rtol=2e-2, msg=lambda m: f"{(where, config)}\n{m}"
        )


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_all_reduce_correctness(monkeypatch, tp_size, quantization):
    # The input space: the rows (NUM_TOKENS, a part whole and cut), the dtype
    # (DTYPES), and the config: the table's pick for the shape, each algorithm
    # and protocol's config nearest the shape, and every build of the table
    # that no input picks, as the table holds it. The width is pinned at
    # HIDDEN, the model's. Left out: an LL build at a world its groups do not
    # fit (peers_per_group not dividing it), which the host refuses by name
    # (test_hip_custom_communicator_refusal). Every case runs: a refusal fails
    # the test.
    def body(comm, group, device, rank):
        world = comm.arguments.world
        q = comm.arguments.quantization
        # Every build of the table at this world: a case's knobs but the
        # launch's.
        builds: dict[object, AllReduceConfig] = {}
        for c in comm.state.tuned_table.configs:
            if (
                isinstance(c, AllReduceLamportConfig)
                and c.quantization == q
                and c.runs_at(world)
            ):
                builds.setdefault(c, c)
            elif (
                isinstance(c, AllReduceLLConfig)
                and c.quantization == q
                and c.runs_at(world)
            ):
                builds.setdefault(replace(c, blocks_per_grid=1), c)
            elif (
                isinstance(c, AllReduceSimplePushConfig | AllReduceSimplePullConfig)
                and c.quantization == q
            ):
                builds.setdefault(
                    replace(c, blocks_per_grid=1, bytes_per_inbox_tile=1), c
                )
        for rows in NUM_TOKENS:
            for dtype in DTYPES:
                xs = [
                    torch.randint(
                        -8,
                        8,
                        (rows, HIDDEN),
                        generator=torch.Generator(device=device).manual_seed(r),
                        device=device,
                    ).to(dtype)
                    for r in range(world)
                ]
                x = xs[rank]
                summed = x.clone()
                dist.all_reduce(summed, group=group.device_group)
                assert comm.should_allreduce(x)

                nearest = [
                    comm.all_reduce_kernel_config(kind, a, rows, HIDDEN, q)
                    for kind in get_args(AllReduceConfig)
                    for a in get_args(AllReduceAlgorithm)
                ]
                forced = dict.fromkeys(
                    [*(c for c in nearest if c is not None), *builds.values()]
                )
                first: dict[str, torch.Tensor] = {}
                for config in [None, *forced]:
                    got = comm.all_reduce(x, config=config)
                    used = config or comm.tuned("all_reduce", rows, HIDDEN, None)
                    if used.quantization == "int4":
                        want = _int4_sum(xs, used).to(dtype)
                    else:
                        want = summed
                    _check_state(comm, group, (rows, dtype, used))
                    _compare(got, want, used, (rows, dtype), exact=True)
                    # A one-shot's bits are its build's alone: every one-shot
                    # at the shape answers with the same. Lamport's INT4 alone
                    # differs, where four values in a row are at the highest
                    # level (the sentinel's bits): the first goes a level lower.
                    if used.algorithm == "one_shot":
                        same = first.setdefault(used.quantization, got)
                        if used.quantization == "int4":
                            off = (got != same).float().mean().item()
                            apart = (got.float() - same.float()).abs().max().item()
                            level = 8 * world / 7
                            assert off < 1e-3 and apart <= level, (
                                rows, dtype, used, off, apart,
                            )  # fmt: skip
                        else:
                            assert torch.equal(got, same), (rows, dtype, used)

    _on_ranks(monkeypatch, tp_size, quantization, body)


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_all_reduce_add_rms_norm_correctness(monkeypatch, tp_size, quantization):
    def body(comm, group, device, rank):
        from vllm.ir.ops import fused_add_rms_norm, rms_norm

        for rows in NUM_TOKENS:
            for dtype in DTYPES:
                for with_residual in [False, True]:
                    xs = [
                        torch.randint(
                            -8,
                            8,
                            (rows, HIDDEN),
                            generator=torch.Generator(device=device).manual_seed(r),
                            device=device,
                        ).to(dtype)
                        for r in range(comm.arguments.world)
                    ]
                    x = xs[rank]
                    g = torch.Generator(device=device).manual_seed(0)
                    residual = torch.randint(
                        -8, 8, (rows, HIDDEN), generator=g, device=device
                    ).to(dtype)
                    weight = torch.empty(HIDDEN, dtype=dtype, device=device)
                    weight.normal_(mean=1.0, std=0.1, generator=g)

                    exact_sum = x.clone()
                    dist.all_reduce(exact_sum, group=group.device_group)
                    r = residual if with_residual else None
                    assert comm.should_allreduce_add_rms_norm(x, weight, r)

                    q = comm.arguments.quantization
                    forced = [
                        comm.add_rms_norm_kernel_config(kind, a, rows, HIDDEN, q)
                        for kind in get_args(AllReduceAddRmsNormConfig)
                        for a in get_args(AllReduceAddRmsNormAlgorithm)
                    ]
                    for config in [None, *(c for c in forced if c is not None)]:
                        got = comm.all_reduce_add_rms_norm(
                            x, weight, EPS, residual=r, config=config
                        )
                        got = got if with_residual else (got,)
                        used = config or comm.tuned(
                            "all_reduce_add_rms_norm", rows, HIDDEN, with_residual
                        )
                        if used.quantization == "int4":
                            summed = _int4_sum(xs, used).to(dtype)
                        else:
                            summed = exact_sum
                        if with_residual:
                            want = fused_add_rms_norm(
                                summed, residual.clone(), weight, EPS
                            )
                        else:
                            want = (rms_norm(summed, weight, EPS),)
                        for g_, w_ in zip(got, want, strict=True):
                            _compare(g_, w_, used, (rows, dtype, with_residual))

    _on_ranks(monkeypatch, tp_size, quantization, body)


@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_fused_lamport_builds_correctness(monkeypatch, tp_size):
    # Every Lamport build of the fused ops in the table that runs at this
    # world, whether or not an input picks it (the tests by op run only the
    # configs nearest a pick), and a row shared by blocks (a step shorter than
    # the row) on grids its parts do and do not divide, few enough that a group
    # takes many rows. Every case runs: a refusal fails the test.
    def body(comm, group, device, rank):
        from vllm.ir.ops import rms_norm
        from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

        world = comm.arguments.world
        dtype = torch.bfloat16
        kinds = (
            AllReduceAddRmsNormLamportConfig | AllReduceAddAttnResRmsNormLamportConfig
        )
        builds: dict[
            object,
            AllReduceAddRmsNormLamportConfig | AllReduceAddAttnResRmsNormLamportConfig,
        ] = {}
        for c in comm.state.tuned_table.configs:
            if isinstance(c, kinds) and c.quantization == "exact" and c.runs_at(world):
                builds.setdefault(replace(c, blocks_per_grid=1), c)
        configs = list(builds.values())
        for c in builds.values():
            if c.cols_per_shared_memory_tile < HIDDEN:
                configs += [replace(c, blocks_per_grid=g) for g in (4, 5)]
        assert configs, "no fused Lamport build at this world"

        def draw(seed, *shape):
            g = torch.Generator(device=device).manual_seed(seed)
            return torch.randint(-8, 8, shape, generator=g, device=device).to(dtype)

        def weight(seed, mean):
            g = torch.Generator(device=device).manual_seed(seed)
            return torch.empty(HIDDEN, dtype=dtype, device=device).normal_(
                mean=mean, std=0.1, generator=g
            )

        norm_weight, qk_weight, out_weight = (
            weight(1, 1.0),
            weight(2, 0.0),
            weight(3, 1.0),
        )

        def check(got, want, config, where):
            _compare(got, want, config, where)
            every = [torch.empty_like(got) for _ in range(world)]
            dist.all_gather(every, got.contiguous(), group=group.device_group)
            assert all(torch.equal(t, every[0]) for t in every), (
                where, config, "ranks hold different bits",
            )  # fmt: skip

        for rows in (1, 5, 16, 20, 33, 64):
            x = draw(100 + rank, rows, HIDDEN)
            summed = x.clone()
            dist.all_reduce(summed, group=group.device_group)
            prefix, blocks = draw(0, rows, HIDDEN), draw(4, rows, 10, HIDDEN)
            for config in configs:
                if isinstance(config, AllReduceAddRmsNormLamportConfig):
                    # A tile narrower than the row is another hidden size's.
                    cols = min(HIDDEN, config.cols_per_shared_memory_tile)
                    got = comm.all_reduce_add_rms_norm(
                        x[:, :cols].contiguous(), out_weight[:cols], EPS, config=config
                    )
                    want = rms_norm(
                        summed[:, :cols].contiguous(), out_weight[:cols], EPS
                    )
                    check(got, want, config, (rows, cols))
                    continue
                for num_blocks in (0, 1, 2, 3, 4, 5, 8):
                    for with_prefix in (True, False):
                        write_index = -1 if with_prefix else num_blocks
                        got_blocks, want_blocks = blocks.clone(), blocks.clone()
                        got_prefix, got = comm.all_reduce_add_attn_res_rms_norm(
                            x, prefix if with_prefix else None, got_blocks,
                            norm_weight, qk_weight, out_weight, num_blocks,
                            write_index, ATTN_RES_EPS, EPS, config=config,
                        )  # fmt: skip
                        want_prefix = prefix.clone() if with_prefix else summed.clone()
                        want = attn_res(
                            want_prefix, summed if with_prefix else None, want_blocks,
                            norm_weight, qk_weight, out_weight, num_blocks,
                            write_index, ATTN_RES_EPS, EPS,
                        )  # fmt: skip
                        where = (rows, num_blocks, with_prefix)
                        check(got, want, config, where)
                        check(got_prefix, want_prefix, config, where)
                        check(got_blocks, want_blocks, config, where)
                # Sources that cancel but for two elements a row, weighed alike: the
                # output's norm is those elements', below the rounding of theirs.
                g = torch.Generator(device=device).manual_seed(5)
                alone = torch.randn(rows, HIDDEN, generator=g, device=device)
                alone = (alone * 50).to(dtype)
                against = blocks.clone()
                against[:, 0] = -alone
                against[:, 0, 5::4000] += 4
                still, even = torch.zeros_like(x), torch.zeros_like(qk_weight)
                _, got = comm.all_reduce_add_attn_res_rms_norm(
                    still, alone, against.clone(), norm_weight, even, out_weight, 1,
                    -1, ATTN_RES_EPS, EPS, config=config,
                )  # fmt: skip
                want = attn_res(
                    alone.clone(), still, against.clone(), norm_weight, even,
                    out_weight, 1, -1, ATTN_RES_EPS, EPS,
                )  # fmt: skip
                check(got, want, config, (rows, "sources that cancel"))
                _check_state(comm, group, (rows, config))

    _on_ranks(monkeypatch, tp_size, "exact", body)


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_all_reduce_add_attn_res_rms_norm_correctness(
    monkeypatch, tp_size, quantization
):
    def body(comm, group, device, rank):
        from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

        dtype = torch.bfloat16
        for rows in NUM_TOKENS:
            for with_prefix, write_index in [(True, -1), (False, NUM_BLOCKS)]:
                xs = [
                    torch.randint(
                        -8,
                        8,
                        (rows, HIDDEN),
                        generator=torch.Generator(device=device).manual_seed(r),
                        device=device,
                    ).to(dtype)
                    for r in range(comm.arguments.world)
                ]
                x = xs[rank]
                g = torch.Generator(device=device).manual_seed(0)
                prefix = (
                    torch.randint(-8, 8, (rows, HIDDEN), generator=g, device=device).to(
                        dtype
                    )
                    if with_prefix
                    else None
                )
                blocks = torch.randint(
                    -8, 8, (rows, 10, HIDDEN), generator=g, device=device
                ).to(dtype)
                norm_weight = torch.empty(HIDDEN, dtype=dtype, device=device)
                norm_weight.normal_(mean=1.0, std=0.1, generator=g)
                qk_weight = torch.empty(HIDDEN, dtype=dtype, device=device)
                qk_weight.normal_(mean=0.0, std=0.1, generator=g)
                out_weight = torch.empty(HIDDEN, dtype=dtype, device=device)
                out_weight.normal_(mean=1.0, std=0.1, generator=g)

                exact_sum = x.clone()
                dist.all_reduce(exact_sum, group=group.device_group)
                assert comm.should_allreduce_add_attn_res_rms_norm(
                    x,
                    prefix,
                    blocks,
                    norm_weight,
                    qk_weight,
                    out_weight,
                    NUM_BLOCKS,
                    write_index,
                )

                q = comm.arguments.quantization
                forced = [
                    comm.add_attn_res_rms_norm_kernel_config(kind, a, rows, HIDDEN, q)
                    for kind in get_args(AllReduceAddAttnResRmsNormConfig)
                    for a in get_args(AllReduceAddAttnResRmsNormAlgorithm)
                ]
                for config in [None, *(c for c in forced if c is not None)]:
                    got_blocks = blocks.clone()
                    got_prefix, got_out = comm.all_reduce_add_attn_res_rms_norm(
                        x,
                        prefix,
                        got_blocks,
                        norm_weight,
                        qk_weight,
                        out_weight,
                        NUM_BLOCKS,
                        write_index,
                        ATTN_RES_EPS,
                        EPS,
                        config=config,
                    )
                    used = config or comm.tuned(
                        "all_reduce_add_attn_res_rms_norm", rows, HIDDEN, None
                    )
                    if used.quantization == "int4":
                        summed = _int4_sum(xs, used).to(dtype)
                    else:
                        summed = exact_sum
                    want_prefix = (
                        prefix.clone() if prefix is not None else summed.clone()
                    )
                    want_blocks = blocks.clone()
                    want_out = attn_res(
                        want_prefix,
                        summed if prefix is not None else None,
                        want_blocks,
                        norm_weight,
                        qk_weight,
                        out_weight,
                        NUM_BLOCKS,
                        write_index,
                        ATTN_RES_EPS,
                        EPS,
                    )
                    where = (rows, with_prefix)
                    _compare(got_out, want_out, used, where)
                    _compare(got_prefix, want_prefix, used, where)
                    _compare(got_blocks, want_blocks, used, where)

        if comm.arguments.quantization != "exact":
            return
        for rows in [1, 24, 2048]:
            g = torch.Generator(device=device).manual_seed(rank)
            deltas = [
                torch.randint(-8, 8, (rows, HIDDEN), generator=g, device=device).to(
                    dtype
                )
                for _ in range(8)
            ]
            g.manual_seed(0)
            prefix = torch.randint(-8, 8, (rows, HIDDEN), generator=g, device=device)
            prefix = prefix.to(dtype)
            blocks = torch.randint(
                -8, 8, (rows, 10, HIDDEN), generator=g, device=device
            ).to(dtype)
            norm_weight = torch.empty(HIDDEN, dtype=dtype, device=device)
            norm_weight.normal_(mean=1.0, std=0.1, generator=g)
            qk_weight = torch.empty(HIDDEN, dtype=dtype, device=device)
            qk_weight.normal_(mean=0.0, std=0.1, generator=g)
            out_weight = torch.empty(HIDDEN, dtype=dtype, device=device)
            out_weight.normal_(mean=1.0, std=0.1, generator=g)

            want_prefix, want_blocks = prefix.clone(), blocks.clone()
            got_prefix, got_blocks = prefix.clone(), blocks.clone()
            valid = 2
            for layer, delta in enumerate(deltas):
                write_index = valid if layer % 3 == 2 else -1
                summed = delta.clone()
                dist.all_reduce(summed, group=group.device_group)
                if want_prefix is None:
                    want_prefix, want_delta = summed.clone(), None
                else:
                    want_delta = summed
                want_out = attn_res(
                    want_prefix,
                    want_delta,
                    want_blocks,
                    norm_weight,
                    qk_weight,
                    out_weight,
                    valid,
                    write_index,
                    ATTN_RES_EPS,
                    EPS,
                )
                got_prefix, got_out = comm.all_reduce_add_attn_res_rms_norm(
                    delta,
                    got_prefix,
                    got_blocks,
                    norm_weight,
                    qk_weight,
                    out_weight,
                    valid,
                    write_index,
                    ATTN_RES_EPS,
                    EPS,
                )
                used = comm.tuned(
                    "all_reduce_add_attn_res_rms_norm", rows, HIDDEN, None
                )
                where = ("chain", rows, layer)
                _compare(got_out, want_out, used, where)
                _compare(got_prefix, want_prefix, used, where)
                _compare(got_blocks, want_blocks, used, where)
                if write_index >= 0:
                    want_prefix = got_prefix = None
                    valid += 1

    _on_ranks(monkeypatch, tp_size, quantization, body)


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_hip_custom_communicator_capture(monkeypatch, tp_size, quantization):
    """Each op captured in a CUDA graph replays to the right answer on new input."""

    def body(comm, group, device, rank):
        from vllm.ir.ops import fused_add_rms_norm, rms_norm
        from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

        for rows in NUM_TOKENS:
            for dtype in DTYPES:
                attn = dtype == torch.bfloat16
                xs = [
                    torch.randint(
                        -8,
                        8,
                        (rows, HIDDEN),
                        generator=torch.Generator(device=device).manual_seed(r),
                        device=device,
                    ).to(dtype)
                    for r in range(comm.arguments.world)
                ]
                x = xs[rank]
                g = torch.Generator(device=device).manual_seed(0)
                residual = torch.randint(
                    -8, 8, (rows, HIDDEN), generator=g, device=device
                ).to(dtype)
                prefix = torch.randint(
                    -8, 8, (rows, HIDDEN), generator=g, device=device
                ).to(dtype)
                blocks = torch.randint(
                    -8, 8, (rows, 10, HIDDEN), generator=g, device=device
                ).to(dtype)
                write_blocks = blocks.clone()
                weight = torch.empty(HIDDEN, dtype=dtype, device=device)
                weight.normal_(mean=1.0, std=0.1, generator=g)
                qk_weight = torch.empty(HIDDEN, dtype=dtype, device=device)
                qk_weight.normal_(mean=0.0, std=0.1, generator=g)
                attn_args = (weight, qk_weight, weight, NUM_BLOCKS)

                graph = torch.cuda.CUDAGraph()
                with comm.capture():
                    comm.all_reduce(x)
                    comm.all_reduce_add_rms_norm(x, weight, EPS)
                    comm.all_reduce_add_rms_norm(x, weight, EPS, residual=residual)
                    if attn:
                        comm.all_reduce_add_attn_res_rms_norm(
                            x, prefix, blocks, *attn_args, -1, ATTN_RES_EPS, EPS
                        )
                        comm.all_reduce_add_attn_res_rms_norm(
                            x,
                            None,
                            write_blocks,
                            *attn_args,
                            NUM_BLOCKS,
                            ATTN_RES_EPS,
                            EPS,
                        )
                    with torch.cuda.graph(graph):
                        reduced = comm.all_reduce(x)
                        normed = comm.all_reduce_add_rms_norm(x, weight, EPS)
                        added, added_residual = comm.all_reduce_add_rms_norm(
                            x, weight, EPS, residual=residual
                        )
                        if attn:
                            attn_prefix, attn_out = (
                                comm.all_reduce_add_attn_res_rms_norm(
                                    x,
                                    prefix,
                                    blocks,
                                    *attn_args,
                                    -1,
                                    ATTN_RES_EPS,
                                    EPS,
                                )
                            )
                            write_prefix, write_out = (
                                comm.all_reduce_add_attn_res_rms_norm(
                                    x,
                                    None,
                                    write_blocks,
                                    *attn_args,
                                    NUM_BLOCKS,
                                    ATTN_RES_EPS,
                                    EPS,
                                )
                            )

                later = [t + 1 for t in xs]
                x.copy_(later[rank])
                exact_sum = x.clone()
                dist.all_reduce(exact_sum, group=group.device_group)
                ar = comm.tuned("all_reduce", rows, HIDDEN, None)
                norm = comm.tuned("all_reduce_add_rms_norm", rows, HIDDEN, False)
                add = comm.tuned("all_reduce_add_rms_norm", rows, HIDDEN, True)
                ra = comm.tuned("all_reduce_add_attn_res_rms_norm", rows, HIDDEN, None)
                ar_sum, norm_sum, add_sum, ra_sum = (
                    _int4_sum(later, c).to(dtype)
                    if c.quantization == "int4"
                    else exact_sum
                    for c in (ar, norm, add, ra)
                )
                want_normed = rms_norm(norm_sum, weight, EPS)
                want_added, want_residual = fused_add_rms_norm(
                    add_sum, residual.clone(), weight, EPS
                )
                if attn:
                    want_prefix = prefix.clone()
                    want_attn = attn_res(
                        want_prefix,
                        ra_sum,
                        blocks.clone(),
                        *attn_args,
                        -1,
                        ATTN_RES_EPS,
                        EPS,
                    )
                    want_write_prefix = ra_sum.clone()
                    want_write_blocks = write_blocks.clone()
                    want_write = attn_res(
                        want_write_prefix,
                        None,
                        want_write_blocks,
                        *attn_args,
                        NUM_BLOCKS,
                        ATTN_RES_EPS,
                        EPS,
                    )
                graph.replay()
                torch.accelerator.synchronize()

                _compare(reduced, ar_sum, ar, (rows, dtype), exact=True)
                _compare(normed, want_normed, norm, (rows, dtype))
                _compare(added, want_added, add, (rows, dtype))
                _compare(added_residual, want_residual, add, (rows, dtype))
                if attn:
                    _compare(attn_out, want_attn, ra, rows)
                    _compare(attn_prefix, want_prefix, ra, rows)
                    _compare(write_out, want_write, ra, rows)
                    _compare(write_prefix, want_write_prefix, ra, rows)
                    _compare(write_blocks, want_write_blocks, ra, rows)

    _on_ranks(monkeypatch, tp_size, quantization, body)


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_all_reduce_capture(monkeypatch, tp_size, quantization):
    """Many graphs captured on one communicator each replay to the eager call's
    answer, bit for bit, and to the sum. The all-reduce on its own: its captured
    launches can be zero-copy (a simple_pull exact two-shot reads its peers'
    registered inputs, ZeroCopyInputTables), its eager ones never. At each shape the
    tuned pick and the simple_pull two-shot forced; shapes repeated, and every
    other graph freed with its inputs after its replays, so the caching
    allocator hands a later capture an earlier one's addresses while the kept
    graphs hold theirs; one input twice in a graph. Every graph replays on new
    input twice when captured and again at the end, after all the captures. The
    fault (2026-08-19): ranks that skipped recording an address they had seen
    recorded different counts, and the exchange after the capture paired the
    wrong handles."""

    def body(comm, group, device, rank):
        world = comm.arguments.world
        q = comm.arguments.quantization
        dtype = torch.bfloat16
        kept = []
        seed = captured = 0
        for rows in [136, 1, 512, 136, 2048, 8, 512, 136, 256, 2048]:
            forced = comm.all_reduce_kernel_config(
                AllReduceSimplePullConfig, "two_shot", rows, HIDDEN, q
            )
            for config in [None, *([forced] if forced is not None else [])]:
                used = config or comm.tuned("all_reduce", rows, HIDDEN, None)
                x = torch.empty((rows, HIDDEN), dtype=dtype, device=device)
                y = torch.empty((rows, HIDDEN), dtype=dtype, device=device)
                comm.all_reduce(x.normal_(), config=config)
                graph = torch.cuda.CUDAGraph()
                with comm.capture(), torch.cuda.graph(graph):
                    out_x = comm.all_reduce(x, config=config)
                    out_again = comm.all_reduce(x, config=config)
                    out_y = comm.all_reduce(y, config=config)
                for _ in range(2):
                    seed += 1
                    xs = [
                        torch.randn(
                            (rows, HIDDEN),
                            generator=torch.Generator(device=device).manual_seed(
                                seed * world + r
                            ),
                            device=device,
                        ).to(dtype)
                        for r in range(world)
                    ]
                    x.copy_(xs[rank])
                    y.copy_(xs[(rank + 1) % world])
                    graph.replay()
                    torch.accelerator.synchronize()
                    where = (rows, used, "captured")
                    _check_state(comm, group, where)
                    want_x = comm.all_reduce(x, config=config)
                    want_y = comm.all_reduce(y, config=config)
                    _check_state(comm, group, (rows, used, "eager"))
                    assert torch.equal(out_x, want_x), where
                    assert torch.equal(out_again, want_x), where
                    assert torch.equal(out_y, want_y), where
                    if used.quantization == "int4":
                        summed = _int4_sum(xs, used).to(dtype)
                    else:
                        # The exact sum, rounded once: the kernel sums in float
                        # and rounds once, where RCCL rounds its partial sums
                        # (at TP 4 a bf16 step of a partial is about 0.03).
                        summed = torch.stack([t.float() for t in xs]).sum(0)
                        summed = summed.to(dtype)
                    _compare(out_x, summed, used, where)
                captured += 1
                if captured % 2 == 0:
                    kept.append((graph, x, y, out_x, out_again, out_y, config, used))
                del graph, x, y, out_x, out_again, out_y

        for graph, x, y, out_x, out_again, out_y, config, used in kept:
            x.normal_()
            y.normal_()
            graph.replay()
            torch.accelerator.synchronize()
            where = (tuple(x.shape), used, "replayed after every capture")
            _check_state(comm, group, where)
            want_x = comm.all_reduce(x, config=config)
            want_y = comm.all_reduce(y, config=config)
            assert torch.equal(out_x, want_x), where
            assert torch.equal(out_again, want_x), where
            assert torch.equal(out_y, want_y), where

    _on_ranks(monkeypatch, tp_size, quantization, body)


@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_hip_custom_communicator_boundedness(monkeypatch, tp_size):
    """What the communicator holds is bounded by the graphs that are live,
    however many it has captured. The resource: the input tables' slots
    (ZeroCopyInputTables), a slot a captured zero-copy launch, which the graph that
    captured it owns until it is freed. Opened with 8 slots; a graph here takes
    3 (a simple_pull exact two-shot, three times).

    The cycle, run far past the limit: 20 graphs, each captured, replayed to
    the sum and freed, 60 launches through 8 slots. A slot that leaked would
    stop it at the third graph with tables_full.
    The limit itself: two live graphs hold 6 slots, so a third is refused,
    tables_full, and the communicator still serves; with the two freed, a
    graph captures and replays again.
    The fault (2026-12-09): a slot was never given back, so a process that
    captured many graphs (a bench of candidates) ran out at 2^18."""
    slots, launches = 8, 3

    def body(comm, group, device, rank):
        world = comm.arguments.world
        dtype = torch.bfloat16
        rows = 136
        config = comm.all_reduce_kernel_config(
            AllReduceSimplePullConfig, "two_shot", rows, HIDDEN, "exact"
        )
        assert config is not None
        seed = 0

        def captured():
            x = torch.empty((rows, HIDDEN), dtype=dtype, device=device)
            graph = torch.cuda.CUDAGraph()
            with comm.capture(graph), torch.cuda.graph(graph):
                outs = [comm.all_reduce(x, config=config) for _ in range(launches)]
            return graph, x, outs

        def replayed(graph, x, outs, where):
            nonlocal seed
            seed += 1
            xs = [
                torch.randn(
                    (rows, HIDDEN),
                    generator=torch.Generator(device=device).manual_seed(
                        seed * world + r
                    ),
                    device=device,
                ).to(dtype)
                for r in range(world)
            ]
            x.copy_(xs[rank])
            graph.replay()
            torch.accelerator.synchronize()
            _check_state(comm, group, where)
            summed = torch.stack([t.float() for t in xs]).sum(0).to(dtype)
            for out in outs:
                _compare(out, summed, config, where)

        comm.all_reduce(
            torch.empty((rows, HIDDEN), dtype=dtype, device=device).normal_(),
            config=config,
        )
        for turn in range(20):
            graph, x, outs = captured()
            replayed(graph, x, outs, ("the cycle", turn))
            del graph, x, outs

        kept = [captured(), captured()]
        assert len(kept) * launches <= slots < (len(kept) + 1) * launches
        with pytest.raises(RuntimeError, match="^tables_full"):
            captured()
        for graph, x, outs in kept:
            replayed(graph, x, outs, "live at the limit")
        del kept, graph, x, outs
        graph, x, outs = captured()
        replayed(graph, x, outs, "after the limit")

    _on_ranks(monkeypatch, tp_size, "exact", body, input_table_slots=slots)


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_hip_custom_communicator_independence(monkeypatch, tp_size, quantization):
    """Outputs must not depend on what their memory held before."""

    def body(comm, group, device, rank):
        dtype = torch.bfloat16
        failures = []
        for cols in [HIDDEN, HIDDEN // 2]:
            for rows in [8, 256, MAX_TOKENS]:
                g = torch.Generator(device=device).manual_seed(rank)
                x = torch.randn((rows, cols), generator=g, device=device)
                g.manual_seed(0)
                x[:, torch.randperm(cols, generator=g, device=device)[:8]] *= 50
                x = x.to(dtype)
                residual = torch.randn((rows, cols), generator=g, device=device)
                residual = residual.to(dtype)
                prefix = torch.randn((rows, cols), generator=g, device=device) * 4
                prefix = prefix.to(dtype)
                blocks = torch.randn((rows, 10, cols), generator=g, device=device)
                blocks = blocks.to(dtype)
                weight = torch.empty(cols, dtype=dtype, device=device)
                weight.normal_(mean=1.0, std=0.1, generator=g)
                qk_weight = torch.empty(cols, dtype=dtype, device=device)
                qk_weight.normal_(mean=0.0, std=0.1, generator=g)

                for variant, op in [
                    ("all_reduce", "all_reduce"),
                    ("rms_norm", "all_reduce_add_rms_norm"),
                    ("add_rms_norm", "all_reduce_add_rms_norm"),
                    ("attn_res", "all_reduce_add_attn_res_rms_norm"),
                    ("attn_res_block_write", "all_reduce_add_attn_res_rms_norm"),
                ]:
                    q = comm.arguments.quantization
                    if op == "all_reduce":
                        forced = [
                            c
                            for kind in get_args(AllReduceConfig)
                            for a in get_args(AllReduceAlgorithm)
                            if (
                                c := comm.all_reduce_kernel_config(
                                    kind, a, rows, cols, q
                                )
                            )
                            is not None
                        ]
                    elif op == "all_reduce_add_rms_norm":
                        forced = [
                            c
                            for kind in get_args(AllReduceAddRmsNormConfig)
                            for a in get_args(AllReduceAddRmsNormAlgorithm)
                            if (
                                c := comm.add_rms_norm_kernel_config(
                                    kind, a, rows, cols, q
                                )
                            )
                            is not None
                        ]
                    else:
                        forced = [
                            c
                            for kind in get_args(AllReduceAddAttnResRmsNormConfig)
                            for a in get_args(AllReduceAddAttnResRmsNormAlgorithm)
                            if (
                                c := comm.add_attn_res_rms_norm_kernel_config(
                                    kind, a, rows, cols, q
                                )
                            )
                            is not None
                        ]
                    for config in [None, *(c for c in forced if c is not None)]:
                        answers = []
                        for fill in [float("nan"), 1e4]:
                            poison = [torch.full_like(x, fill) for _ in range(4)]
                            del poison
                            if variant == "all_reduce":
                                got = [comm.all_reduce(x, config=config)]
                            elif variant == "rms_norm":
                                got = [
                                    comm.all_reduce_add_rms_norm(
                                        x, weight, EPS, config=config
                                    )
                                ]
                            elif variant == "add_rms_norm":
                                got = list(
                                    comm.all_reduce_add_rms_norm(
                                        x,
                                        weight,
                                        EPS,
                                        residual=residual,
                                        config=config,
                                    )
                                )
                            else:
                                with_prefix = variant == "attn_res"
                                written = blocks.clone()
                                got = [
                                    written,
                                    *comm.all_reduce_add_attn_res_rms_norm(
                                        x,
                                        prefix if with_prefix else None,
                                        written,
                                        weight,
                                        qk_weight,
                                        weight,
                                        NUM_BLOCKS,
                                        -1 if with_prefix else NUM_BLOCKS,
                                        ATTN_RES_EPS,
                                        EPS,
                                        config=config,
                                    ),
                                ]
                            answers.append([t.clone() for t in got])
                        torch.accelerator.synchronize()
                        where = (variant, config, rows, cols)
                        if len(answers) == 2:
                            for nan_filled, finite_filled in zip(*answers):
                                if not torch.isfinite(nan_filled).all():
                                    failures.append(("not finite", *where))
                                elif not torch.equal(nan_filled, finite_filled):
                                    failures.append(("differs", *where))
        assert not failures, "\n".join(map(str, failures))

    _on_ranks(monkeypatch, tp_size, quantization, body)


def test_hip_custom_communicator_refusal(monkeypatch):
    def body(comm, group, device, rank):
        past = torch.ones(16 * MAX_TOKENS, HIDDEN, dtype=torch.bfloat16, device=device)
        assert not comm.should_allreduce(past)

        three_d = torch.ones(2, 4, HIDDEN, dtype=torch.bfloat16, device=device)
        with pytest.raises(RuntimeError, match="^not_two_d:"):
            comm.all_reduce(three_d)

        strided = torch.ones(4, 2 * HIDDEN, dtype=torch.bfloat16, device=device)
        x = strided[:, :HIDDEN]
        if comm.should_allreduce(x):
            want = x.clone()
            dist.all_reduce(want, group=group.device_group)
            assert torch.equal(comm.all_reduce(x), want)

        x = torch.ones(4, HIDDEN, dtype=torch.bfloat16, device=device)
        # An LL block of groups of 8 peers at world 2: the groups share the
        # peers evenly, so the host refuses a group that does not divide the
        # world.
        groups_of_8 = next(
            c
            for c in comm.state.tuned_table.configs
            if isinstance(c, AllReduceLLConfig)
            and c.peers_per_group == 8
            and c.quantization == "exact"
        )
        with pytest.raises(RuntimeError, match="^peers_per_group_do_not_divide_world:"):
            comm.all_reduce(x, config=groups_of_8)

        # A Lamport grid past the inbox's 1024 rows is refused, not capped; 4
        # blocks cover 128 by HIDDEN, each taking many of its ranges.
        lamport = next(
            replace(c, blocks_per_grid=2048)
            for c in comm.state.tuned_table.configs
            if isinstance(c, AllReduceLamportConfig)
            and (c.algorithm, c.quantization) == ("one_shot", "exact")
            and c.runs_at(comm.arguments.world)
        )
        wide = torch.ones(128, HIDDEN, dtype=torch.bfloat16, device=device)
        with pytest.raises(RuntimeError, match="^inbox_too_small:"):
            comm.all_reduce(wide, config=lamport)
        want = wide.clone()
        dist.all_reduce(want, group=group.device_group)
        assert torch.equal(
            comm.all_reduce(wide, config=replace(lamport, blocks_per_grid=4)), want
        )

        want = x.clone()
        dist.all_reduce(want, group=group.device_group)
        graph = torch.cuda.CUDAGraph()
        with (
            pytest.raises(RuntimeError, match="^ranks_disagree:"),
            comm.capture(),
            torch.cuda.graph(graph),
        ):
            for _ in range(rank + 1):
                comm.all_reduce(x)
        assert not comm.disabled
        with pytest.raises(RuntimeError, match="^broken: "):
            comm.should_allreduce(x)
        with pytest.raises(RuntimeError, match="^broken: "):
            comm.all_reduce(x)
        comm.close()
        again = HipCustomCommunicator(
            group.cpu_group,
            group.device_group,
            device,
            max_rows=MAX_TOKENS,
            max_cols=HIDDEN,
            quantization="exact",
        )
        try:
            assert torch.equal(again.all_reduce(x), want)
        finally:
            again.close()

    _on_ranks(monkeypatch, 2, "exact", body)


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_hip_custom_communicator_routing(monkeypatch, tp_size, quantization):
    """Every row count up to max_rows is admitted and has a tuned config."""

    def body(comm, group, device, rank):
        dtype = torch.bfloat16
        x = torch.zeros(MAX_TOKENS, HIDDEN, dtype=dtype, device=device)
        residual = torch.zeros(MAX_TOKENS, HIDDEN, dtype=dtype, device=device)
        prefix = torch.zeros(MAX_TOKENS, HIDDEN, dtype=dtype, device=device)
        blocks = torch.zeros(MAX_TOKENS, 10, HIDDEN, dtype=dtype, device=device)
        weight = torch.ones(HIDDEN, dtype=dtype, device=device)
        for rows in range(1, MAX_TOKENS + 1):
            assert comm.should_allreduce(x[:rows]), rows
            assert comm.should_allreduce_add_rms_norm(x[:rows], weight), rows
            assert comm.should_allreduce_add_rms_norm(
                x[:rows], weight, residual[:rows]
            ), rows
            assert comm.should_allreduce_add_attn_res_rms_norm(
                x[:rows],
                prefix[:rows],
                blocks[:rows],
                weight,
                weight,
                weight,
                NUM_BLOCKS,
                -1,
            ), rows
            for op, with_residual in [
                ("all_reduce", None),
                ("all_reduce_add_rms_norm", False),
                ("all_reduce_add_rms_norm", True),
                ("all_reduce_add_attn_res_rms_norm", None),
            ]:
                config = comm.tuned(op, rows, HIDDEN, with_residual)
                assert config is not None, (op, rows)

    _on_ranks(monkeypatch, tp_size, quantization, body)


def test_tensor_model_parallel_all_reduce_routing(monkeypatch):
    """VLLM's TP all-reduce runs ours when it is on, eagerly and in graph_capture."""
    if torch.accelerator.device_count() < 2:
        pytest.skip("Not enough GPUs to run the test.")
    monkeypatch.setenv("VLLM_ROCM_USE_HIP_CUSTOM_COMMUNICATOR", "1")
    monkeypatch.setenv("VLLM_ROCM_HIP_CUSTOM_COMMUNICATOR_QUANTIZATION", "NONE")

    @ray.remote(num_gpus=1, max_calls=1)
    def ranks(monkeypatch, tp_size, pp_size, rank, port):
        import tempfile

        from transformers import LlamaConfig

        from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config

        with monkeypatch.context() as m, tempfile.TemporaryDirectory() as model:
            for var in [
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
            ]:
                m.delenv(var, raising=False)
            # vLLM sizes the communicator from the served model, as in serving.
            LlamaConfig(
                hidden_size=HIDDEN,
                intermediate_size=512,
                num_hidden_layers=1,
                num_attention_heads=56,
                num_key_value_heads=8,
                vocab_size=256,
            ).save_pretrained(model)
            served = VllmConfig(
                model_config=ModelConfig(
                    model=model, skip_tokenizer_init=True, dtype="bfloat16"
                )
            )
            device = torch.device(f"cuda:{rank}")
            torch.accelerator.set_device_index(device)
            with set_current_vllm_config(served):
                init_test_distributed_environment(tp_size, pp_size, rank, port)
                ensure_model_parallel_initialized(tp_size, pp_size)
            group = get_tp_group()
            ours = group.device_communicator.hip_custom_communicator
            assert ours is not None and not ours.disabled

            x = torch.randint(
                -8,
                8,
                (16, HIDDEN),
                generator=torch.Generator(device=device).manual_seed(rank),
                device=device,
            ).to(torch.bfloat16)
            want = x.clone()
            dist.all_reduce(want, group=group.device_group)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as profile:
                got = tensor_model_parallel_all_reduce(x)
                torch.accelerator.synchronize()
            assert torch.equal(got, want)
            kernels = [e.name for e in profile.events() if e.device_type.name == "CUDA"]
            assert any("hip_custom_communicator" in k for k in kernels), kernels

            graph = torch.cuda.CUDAGraph()
            with graph_capture(device=device) as context:
                assert ours.lifecycle.status == "capturing"
                with torch.cuda.graph(graph, stream=context.stream):
                    out = tensor_model_parallel_all_reduce(x)
            assert ours.lifecycle.status == "open"
            x.add_(1)
            want = x.clone()
            dist.all_reduce(want, group=group.device_group)
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.equal(out, want)

    multi_process_parallel(monkeypatch, 2, 1, ranks)
