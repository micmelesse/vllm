# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import os
import sys
from collections.abc import Iterator

import pytest
import torch

from tests.conftest import VllmRunner
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    example_hidden_states_connector,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="HipCustomCommunicator is ROCm-only"
)


@pytest.fixture(scope="module", name="engines")
def start_engines(
    vllm_runner: type[VllmRunner],
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[bool, tuple[LLM, LLM]]]:
    """A tiny Kimi-K3 served four times at once: fused and unfused, each with
    CUDA graphs on and off, keyed by graphs, every engine saving every layer's
    output through the hidden-states connector. Started once for the file and
    shared by its points, because a start costs a minute (agreed 2026-12-06)."""
    if torch.accelerator.device_count() < 2:
        pytest.skip("Not enough GPUs to run the test.")
    root = tmp_path_factory.mktemp("kimi-k3")
    model = root / "tiny-kimi-k3"
    # Every layer kind, by index: KDA 0-2 and MLA 3, dense 0 and MoE 1-3,
    # AttnRes block-writing 0 and 2.
    KimiK3Config(
        text_config={
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "vocab_size": 256,
            "hidden_size": 7168,
            "head_dim": 32,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "attn_res_block_size": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "num_experts": 8,
            "num_experts_per_token": 2,
            "moe_intermediate_size": 512,  # unpadded at TP 2: 256 a rank
            "first_k_dense_replace": 1,
            "num_shared_experts": 1,
            "q_lora_rank": 128,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "mla_use_nope": True,
            "mla_use_output_gate": True,
            "linear_attn_config": {
                "full_attn_layers": [4],
                "head_dim": 128,
                "kda_layers": [1, 2, 3],
                "num_heads": 8,
                "short_conv_kernel_size": 4,
                "use_full_rank_gate": True,
            },
            "max_position_embeddings": 512,
            "model_max_length": 512,
        },
        vision_config={
            "vt_num_attention_heads": 2,
            "vt_num_hidden_layers": 1,
            "vt_hidden_size": 32,
            "vt_intermediate_size": 64,
            "qkv_hidden_size": 48,
        },
        architectures=["KimiK3ForConditionalGeneration"],
    ).save_pretrained(model)
    with contextlib.ExitStack() as stack:
        started_engines: dict[tuple[bool, bool], LLM] = {}
        for graphs, fused in [(g, f) for g in (True, False) for f in (True, False)]:
            # The engine's workers inherit the environment and these
            # descriptors, so the log gets what an operator would see.
            log = root / f"graphs_{graphs}_fused_{fused}.log"
            sys.stdout.flush()
            sys.stderr.flush()
            saved = os.dup(1), os.dup(2)
            with open(log, "w") as sink:
                os.dup2(sink.fileno(), 1)
                os.dup2(sink.fileno(), 2)
            try:
                with pytest.MonkeyPatch.context() as env:
                    env.setenv("VLLM_ROCM_USE_HIP_CUSTOM_COMMUNICATOR", str(int(fused)))
                    runner = stack.enter_context(
                        vllm_runner(
                            model_name=str(model),
                            skip_tokenizer_init=True,
                            load_format="dummy",
                            language_model_only=True,
                            tensor_parallel_size=2,
                            distributed_executor_backend="mp",
                            dtype="bfloat16",
                            seed=0,
                            enforce_eager=not graphs,
                            # The reference reduces through RCCL, the
                            # independent oracle; custom all-reduces are
                            # what is under test.
                            disable_custom_all_reduce=not fused,
                            max_model_len=512,
                            max_num_seqs=4,
                            gpu_memory_utilization=0.2,
                            enable_chunked_prefill=True,
                            enable_prefix_caching=False,
                            speculative_config={
                                "method": "extract_hidden_states",
                                "num_speculative_tokens": 1,
                                "draft_model_config": {
                                    "hf_config": {
                                        "eagle_aux_hidden_state_layer_ids": [1, 2, 3, 4]
                                    }
                                },
                            },
                            kv_transfer_config={
                                "kv_connector": "ExampleHiddenStatesConnector",
                                "kv_role": "kv_producer",
                                "kv_connector_extra_config": {
                                    "shared_storage_path": str(
                                        root / f"graphs_{graphs}_fused_{fused}"
                                    )
                                },
                            },
                        )
                    )
            except BaseException:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
                print(f"The engine's log, {log}, ends:\n{log.read_text()[-20000:]}")
                raise
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            fuse_line = "Kimi-K3 fuses its TP all-reduces into the ops after them"
            assert (fuse_line in log.read_text()) == fused, log
            started_engines[graphs, fused] = runner.llm
        yield {
            graphs: (started_engines[graphs, True], started_engines[graphs, False])
            for graphs in (True, False)
        }


# Input space of the Kimi-K3 forward, fused against unfused. An example is one
# point, a value on every dimension; together the points take every value of
# every dimension, and combining them all is a sweep's job.
#   lengths   the prompts of one step: one request or a batch; rows around
#             KDA's prefill chunk of 64, and around 1 MiB a step's all-reduce.
#   decode    decode steps after the prefill: none, or a few.
#   graphs    CUDA graphs on (users' default) or off.
# Every point runs every layer kind, and saves every layer's output.
# Pinned: TP 2 (users run 4 and 8; the communicator's own tests cover 8). bf16
# dummy weights: INT4 experts and FP8 KV need the real model, which the GSM8K
# gate serves. Left out: DCP, PP, prefix caching.
@pytest.mark.parametrize(
    ("lengths", "decode", "graphs"),
    [
        pytest.param((1,), 3, False, id="one token, decode, eager"),
        pytest.param((17,), 0, True, id="under a KDA chunk, prefill only, graphs"),
        pytest.param((64,), 3, False, id="one KDA chunk, decode, eager"),
        pytest.param((65,), 3, True, id="one past a KDA chunk, decode, graphs"),
        # Regression: 73 and 74 rows put a step's all-reduce (7168 bf16 a row)
        # either side of 1 MiB. Above it, the reference lost rows to zeros at
        # TP 2 while it reduced through a custom all-reduce, AITER's or vLLM's.
        pytest.param((73,), 0, False, id="all-reduce under 1 MiB, prefill only, eager"),
        pytest.param((74,), 0, False, id="all-reduce over 1 MiB, prefill only, eager"),
        pytest.param((96,), 0, False, id="between KDA chunks, prefill only, eager"),
        pytest.param((128,), 0, False, id="two KDA chunks, prefill only, eager"),
        pytest.param(
            (129,), 0, False, id="one past two KDA chunks, prefill only, eager"
        ),
        pytest.param((130,), 0, False, id="several KDA chunks, prefill only, eager"),
        pytest.param((1, 17, 130), 3, True, id="a mixed batch, decode, graphs"),
    ],
)
@pytest.mark.distributed(num_gpus=2)
def test_forward_correctness(
    engines: dict[bool, tuple[LLM, LLM]],
    lengths: tuple[int, ...],
    decode: int,
    graphs: bool,
) -> None:
    """Fused, every token's hidden state after every layer is the one the
    unfused reference gives, its all-reduces through RCCL, in prefill and
    decode. The engine runs forward and a speculative
    method saves the aux layers, as in serving; the arms differ only in the
    communicator. Rows are compared one by one, so a lost row cannot hide in a
    norm over the tensor."""
    fused_engine, unfused_engine = engines[graphs]
    prompts = [
        TokensPrompt(prompt_token_ids=[3 + (i * 7 + n) % 251 for i in range(n)])
        for n in lengths
    ]
    # Decode is pinned to one token, so both arms decode the same input.
    sampling = SamplingParams(
        max_tokens=decode + 1,
        temperature=0.0,
        allowed_token_ids=[7],
        extra_args={"kv_transfer_params": {"include_output_tokens": True}},
    )

    fused_outputs = fused_engine.generate(prompts, sampling, use_tqdm=False)
    unfused_outputs = unfused_engine.generate(prompts, sampling, use_tqdm=False)

    failures = []
    for n, fused_output, unfused_output in zip(
        lengths, fused_outputs, unfused_outputs, strict=True
    ):
        fused_params = fused_output.kv_transfer_params
        unfused_params = unfused_output.kv_transfer_params
        assert fused_params is not None and unfused_params is not None
        fused_states = example_hidden_states_connector.load_hidden_states(
            fused_params["hidden_states_path"]
        )["hidden_states"]
        unfused_states = example_hidden_states_connector.load_hidden_states(
            unfused_params["hidden_states_path"]
        )["hidden_states"]
        # Rows: the prompt and the decoded tokens. Layers: aux layers 1-4.
        assert fused_states.shape == unfused_states.shape == (n + decode, 4, 7168)
        for i in range(4):
            fused_layer = fused_states[:, i].float()
            unfused_layer = unfused_states[:, i].float()
            for arm, layer_states in (
                ("fused", fused_layer),
                ("unfused", unfused_layer),
            ):
                lost_rows = (layer_states.norm(dim=-1) == 0).nonzero().flatten()
                if len(lost_rows) or not torch.isfinite(layer_states).all():
                    failures.append(
                        f"{n} tokens, layer {i + 1}: {arm} rows "
                        f"{lost_rows.tolist()} are zero or not finite"
                    )
            row_errors = (fused_layer - unfused_layer).norm(
                dim=-1
            ) / unfused_layer.norm(dim=-1)
            # The bound sits above the model's own floor: the reference
            # against itself differs by up to 0.058 a row above a few tens of
            # rows (its kernels are not deterministic between engines). The
            # faults this test is for (a wrong residual, weight or layer) are
            # near 1; the communicator's arithmetic is its own test's.
            far_rows = (row_errors > 1e-1).nonzero().flatten().tolist()
            if far_rows:
                failures.append(
                    f"{n} tokens, layer {i + 1}: rows {far_rows} differ, worst "
                    f"{row_errors.max().item():.3g}"
                )
    assert not failures, "\n".join(failures)
