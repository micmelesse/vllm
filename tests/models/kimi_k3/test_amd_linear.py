# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import sys
from pathlib import Path

import pytest
import torch

from tests.conftest import VllmRunner
from tests.utils import create_new_process_for_each_test
from vllm import SamplingParams, TokensPrompt
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    example_hidden_states_connector,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="HipCustomCommunicator is ROCm-only"
)

HIDDEN = 7168

TINY_KIMI_K3 = {
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "vocab_size": 256,
    "hidden_size": HIDDEN,
    "head_dim": 32,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "attn_res_block_size": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "num_experts": 8,
    "num_experts_per_token": 2,
    "moe_intermediate_size": 256,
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
}


# Input space of the Kimi-K3 forward, fused against unfused:
#   communicator  fused, and unfused as the reference: both, in every case.
#   graphs        on (users' default) and off: parametrized, an engine pair each.
#   step          prefill, then decode: each case prefills, then decodes DECODE_STEPS
#                 tokens, all pinned to one token id so both arms decode the same input.
#   rows a step   CASES: around KDA's prefill chunk of 64, and a mixed batch.
#   layers        TINY_KIMI_K3, by index: KDA 0-2 and MLA 3, dense 0 and MoE 1-3,
#                 AttnRes block-writing 0 and 2. Every layer's output is an aux layer.
# Pinned: TP 2 (users run 4 and 8; the communicator's own tests cover 8). bf16 dummy
# weights: INT4 experts and FP8 KV need the real model, which the GSM8K gate serves.
# Left out: DCP, PP, prefix caching.
CASES = [
    ("one token", [1]),  # the smallest step
    ("under a KDA chunk", [17]),
    ("one KDA chunk", [64]),
    ("one past a KDA chunk", [65]),
    ("several KDA chunks, ragged", [130]),
    ("a batch of mixed lengths", [1, 17, 130]),  # one step, several requests
]
DECODE_STEPS = 3
AUX_LAYERS = [1, 2, 3, 4]


@pytest.mark.parametrize("graphs", [True, False], ids=["graphs", "eager"])
@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
def test_forward_correctness(
    vllm_runner: type[VllmRunner],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graphs: bool,
):
    """Fused, every token's hidden state after every layer is the one unfused
    gives, in prefill and decode. The engine runs forward and a speculative
    method saves the aux layers, as in serving; the arms differ only in the
    communicator. Rows are compared one by one, so a lost row cannot hide in a
    norm over the tensor."""
    if torch.accelerator.device_count() < 2:
        pytest.skip("Not enough GPUs to run the test.")
    model = tmp_path / "tiny-kimi-k3"
    KimiK3Config(
        text_config=TINY_KIMI_K3,
        vision_config={
            "vt_num_attention_heads": 2,
            "vt_num_hidden_layers": 1,
            "vt_hidden_size": 32,
            "vt_intermediate_size": 64,
            "qkv_hidden_size": 48,
        },
        architectures=["KimiK3ForConditionalGeneration"],
    ).save_pretrained(model)
    sampling = SamplingParams(
        max_tokens=DECODE_STEPS + 1,
        temperature=0.0,
        allowed_token_ids=[7],
        extra_args={"kv_transfer_params": {"include_output_tokens": True}},
    )
    fuse_line = "Kimi-K3 fuses its TP all-reduces into the ops after them"

    states: dict[bool, dict[str, list[torch.Tensor]]] = {}
    for fused in [True, False]:
        monkeypatch.setenv("VLLM_ROCM_USE_HIP_CUSTOM_COMMUNICATOR", str(int(fused)))
        # The engine's workers inherit these descriptors, so the file gets
        # what an operator would see on the server's output.
        log = tmp_path / f"server_{fused}.log"
        sys.stdout.flush()
        sys.stderr.flush()
        saved = os.dup(1), os.dup(2)
        with open(log, "w") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
        try:
            with vllm_runner(
                model_name=str(model),
                skip_tokenizer_init=True,
                load_format="dummy",
                language_model_only=True,
                tensor_parallel_size=2,
                distributed_executor_backend="mp",
                dtype="bfloat16",
                seed=0,
                enforce_eager=not graphs,
                max_model_len=512,
                max_num_seqs=4,
                gpu_memory_utilization=0.5,
                enable_chunked_prefill=True,
                enable_prefix_caching=False,
                speculative_config={
                    "method": "extract_hidden_states",
                    "num_speculative_tokens": 1,
                    "draft_model_config": {
                        "hf_config": {"eagle_aux_hidden_state_layer_ids": AUX_LAYERS}
                    },
                },
                kv_transfer_config={
                    "kv_connector": "ExampleHiddenStatesConnector",
                    "kv_role": "kv_producer",
                    "kv_connector_extra_config": {
                        "shared_storage_path": str(tmp_path / f"fused_{fused}")
                    },
                },
            ) as runner:
                states[fused] = {}
                for case, lengths in CASES:
                    prompts = [
                        TokensPrompt(
                            prompt_token_ids=[3 + (i * 7 + n) % 251 for i in range(n)]
                        )
                        for n in lengths
                    ]
                    outputs = runner.llm.generate(prompts, sampling, use_tqdm=False)
                    states[fused][case] = [
                        example_hidden_states_connector.load_hidden_states(
                            o.kv_transfer_params["hidden_states_path"]
                        )["hidden_states"]
                        for o in outputs
                    ]
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
        assert (fuse_line in log.read_text()) == fused

    failures = []
    for case, lengths in CASES:
        for n, got, want in zip(
            lengths, states[True][case], states[False][case], strict=True
        ):
            rows = n + DECODE_STEPS
            assert got.shape == want.shape == (rows, len(AUX_LAYERS), HIDDEN)
            for i, layer in enumerate(AUX_LAYERS):
                a, b = got[:, i].float(), want[:, i].float()
                for arm, x in (("fused", a), ("unfused", b)):
                    lost = (x.norm(dim=-1) == 0).nonzero().flatten().tolist()
                    if lost or not torch.isfinite(x).all():
                        failures.append(
                            f"{case}, {n} tokens, layer {layer}: {arm} rows "
                            f"{lost} are zero or not finite"
                        )
                err = (a - b).norm(dim=-1) / b.norm(dim=-1)
                far = (err > 5e-2).nonzero().flatten().tolist()
                if far:
                    failures.append(
                        f"{case}, {n} tokens, layer {layer}: rows {far} differ, "
                        f"worst {err.max().item():.3g}"
                    )
    assert not failures, "\n".join(failures)
