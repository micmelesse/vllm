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
    "num_experts": None,
    "num_experts_per_token": None,
    "num_shared_experts": 0,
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


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
def test_forward_correctness(
    vllm_runner: type[VllmRunner],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Fused, forward returns the hidden states and aux hidden states it returns
    unfused. The engine calls forward and a speculative method sets and reads
    the aux layers, as in serving; the arms differ only in the communicator."""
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
    layers = [1, 2, 3, 4]
    prompts = [
        TokensPrompt(prompt_token_ids=[3 + (i * 7 + n) % 251 for i in range(n)])
        for n in (1, 17, 130)
    ]
    fuse_line = "Kimi-K3 fuses its TP all-reduces into the ops after them"

    aux = {}
    logprobs = {}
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
                enforce_eager=True,
                max_model_len=512,
                max_num_seqs=4,
                gpu_memory_utilization=0.5,
                enable_chunked_prefill=True,
                enable_prefix_caching=False,
                speculative_config={
                    "method": "extract_hidden_states",
                    "num_speculative_tokens": 1,
                    "draft_model_config": {
                        "hf_config": {"eagle_aux_hidden_state_layer_ids": layers}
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
                outputs = runner.llm.generate(
                    prompts,
                    SamplingParams(max_tokens=1, temperature=0.0, logprobs=5),
                    use_tqdm=False,
                )
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
        assert (fuse_line in log.read_text()) == fused
        aux[fused] = [
            example_hidden_states_connector.load_hidden_states(
                o.kv_transfer_params["hidden_states_path"]
            )["hidden_states"]
            for o in outputs
        ]
        logprobs[fused] = [o.outputs[0].logprobs[0] for o in outputs]

    cos = torch.nn.functional.cosine_similarity
    for p, (got, want) in enumerate(zip(aux[True], aux[False], strict=True)):
        print(f"PROBE prompt {p} shapes {tuple(got.shape)} {tuple(want.shape)}")
        for i, layer in enumerate(layers):
            a, b = got[:, i].float(), want[:, i].float()
            err = ((a - b).norm() / b.norm()).item()
            c = cos(a.flatten(), b.flatten(), dim=0).item()
            print(
                f"PROBE prompt {p} layer {layer} |fused| {a.norm().item():.4g}"
                f" |unfused| {b.norm().item():.4g} rel {err:.4g} cos {c:.4f}"
            )
            for j in range(len(layers)):
                u = want[:, j].float()
                r = ((a - u).norm() / u.norm()).item()
                print(f"PROBE   fused {layer} vs unfused {layers[j]} rel {r:.4g}")
    for p, (got, want) in enumerate(zip(aux[True], aux[False], strict=True)):
        for i, layer in enumerate(layers):
            a, b = got[:, i].float(), want[:, i].float()
            row = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).tolist()
            zf = (a.norm(dim=-1) == 0).nonzero().flatten().tolist()
            zu = (b.norm(dim=-1) == 0).nonzero().flatten().tolist()
            print(f"PROBE rows {p} layer {layer} rel {[round(r, 3) for r in row]}")
            print(f"PROBE zero rows {p} layer {layer} fused {zf} unfused {zu}")
    for p, (got, want) in enumerate(zip(logprobs[True], logprobs[False], strict=True)):
        f = sorted((t, round(v.logprob, 3)) for t, v in got.items())
        u = sorted((t, round(v.logprob, 3)) for t, v in want.items())
        print(f"PROBE logprobs {p} fused {f}")
        print(f"PROBE logprobs {p} unfused {u}")
    raise AssertionError("probe")
