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
    for arm, fused in enumerate([False, False, True, True]):
        monkeypatch.setenv("VLLM_ROCM_USE_HIP_CUSTOM_COMMUNICATOR", str(int(fused)))
        # The engine's workers inherit these descriptors, so the file gets
        # what an operator would see on the server's output.
        log = tmp_path / f"server_{arm}.log"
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
                        "shared_storage_path": str(tmp_path / f"arm_{arm}")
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
        aux[arm] = [
            example_hidden_states_connector.load_hidden_states(
                o.kv_transfer_params["hidden_states_path"]
            )["hidden_states"]
            for o in outputs
        ]
        logprobs[arm] = [o.outputs[0].logprobs[0] for o in outputs]

    for arm in range(4):
        for line in (tmp_path / f"server_{arm}.log").read_text().splitlines():
            if "PROBECAP" in line:
                print(f"PROBE arm {arm} {line[line.index('PROBECAP') :]}")
    for x, y in ((0, 1), (2, 3), (0, 2), (1, 3)):
        for p in range(len(prompts)):
            for i, layer in enumerate(layers):
                a, b = aux[x][p][:, i].float(), aux[y][p][:, i].float()
                err = ((a - b).norm() / b.norm()).item()
                za = (a.norm(dim=-1) == 0).sum().item()
                zb = (b.norm(dim=-1) == 0).sum().item()
                print(
                    f"PROBE arms {x} {y} prompt {p} layer {layer} rel {err:.4g}"
                    f" zero rows {za} {zb} of {a.shape[0]}"
                )
    raise AssertionError("probe")
