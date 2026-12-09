# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_ascend import ascend_config
from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe import megamoe_bf16_nz as nz


def test_reuses_batched_nz_weights(monkeypatch):
    w13 = torch.zeros(3, 32, 32, dtype=torch.bfloat16)
    w2 = torch.zeros(3, 16, 32, dtype=torch.bfloat16)
    packed = []

    def cast(weight, fmt):
        assert fmt == 29
        result = weight.clone()
        packed.append(result)
        return result

    monkeypatch.setattr(nz.torch_npu, "get_npu_format", lambda w: 29 if any(w is p for p in packed) else 2)
    monkeypatch.setattr(nz.torch_npu, "npu_format_cast", cast)
    a, b = nz.pack_bf16_nz_expert_weights(w13, w2)
    torch.testing.assert_close(a, w13)
    torch.testing.assert_close(b, w2)
    reused_a, reused_b = nz.pack_bf16_nz_expert_weights(a, b)
    assert reused_a is a and reused_b is b
    assert len(packed) == 2
    with pytest.raises(ValueError, match="matching"):
        nz.pack_bf16_nz_expert_weights(w13, w2.float())


@pytest.mark.parametrize("device,mode,error", [
    (AscendDeviceType.A2, 2, None),
    (AscendDeviceType.A3, 2, "only supported"),
    (AscendDeviceType.A2, 1, "enable_fused_mc2=2"),
    (AscendDeviceType.A2, 3, "enable_fused_mc2=2"),
])
def test_nz_configuration(monkeypatch, device, mode, error):
    monkeypatch.setattr(ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(ascend_config.importlib.util, "find_spec", lambda _: object())
    args = dict(sparse_kv_offload_config=None, mega_moe_bf16_nz=True, enable_fused_mc2=mode)
    if error:
        with pytest.raises(ValueError, match=error):
            AscendConfig(**args)
        return
    config = AscendConfig(**args, fla_gdn_chunk_size=128)
    assert config.enable_fused_mc2 == 1 and config._megamoe_supported
    assert config.fla_gdn_chunk_size == 128
    parallel = NS(
        enable_expert_parallel=True,
        tensor_parallel_size=2,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    vc = NS(
        parallel_config=parallel,
        model_config=NS(dtype=torch.bfloat16, get_num_experts=lambda: 256),
        quant_config=None,
        lora_config=None,
        speculative_config=None,
    )
    config._validate_mega_moe_bf16_nz(vc, False)
    with pytest.raises(ValueError, match="FlashComm"):
        config._validate_mega_moe_bf16_nz(vc, True)
    parallel.tensor_parallel_size = 1
    with pytest.raises(ValueError, match="TP=EP"):
        config._validate_mega_moe_bf16_nz(vc, False)


@pytest.mark.parametrize(
    ("ep", "tokens", "prefill", "draft", "expected"),
    [
        (2, 1, True, False, "FUSED_MC2"),
        (2, 4096, True, False, "FUSED_MC2"),
        (2, 4097, True, False, "ALLGATHER"),
        (2, 1, False, False, "ALLGATHER"),
        (2, 4096, False, False, "ALLGATHER"),
        (2, 512, True, True, "ALLGATHER"),
        (16, 64, False, False, "MC2"),
        (16, 129, False, False, "ALLGATHER"),
    ],
)
def test_bf16_nz_batch_routing(monkeypatch, ep, tokens, prefill, draft, expected):
    monkeypatch.setattr(afc, "get_ascend_config", lambda: NS(mega_moe_bf16_nz=True, enable_fused_mc2=1))
    monkeypatch.setattr(afc, "is_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: True)
    monkeypatch.setattr(afc, "get_ep_group", lambda: NS(world_size=ep))
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    monkeypatch.setattr(afc, "get_mega_moe_prefill_token_capacity", lambda _: 4096)
    monkeypatch.setattr(afc, "get_unfused_mc2_tokens_capacity", lambda: 128)
    vc = NS(
        parallel_config=NS(
            enable_expert_parallel=True,
            world_size_across_dp=ep,
            pipeline_parallel_size=1,
        ),
        model_config=NS(get_num_experts=lambda: 256),
    )
    method = afc.select_moe_comm_method(tokens, vc, is_draft_model=draft, is_pure_prefill=prefill)
    assert method.name == expected
    assert afc.use_cann_megamoe_for_batch(vc, method) is (expected == "FUSED_MC2")


def test_prefill_scope_excludes_mixed_decode_and_dummy_batches():
    assert not afc.is_mrv2_prefill_batch()
    with afc.mrv2_prefill_batch_scope():
        afc.set_mrv2_prefill_batch(np.array([True, True]))
        assert afc.is_mrv2_prefill_batch()
        with afc.mrv2_prefill_batch_scope():
            assert not afc.is_mrv2_prefill_batch()
        assert afc.is_mrv2_prefill_batch()
        for flags in ([True, False], [False, False], []):
            afc.set_mrv2_prefill_batch(np.array(flags, dtype=bool))
            assert not afc.is_mrv2_prefill_batch()
    assert not afc.is_mrv2_prefill_batch()
