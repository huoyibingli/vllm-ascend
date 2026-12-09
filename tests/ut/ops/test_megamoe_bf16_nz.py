# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_ascend import ascend_config
from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.ascend_config import AscendConfig, MegaMoeMixedPrefillConfig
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
    config = AscendConfig(**args)
    assert config.enable_fused_mc2 == 1 and config._megamoe_supported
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


@pytest.fixture
def routing(monkeypatch):
    config = NS(
        mega_moe_bf16_nz=True, enable_fused_mc2=1, mega_moe_mixed_prefill=MegaMoeMixedPrefillConfig()
    )
    ep_group = NS(world_size=2)
    monkeypatch.setattr(afc, "get_ascend_config", lambda: config)
    monkeypatch.setattr(afc, "is_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: True)
    monkeypatch.setattr(afc, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    monkeypatch.setattr(afc, "get_mega_moe_prefill_token_capacity", lambda _: 8192)
    monkeypatch.setattr(afc, "get_unfused_mc2_tokens_capacity", lambda: 128)
    vc = NS(
        parallel_config=NS(
            enable_expert_parallel=True,
            world_size_across_dp=2,
            pipeline_parallel_size=1,
        ),
        model_config=NS(get_num_experts=lambda: 256),
    )
    return config, ep_group, vc


@pytest.mark.parametrize(
    ("ep", "tokens", "prefill", "draft", "expected"),
    [
        (2, 1, True, False, "FUSED_MC2"),
        (2, 8192, True, False, "FUSED_MC2"),
        (2, 8193, True, False, "ALLGATHER"),
        (2, 1, False, False, "ALLGATHER"),
        (2, 4096, False, False, "ALLGATHER"),
        (2, 512, True, True, "ALLGATHER"),
        (16, 64, False, False, "MC2"),
        (16, 129, False, False, "ALLGATHER"),
    ],
)
def test_bf16_nz_batch_routing(routing, ep, tokens, prefill, draft, expected):
    _, ep_group, vc = routing
    ep_group.world_size = ep
    vc.parallel_config.world_size_across_dp = ep
    method = afc.select_moe_comm_method(tokens, vc, is_draft_model=draft, is_pure_prefill=prefill)
    assert method.name == expected
    assert afc.use_cann_megamoe_for_batch(vc, method) is (expected == "FUSED_MC2")


@pytest.mark.parametrize(
    ("enabled", "prefill", "decode", "tokens", "draft", "expected"),
    [
        (False, 4096, 32, 4128, False, "ALLGATHER"),
        (True, 4096, 1, 4098, False, "FUSED_MC2"),
        (True, 4096, 32, 4128, False, "FUSED_MC2"),
        (True, 4095, 1, 4096, False, "ALLGATHER"),
        (True, 4096, 33, 4130, False, "ALLGATHER"),
        (True, 0, 32, 32, False, "ALLGATHER"),
        (True, 4096, 0, 4096, False, "ALLGATHER"),
        (True, 8160, 32, 8192, False, "FUSED_MC2"),
        (True, 8161, 32, 8194, False, "ALLGATHER"),
        (True, 4096, 32, 4096, False, "ALLGATHER"),
        (True, 4096, 32, 4128, True, "ALLGATHER"),
    ],
)
def test_mixed_prefill_token_thresholds(routing, enabled, prefill, decode, tokens, draft, expected):
    config, _, vc = routing
    config.mega_moe_mixed_prefill = MegaMoeMixedPrefillConfig(enabled=enabled)
    method = afc.select_moe_comm_method(
        tokens, vc, prefill_tokens=prefill, decode_tokens=decode, is_draft_model=draft
    )
    assert method.name == expected
    assert afc.use_cann_megamoe_for_batch(vc, method) is (expected == "FUSED_MC2")


def test_mixed_prefill_uses_configured_thresholds(routing):
    config, _, vc = routing
    config.mega_moe_mixed_prefill = MegaMoeMixedPrefillConfig(
        enabled=True, min_prefill_tokens=1024, max_decode_tokens=4
    )
    assert afc.select_moe_comm_method(
        1028, vc, prefill_tokens=1024, decode_tokens=4
    ) is afc.MoECommType.FUSED_MC2
    assert afc.select_moe_comm_method(
        1030, vc, prefill_tokens=1024, decode_tokens=5
    ) is afc.MoECommType.ALLGATHER


def test_mixed_prefill_requires_bf16_nz():
    with pytest.raises(ValueError, match="mega_moe_mixed_prefill requires mega_moe_bf16_nz"):
        AscendConfig(sparse_kv_offload_config=None, mega_moe_mixed_prefill={"enabled": True})


@pytest.mark.parametrize("name", ["min_prefill_tokens", "max_decode_tokens"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "32"])
def test_mixed_prefill_rejects_invalid_thresholds(name, value):
    with pytest.raises(ValueError, match=name):
        MegaMoeMixedPrefillConfig(**{name: value})


def test_mixed_batch_token_counts_are_scoped_and_eager_only():
    eager = afc.CUDAGraphMode.NONE
    assert afc.get_mrv2_eager_moe_batch_tokens(eager) == (0, 0)
    with afc.mrv2_moe_batch_token_scope():
        # Count tokens, including a short prefill and multiple decode rows,
        # using the scheduler's phase flags instead of request lengths.
        afc.set_mrv2_moe_batch_tokens(np.array([True, False, True]), np.array([4095, 6, 1]))
        assert afc.get_mrv2_eager_moe_batch_tokens(eager) == (4096, 6)
        assert afc.get_mrv2_eager_moe_batch_tokens(afc.CUDAGraphMode.FULL) == (0, 0)
        assert afc.get_mrv2_eager_moe_batch_tokens(afc.CUDAGraphMode.PIECEWISE) == (0, 0)
        with afc.mrv2_moe_batch_token_scope():
            assert afc.get_mrv2_eager_moe_batch_tokens(eager) == (0, 0)
        assert afc.get_mrv2_eager_moe_batch_tokens(eager) == (4096, 6)
        afc.set_mrv2_moe_batch_tokens(np.array([], dtype=bool), np.array([], dtype=int))
        assert afc.get_mrv2_eager_moe_batch_tokens(eager) == (0, 0)
    assert afc.get_mrv2_eager_moe_batch_tokens(eager) == (0, 0)
