# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend import ascend_config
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
