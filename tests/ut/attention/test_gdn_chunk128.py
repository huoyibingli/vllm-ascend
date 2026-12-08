# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend import ascend_config
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
from vllm_ascend.device.device_op import BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.mark.parametrize("device_type", list(AscendDeviceType))
def test_fla_gdn_chunk_size_defaults_to_64(monkeypatch, device_type):
    monkeypatch.setattr(ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    assert AscendConfig(sparse_kv_offload_config=None).fla_gdn_chunk_size == 64


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_fla_gdn_chunk128_supported_profiles(monkeypatch, device_type):
    monkeypatch.setattr(ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    assert AscendConfig(sparse_kv_offload_config=None, fla_gdn_chunk_size=128).fla_gdn_chunk_size == 128


@pytest.mark.parametrize("device_type", [AscendDeviceType.A5, AscendDeviceType._310P])
def test_fla_gdn_chunk128_rejects_unsupported_profiles(monkeypatch, device_type):
    monkeypatch.setattr(ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    with pytest.raises(ValueError, match="only supported by the A2/A3 FLA GDN prefill path"):
        AscendConfig(sparse_kv_offload_config=None, fla_gdn_chunk_size=128)


@pytest.mark.parametrize("size", [0, 32, 256, None, True, "128", "invalid"])
def test_fla_gdn_chunk_size_rejects_invalid_values(size):
    with pytest.raises(ValueError, match="fla_gdn_chunk_size"):
        AscendConfig(sparse_kv_offload_config=None, fla_gdn_chunk_size=size)


@pytest.mark.parametrize("chunk_size", [64, 128])
@pytest.mark.parametrize("head_first", [False, True])
@pytest.mark.parametrize("with_empty", [False, True])
def test_gdn_prefill_chunk_layout(chunk_size, head_first, with_empty):
    config = SimpleNamespace(additional_config={"fla_gdn_chunk_size": chunk_size})
    cu = [0, 0, 65, 65, 194] if with_empty else [0, 65, 194]
    active = [1, 3] if with_empty else [0, 1]
    meta = _build_non_spec_chunked_prefill_metadata(
        SimpleNamespace(vllm_config=config), torch.tensor(cu, dtype=torch.int32), torch.device("cpu"), False
    )
    indices64 = (0, 0, 0, 1, 1, 0, 1, 1, 1, 2)
    assert meta.chunk_indices_chunk64_host == indices64
    use128 = chunk_size == 128

    def tensor(heads):
        x = torch.randn(1, 194, heads, 128, dtype=torch.bfloat16)
        return x.transpose(1, 2).contiguous().transpose(1, 2) if head_first else x

    q, k, v = tensor(2), tensor(2), tensor(4)
    gate = torch.randn(1, 194, 4)
    beta = torch.rand_like(gate).bfloat16()
    state = torch.randn(len(cu) - 1, 4, 128, 128)
    original = state.clone()
    output = torch.randn_like(v)
    updated = torch.randn_like(state[active])

    def fused(q_in, k_in, v_in, g_in, beta_in, **kw):
        assert kw["chunk_size"] == chunk_size
        assert kw["cu_seqlens"] == (0, 65, 194)
        assert kw["chunk_indices"] == ((0, 0, 1, 0, 1, 1) if use128 else indices64)
        assert kw["layout"] == ("BNSD" if use128 or head_first else "BSND")
        assert kw["state_v_first"] is (not use128)
        assert kw["use_qk_l2norm_in_kernel"] is (not use128)
        assert kw["use_beta_sigmoid_in_kernel"] is False
        torch.testing.assert_close(g_in, gate)
        torch.testing.assert_close(beta_in, beta)
        for actual, ref in ((q_in, q), (k_in, k), (v_in, v)):
            if use128 and ref is not v:
                ref = torch.nn.functional.normalize(ref.contiguous(), dim=-1)
            torch.testing.assert_close(actual, ref.transpose(1, 2) if use128 or head_first else ref)
            assert actual.is_contiguous()
        initial = original[active]
        torch.testing.assert_close(kw["initial_state"], initial.transpose(-1, -2) if use128 else initial)
        return output, updated.transpose(-1, -2).contiguous() if use128 else updated

    with patch(
        "vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd",
        side_effect=lambda x: torch.nn.functional.normalize(x, dim=-1),
    ) as norm:
        result, final = BaseDeviceAdaptor.fla_gdn_prefill(q, k, v, gate, beta, state, 128**-0.5, meta, fused)
    assert norm.call_count == (2 if use128 else 0)
    assert result is output
    torch.testing.assert_close(state, original)
    original[active] = updated
    torch.testing.assert_close(final, original)
