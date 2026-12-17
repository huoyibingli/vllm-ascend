# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Check A2 chunk128 metadata, state layout and chunk64 fallback on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import vllm  # noqa: F401 - Initialize vLLM before Ascend adaptors.

from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
from vllm_ascend.device.device_op import BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


def _metadata(device_type, size, cu):
    profile = get_hardware_profile(device_type)
    with patch("vllm_ascend.attention.gdn_attn_builder.get_current_hardware_profile", return_value=profile):
        return _build_non_spec_chunked_prefill_metadata(
            SimpleNamespace(_fla_gdn_chunk_size=size), torch.tensor(cu), torch.device("cpu"), False
        )


@pytest.mark.parametrize(
    "device,size", [(AscendDeviceType.A2, 64), (AscendDeviceType.A3, 128), (AscendDeviceType.A5, 128)]
)
def test_keep_default_descriptors(device, size):
    meta = _metadata(device, size, [0, 129])
    assert meta.chunk_indices_chunk128_host is None
    assert meta.chunk_indices_chunk64_host == (0, 0, 0, 1, 0, 2)


@pytest.mark.parametrize("head_first", [True, False])
@pytest.mark.parametrize("width", [64, 128])
def test_chunk128_state_and_layout(head_first, width):
    meta = _metadata(AscendDeviceType.A2, 128, [0, 0, 129, 129, 130])
    assert meta.cu_seqlens_kern == (0, 129, 130)
    assert meta.chunk_indices_chunk128_host == (0, 0, 0, 1, 1, 0)
    assert meta.chunk_indices_chunk64_host == (0, 0, 0, 1, 0, 2, 1, 0)
    state = torch.arange(4 * 4 * width * width, dtype=torch.float32).reshape(4, 4, width, width)
    original = state.clone()
    gate = torch.rand(1, 130, 4)
    q, k, v = [torch.randn(1, 130, h, width, dtype=torch.bfloat16) for h in (2, 2, 4)]
    if head_first:
        q, k, v = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k, v)]
    use128 = width == 128
    live = state[[1, 3]]
    expected_state = live.transpose(-1, -2).contiguous() if use128 else live
    fused = Mock(return_value=(v, expected_state + 3))
    with patch("vllm_ascend.ops.triton.fla.l2norm.l2norm_fwd", side_effect=lambda x: x + 1) as norm:
        out, final = BaseDeviceAdaptor.fla_gdn_prefill(q, k, v, gate, gate, state, width**-0.5, meta, fused)
    args, kwargs = fused.call_args
    assert kwargs["chunk_size"] == width
    assert kwargs["chunk_indices"] is (meta.chunk_indices_chunk128_host if use128 else meta.chunk_indices_chunk64_host)
    assert kwargs["use_qk_l2norm_in_kernel"] is not use128 and kwargs["state_v_first"] is not use128
    assert not kwargs["use_beta_sigmoid_in_kernel"] and not kwargs["disable_recompute"]
    assert kwargs["layout"] == ("BNSD" if head_first else "BSND")
    assert kwargs["initial_state"].is_contiguous()
    torch.testing.assert_close(kwargs["initial_state"], expected_state)
    assert norm.call_count == (2 if use128 else 0)
    for actual, tensor in zip(args[:3], (q, k, v)):
        expected = tensor.transpose(1, 2) if head_first else tensor
        torch.testing.assert_close(actual, expected + 1 if use128 and tensor is not v else expected)
    assert out is v
    torch.testing.assert_close(state, original)
    original[[1, 3]] += 3
    torch.testing.assert_close(final, original)


def test_chunk128_all_empty():
    meta = _metadata(AscendDeviceType.A2, 128, [0, 0, 0])
    assert meta.chunk_indices_chunk128_host == ()
    x = torch.empty(1, 0, 2, 128, dtype=torch.bfloat16)
    state = torch.randn(2, 2, 128, 128)
    fused = Mock()
    out, final = BaseDeviceAdaptor.fla_gdn_prefill(x, x, x, x[..., 0], x[..., 0], state, 1.0, meta, fused)
    assert out.shape == x.shape and final is state
    fused.assert_not_called()
