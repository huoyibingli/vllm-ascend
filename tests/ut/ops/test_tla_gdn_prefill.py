# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.attention import gdn as gdn_mod
from vllm_ascend.device.device_op import BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.ops.triton.gdn import tla_gdn_prefill as tla_mod


def _gdn_sequential_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = True,
    cube_cores: int | None = None,
):
    """Exact FP64 sequential GDN reference matching tla_gdn_forward's BNSD contract."""
    del cube_cores
    batch, q_heads, seq_len, head_dim = q.shape
    kv_heads = v.shape[1]
    group_size = kv_heads // q_heads
    scale_val = head_dim**-0.5 if scale is None else float(scale)

    qf = q.to(torch.float64)
    kf = k.to(torch.float64)
    vf = v.to(torch.float64)
    gf = g.to(torch.float64)
    bf = beta.to(torch.float64)

    if initial_state is not None:
        h = initial_state.to(torch.float64).clone()
    else:
        h = torch.zeros((batch, kv_heads, head_dim, head_dim), dtype=torch.float64, device=q.device)

    out = torch.empty((batch, kv_heads, seq_len, head_dim), dtype=torch.float64, device=q.device)
    for t in range(seq_len):
        for hv in range(kv_heads):
            hq = hv // group_size
            kt = kf[:, hq, t, :]
            qt = qf[:, hq, t, :]
            vt = vf[:, hv, t, :]
            gt = torch.exp(gf[:, hv, t])[:, None, None]
            bt = bf[:, hv, t][:, None]

            h_hv = h[:, hv] * gt
            v_pred = torch.einsum("bk,bkv->bv", kt, h_hv)
            delta = bt * (vt - v_pred)
            h_hv = h_hv + torch.einsum("bk,bv->bkv", kt, delta)
            h[:, hv] = h_hv
            out[:, hv, t, :] = torch.einsum("bk,bkv->bv", qt, h_hv) * scale_val

    out_bf16 = out.to(v.dtype)
    state_fp32 = h.to(torch.float32) if output_final_state else None
    return out_bf16, state_fp32


def test_padded_seq_len_alignment_and_pair_rule():
    assert tla_mod._padded_seq_len(64, batch=1, kv_heads=4) == 64
    assert tla_mod._padded_seq_len(70, batch=1, kv_heads=4) == 128
    # batch * kv_heads * chunks = 1 * 1 * 1 (odd) -> padded to 2 chunks (128).
    assert tla_mod._padded_seq_len(17, batch=1, kv_heads=1) == 128
    # batch * kv_heads * chunks = 1 * 3 * 1 (odd) -> padded to 2 chunks (128).
    assert tla_mod._padded_seq_len(64, batch=1, kv_heads=3) == 128
    # Zero length still rounds up cleanly to at least 1 chunk (or 2 if odd).
    assert tla_mod._padded_seq_len(0, batch=1, kv_heads=4) == 64


@pytest.mark.parametrize("seq_len", [64, 70])
@pytest.mark.parametrize("head_first", [False, True])
def test_tla_chunk_gated_delta_rule_single_seq_parity(seq_len: int, head_first: bool):
    torch.manual_seed(0)
    hq, hv, dim = 2, 4, 128
    q = torch.randn((1, seq_len, hq, dim), dtype=torch.bfloat16)
    k = torch.randn((1, seq_len, hq, dim), dtype=torch.bfloat16)
    v = torch.randn((1, seq_len, hv, dim), dtype=torch.bfloat16)
    g = -torch.rand((1, seq_len, hv), dtype=torch.float32) * 0.2
    beta = torch.sigmoid(torch.randn((1, seq_len, hv), dtype=torch.float32))
    init_state_v_first = torch.randn((1, hv, dim, dim), dtype=torch.float32) * 0.1

    q_in = q.transpose(1, 2).contiguous() if head_first else q
    k_in = k.transpose(1, 2).contiguous() if head_first else k
    v_in = v.transpose(1, 2).contiguous() if head_first else v
    g_in = g.transpose(1, 2).contiguous() if head_first else g
    beta_in = beta.transpose(1, 2).contiguous() if head_first else beta

    with patch.object(tla_mod, "tla_gdn_forward", side_effect=_gdn_sequential_ref):
        out, final_state = tla_mod.tla_chunk_gated_delta_rule(
            q_in,
            k_in,
            v_in,
            g_in,
            beta_in,
            initial_state=init_state_v_first,
            cu_seqlens=[0, seq_len],
            output_final_state=True,
            use_qk_l2norm=True,
            state_v_first=True,
            head_first=head_first,
            g_head_major=head_first,
        )

    q_ref = F.normalize(q.transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(torch.bfloat16)
    k_ref = F.normalize(k.transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(torch.bfloat16)
    ref_out_bnsd, ref_state_k_first = _gdn_sequential_ref(
        q_ref,
        k_ref,
        v.transpose(1, 2).contiguous(),
        g.transpose(1, 2).contiguous(),
        beta.transpose(1, 2).contiguous(),
        initial_state=init_state_v_first.transpose(-1, -2).contiguous(),
    )
    assert out.shape == (1, seq_len, hv, dim)
    assert final_state is not None
    assert final_state.shape == (1, hv, dim, dim)
    torch.testing.assert_close(out, ref_out_bnsd.transpose(1, 2).contiguous(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(final_state, ref_state_k_first.transpose(-1, -2).contiguous(), atol=1e-4, rtol=1e-4)


def test_tla_chunk_gated_delta_rule_varlen_bucketing_and_empty_segments():
    torch.manual_seed(42)
    hq, hv, dim = 2, 4, 128
    # 4 segments: lengths 35 (1 chunk), 0 (empty), 65 (2 chunks), 45 (1 chunk)
    cu_seqlens = [0, 35, 35, 100, 145]
    total_tokens = cu_seqlens[-1]
    q = torch.randn((1, total_tokens, hq, dim), dtype=torch.bfloat16)
    k = torch.randn((1, total_tokens, hq, dim), dtype=torch.bfloat16)
    v = torch.randn((1, total_tokens, hv, dim), dtype=torch.bfloat16)
    g = -torch.rand((1, total_tokens, hv), dtype=torch.float32) * 0.2
    beta = torch.sigmoid(torch.randn((1, total_tokens, hv), dtype=torch.float32))
    init_state = torch.randn((4, hv, dim, dim), dtype=torch.float32) * 0.1

    call_shapes: list[tuple[int, int]] = []

    def _recording_ref(*args, **kwargs):
        q_arg = args[0]
        call_shapes.append((q_arg.shape[0], q_arg.shape[2]))
        return _gdn_sequential_ref(*args, **kwargs)

    with patch.object(tla_mod, "tla_gdn_forward", side_effect=_recording_ref):
        out, final_state = tla_mod.tla_chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=init_state,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            use_qk_l2norm=True,
            state_v_first=True,
        )

    assert sorted(call_shapes) == [(1, 128), (2, 64)]
    assert final_state is not None
    # Empty segment 1 must preserve its initial state verbatim.
    torch.testing.assert_close(final_state[1], init_state[1], atol=0.0, rtol=0.0)

    for idx in (0, 2, 3):
        s, e = cu_seqlens[idx], cu_seqlens[idx + 1]
        q_seg = F.normalize(q[:, s:e].transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(torch.bfloat16)
        k_seg = F.normalize(k[:, s:e].transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(torch.bfloat16)
        ref_out, ref_state = _gdn_sequential_ref(
            q_seg,
            k_seg,
            v[:, s:e].transpose(1, 2).contiguous(),
            g[:, s:e].transpose(1, 2).contiguous(),
            beta[:, s:e].transpose(1, 2).contiguous(),
            initial_state=init_state[idx : idx + 1].transpose(-1, -2).contiguous(),
        )
        torch.testing.assert_close(out[:, s:e], ref_out.transpose(1, 2).contiguous(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(final_state[idx], ref_state[0].transpose(-1, -2).contiguous(), atol=1e-4, rtol=1e-4)


def test_base_device_adaptor_tla_gdn_prefill_keep_meta_and_bnsd_view():
    torch.manual_seed(7)
    hq, hv, dim = 2, 4, 128
    total_tokens = 80
    # Create BNSD contiguous tensors and pass BSND transposed views to verify zero-copy recovery.
    q_bnsd = torch.randn((1, hq, total_tokens, dim), dtype=torch.bfloat16)
    k_bnsd = torch.randn((1, hq, total_tokens, dim), dtype=torch.bfloat16)
    v_bnsd = torch.randn((1, hv, total_tokens, dim), dtype=torch.bfloat16)
    g_bhs = -torch.rand((1, hv, total_tokens), dtype=torch.float32) * 0.2
    beta_bhs = torch.sigmoid(torch.randn((1, hv, total_tokens), dtype=torch.float32))
    init_state = torch.randn((2, hv, dim, dim), dtype=torch.float32) * 0.1

    seen_kwargs: dict = {}

    def _wrapped_entry(*args, **kwargs):
        seen_kwargs.update(kwargs)
        with patch.object(tla_mod, "tla_gdn_forward", side_effect=_gdn_sequential_ref):
            return tla_mod.tla_chunk_gated_delta_rule(*args, **kwargs)

    # Sequence 0 is active (80 tokens), sequence 1 is skipped (0 tokens).
    keep_meta = (torch.tensor([0], dtype=torch.long), [0, 80])
    with patch.object(tla_mod, "tla_chunk_gated_delta_rule", side_effect=_wrapped_entry):
        out, final_state = BaseDeviceAdaptor.tla_gdn_prefill(
            q_bnsd.transpose(1, 2),
            k_bnsd.transpose(1, 2),
            v_bnsd.transpose(1, 2),
            g_bhs,
            beta_bhs,
            initial_state=init_state,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, 80, 80], dtype=torch.int32),
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            keep_meta=keep_meta,
        )

    assert seen_kwargs["head_first"] is True
    assert seen_kwargs["g_head_major"] is True
    assert out.shape == (1, total_tokens, hv, dim)
    assert final_state is not None
    assert final_state.shape == (2, hv, dim, dim)
    torch.testing.assert_close(final_state[1], init_state[1], atol=0.0, rtol=0.0)


def test_hardware_profile_and_gdn_dispatch_gating(monkeypatch):
    a2_profile = get_hardware_profile(AscendDeviceType.A2)
    a3_profile = get_hardware_profile(AscendDeviceType.A3)
    assert a2_profile.supports(HardwareCapability.TLA_GDN_PREFILL)
    assert not a3_profile.supports(HardwareCapability.TLA_GDN_PREFILL)

    qwen4_layer = SimpleNamespace(head_k_dim=128, head_v_dim=128, use_tla_gdn_prefill=True)
    other_layer = SimpleNamespace(head_k_dim=128, head_v_dim=128, use_tla_gdn_prefill=False)
    bad_dim_layer = SimpleNamespace(head_k_dim=64, head_v_dim=64, use_tla_gdn_prefill=True)

    monkeypatch.setattr(gdn_mod, "get_current_hardware_profile", lambda: a2_profile)
    monkeypatch.setattr(gdn_mod, "_is_tla_gdn_prefill_runtime_available", lambda: True)
    monkeypatch.setattr(gdn_mod.envs, "VLLM_ASCEND_ENABLE_TLA_GDN_PREFILL", "")

    assert gdn_mod._should_use_tla_gdn_prefill(qwen4_layer) is True
    assert gdn_mod._should_use_tla_gdn_prefill(other_layer) is False
    assert gdn_mod._should_use_tla_gdn_prefill(bad_dim_layer) is False

    # Env override "0" disables even for Qwen4Exp.
    monkeypatch.setattr(gdn_mod.envs, "VLLM_ASCEND_ENABLE_TLA_GDN_PREFILL", "0")
    assert gdn_mod._should_use_tla_gdn_prefill(qwen4_layer) is False

    # Env override "1" enables for non-Qwen4Exp models on A2.
    monkeypatch.setattr(gdn_mod.envs, "VLLM_ASCEND_ENABLE_TLA_GDN_PREFILL", "1")
    assert gdn_mod._should_use_tla_gdn_prefill(other_layer) is True

    # Non-A2 profile never enables TLA even if env="1".
    monkeypatch.setattr(gdn_mod, "get_current_hardware_profile", lambda: a3_profile)
    assert gdn_mod._should_use_tla_gdn_prefill(qwen4_layer) is False
