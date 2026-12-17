# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention.gdn import (
    _run_recurrent_gated_delta_rule,
    _supports_fused_recurrent_gdn,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


def test_direct_catlass_recurrent_gdn_call_and_fusion_probe():
    def fake_catlass_op(
        query,
        key,
        value,
        beta,
        state,
        actual_seq_lengths,
        ssm_state_indices,
        g=None,
        num_accepted_tokens=None,
        A_log=None,
        dt_bias=None,
        scale=None,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
    ):
        return value.clone()

    q = torch.zeros((32, 8, 128), dtype=torch.bfloat16)
    k = torch.zeros((32, 8, 128), dtype=torch.bfloat16)
    v = torch.zeros((32, 16, 128), dtype=torch.bfloat16)
    state = torch.zeros((64, 16, 128, 128), dtype=torch.bfloat16)
    g = torch.zeros((32, 16), dtype=torch.float32)
    beta = torch.zeros((32, 16), dtype=torch.bfloat16)
    actual_seq_lengths = torch.tensor([0] + [1] * 32, dtype=torch.int32)
    ssm_state_indices = torch.arange(32, dtype=torch.int32)
    a_log = torch.zeros((16,), dtype=torch.float32)
    dt_bias = torch.zeros((16,), dtype=torch.float32)

    mock_op = Mock(wraps=fake_catlass_op)
    _supports_fused_recurrent_gdn.cache_clear()
    try:
        with (
            patch("vllm_ascend.attention.gdn.recurrent_gated_delta_rule", mock_op),
            patch(
                "vllm_ascend.attention.gdn.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A2),
            ),
        ):
            assert _supports_fused_recurrent_gdn() is True
            out = _run_recurrent_gated_delta_rule(
                q,
                k,
                v,
                state,
                g=g,
                beta=beta,
                scale=128**-0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=ssm_state_indices,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                A_log=a_log,
                dt_bias=dt_bias,
            )
            mock_op.assert_called_once()
            kw = mock_op.call_args.kwargs
            assert kw["query"] is q
            assert kw["key"] is k
            assert kw["value"] is v
            assert kw["beta"] is beta
            assert kw["state"] is state
            assert kw["g"] is g
            assert kw["A_log"] is a_log
            assert kw["dt_bias"] is dt_bias
            assert kw["use_qk_l2norm_in_kernel"] is True
            assert kw["use_gate_in_kernel"] is True
            assert kw["use_beta_sigmoid_in_kernel"] is True
            assert out.shape == v.shape
    finally:
        _supports_fused_recurrent_gdn.cache_clear()
