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
"""A2-compatible Triton-Ascend chunk-64 WY Gated Delta Net (GDN) prefill kernel.

Preserves the 2-stage fused WY algorithm (fused prepare + fused state/output
recurrence without intermediate H or v_new GM round-trips) while using only
standard Triton-Ascend (``@triton.jit`` / ``tl.*``) primitives that compile and
run cleanly on Atlas A2 (DAV_2201 / Ascend910B, 192 KB UB per AIV).

Supported inference features:
- Shared GQA K-heads (``Q`` and ``K`` have ``HQ`` heads, ``V``/``g``/``beta``
  have ``HV`` heads, ``HV % HQ == 0``) without K expansion copies.
- Non-zero ``initial_state`` (chunked prefill & prefix cache hits).
- Arbitrary sequence lengths (no 64-alignment or even-chunk-count restriction).
- Multi-sequence varlen (``cu_seqlens``) via chunk-64 bucketing and empty
  segment preservation.
- Optional Q/K L2 normalization and V-first / K-first state orientation.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton

# Exported for backward compatibility with callers checking HAS_TLA.
HAS_TLA = bool(HAS_TRITON)

_CHUNK_SIZE = 64
_HEAD_DIM = 128
_DEFAULT_A2_CUBE_CORES = 24


def is_tla_gdn_available() -> bool:
    """Return True when the A2-compatible Triton-Ascend GDN prefill runtime is available."""
    return HAS_TLA


def get_tla_cube_cores() -> int:
    """Detect the active device's AICore count (with env override)."""
    override = os.environ.get("VLLM_ASCEND_TLA_GDN_CUBE_CORES")
    if override is not None and override.strip():
        val = int(override.strip())
        if val > 0:
            return val
    if HAS_TRITON and hasattr(torch, "npu") and torch.npu.is_available():
        try:
            props = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
            num_aicore = int(props.get("num_aicore", 0))
            if num_aicore > 0:
                return num_aicore
        except Exception:
            pass
    return _DEFAULT_A2_CUBE_CORES


def _padded_seq_len(seq_len: int, batch: int = 1, kv_heads: int = 1) -> int:
    """Round ``seq_len`` up to a positive multiple of 64 for varlen bucketing."""
    del batch, kv_heads
    if seq_len <= 0:
        return _CHUNK_SIZE
    return ((seq_len + _CHUNK_SIZE - 1) // _CHUNK_SIZE) * _CHUNK_SIZE


if HAS_TRITON:

    @triton.jit(do_not_specialize=["S", "NUM_CHUNKS", "scale"])
    def _prepare_wy_chunk64_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        g_in_ptr,
        beta_in_ptr,
        G_out_ptr,
        W_out_ptr,
        U_out_ptr,
        QKD_out_ptr,
        S,
        NUM_CHUNKS,
        scale,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
    ):
        """Stage 1: Fused chunk-64 cumsum, Q@K^T decay, (I+L)^-1 inverse, W and U.

        Grid: ``(B * HV, NUM_CHUNKS)``.
        Peak UB stays well under Atlas A2's 192 KB per-AIV limit by tiling the
        128-dim head into two 64-col halves for K/Q/V/W/U and computing
        ``(I + L)^-1`` via exact 6-step recursive block inversion on Cube.
        """
        bh = tl.program_id(0).to(tl.int32)
        c = tl.program_id(1).to(tl.int32)

        b = bh // HV
        hv = bh % HV
        hq = hv // GROUP_SIZE
        qbh = b * HQ + hq

        s_i64 = S.to(tl.int64)
        q_base = qbh.to(tl.int64) * s_i64 * 128
        v_base = bh.to(tl.int64) * s_i64 * 128
        g_base = bh.to(tl.int64) * s_i64
        qkd_base = (bh.to(tl.int64) * NUM_CHUNKS.to(tl.int64) + c.to(tl.int64)) * 4096

        offs_r = tl.arange(0, 64).to(tl.int32)
        offs_c = tl.arange(0, 64).to(tl.int32)
        offs_t = c * 64 + offs_r
        mask_t = offs_t < S
        offs_t_i64 = offs_t.to(tl.int64)

        # 1) Chunk-local gate cumsum G and beta.
        g_val = tl.load(g_in_ptr + g_base + offs_t_i64, mask=mask_t, other=0.0).to(tl.float32)
        beta_val = tl.load(beta_in_ptr + g_base + offs_t_i64, mask=mask_t, other=0.0).to(tl.float32)
        G = tl.cumsum(g_val, axis=0)
        tl.store(G_out_ptr + g_base + offs_t_i64, G, mask=mask_t)

        diff_g = G[:, None] - G[None, :]
        mask_le = offs_r[:, None] >= offs_c[None, :]
        mask_gt = offs_r[:, None] > offs_c[None, :]

        # 2) Load K and Q in two 64-col halves to keep UB compact.
        offs_d_lo = tl.arange(0, 64).to(tl.int64)
        offs_d_hi = offs_d_lo + 64
        row_off_128 = offs_t_i64[:, None] * 128
        mask_row = mask_t[:, None]

        k_lo = tl.load(K_ptr + q_base + row_off_128 + offs_d_lo[None, :], mask=mask_row, other=0.0)
        k_hi = tl.load(K_ptr + q_base + row_off_128 + offs_d_hi[None, :], mask=mask_row, other=0.0)
        q_lo = tl.load(Q_ptr + q_base + row_off_128 + offs_d_lo[None, :], mask=mask_row, other=0.0)
        q_hi = tl.load(Q_ptr + q_base + row_off_128 + offs_d_hi[None, :], mask=mask_row, other=0.0)

        # 3) Local causal attention weights QKD = tril(Q @ K^T * exp(G_i - G_j)) * scale.
        qkt = tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))
        decay_le = tl.where(mask_le, tl.exp(tl.where(mask_le, diff_g, 0.0)), 0.0)
        qkd = (qkt * decay_le * scale).to(tl.bfloat16)
        qkd_offs = offs_r.to(tl.int64)[:, None] * 64 + offs_c.to(tl.int64)[None, :]
        tl.store(QKD_out_ptr + qkd_base + qkd_offs, qkd)

        # 4) Strictly lower-triangular L = tril_strict(K @ K^T * beta_i * exp(G_i - G_j)).
        kkt = tl.dot(k_lo, tl.trans(k_lo)) + tl.dot(k_hi, tl.trans(k_hi))
        decay_gt = tl.where(mask_gt, tl.exp(tl.where(mask_gt, diff_g, 0.0)), 0.0)
        L = tl.where(mask_gt, kkt * beta_val[:, None] * decay_gt, 0.0)

        # 5) Exact 6-step recursive block inversion A = (I + L)^-1 in FP32.
        #    Every step doubles the inverted diagonal block size (1->2->4->8->16->32->64)
        #    using exact Schur complement: A_{21} = -A_{22} @ L_{21} @ A_{11}.
        A = tl.where(offs_r[:, None] == offs_c[None, :], 1.0, 0.0)
        mask_b1 = (offs_r[:, None] == offs_c[None, :] + 1) & ((offs_c[None, :] & 1) == 0)
        A = tl.where(mask_b1, -L, A)

        # Reuse the inverse workspace across levels. Full unrolling exceeds
        # the 192 KiB UB budget on Ascend910B3 with Triton-Ascend 3.6.0.post2.
        for shift in tl.range(1, 6, loop_unroll_factor=1):
            r_blk = offs_r[:, None] >> shift
            c_blk = offs_c[None, :] >> shift
            mask_off = (r_blk == c_blk + 1) & ((c_blk & 1) == 0)
            M21 = tl.where(mask_off, L, 0.0)
            tmp = tl.dot(A, M21, input_precision="ieee")
            A = A - tl.dot(tmp, A, input_precision="ieee")

        A_bf16 = A.to(tl.bfloat16)

        # 6) Compute W = A @ (K * (beta * exp(G))[:, None]) in two 64-col halves.
        w_scale = beta_val * tl.exp(G)
        k_lo_s = (k_lo.to(tl.float32) * w_scale[:, None]).to(tl.bfloat16)
        w_lo = tl.dot(A_bf16, k_lo_s).to(tl.bfloat16)
        tl.store(W_out_ptr + v_base + row_off_128 + offs_d_lo[None, :], w_lo, mask=mask_row)

        k_hi_s = (k_hi.to(tl.float32) * w_scale[:, None]).to(tl.bfloat16)
        w_hi = tl.dot(A_bf16, k_hi_s).to(tl.bfloat16)
        tl.store(W_out_ptr + v_base + row_off_128 + offs_d_hi[None, :], w_hi, mask=mask_row)

        # 7) Compute U = A @ (V * beta[:, None]) in two 64-col halves.
        v_lo = tl.load(V_ptr + v_base + row_off_128 + offs_d_lo[None, :], mask=mask_row, other=0.0)
        u_lo = tl.dot(A_bf16, (v_lo.to(tl.float32) * beta_val[:, None]).to(tl.bfloat16)).to(tl.bfloat16)
        tl.store(U_out_ptr + v_base + row_off_128 + offs_d_lo[None, :], u_lo, mask=mask_row)

        v_hi = tl.load(V_ptr + v_base + row_off_128 + offs_d_hi[None, :], mask=mask_row, other=0.0)
        u_hi = tl.dot(A_bf16, (v_hi.to(tl.float32) * beta_val[:, None]).to(tl.bfloat16)).to(tl.bfloat16)
        tl.store(U_out_ptr + v_base + row_off_128 + offs_d_hi[None, :], u_hi, mask=mask_row)

    @triton.jit(do_not_specialize=["S", "NUM_CHUNKS", "scale"])
    def _state_output_a2_kernel(
        Q_ptr,
        K_ptr,
        G_ptr,
        W_ptr,
        U_ptr,
        QKD_ptr,
        H0_ptr,
        OUT_ptr,
        HT_ptr,
        S,
        NUM_CHUNKS,
        scale,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
    ):
        """Stage 2: Fused chunk-64 state recurrence and output projection.

        Grid: ``(B * HV,)``.
        Keeps the recurrent state ``H[128, 128]`` FP32 resident in UB as two
        ``[128, 64]`` halves (64 KB total, matching A2's 192 KB UB budget) and
        eliminates all GM traffic for intermediate per-chunk ``H`` and ``v_new``.
        """
        bh = tl.program_id(0).to(tl.int32)
        b = bh // HV
        hv = bh % HV
        hq = hv // GROUP_SIZE
        qbh = b * HQ + hq

        s_i64 = S.to(tl.int64)
        q_base = qbh.to(tl.int64) * s_i64 * 128
        v_base = bh.to(tl.int64) * s_i64 * 128
        g_base = bh.to(tl.int64) * s_i64
        qkd_head_base = bh.to(tl.int64) * NUM_CHUNKS.to(tl.int64) * 4096
        h_base = bh.to(tl.int64) * 128 * 128

        offs_k = tl.arange(0, 128).to(tl.int64)
        offs_v1 = tl.arange(0, 64).to(tl.int64)
        offs_v2 = offs_v1 + 64
        offs_64 = tl.arange(0, 64).to(tl.int32)
        offs_64_i64 = offs_64.to(tl.int64)
        qkd_offs = offs_64_i64[:, None] * 64 + offs_64_i64[None, :]

        # Resident FP32 state H [128, 128] split across two V-halves [128, 64].
        if USE_INITIAL_STATE:
            b_h1 = tl.load(H0_ptr + h_base + offs_k[:, None] * 128 + offs_v1[None, :]).to(tl.float32)
            b_h2 = tl.load(H0_ptr + h_base + offs_k[:, None] * 128 + offs_v2[None, :]).to(tl.float32)
        else:
            b_h1 = tl.zeros([128, 64], dtype=tl.float32)
            b_h2 = tl.zeros([128, 64], dtype=tl.float32)

        for c in range(NUM_CHUNKS):
            t_start = c * 64
            offs_t = t_start + offs_64
            mask_t = offs_t < S
            offs_t_i64 = offs_t.to(tl.int64)
            row_off_128 = offs_t_i64[:, None] * 128
            mask_row = mask_t[:, None]

            b_g = tl.load(G_ptr + g_base + offs_t_i64, mask=mask_t, other=0.0).to(tl.float32)
            last_idx = tl.minimum(t_start + 64, S) - 1
            g_last = tl.load(G_ptr + g_base + last_idx.to(tl.int64)).to(tl.float32)

            decay_last = tl.exp(g_last)
            decay_k = tl.where(mask_t, tl.exp(g_last - b_g), 0.0)
            decay_q = tl.where(mask_t, tl.exp(b_g) * scale, 0.0)

            b_w = tl.load(W_ptr + v_base + row_off_128 + offs_k[None, :], mask=mask_row, other=0.0)
            b_q = tl.load(Q_ptr + q_base + row_off_128 + offs_k[None, :], mask=mask_row, other=0.0)
            b_q_scaled = (b_q.to(tl.float32) * decay_q[:, None]).to(tl.bfloat16)
            b_k_t = tl.load(
                K_ptr + q_base + offs_t_i64[None, :] * 128 + offs_k[:, None],
                mask=mask_t[None, :],
                other=0.0,
            )
            b_qkd = tl.load(QKD_ptr + qkd_head_base + c.to(tl.int64) * 4096 + qkd_offs)

            # V-half 1: cols [0, 64)
            b_h1_bf16 = b_h1.to(tl.bfloat16)
            b_u1 = tl.load(U_ptr + v_base + row_off_128 + offs_v1[None, :], mask=mask_row, other=0.0)
            b_vnew1 = b_u1.to(tl.float32) - tl.dot(b_w, b_h1_bf16)
            b_out1 = tl.dot(b_q_scaled, b_h1_bf16) + tl.dot(b_qkd, b_vnew1.to(tl.bfloat16))
            tl.store(OUT_ptr + v_base + row_off_128 + offs_v1[None, :], b_out1.to(tl.bfloat16), mask=mask_row)
            b_h1 = b_h1 * decay_last + tl.dot(b_k_t, (b_vnew1 * decay_k[:, None]).to(tl.bfloat16))

            # V-half 2: cols [64, 128)
            b_h2_bf16 = b_h2.to(tl.bfloat16)
            b_u2 = tl.load(U_ptr + v_base + row_off_128 + offs_v2[None, :], mask=mask_row, other=0.0)
            b_vnew2 = b_u2.to(tl.float32) - tl.dot(b_w, b_h2_bf16)
            b_out2 = tl.dot(b_q_scaled, b_h2_bf16) + tl.dot(b_qkd, b_vnew2.to(tl.bfloat16))
            tl.store(OUT_ptr + v_base + row_off_128 + offs_v2[None, :], b_out2.to(tl.bfloat16), mask=mask_row)
            b_h2 = b_h2 * decay_last + tl.dot(b_k_t, (b_vnew2 * decay_k[:, None]).to(tl.bfloat16))

        if STORE_FINAL_STATE:
            tl.store(HT_ptr + h_base + offs_k[:, None] * 128 + offs_v1[None, :], b_h1)
            tl.store(HT_ptr + h_base + offs_k[:, None] * 128 + offs_v2[None, :], b_h2)


def tla_gdn_forward(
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the A2-compatible 2-stage Triton-Ascend chunk-64 GDN forward pass.

    Args:
        q: ``[B, HQ, S, 128]`` BF16, contiguous.
        k: ``[B, HQ, S, 128]`` BF16, contiguous.
        v: ``[B, HV, S, 128]`` BF16, contiguous (``HV % HQ == 0``).
        g: ``[B, HV, S]`` FP32 log-decay gate, contiguous.
        beta: ``[B, HV, S]`` FP32 update rate, contiguous.
        initial_state: Optional ``[B, HV, 128, 128]`` FP32 K-first state.
        scale: Query scale; defaults to ``128**-0.5``.
        output_final_state: If True, returns FP32 K-first final state
            ``[B, HV, 128, 128]``.
        cube_cores: Unused on standard Triton-Ascend (kept for API parity).
    """
    del cube_cores
    if not HAS_TRITON:
        raise RuntimeError("Triton-Ascend is not available in this environment.")

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D BNSD q/k/v tensors, got {q.shape}, {k.shape}, {v.shape}")
    if q.shape != k.shape:
        raise ValueError(f"q and k must share the same shape, got {q.shape} vs {k.shape}")

    batch, q_heads, seq_len, head_dim = q.shape
    v_batch, kv_heads, v_seq_len, v_dim = v.shape
    if (v_batch, v_seq_len, head_dim, v_dim) != (batch, seq_len, _HEAD_DIM, _HEAD_DIM):
        raise ValueError(f"Incompatible shapes for chunk-64 GDN (D=128): q={q.shape}, v={v.shape}")
    if kv_heads % q_heads != 0:
        raise ValueError(f"HV ({kv_heads}) must be divisible by HQ ({q_heads})")
    if g.shape != (batch, kv_heads, seq_len) or beta.shape != (batch, kv_heads, seq_len):
        raise ValueError(f"g/beta shape mismatch: g={g.shape}, beta={beta.shape}, expected {(batch, kv_heads, seq_len)}")

    group_size = kv_heads // q_heads
    scale_val = float(_HEAD_DIM**-0.5 if scale is None else scale)

    if seq_len == 0:
        out_empty = torch.empty_like(v)
        if not output_final_state:
            return out_empty, None
        if initial_state is not None:
            return out_empty, initial_state.to(torch.float32).contiguous().clone()
        return out_empty, torch.zeros((batch, kv_heads, _HEAD_DIM, _HEAD_DIM), dtype=torch.float32, device=v.device)

    q_c = q.to(torch.bfloat16).contiguous()
    k_c = k.to(torch.bfloat16).contiguous()
    v_c = v.to(torch.bfloat16).contiguous()
    g_c = g.to(torch.float32).contiguous()
    beta_c = beta.to(torch.float32).contiguous()

    use_initial_state = initial_state is not None
    if use_initial_state:
        h0_c = initial_state.to(torch.float32).contiguous()
        if h0_c.shape != (batch, kv_heads, _HEAD_DIM, _HEAD_DIM):
            raise ValueError(f"initial_state shape mismatch: {h0_c.shape} vs {(batch, kv_heads, _HEAD_DIM, _HEAD_DIM)}")
    else:
        # Dummy non-null pointer (never dereferenced when USE_INITIAL_STATE=False).
        h0_c = g_c

    num_chunks = (seq_len + _CHUNK_SIZE - 1) // _CHUNK_SIZE
    device = v_c.device

    g_cumsum = torch.empty((batch, kv_heads, seq_len), dtype=torch.float32, device=device)
    w_buf = torch.empty((batch, kv_heads, seq_len, _HEAD_DIM), dtype=torch.bfloat16, device=device)
    u_buf = torch.empty((batch, kv_heads, seq_len, _HEAD_DIM), dtype=torch.bfloat16, device=device)
    qkd_buf = torch.empty(
        (batch, kv_heads, num_chunks, _CHUNK_SIZE, _CHUNK_SIZE),
        dtype=torch.bfloat16,
        device=device,
    )
    out = torch.empty((batch, kv_heads, seq_len, _HEAD_DIM), dtype=torch.bfloat16, device=device)
    if output_final_state:
        final_state = torch.empty((batch, kv_heads, _HEAD_DIM, _HEAD_DIM), dtype=torch.float32, device=device)
        ht_arg = final_state
    else:
        final_state = None
        ht_arg = g_c

    _prepare_wy_chunk64_kernel[(batch * kv_heads, num_chunks)](
        q_c,
        k_c,
        v_c,
        g_c,
        beta_c,
        g_cumsum,
        w_buf,
        u_buf,
        qkd_buf,
        seq_len,
        num_chunks,
        scale_val,
        HQ=q_heads,
        HV=kv_heads,
        GROUP_SIZE=group_size,
    )

    _state_output_a2_kernel[(batch * kv_heads,)](
        q_c,
        k_c,
        g_cumsum,
        w_buf,
        u_buf,
        qkd_buf,
        h0_c,
        out,
        ht_arg,
        seq_len,
        num_chunks,
        scale_val,
        HQ=q_heads,
        HV=kv_heads,
        GROUP_SIZE=group_size,
        USE_INITIAL_STATE=use_initial_state,
        STORE_FINAL_STATE=output_final_state,
    )

    return out, final_state


def _apply_qk_l2norm(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize Q or K along the last dimension using FLA Triton kernel on NPU."""
    if x.device.type == "npu":
        try:
            from vllm_ascend.ops.triton.fla.l2norm import l2norm_fwd

            return l2norm_fwd(x)
        except Exception:
            pass
    return F.normalize(x.to(torch.float32), p=2, dim=-1, eps=1e-6).to(x.dtype)


def _normalize_cu_seqlens(cu_seqlens: Sequence[int] | torch.Tensor | None, total_tokens: int) -> list[int]:
    if cu_seqlens is None:
        return [0, total_tokens]
    if isinstance(cu_seqlens, torch.Tensor):
        return [int(x) for x in cu_seqlens.detach().cpu().tolist()]
    return [int(x) for x in cu_seqlens]


def tla_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    cu_seqlens: Sequence[int] | torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
    state_v_first: bool = True,
    head_first: bool = False,
    g_head_major: bool = False,
    cube_cores: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """High-level vllm-ascend entry point for the A2 Triton-Ascend GDN prefill kernel.

    Accepts either BSND ``[1, T, H, D]`` (``head_first=False``) or BNSD
    ``[1, H, T, D]`` (``head_first=True``) tensors, optional head-major ``g``/
    ``beta`` (``[1, HV, T]`` when ``g_head_major=True``), ``cu_seqlens`` varlen
    boundaries, and optional V-first ``[N, HV, V, K]`` initial states.

    Returns:
        ``(out, final_state)`` where ``out`` has shape ``[1, T, HV, D]`` (BSND)
        and ``final_state`` (if ``output_final_state=True``) has shape
        ``[N, HV, V, K]`` when ``state_v_first=True`` else ``[N, HV, K, V]``.
    """
    if head_first:
        q_bnsd = q.contiguous()
        k_bnsd = k.contiguous()
        v_bnsd = v.contiguous()
    else:
        q_bnsd = q.transpose(1, 2).contiguous()
        k_bnsd = k.transpose(1, 2).contiguous()
        v_bnsd = v.transpose(1, 2).contiguous()

    if g_head_major:
        g_bhs = g.contiguous()
        beta_bhs = beta.contiguous()
    else:
        g_bhs = g.transpose(1, 2).contiguous()
        beta_bhs = beta.transpose(1, 2).contiguous()

    if use_qk_l2norm:
        q_bnsd = _apply_qk_l2norm(q_bnsd)
        k_bnsd = _apply_qk_l2norm(k_bnsd)

    batch, q_heads, total_tokens, head_dim = q_bnsd.shape
    kv_heads = v_bnsd.shape[1]
    cu_list = _normalize_cu_seqlens(cu_seqlens, total_tokens)
    num_seqs = len(cu_list) - 1

    if num_seqs <= 0:
        out_empty = torch.empty((1, 0, kv_heads, head_dim), dtype=v_bnsd.dtype, device=v_bnsd.device)
        if not output_final_state:
            return out_empty, None
        empty_state = torch.empty((0, kv_heads, head_dim, head_dim), dtype=torch.float32, device=v_bnsd.device)
        return out_empty, empty_state

    # Convert optional initial_state to kernel's internal K-first [N, HV, K, V].
    init_k_first: torch.Tensor | None = None
    if initial_state is not None:
        if state_v_first:
            init_k_first = initial_state.transpose(-1, -2).to(torch.float32).contiguous()
        else:
            init_k_first = initial_state.to(torch.float32).contiguous()

    # Fast path: single sequence (no padding needed — kernel natively handles any S).
    if num_seqs == 1 and batch == 1 and cu_list[0] == 0 and cu_list[1] == total_tokens:
        out_bnsd, final_k_first = tla_gdn_forward(
            q_bnsd,
            k_bnsd,
            v_bnsd,
            g_bhs,
            beta_bhs,
            initial_state=init_k_first,
            scale=scale,
            output_final_state=output_final_state,
            cube_cores=cube_cores,
        )
        out_bsnd = out_bnsd.transpose(1, 2).contiguous()
        if not output_final_state or final_k_first is None:
            return out_bsnd, None
        final_out = final_k_first.transpose(-1, -2).contiguous() if state_v_first else final_k_first
        return out_bsnd, final_out

    # Multi-sequence varlen path: bucket active sequences by ceil(L / 64).
    out_bnsd_full = torch.empty((1, kv_heads, total_tokens, head_dim), dtype=torch.bfloat16, device=v_bnsd.device)
    if output_final_state:
        if init_k_first is not None:
            final_k_full = init_k_first.clone()
        else:
            final_k_full = torch.zeros(
                (num_seqs, kv_heads, head_dim, head_dim), dtype=torch.float32, device=v_bnsd.device
            )
    else:
        final_k_full = None

    buckets: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for seq_idx in range(num_seqs):
        start, end = cu_list[seq_idx], cu_list[seq_idx + 1]
        seg_len = end - start
        if seg_len <= 0:
            continue
        padded_len = _padded_seq_len(seg_len)
        buckets[padded_len].append((seq_idx, start, end))

    for padded_len, segs in buckets.items():
        bs = len(segs)
        q_blk = torch.zeros((bs, q_heads, padded_len, head_dim), dtype=torch.bfloat16, device=v_bnsd.device)
        k_blk = torch.zeros((bs, q_heads, padded_len, head_dim), dtype=torch.bfloat16, device=v_bnsd.device)
        v_blk = torch.zeros((bs, kv_heads, padded_len, head_dim), dtype=torch.bfloat16, device=v_bnsd.device)
        g_blk = torch.zeros((bs, kv_heads, padded_len), dtype=torch.float32, device=v_bnsd.device)
        b_blk = torch.zeros((bs, kv_heads, padded_len), dtype=torch.float32, device=v_bnsd.device)
        h0_blk: torch.Tensor | None = None
        if init_k_first is not None:
            h0_blk = torch.empty((bs, kv_heads, head_dim, head_dim), dtype=torch.float32, device=v_bnsd.device)

        for local_i, (seq_idx, start, end) in enumerate(segs):
            seg_len = end - start
            q_blk[local_i, :, :seg_len, :] = q_bnsd[0, :, start:end, :]
            k_blk[local_i, :, :seg_len, :] = k_bnsd[0, :, start:end, :]
            v_blk[local_i, :, :seg_len, :] = v_bnsd[0, :, start:end, :]
            g_blk[local_i, :, :seg_len] = g_bhs[0, :, start:end]
            b_blk[local_i, :, :seg_len] = beta_bhs[0, :, start:end]
            if h0_blk is not None and init_k_first is not None:
                h0_blk[local_i] = init_k_first[seq_idx]

        out_blk, state_blk = tla_gdn_forward(
            q_blk,
            k_blk,
            v_blk,
            g_blk,
            b_blk,
            initial_state=h0_blk,
            scale=scale,
            output_final_state=output_final_state,
            cube_cores=cube_cores,
        )

        for local_i, (seq_idx, start, end) in enumerate(segs):
            seg_len = end - start
            out_bnsd_full[0, :, start:end, :] = out_blk[local_i, :, :seg_len, :]
            if output_final_state and final_k_full is not None and state_blk is not None:
                final_k_full[seq_idx] = state_blk[local_i]

    out_bsnd = out_bnsd_full.transpose(1, 2).contiguous()
    if not output_final_state or final_k_full is None:
        return out_bsnd, None
    final_out = final_k_full.transpose(-1, -2).contiguous() if state_v_first else final_k_full
    return out_bsnd, final_out
