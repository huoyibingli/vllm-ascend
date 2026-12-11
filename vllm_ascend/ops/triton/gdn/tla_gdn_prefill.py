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

"""Gated Delta Net (GDN) chunkwise prefill kernels implemented with Triton TLA.

Extends the core chunk-64 TLA WY-formulation kernels with full inference
capabilities required by vLLM-Ascend:
- Shared GQA K heads (`Q` and `K` both use `HQ` heads, `V`/`g`/`beta` use `HV`
  heads with `HV % HQ == 0`), avoiding K head expansion copies.
- Non-zero ``initial_state`` support for chunked prefill and prefix-cache hits.
- Variable-length packed batches (``cu_seqlens``), arbitrary sequence lengths
  (non-64-aligned tails zero-padded mathematically without altering state or
  outputs), and odd chunk-count handling.
- Optional Q/K L2 normalization and V-first/K-first recurrent state layout
  adaptation.
- Dynamic AICore (Cube core) scheduling without hardcoding a single SoC's core
  count, and runtime runtime-int loop bounds so one compilation covers all
  sequence lengths.
"""

from collections import defaultdict
import os
from typing import Sequence

import torch
import torch.nn.functional as F

try:
    import triton
    from triton import language as tl
    from triton.language.extra import tla as t

    # Some TLA wheels expose standard Triton constructs only through tl.
    for _name in ("constexpr", "program_id", "range", "static_range"):
        if not hasattr(t, _name):
            setattr(t, _name, getattr(tl, _name))
    HAS_TLA = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    t = None  # type: ignore[assignment]
    HAS_TLA = False

try:
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd as _fla_l2norm_fwd
except ImportError:
    _fla_l2norm_fwd = None

_CHUNK_SIZE = 64
_HEAD_DIM = 128
_DEFAULT_CUBE_CORES = 24


def is_tla_gdn_available() -> bool:
    """Return whether the Triton TLA runtime required by this kernel is importable."""
    return HAS_TLA


def get_tla_cube_cores(default: int = _DEFAULT_CUBE_CORES) -> int:
    """Resolve the number of AICores (Cube cores) for TLA grid sizing."""
    override = os.environ.get("VLLM_ASCEND_TLA_GDN_CUBE_CORES")
    if override is not None and override.strip():
        cores = int(override.strip())
        if cores > 0:
            return cores
    try:
        from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

        init_device_properties_triton()
        cores = int(get_aicore_num())
        if cores > 0:
            return cores
    except Exception:
        pass
    return default


def _apply_qk_l2norm(x: torch.Tensor) -> torch.Tensor:
    """Apply last-dim L2 normalization to Q or K."""
    if _fla_l2norm_fwd is not None and x.device.type != "cpu":
        return _fla_l2norm_fwd(x.contiguous())
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)


if HAS_TLA:

    @t.jit
    def _prepare_all(
        Q,
        K,
        G,
        Beta,
        A,
        GC,
        QKD,
        W,
        S,
        HQ: t.constexpr,
        HV: t.constexpr,
        TOTAL,
        CORES,
        STORE_A: t.constexpr,
    ):
        g = t.alloc((64,), t.float32)
        beta = t.alloc((64,), t.float32)
        gc = t.alloc((64,), t.float32)
        k_weights = t.alloc((64,), t.float32)
        kk = t.alloc((64, 64), t.float32)
        coefficients = t.alloc((64, 72), t.float32)
        qk = t.alloc((64, 64), t.float32)
        inv = t.alloc((64, 64), t.float32)
        invb = t.alloc((64, 64), t.bfloat16)
        qkb = t.alloc((64, 64), t.bfloat16)
        k = t.alloc((64, 128), t.bfloat16)
        al = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
        kbl = t.alloc((16, 4, 16, 16), t.bfloat16, space="l1")
        ac = t.alloc((8, 4, 16, 16), t.float32, space="l0c")
        af = t.reshape(al, (8, 1024))
        kbf = t.reshape(kbl, (16, 1024))

        ap = t.alloc((4, 65 * 16), t.bfloat16)
        kp = t.alloc((8, 65 * 16), t.bfloat16)
        dotk = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
        dotqk = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
        dotacc = t.alloc((4, 4, 16, 16), t.float32, space="l0c")
        # Flags 2 and 3 protect the raw KKT/QKT buffers. Flags 0 and 1
        # protect the packed L1 operands of the W product.
        # Schedule chunk-major across heads. Q and K both have HQ heads and
        # are shared across contiguous groups of (HV // HQ) V heads.
        num_chunks = S // 64
        heads = TOTAL // num_chunks
        group_size: t.constexpr = HV // HQ
        first_pair = t.program_id(0)
        with t.scope.cube():
            t.sync.barrier(t.sync.PIPE.ALL)
            for half in t.static_range(2):
                djob_index = first_pair * 2 + half
                djob = (djob_index % heads) * num_chunks + djob_index // heads
                dbh = djob // num_chunks
                dchunk = djob % num_chunks
                dqh = (dbh // HV) * HQ + (dbh % HV) // group_size
                if half == 0 or (dbh % HV) % group_size == 0:
                    t.load_gm_to_l1(t.view(K + dqh * S * 128 + dchunk * 8192, (64, 128)), dotk)
                    t.load_gm_to_l1(t.view(Q + dqh * S * 128 + dchunk * 8192, (64, 128)), dotqk)
                t.sync.barrier(t.sync.PIPE.ALL)
                t.cube.mmad(dotk, dotk, dotacc, transpose_b=True, clear_accum=True)
                t.sync.barrier(t.sync.PIPE.ALL)
                t.copy_l0c_to_ub(
                    dotacc,
                    kk,
                    t.FixpipeL0C2UBParams(
                        dma_mode=t.FixpipeDMAMode.NZ2ND,
                        sub_block_idx=(
                            t.FixpipeSubBlock.SUB_BLOCK_0 if half == 0 else t.FixpipeSubBlock.SUB_BLOCK_1
                        ),
                    ),
                )
                t.sync.barrier(t.sync.PIPE.ALL)
                t.cube.mmad(dotqk, dotk, dotacc, transpose_b=True, clear_accum=True)
                t.sync.barrier(t.sync.PIPE.ALL)
                t.copy_l0c_to_ub(
                    dotacc,
                    qk,
                    t.FixpipeL0C2UBParams(
                        dma_mode=t.FixpipeDMAMode.NZ2ND,
                        sub_block_idx=(
                            t.FixpipeSubBlock.SUB_BLOCK_0 if half == 0 else t.FixpipeSubBlock.SUB_BLOCK_1
                        ),
                    ),
                )
                t.sync.barrier(t.sync.PIPE.ALL)
            t.sync.block_set_flag(t.sync.MODE.BLOCK, t.sync.PIPE.F, 2)
        for pair in t.range(first_pair, TOTAL // 2, CORES):
            with t.scope.vector():
                t.sync.barrier(t.sync.PIPE.ALL)
                sub = t.sub_block_id()
                job_index = pair * 2 + sub
                job = (job_index % heads) * num_chunks + job_index // heads
                bh = job // num_chunks
                chunk = job % num_chunks
                qh = (bh // HV) * HQ + (bh % HV) // group_size
                off = job * 64
                t.load_gm_to_ub(t.view(G + off, (64,)), g)
                t.load_gm_to_ub(t.view(Beta + off, (64,)), beta)
                t.load_gm_to_ub(t.view(K + qh * S * 128 + chunk * 8192, (64, 128)), k)
                t.sync.barrier(t.sync.PIPE.ALL)
                t.sync.block_wait_flag(t.sync.MODE.BLOCK, t.sync.PIPE.S, 2)
                with t.scope.simd():
                    accum = t.simd.vdup(0.0, t.float32)
                    for i in t.range(64):
                        accum = t.simd.vadd(accum, t.simd.vlds(g[i], dist="BRC_B32"))
                        t.simd.vsts(gc[i], accum, dist="ONEPT_B32")
                    t.simd.membar("VST_VLD")
                    allg = t.simd.vlds(gc[0])
                    idx = t.simd.vci(0)
                    zero = t.simd.vdup(0.0, t.float32)
                    for i in t.range(64):
                        gi = t.simd.vlds(gc[i], dist="BRC_B32")
                        bi = t.simd.vlds(beta[i], dist="BRC_B32")
                        decay = t.simd.vexp(t.simd.vsub(gi, allg))
                        neg = t.simd.vneg(t.simd.vmul(t.simd.vmul(t.simd.vlds(kk[i, 0]), bi), decay))
                        row = t.simd.vsel(t.simd.vcmps(idx, i, op=t.simd.CMP.LT), neg, zero)
                        # Save raw -L separately: the inverse uses FP32 row substitution.
                        t.simd.vsts(coefficients[i, 0], row)
                        qrow = t.simd.vmul(t.simd.vlds(qk[i, 0]), decay)
                        qrow = t.simd.vsel(t.simd.vcmps(idx, i, op=t.simd.CMP.LE), qrow, zero)
                        cast = t.simd.vcvt(qrow, t.bfloat16, round=t.simd.ROUND.A)
                        t.simd.vsts(qkb[i, 0], cast, dist="PK_B32")
                    t.simd.membar("VST_VLD")
                t.sync.barrier(t.sync.PIPE.ALL)
                # The dot buffers can now be reused on the Cube. The inverse reads coefficients.
                t.sync.block_set_flag(t.sync.MODE.BLOCK, t.sync.PIPE.MTE3, 3)
                with t.scope.simd():
                    allg = t.simd.vlds(gc[0])
                    idx = t.simd.vci(0)
                    zero = t.simd.vdup(0.0, t.float32)
                    one = t.simd.vdup(1.0, t.float32)
                    for block in t.range(64 // 4):
                        r0 = zero
                        r1 = zero
                        r2 = zero
                        r3 = zero
                        for j in t.range(block * 4):
                            prev = t.simd.vlds(inv[j, 0])
                            factor = t.simd.vlds(coefficients[block * 4 + 0, j], dist="BRC_B32")
                            r0 = t.simd.vmula(r0, factor, prev)
                            factor = t.simd.vlds(coefficients[block * 4 + 1, j], dist="BRC_B32")
                            r1 = t.simd.vmula(r1, factor, prev)
                            factor = t.simd.vlds(coefficients[block * 4 + 2, j], dist="BRC_B32")
                            r2 = t.simd.vmula(r2, factor, prev)
                            factor = t.simd.vlds(coefficients[block * 4 + 3, j], dist="BRC_B32")
                            r3 = t.simd.vmula(r3, factor, prev)
                        r0 = t.simd.vadd(r0, t.simd.vsel(t.simd.vcmps(idx, block * 4 + 0, op=t.simd.CMP.EQ), one, zero))
                        factor = t.simd.vlds(coefficients[block * 4 + 1, block * 4 + 0], dist="BRC_B32")
                        r1 = t.simd.vmula(r1, factor, r0)
                        r1 = t.simd.vadd(r1, t.simd.vsel(t.simd.vcmps(idx, block * 4 + 1, op=t.simd.CMP.EQ), one, zero))
                        factor = t.simd.vlds(coefficients[block * 4 + 2, block * 4 + 0], dist="BRC_B32")
                        r2 = t.simd.vmula(r2, factor, r0)
                        factor = t.simd.vlds(coefficients[block * 4 + 2, block * 4 + 1], dist="BRC_B32")
                        r2 = t.simd.vmula(r2, factor, r1)
                        r2 = t.simd.vadd(r2, t.simd.vsel(t.simd.vcmps(idx, block * 4 + 2, op=t.simd.CMP.EQ), one, zero))
                        factor = t.simd.vlds(coefficients[block * 4 + 3, block * 4 + 0], dist="BRC_B32")
                        r3 = t.simd.vmula(r3, factor, r0)
                        factor = t.simd.vlds(coefficients[block * 4 + 3, block * 4 + 1], dist="BRC_B32")
                        r3 = t.simd.vmula(r3, factor, r1)
                        factor = t.simd.vlds(coefficients[block * 4 + 3, block * 4 + 2], dist="BRC_B32")
                        r3 = t.simd.vmula(r3, factor, r2)
                        r3 = t.simd.vadd(r3, t.simd.vsel(t.simd.vcmps(idx, block * 4 + 3, op=t.simd.CMP.EQ), one, zero))
                        t.simd.vsts(inv[block * 4 + 0, 0], r0)
                        t.simd.vsts(invb[block * 4 + 0, 0], t.simd.vcvt(r0, t.bfloat16, round=t.simd.ROUND.A), dist="PK_B32")
                        t.simd.vsts(inv[block * 4 + 1, 0], r1)
                        t.simd.vsts(invb[block * 4 + 1, 0], t.simd.vcvt(r1, t.bfloat16, round=t.simd.ROUND.A), dist="PK_B32")
                        t.simd.vsts(inv[block * 4 + 2, 0], r2)
                        t.simd.vsts(invb[block * 4 + 2, 0], t.simd.vcvt(r2, t.bfloat16, round=t.simd.ROUND.A), dist="PK_B32")
                        t.simd.vsts(inv[block * 4 + 3, 0], r3)
                        t.simd.vsts(invb[block * 4 + 3, 0], t.simd.vcvt(r3, t.bfloat16, round=t.simd.ROUND.A), dist="PK_B32")
                        t.simd.membar("VST_VLD")
                    beta_vec = t.simd.vlds(beta[0])
                    key_weights = t.simd.vmul(beta_vec, t.simd.vexp(allg))
                    t.simd.vsts(k_weights[0], key_weights)
                    t.simd.membar("VST_VLD")
                    for i in t.range(64):
                        kw = t.simd.vlds(k_weights[i], dist="BRC_B32")
                        k0 = t.simd.vextf(t.simd.vlds(k[i, 0], dist="UNPK_B16"), t.float32)
                        k1 = t.simd.vextf(t.simd.vlds(k[i, 64], dist="UNPK_B16"), t.float32)
                        packed_1, unused_1 = t.simd.vdintlv(
                            t.simd.vcvt(t.simd.vmul(k0, kw), t.bfloat16, round=t.simd.ROUND.A),
                            t.simd.vcvt(t.simd.vmul(k1, kw), t.bfloat16, round=t.simd.ROUND.A),
                        )
                        t.simd.vsstb(packed_1, kp[0, i * 16], 65 * 16)
                t.sync.barrier(t.sync.PIPE.ALL)
                if STORE_A:
                    t.store_ub_to_gm(invb, t.view(A + job * 4096, (64, 64)))
                t.store_ub_to_gm(qkb, t.view(QKD + job * 4096, (64, 64)))
                t.sync.barrier(t.sync.PIPE.ALL)
                t.store_ub_to_gm(gc, t.view(GC + off, (64,)))
                t.sync.barrier(t.sync.PIPE.ALL)
                with t.scope.simd():
                    for r in t.range(64):
                        av_sparse = t.simd.vlds(invb[r, 0], dist="UNPK_B16")
                        av, av_unused = t.simd.vdintlv(av_sparse, t.simd.vdup(0.0, t.bfloat16))
                        t.simd.vsstb(av, ap[0, r * 16], 65 * 16, mask=t.simd.pset(16, t.simd.PAT.VL64))
                t.sync.barrier(t.sync.PIPE.ALL)
                if pair != first_pair:
                    t.sync.block_wait_flag(t.sync.MODE.BLOCK, t.sync.PIPE.S, 1)
                t.copy_ub_to_l1(
                    t.subview(ap, offsets=(0, 0), sizes=(4, 1024)),
                    t.subview(af, offsets=(sub * 4, 0), sizes=(4, 1024)),
                )
                t.copy_ub_to_l1(
                    t.subview(kp, offsets=(0, 0), sizes=(8, 1024)),
                    t.subview(kbf, offsets=(sub * 8, 0), sizes=(8, 1024)),
                )
                t.sync.barrier(t.sync.PIPE.ALL)
                t.sync.block_set_flag(t.sync.MODE.BLOCK, t.sync.PIPE.MTE3, 0)
            with t.scope.cube():
                t.sync.barrier(t.sync.PIPE.ALL)
                t.sync.block_wait_flag(t.sync.MODE.BLOCK, t.sync.PIPE.S, 3)
                if pair + CORES < TOTAL // 2:
                    t.sync.barrier(t.sync.PIPE.ALL)
                    for half in t.static_range(2):
                        djob_index = (pair + CORES) * 2 + half
                        djob = (djob_index % heads) * num_chunks + djob_index // heads
                        dbh = djob // num_chunks
                        dchunk = djob % num_chunks
                        dqh = (dbh // HV) * HQ + (dbh % HV) // group_size
                        if half == 0 or (dbh % HV) % group_size == 0:
                            t.load_gm_to_l1(t.view(K + dqh * S * 128 + dchunk * 8192, (64, 128)), dotk)
                            t.load_gm_to_l1(t.view(Q + dqh * S * 128 + dchunk * 8192, (64, 128)), dotqk)
                        t.sync.barrier(t.sync.PIPE.ALL)
                        t.cube.mmad(dotk, dotk, dotacc, transpose_b=True, clear_accum=True)
                        t.sync.barrier(t.sync.PIPE.ALL)
                        t.copy_l0c_to_ub(
                            dotacc,
                            kk,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                sub_block_idx=(
                                    t.FixpipeSubBlock.SUB_BLOCK_0 if half == 0 else t.FixpipeSubBlock.SUB_BLOCK_1
                                ),
                            ),
                        )
                        t.sync.barrier(t.sync.PIPE.ALL)
                        t.cube.mmad(dotqk, dotk, dotacc, transpose_b=True, clear_accum=True)
                        t.sync.barrier(t.sync.PIPE.ALL)
                        t.copy_l0c_to_ub(
                            dotacc,
                            qk,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                sub_block_idx=(
                                    t.FixpipeSubBlock.SUB_BLOCK_0 if half == 0 else t.FixpipeSubBlock.SUB_BLOCK_1
                                ),
                            ),
                        )
                        t.sync.barrier(t.sync.PIPE.ALL)
                    t.sync.block_set_flag(t.sync.MODE.BLOCK, t.sync.PIPE.F, 2)
                t.sync.block_wait_flag(t.sync.MODE.BLOCK, t.sync.PIPE.S, 0)
                for half in t.range(2):
                    job_index = pair * 2 + half
                    job = (job_index % heads) * num_chunks + job_index // heads
                    aa = t.subview(al, offsets=(half * 4, 0, 0, 0), sizes=(4, 4, 16, 16))
                    kkb = t.subview(kbl, offsets=(half * 8, 0, 0, 0), sizes=(8, 4, 16, 16))
                    t.cube.mmad(aa, kkb, ac, clear_accum=True)
                    t.sync.barrier(t.sync.PIPE.ALL)
                    t.store_l0c_to_gm(
                        ac,
                        t.view(W + job * 8192, (64, 128)),
                        t.FixpipeL0C2GMParams(
                            dma_mode=t.FixpipeDMAMode.NZ2ND,
                            pre_quant=t.FixpipePreQuantMode.F322BF16,
                        ),
                    )
                    t.sync.barrier(t.sync.PIPE.ALL)
                t.sync.block_set_flag(t.sync.MODE.BLOCK, t.sync.PIPE.F, 1)
        with t.scope.vector():
            # Drain the last L1-release flag. There is no next pair to consume it.
            t.sync.block_wait_flag(t.sync.MODE.BLOCK, t.sync.PIPE.S, 1)

    @t.jit
    def _state_output(
        Q,
        K,
        V,
        Beta,
        A,
        QKD,
        W,
        U,
        KD,
        GC,
        H0,
        HT,
        O,
        S,
        HQ: t.constexpr,
        HV: t.constexpr,
        SCALE: t.constexpr,
        TOTAL,
        CORES,
        STORE_KD: t.constexpr,
        USE_INITIAL_STATE: t.constexpr,
    ):
        num_chunks = S // 64
        group_size: t.constexpr = HV // HQ
        for head_pair in t.range(t.program_id(0), TOTAL // 2, CORES):
            bh_a = head_pair * 2
            bh_b = bh_a + 1
            qh_a = (bh_a // HV) * HQ + (bh_a % HV) // group_size
            qh_b = (bh_b // HV) * HQ + (bh_b % HV) // group_size
            prod_a = t.alloc((32, 128), t.float32)
            prod_b = t.alloc((32, 128), t.float32)
            local = t.alloc((32, 128), t.float32)
            out = t.alloc((32, 128), t.bfloat16)
            qkdl = t.alloc((4, 4, 16, 16), t.bfloat16, space="l1")
            h_l1_a = t.alloc((8, 8, 16, 16), t.bfloat16, space="l1")
            h_l1_b = t.alloc((8, 8, 16, 16), t.bfloat16, space="l1")
            vn_l1 = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
            hflat_a = t.reshape(h_l1_a, (8, 2048))
            hflat_b = t.reshape(h_l1_b, (8, 2048))
            vnflat = t.reshape(vn_l1, (8, 1024))
            # Each AIV owns half the state rows, and half the token rows of Vnew.
            state_a = t.alloc((64, 128), t.float32)
            state_b = t.alloc((64, 128), t.float32)
            packed_h = t.alloc((8, 64 * 16 + 16), t.bfloat16)
            wh = t.alloc((32, 128), t.float32)
            upd = t.alloc((64, 128), t.float32)
            u = t.alloc((32, 128), t.bfloat16)
            packed_v = t.alloc((8, 32 * 16 + 16), t.bfloat16)
            gates_a = t.alloc((64,), t.float32)
            output_decay_a = t.alloc((64,), t.float32)
            gates_b = t.alloc((64,), t.float32)
            output_decay_b = t.alloc((64,), t.float32)
            wq_l1 = t.alloc((8, 8, 16, 16), t.bfloat16, space="l1")
            wq_l0c = t.alloc((8, 8, 16, 16), t.float32, space="l0c")
            wl = t.subview(wq_l1, offsets=(0, 0, 0, 0), sizes=(8, 4, 16, 16))
            ql = t.subview(wq_l1, offsets=(0, 4, 0, 0), sizes=(8, 4, 16, 16))
            wh_l0c = t.subview(wq_l0c, offsets=(0, 0, 0, 0), sizes=(8, 4, 16, 16))
            qh_l0c = t.subview(wq_l0c, offsets=(0, 4, 0, 0), sizes=(8, 4, 16, 16))
            kl_a = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
            kl_b = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
            key_tile = t.alloc((32, 128), t.bfloat16)
            kd_weights = t.alloc((64,), t.float32)
            kd_packed = t.alloc((8, 33 * 16), t.bfloat16)
            kd_flat_a = t.reshape(kl_a, (8, 1024))
            kd_flat_b = t.reshape(kl_b, (8, 1024))
            if STORE_KD:
                kd_nd = key_tile
            v_tile = t.alloc((32, 128), t.bfloat16)
            beta_half = t.alloc((32,), t.float32)
            v_packed = t.alloc((8, 33 * 16), t.bfloat16)
            v_beta_l1 = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
            v_beta_flat = t.reshape(v_beta_l1, (8, 1024))
            inverse_l1 = t.alloc((4, 4, 16, 16), t.bfloat16, space="l1")
            u_acc = t.alloc((8, 4, 16, 16), t.float32, space="l0c")
            wc = t.alloc((8, 4, 16, 16), t.float32, space="l0c")
            hc = t.alloc((8, 8, 16, 16), t.float32, space="l0c")
            with t.scope.vector():
                if USE_INITIAL_STATE:
                    sub = t.sub_block_id()
                    t.load_gm_to_ub(t.view(H0 + bh_a * 16384 + sub * 8192, (64, 128)), state_a)
                    t.load_gm_to_ub(t.view(H0 + bh_b * 16384 + sub * 8192, (64, 128)), state_b)
                else:
                    t.fill(state_a, 0.0)
                    t.fill(state_b, 0.0)
            for chunk in t.range(num_chunks):
                for tick in t.pipeline(1):
                    with triton.language.extra.tla.scope.vector.task("state_input_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        sub = t.sub_block_id()
                        t.load_gm_to_ub(t.view(GC + job * 64, (64,)), gates_a)
                        if chunk == 0:
                            if USE_INITIAL_STATE:
                                with t.scope.simd():
                                    for r in t.range(64):
                                        lo = t.simd.vlds(state_a[r, 0])
                                        hi = t.simd.vlds(state_a[r, 64])
                                        init_h, unused = t.simd.vdintlv(
                                            t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                            t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                        )
                                        t.simd.vsstb(init_h, packed_h[0, r * 16], 65 * 16)
                            else:
                                t.fill(packed_h, 0)
                            t.copy_ub_to_l1(
                                t.subview(packed_h, offsets=(0, 0), sizes=(8, 1024)),
                                t.subview(hflat_a, offsets=(0, sub * 1024), sizes=(8, 1024)),
                            )
                    with triton.language.extra.tla.scope.vector.task("gated_key_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        sub = t.sub_block_id()
                        t.load_gm_to_ub(t.view(K + qh_a * S * 128 + chunk * 8192 + sub * 4096, (32, 128)), key_tile)
                        t.load_gm_to_ub(t.view(V + job * 8192 + sub * 4096, (32, 128)), v_tile)
                        t.load_gm_to_ub(t.view(Beta + job * 64 + sub * 32, (32,)), beta_half)
                        with t.scope.simd():
                            last = t.simd.vlds(gates_a[63], dist="BRC_B32")
                            prefix = t.simd.vlds(gates_a[0])
                            t.simd.vsts(kd_weights[0], t.simd.vexp(t.simd.vsub(last, prefix)))
                            t.simd.vsts(output_decay_a[0], t.simd.vexp(prefix))
                            t.simd.membar("VST_VLD")
                            for row in t.range(32):
                                factor = t.simd.vlds(kd_weights[sub * 32 + row], dist="BRC_B32")
                                lo = t.simd.vextf(t.simd.vlds(key_tile[row, 0], dist="UNPK_B16"), t.float32)
                                hi = t.simd.vextf(t.simd.vlds(key_tile[row, 64], dist="UNPK_B16"), t.float32)
                                packed, unused = t.simd.vdintlv(
                                    t.simd.vcvt(t.simd.vmul(lo, factor), t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(t.simd.vmul(hi, factor), t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed, kd_packed[0, row * 16], 33 * 16)
                                if STORE_KD:
                                    t.simd.vsts(kd_nd[row, 0], packed)
                                beta = t.simd.vlds(beta_half[row], dist="BRC_B32")
                                lo = t.simd.vextf(t.simd.vlds(v_tile[row, 0], dist="UNPK_B16"), t.float32)
                                hi = t.simd.vextf(t.simd.vlds(v_tile[row, 64], dist="UNPK_B16"), t.float32)
                                packed, unused = t.simd.vdintlv(
                                    t.simd.vcvt(t.simd.vmul(lo, beta), t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(t.simd.vmul(hi, beta), t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed, v_packed[0, row * 16], 33 * 16)
                        t.copy_ub_to_l1(
                            t.subview(v_packed, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(v_beta_flat, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                        t.copy_ub_to_l1(
                            t.subview(kd_packed, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(kd_flat_a, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                        if STORE_KD:
                            t.store_ub_to_gm(kd_nd, t.view(KD + job * 8192 + sub * 4096, (32, 128)))
                    with triton.language.extra.tla.scope.cube.task("state_products_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        t.load_gm_to_l1(t.view(W + job * 8192, (64, 128)), wl)
                        t.load_gm_to_l1(t.view(Q + qh_a * S * 128 + chunk * 8192, (64, 128)), ql)
                        t.load_gm_to_l1(t.view(QKD + job * 4096, (64, 64)), qkdl)
                        t.cube.mmad(wq_l1, h_l1_a, wq_l0c, clear_accum=True)
                        t.copy_l0c_to_ub(
                            wh_l0c,
                            wh,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                        t.copy_l0c_to_ub(
                            qh_l0c,
                            prod_a,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.cube.task("produce_u_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        t.load_gm_to_l1(t.view(A + job * 4096, (64, 64)), inverse_l1)
                        t.cube.mmad(inverse_l1, v_beta_l1, u_acc, clear_accum=True)
                        t.copy_l0c_to_ub(
                            u_acc,
                            u,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                pre_quant=t.FixpipePreQuantMode.F322BF16,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                        if STORE_KD:
                            t.store_l0c_to_gm(
                                u_acc,
                                t.view(U + job * 8192, (64, 128)),
                                t.FixpipeL0C2GMParams(
                                    dma_mode=t.FixpipeDMAMode.NZ2ND,
                                    pre_quant=t.FixpipePreQuantMode.F322BF16,
                                ),
                            )
                    with triton.language.extra.tla.scope.vector.task("state_input_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        sub = t.sub_block_id()
                        t.load_gm_to_ub(t.view(GC + job * 64, (64,)), gates_b)
                        if chunk == 0:
                            if USE_INITIAL_STATE:
                                with t.scope.simd():
                                    for r in t.range(64):
                                        lo = t.simd.vlds(state_b[r, 0])
                                        hi = t.simd.vlds(state_b[r, 64])
                                        init_h, unused = t.simd.vdintlv(
                                            t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                            t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                        )
                                        t.simd.vsstb(init_h, packed_h[0, r * 16], 65 * 16)
                            else:
                                t.fill(packed_h, 0)
                            t.copy_ub_to_l1(
                                t.subview(packed_h, offsets=(0, 0), sizes=(8, 1024)),
                                t.subview(hflat_b, offsets=(0, sub * 1024), sizes=(8, 1024)),
                            )
                    with triton.language.extra.tla.scope.vector.task("value_residual_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        sub = t.sub_block_id()
                        with t.scope.simd():
                            for r in t.range(32):
                                lo = t.simd.vsub(
                                    t.simd.vextf(t.simd.vlds(u[r, 0], dist="UNPK_B16"), t.float32),
                                    t.simd.vlds(wh[r, 0]),
                                )
                                hi = t.simd.vsub(
                                    t.simd.vextf(t.simd.vlds(u[r, 64], dist="UNPK_B16"), t.float32),
                                    t.simd.vlds(wh[r, 64]),
                                )
                                packed_5, unused_5 = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed_5, packed_v[0, r * 16], 33 * 16)
                        t.copy_ub_to_l1(
                            t.subview(packed_v, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(vnflat, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                    with triton.language.extra.tla.scope.cube.task("local_output_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        t.cube.mmad(qkdl, vn_l1, wc, clear_accum=True)
                        t.copy_l0c_to_ub(
                            wc,
                            local,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.vector.task("gated_key_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        sub = t.sub_block_id()
                        t.load_gm_to_ub(t.view(K + qh_b * S * 128 + chunk * 8192 + sub * 4096, (32, 128)), key_tile)
                        t.load_gm_to_ub(t.view(V + job * 8192 + sub * 4096, (32, 128)), v_tile)
                        t.load_gm_to_ub(t.view(Beta + job * 64 + sub * 32, (32,)), beta_half)
                        with t.scope.simd():
                            last = t.simd.vlds(gates_b[63], dist="BRC_B32")
                            prefix = t.simd.vlds(gates_b[0])
                            t.simd.vsts(kd_weights[0], t.simd.vexp(t.simd.vsub(last, prefix)))
                            t.simd.vsts(output_decay_b[0], t.simd.vexp(prefix))
                            t.simd.membar("VST_VLD")
                            for row in t.range(32):
                                factor = t.simd.vlds(kd_weights[sub * 32 + row], dist="BRC_B32")
                                lo = t.simd.vextf(t.simd.vlds(key_tile[row, 0], dist="UNPK_B16"), t.float32)
                                hi = t.simd.vextf(t.simd.vlds(key_tile[row, 64], dist="UNPK_B16"), t.float32)
                                packed, unused = t.simd.vdintlv(
                                    t.simd.vcvt(t.simd.vmul(lo, factor), t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(t.simd.vmul(hi, factor), t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed, kd_packed[0, row * 16], 33 * 16)
                                if STORE_KD:
                                    t.simd.vsts(kd_nd[row, 0], packed)
                                beta = t.simd.vlds(beta_half[row], dist="BRC_B32")
                                lo = t.simd.vextf(t.simd.vlds(v_tile[row, 0], dist="UNPK_B16"), t.float32)
                                hi = t.simd.vextf(t.simd.vlds(v_tile[row, 64], dist="UNPK_B16"), t.float32)
                                packed, unused = t.simd.vdintlv(
                                    t.simd.vcvt(t.simd.vmul(lo, beta), t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(t.simd.vmul(hi, beta), t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed, v_packed[0, row * 16], 33 * 16)
                        t.copy_ub_to_l1(
                            t.subview(v_packed, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(v_beta_flat, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                        t.copy_ub_to_l1(
                            t.subview(kd_packed, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(kd_flat_b, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                        if STORE_KD:
                            t.store_ub_to_gm(kd_nd, t.view(KD + job * 8192 + sub * 4096, (32, 128)))
                    with triton.language.extra.tla.scope.cube.task("state_products_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        t.load_gm_to_l1(t.view(W + job * 8192, (64, 128)), wl)
                        t.load_gm_to_l1(t.view(Q + qh_b * S * 128 + chunk * 8192, (64, 128)), ql)
                        t.load_gm_to_l1(t.view(QKD + job * 4096, (64, 64)), qkdl)
                        t.cube.mmad(wq_l1, h_l1_b, wq_l0c, clear_accum=True)
                        t.copy_l0c_to_ub(
                            wh_l0c,
                            wh,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                        t.copy_l0c_to_ub(
                            qh_l0c,
                            prod_b,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.cube.task("produce_u_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        t.load_gm_to_l1(t.view(A + job * 4096, (64, 64)), inverse_l1)
                        t.cube.mmad(inverse_l1, v_beta_l1, u_acc, clear_accum=True)
                        t.copy_l0c_to_ub(
                            u_acc,
                            u,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                pre_quant=t.FixpipePreQuantMode.F322BF16,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                        if STORE_KD:
                            t.store_l0c_to_gm(
                                u_acc,
                                t.view(U + job * 8192, (64, 128)),
                                t.FixpipeL0C2GMParams(
                                    dma_mode=t.FixpipeDMAMode.NZ2ND,
                                    pre_quant=t.FixpipePreQuantMode.F322BF16,
                                ),
                            )
                    with triton.language.extra.tla.scope.cube.task("state_delta_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        t.cube.mmad(kl_a, vn_l1, hc, transpose_a=True, clear_accum=True)
                        t.copy_l0c_to_ub(
                            hc,
                            upd,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.vector.task("value_residual_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        sub = t.sub_block_id()
                        with t.scope.simd():
                            for r in t.range(32):
                                lo = t.simd.vsub(
                                    t.simd.vextf(t.simd.vlds(u[r, 0], dist="UNPK_B16"), t.float32),
                                    t.simd.vlds(wh[r, 0]),
                                )
                                hi = t.simd.vsub(
                                    t.simd.vextf(t.simd.vlds(u[r, 64], dist="UNPK_B16"), t.float32),
                                    t.simd.vlds(wh[r, 64]),
                                )
                                packed_5, unused_5 = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed_5, packed_v[0, r * 16], 33 * 16)
                        t.copy_ub_to_l1(
                            t.subview(packed_v, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(vnflat, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                    with triton.language.extra.tla.scope.vector.task("emit_output_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        sub = t.sub_block_id()
                        with t.scope.simd():
                            for r in t.range(32):
                                decay = t.simd.vlds(output_decay_a[sub * 32 + r], dist="BRC_B32")
                                lo = t.simd.vmuls(
                                    t.simd.vadd(t.simd.vmul(t.simd.vlds(prod_a[r, 0]), decay), t.simd.vlds(local[r, 0])),
                                    SCALE,
                                )
                                hi = t.simd.vmuls(
                                    t.simd.vadd(t.simd.vmul(t.simd.vlds(prod_a[r, 64]), decay), t.simd.vlds(local[r, 64])),
                                    SCALE,
                                )
                                packed_out, unused_out = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsts(out[r, 0], packed_out)
                        t.store_ub_to_gm(out, t.view(O + job * 8192 + sub * 4096, (32, 128)))
                    with triton.language.extra.tla.scope.vector.task("advance_state_a", stage=0):
                        job = bh_a * num_chunks + chunk
                        with t.scope.simd():
                            decay = t.simd.vlds(output_decay_a[63], dist="BRC_B32")
                            for r in t.range(64):
                                lo = t.simd.vadd(t.simd.vmul(t.simd.vlds(state_a[r, 0]), decay), t.simd.vlds(upd[r, 0]))
                                hi = t.simd.vadd(t.simd.vmul(t.simd.vlds(state_a[r, 64]), decay), t.simd.vlds(upd[r, 64]))
                                t.simd.vsts(state_a[r, 0], lo)
                                t.simd.vsts(state_a[r, 64], hi)
                                next_h, unused = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(next_h, packed_h[0, r * 16], 65 * 16)
                        sub = t.sub_block_id()
                        t.copy_ub_to_l1(
                            t.subview(packed_h, offsets=(0, 0), sizes=(8, 1024)),
                            t.subview(hflat_a, offsets=(0, sub * 1024), sizes=(8, 1024)),
                        )
                    with triton.language.extra.tla.scope.cube.task("local_output_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        t.cube.mmad(qkdl, vn_l1, wc, clear_accum=True)
                        t.copy_l0c_to_ub(
                            wc,
                            local,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.cube.task("state_delta_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        t.cube.mmad(kl_b, vn_l1, hc, transpose_a=True, clear_accum=True)
                        t.copy_l0c_to_ub(
                            hc,
                            upd,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.vector.task("emit_output_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        sub = t.sub_block_id()
                        with t.scope.simd():
                            for r in t.range(32):
                                decay = t.simd.vlds(output_decay_b[sub * 32 + r], dist="BRC_B32")
                                lo = t.simd.vmuls(
                                    t.simd.vadd(t.simd.vmul(t.simd.vlds(prod_b[r, 0]), decay), t.simd.vlds(local[r, 0])),
                                    SCALE,
                                )
                                hi = t.simd.vmuls(
                                    t.simd.vadd(t.simd.vmul(t.simd.vlds(prod_b[r, 64]), decay), t.simd.vlds(local[r, 64])),
                                    SCALE,
                                )
                                packed_out, unused_out = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsts(out[r, 0], packed_out)
                        t.store_ub_to_gm(out, t.view(O + job * 8192 + sub * 4096, (32, 128)))
                    with triton.language.extra.tla.scope.vector.task("advance_state_b", stage=0):
                        job = bh_b * num_chunks + chunk
                        with t.scope.simd():
                            decay = t.simd.vlds(output_decay_b[63], dist="BRC_B32")
                            for r in t.range(64):
                                lo = t.simd.vadd(t.simd.vmul(t.simd.vlds(state_b[r, 0]), decay), t.simd.vlds(upd[r, 0]))
                                hi = t.simd.vadd(t.simd.vmul(t.simd.vlds(state_b[r, 64]), decay), t.simd.vlds(upd[r, 64]))
                                t.simd.vsts(state_b[r, 0], lo)
                                t.simd.vsts(state_b[r, 64], hi)
                                next_h, unused = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(next_h, packed_h[0, r * 16], 65 * 16)
                        sub = t.sub_block_id()
                        t.copy_ub_to_l1(
                            t.subview(packed_h, offsets=(0, 0), sizes=(8, 1024)),
                            t.subview(hflat_b, offsets=(0, sub * 1024), sizes=(8, 1024)),
                        )

            with t.scope.vector():
                sub = t.sub_block_id()
                t.store_ub_to_gm(state_a, t.view(HT + bh_a * 16384 + sub * 8192, (64, 128)))
                t.store_ub_to_gm(state_b, t.view(HT + bh_b * 16384 + sub * 8192, (64, 128)))

    @t.jit
    def _state_tail(
        Q,
        K,
        V,
        Beta,
        A,
        QKD,
        W,
        U,
        KD,
        GC,
        H0,
        HT,
        O,
        S,
        HQ: t.constexpr,
        HV: t.constexpr,
        SCALE: t.constexpr,
        TOTAL,
        CORES,
        STORE_KD: t.constexpr,
        USE_INITIAL_STATE: t.constexpr,
        OFFSET,
    ):
        num_chunks = S // 64
        group_size: t.constexpr = HV // HQ
        for bh in t.range(OFFSET + t.program_id(0), OFFSET + TOTAL, CORES):
            qh = (bh // HV) * HQ + (bh % HV) // group_size
            prod = t.alloc((32, 128), t.float32)
            local = t.alloc((32, 128), t.float32)
            out = t.alloc((32, 128), t.bfloat16)
            qkdl = t.alloc((4, 4, 16, 16), t.bfloat16, space="l1")
            h_l1 = t.alloc((8, 8, 16, 16), t.bfloat16, space="l1")
            vn_l1 = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
            hflat = t.reshape(h_l1, (8, 2048))
            vnflat = t.reshape(vn_l1, (8, 1024))
            state = t.alloc((64, 128), t.float32)
            packed_h = t.alloc((8, 64 * 16 + 16), t.bfloat16)
            wh = t.alloc((32, 128), t.float32)
            upd = t.alloc((64, 128), t.float32)
            u = t.alloc((32, 128), t.bfloat16)
            packed_v = t.alloc((8, 32 * 16 + 16), t.bfloat16)
            gates = t.alloc((64,), t.float32)
            output_decay = t.alloc((64,), t.float32)
            wq_l1 = t.alloc((8, 8, 16, 16), t.bfloat16, space="l1")
            wq_l0c = t.alloc((8, 8, 16, 16), t.float32, space="l0c")
            wl = t.subview(wq_l1, offsets=(0, 0, 0, 0), sizes=(8, 4, 16, 16))
            ql = t.subview(wq_l1, offsets=(0, 4, 0, 0), sizes=(8, 4, 16, 16))
            wh_l0c = t.subview(wq_l0c, offsets=(0, 0, 0, 0), sizes=(8, 4, 16, 16))
            qh_l0c = t.subview(wq_l0c, offsets=(0, 4, 0, 0), sizes=(8, 4, 16, 16))
            kl = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
            key_tile = t.alloc((32, 128), t.bfloat16)
            kd_weights = t.alloc((64,), t.float32)
            kd_packed = t.alloc((8, 33 * 16), t.bfloat16)
            kd_flat = t.reshape(kl, (8, 1024))
            if STORE_KD:
                kd_nd = t.alloc((32, 128), t.bfloat16)
            v_tile = t.alloc((32, 128), t.bfloat16)
            beta_half = t.alloc((32,), t.float32)
            v_packed = t.alloc((8, 33 * 16), t.bfloat16)
            v_beta_l1 = t.alloc((8, 4, 16, 16), t.bfloat16, space="l1")
            v_beta_flat = t.reshape(v_beta_l1, (8, 1024))
            inverse_l1 = t.alloc((4, 4, 16, 16), t.bfloat16, space="l1")
            u_acc = t.alloc((8, 4, 16, 16), t.float32, space="l0c")
            wc = t.alloc((8, 4, 16, 16), t.float32, space="l0c")
            hc = t.alloc((8, 8, 16, 16), t.float32, space="l0c")
            with t.scope.vector():
                if USE_INITIAL_STATE:
                    sub = t.sub_block_id()
                    t.load_gm_to_ub(t.view(H0 + bh * 16384 + sub * 8192, (64, 128)), state)
                else:
                    t.fill(state, 0.0)
            for chunk in t.range(num_chunks):
                for tick in t.pipeline(1):
                    with triton.language.extra.tla.scope.vector.task("state_input", stage=0):
                        job = bh * num_chunks + chunk
                        sub = t.sub_block_id()
                        t.load_gm_to_ub(t.view(GC + job * 64, (64,)), gates)
                        if chunk == 0:
                            if USE_INITIAL_STATE:
                                with t.scope.simd():
                                    for r in t.range(64):
                                        lo = t.simd.vlds(state[r, 0])
                                        hi = t.simd.vlds(state[r, 64])
                                        init_h, unused = t.simd.vdintlv(
                                            t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                            t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                        )
                                        t.simd.vsstb(init_h, packed_h[0, r * 16], 65 * 16)
                            else:
                                t.fill(packed_h, 0)
                            t.copy_ub_to_l1(
                                t.subview(packed_h, offsets=(0, 0), sizes=(8, 1024)),
                                t.subview(hflat, offsets=(0, sub * 1024), sizes=(8, 1024)),
                            )
                    with triton.language.extra.tla.scope.vector.task("gated_key", stage=0):
                        job = bh * num_chunks + chunk
                        sub = t.sub_block_id()
                        t.load_gm_to_ub(t.view(K + qh * S * 128 + chunk * 8192 + sub * 4096, (32, 128)), key_tile)
                        t.load_gm_to_ub(t.view(V + job * 8192 + sub * 4096, (32, 128)), v_tile)
                        t.load_gm_to_ub(t.view(Beta + job * 64 + sub * 32, (32,)), beta_half)
                        with t.scope.simd():
                            last = t.simd.vlds(gates[63], dist="BRC_B32")
                            prefix = t.simd.vlds(gates[0])
                            t.simd.vsts(kd_weights[0], t.simd.vexp(t.simd.vsub(last, prefix)))
                            t.simd.vsts(output_decay[0], t.simd.vexp(prefix))
                            t.simd.membar("VST_VLD")
                            for row in t.range(32):
                                factor = t.simd.vlds(kd_weights[sub * 32 + row], dist="BRC_B32")
                                lo = t.simd.vextf(t.simd.vlds(key_tile[row, 0], dist="UNPK_B16"), t.float32)
                                hi = t.simd.vextf(t.simd.vlds(key_tile[row, 64], dist="UNPK_B16"), t.float32)
                                packed, unused = t.simd.vdintlv(
                                    t.simd.vcvt(t.simd.vmul(lo, factor), t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(t.simd.vmul(hi, factor), t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed, kd_packed[0, row * 16], 33 * 16)
                                if STORE_KD:
                                    t.simd.vsts(kd_nd[row, 0], packed)
                                beta = t.simd.vlds(beta_half[row], dist="BRC_B32")
                                lo = t.simd.vextf(t.simd.vlds(v_tile[row, 0], dist="UNPK_B16"), t.float32)
                                hi = t.simd.vextf(t.simd.vlds(v_tile[row, 64], dist="UNPK_B16"), t.float32)
                                packed, unused = t.simd.vdintlv(
                                    t.simd.vcvt(t.simd.vmul(lo, beta), t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(t.simd.vmul(hi, beta), t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed, v_packed[0, row * 16], 33 * 16)
                        t.copy_ub_to_l1(
                            t.subview(v_packed, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(v_beta_flat, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                        t.copy_ub_to_l1(
                            t.subview(kd_packed, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(kd_flat, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                        if STORE_KD:
                            t.store_ub_to_gm(kd_nd, t.view(KD + job * 8192 + sub * 4096, (32, 128)))
                    with triton.language.extra.tla.scope.cube.task("state_products", stage=0):
                        job = bh * num_chunks + chunk
                        t.load_gm_to_l1(t.view(W + job * 8192, (64, 128)), wl)
                        t.load_gm_to_l1(t.view(Q + qh * S * 128 + chunk * 8192, (64, 128)), ql)
                        t.load_gm_to_l1(t.view(QKD + job * 4096, (64, 64)), qkdl)
                        t.cube.mmad(wq_l1, h_l1, wq_l0c, clear_accum=True)
                        t.copy_l0c_to_ub(
                            wh_l0c,
                            wh,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                        t.copy_l0c_to_ub(
                            qh_l0c,
                            prod,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.cube.task("produce_u", stage=0):
                        job = bh * num_chunks + chunk
                        t.load_gm_to_l1(t.view(A + job * 4096, (64, 64)), inverse_l1)
                        t.cube.mmad(inverse_l1, v_beta_l1, u_acc, clear_accum=True)
                        t.copy_l0c_to_ub(
                            u_acc,
                            u,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                pre_quant=t.FixpipePreQuantMode.F322BF16,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                        if STORE_KD:
                            t.store_l0c_to_gm(
                                u_acc,
                                t.view(U + job * 8192, (64, 128)),
                                t.FixpipeL0C2GMParams(
                                    dma_mode=t.FixpipeDMAMode.NZ2ND,
                                    pre_quant=t.FixpipePreQuantMode.F322BF16,
                                ),
                            )
                    with triton.language.extra.tla.scope.vector.task("value_residual", stage=0):
                        job = bh * num_chunks + chunk
                        sub = t.sub_block_id()
                        with t.scope.simd():
                            for r in t.range(32):
                                lo = t.simd.vsub(
                                    t.simd.vextf(t.simd.vlds(u[r, 0], dist="UNPK_B16"), t.float32),
                                    t.simd.vlds(wh[r, 0]),
                                )
                                hi = t.simd.vsub(
                                    t.simd.vextf(t.simd.vlds(u[r, 64], dist="UNPK_B16"), t.float32),
                                    t.simd.vlds(wh[r, 64]),
                                )
                                packed_5, unused_5 = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(packed_5, packed_v[0, r * 16], 33 * 16)
                        t.copy_ub_to_l1(
                            t.subview(packed_v, offsets=(0, 0), sizes=(8, 512)),
                            t.subview(vnflat, offsets=(0, sub * 512), sizes=(8, 512)),
                        )
                    with triton.language.extra.tla.scope.cube.task("local_output", stage=0):
                        job = bh * num_chunks + chunk
                        t.cube.mmad(qkdl, vn_l1, wc, clear_accum=True)
                        t.copy_l0c_to_ub(
                            wc,
                            local,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.cube.task("state_delta", stage=0):
                        job = bh * num_chunks + chunk
                        t.cube.mmad(kl, vn_l1, hc, transpose_a=True, clear_accum=True)
                        t.copy_l0c_to_ub(
                            hc,
                            upd,
                            t.FixpipeL0C2UBParams(
                                dma_mode=t.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=t.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )
                    with triton.language.extra.tla.scope.vector.task("emit_output", stage=0):
                        job = bh * num_chunks + chunk
                        sub = t.sub_block_id()
                        with t.scope.simd():
                            for r in t.range(32):
                                decay = t.simd.vlds(output_decay[sub * 32 + r], dist="BRC_B32")
                                lo = t.simd.vmuls(
                                    t.simd.vadd(t.simd.vmul(t.simd.vlds(prod[r, 0]), decay), t.simd.vlds(local[r, 0])),
                                    SCALE,
                                )
                                hi = t.simd.vmuls(
                                    t.simd.vadd(t.simd.vmul(t.simd.vlds(prod[r, 64]), decay), t.simd.vlds(local[r, 64])),
                                    SCALE,
                                )
                                packed_out, unused_out = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsts(out[r, 0], packed_out)
                        t.store_ub_to_gm(out, t.view(O + job * 8192 + sub * 4096, (32, 128)))
                    with triton.language.extra.tla.scope.vector.task("advance_state", stage=0):
                        job = bh * num_chunks + chunk
                        with t.scope.simd():
                            decay = t.simd.vlds(output_decay[63], dist="BRC_B32")
                            for r in t.range(64):
                                lo = t.simd.vadd(t.simd.vmul(t.simd.vlds(state[r, 0]), decay), t.simd.vlds(upd[r, 0]))
                                hi = t.simd.vadd(t.simd.vmul(t.simd.vlds(state[r, 64]), decay), t.simd.vlds(upd[r, 64]))
                                t.simd.vsts(state[r, 0], lo)
                                t.simd.vsts(state[r, 64], hi)
                                next_h, unused = t.simd.vdintlv(
                                    t.simd.vcvt(lo, t.bfloat16, round=t.simd.ROUND.A),
                                    t.simd.vcvt(hi, t.bfloat16, round=t.simd.ROUND.A),
                                )
                                t.simd.vsstb(next_h, packed_h[0, r * 16], 65 * 16)
                        sub = t.sub_block_id()
                        t.copy_ub_to_l1(
                            t.subview(packed_h, offsets=(0, 0), sizes=(8, 1024)),
                            t.subview(hflat, offsets=(0, sub * 1024), sizes=(8, 1024)),
                        )

            with t.scope.vector():
                sub = t.sub_block_id()
                t.store_ub_to_gm(state, t.view(HT + bh * 16384 + sub * 8192, (64, 128)))


def _padded_seq_len(seq_len: int, batch: int, kv_heads: int) -> int:
    """Compute a chunk-64-aligned length that also satisfies paired chunk jobs."""
    chunks = (seq_len + _CHUNK_SIZE - 1) // _CHUNK_SIZE
    if chunks == 0:
        chunks = 1
    # _prepare_all schedules chunk jobs in pairs; add one zero-padded chunk
    # only when batch * kv_heads * chunks is odd (exact identity for GDN).
    if (batch * kv_heads * chunks) % 2 != 0:
        chunks += 1
    return chunks * _CHUNK_SIZE


def _pad_bnsd_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    target_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pad BNSD/BHS tensors along the sequence axis to ``target_len``.

    Zeroing q, k, v, g, and beta on padded tail tokens preserves both the
    prefix outputs and the final recurrent state exactly (exp(0) == 1 and
    beta == 0 yields zero state update).
    """
    pad = target_len - q.shape[2]
    if pad == 0:
        return q, k, v, g, beta
    q = F.pad(q, (0, 0, 0, pad), value=0.0).contiguous()
    k = F.pad(k, (0, 0, 0, pad), value=0.0).contiguous()
    v = F.pad(v, (0, 0, 0, pad), value=0.0).contiguous()
    g = F.pad(g, (0, pad), value=0.0).contiguous()
    beta = F.pad(beta, (0, pad), value=0.0).contiguous()
    return q, k, v, g, beta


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
    return_intermediates: bool = False,
    cube_cores: int | None = None,
):
    """Run batched BNSD TLA GDN forward with optional initial state and padding.

    Args:
        q: ``(B, HQ, S, 128)`` contiguous BF16, pre-normalized.
        k: ``(B, HQ, S, 128)`` contiguous BF16, pre-normalized.
        v: ``(B, HV, S, 128)`` contiguous BF16 (`HV % HQ == 0`).
        g: ``(B, HV, S)`` contiguous FP32 natural-log decay gate (`<= 0`).
        beta: ``(B, HV, S)`` contiguous FP32 post-sigmoid step size in `(0, 1)`.
        initial_state: Optional ``(B, HV, 128, 128)`` FP32 state in K-first
            ``[Dk, Dv]`` orientation.
        scale: Query scale factor (defaults to ``128 ** -0.5``).
        output_final_state: Whether to return the FP32 ``(B, HV, 128, 128)``
            K-first final state.
        return_intermediates: Also return ``A, G, W, U, KD, QKD`` for debugging.
        cube_cores: Override AICore count (auto-detected when ``None``).
    """
    if not HAS_TLA:
        raise RuntimeError("Triton TLA (triton.language.extra.tla) is not available in this environment.")

    batch, q_heads, orig_seq, width = q.shape
    kv_heads = v.shape[1]
    if k.shape != (batch, q_heads, orig_seq, _HEAD_DIM):
        raise ValueError(f"Expected k shape {(batch, q_heads, orig_seq, _HEAD_DIM)}, got {tuple(k.shape)}")
    if v.shape != (batch, kv_heads, orig_seq, _HEAD_DIM):
        raise ValueError(f"Expected v shape {(batch, kv_heads, orig_seq, _HEAD_DIM)}, got {tuple(v.shape)}")
    if width != _HEAD_DIM:
        raise ValueError(f"TLA GDN requires head_dim == {_HEAD_DIM}, got {width}")
    if kv_heads % q_heads != 0:
        raise ValueError(f"kv_heads ({kv_heads}) must be divisible by q_heads ({q_heads})")
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        raise ValueError(f"TLA GDN requires BF16 q/k/v, got {q.dtype}/{k.dtype}/{v.dtype}")
    if g.shape != (batch, kv_heads, orig_seq) or beta.shape != (batch, kv_heads, orig_seq):
        raise ValueError(f"Expected g/beta shape {(batch, kv_heads, orig_seq)}, got {tuple(g.shape)}/{tuple(beta.shape)}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    g = g.to(torch.float32).contiguous()
    beta = beta.to(torch.float32).contiguous()

    use_initial_state = initial_state is not None
    if initial_state is not None:
        if initial_state.shape != (batch, kv_heads, _HEAD_DIM, _HEAD_DIM):
            raise ValueError(
                f"Expected initial_state shape {(batch, kv_heads, _HEAD_DIM, _HEAD_DIM)}, got {tuple(initial_state.shape)}"
            )
        h0 = initial_state.to(torch.float32).contiguous()
    else:
        h0 = None

    seq_pad = _padded_seq_len(orig_seq, batch, kv_heads)
    if seq_pad != orig_seq:
        q, k, v, g, beta = _pad_bnsd_inputs(q, k, v, g, beta, seq_pad)

    scale_val = width**-0.5 if scale is None else float(scale)
    jobs = batch * kv_heads * (seq_pad // _CHUNK_SIZE)
    cores = get_tla_cube_cores() if cube_cores is None else int(cube_cores)

    qkd = torch.empty((jobs, _CHUNK_SIZE, _CHUNK_SIZE), dtype=torch.bfloat16, device=q.device)
    a = torch.empty_like(qkd)
    kd = torch.empty_like(v) if return_intermediates else v
    gc = torch.empty_like(g)
    w = torch.empty_like(v)
    u = torch.empty_like(v) if return_intermediates else v
    state = torch.empty((batch, kv_heads, _HEAD_DIM, _HEAD_DIM), dtype=torch.float32, device=q.device)
    output = torch.empty_like(v)
    h0_arg = h0 if h0 is not None else state

    prepare_blocks = min(jobs // 2, cores)
    _prepare_all[(prepare_blocks,)](
        q,
        k,
        g,
        beta,
        a,
        gc,
        qkd,
        w,
        S=seq_pad,
        HQ=q_heads,
        HV=kv_heads,
        TOTAL=jobs,
        CORES=prepare_blocks,
        STORE_A=True,
    )

    heads = batch * kv_heads
    paired_heads = (heads // (2 * cores)) * (2 * cores)
    remainder = heads - paired_heads
    if paired_heads:
        _state_output[(cores,)](
            q,
            k,
            v,
            beta,
            a,
            qkd,
            w,
            u,
            kd,
            gc,
            h0_arg,
            state,
            output,
            S=seq_pad,
            HQ=q_heads,
            HV=kv_heads,
            SCALE=scale_val,
            TOTAL=paired_heads,
            CORES=cores,
            STORE_KD=return_intermediates,
            USE_INITIAL_STATE=use_initial_state,
        )
    if remainder:
        tail_blocks = min(remainder, cores)
        _state_tail[(tail_blocks,)](
            q,
            k,
            v,
            beta,
            a,
            qkd,
            w,
            u,
            kd,
            gc,
            h0_arg,
            state,
            output,
            S=seq_pad,
            HQ=q_heads,
            HV=kv_heads,
            SCALE=scale_val,
            TOTAL=remainder,
            CORES=tail_blocks,
            STORE_KD=return_intermediates,
            USE_INITIAL_STATE=use_initial_state,
            OFFSET=paired_heads,
        )

    if seq_pad != orig_seq:
        output = output[:, :, :orig_seq, :]

    if return_intermediates:
        return output, state, dict(a=a, g=gc, w=w, u=u, kd=kd, qkd=qkd)
    return output, state if output_final_state else None


def _normalize_cu_seqlens(cu_seqlens: Sequence[int] | torch.Tensor | None, total_tokens: int) -> list[int]:
    if cu_seqlens is None:
        return [0, total_tokens]
    if isinstance(cu_seqlens, torch.Tensor):
        return [int(x) for x in cu_seqlens.detach().cpu().reshape(-1).tolist()]
    return [int(x) for x in cu_seqlens]


def tla_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: Sequence[int] | torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = True,
    use_qk_l2norm: bool = True,
    state_v_first: bool = True,
    head_first: bool = False,
    g_head_major: bool = False,
    cube_cores: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Varlen chunked GDN prefill entry point matching vLLM-Ascend's contract.

    Accepts packed inputs ``q/k: [1, T, Nk, 128]``, ``v: [1, T, Nv, 128]``
    (or ``[1, H, T, 128]`` when ``head_first=True``), ``g/beta: [1, T, Nv]``
    (or ``[1, Nv, T]`` when ``g_head_major=True``), and ``initial_state`` of
    shape ``[N, Nv, 128, 128]`` (V-first when ``state_v_first=True``).

    Returns ``(output, final_state)`` where ``output`` has shape
    ``[1, T, Nv, 128]`` (sequence-major BSND) and ``final_state`` has shape
    ``[N, Nv, 128, 128]`` in the same orientation as ``initial_state``.
    """
    if head_first:
        q_bnsd = q.contiguous()
        k_bnsd = k.contiguous()
        v_bnsd = v.contiguous()
    else:
        q_bnsd = q.transpose(1, 2).contiguous()
        k_bnsd = k.transpose(1, 2).contiguous()
        v_bnsd = v.transpose(1, 2).contiguous()

    if use_qk_l2norm:
        q_bnsd = _apply_qk_l2norm(q_bnsd)
        k_bnsd = _apply_qk_l2norm(k_bnsd)

    if g_head_major:
        g_bhs = g.to(torch.float32).contiguous()
        beta_bhs = beta.to(torch.float32).contiguous()
    else:
        g_bhs = g.transpose(1, 2).to(torch.float32).contiguous()
        beta_bhs = beta.transpose(1, 2).to(torch.float32).contiguous()

    _, q_heads, total_tokens, head_dim = q_bnsd.shape
    kv_heads = v_bnsd.shape[1]
    offsets = _normalize_cu_seqlens(cu_seqlens, total_tokens)
    num_seqs = len(offsets) - 1

    if initial_state is not None:
        init_k_first = (
            initial_state.transpose(-1, -2).to(torch.float32).contiguous()
            if state_v_first
            else initial_state.to(torch.float32).contiguous()
        )
    else:
        init_k_first = None

    if num_seqs <= 0 or total_tokens == 0:
        empty_out = torch.empty((1, total_tokens, kv_heads, head_dim), dtype=v.dtype, device=v.device)
        if not output_final_state:
            return empty_out, None
        if initial_state is not None:
            return empty_out, initial_state.to(torch.float32).clone()
        return empty_out, torch.zeros((num_seqs, kv_heads, head_dim, head_dim), dtype=torch.float32, device=v.device)

    # Fast path: single non-empty sequence (zero-copy when already BNSD + BHS
    # and 64-aligned).
    if num_seqs == 1 and offsets[0] == 0 and offsets[1] == total_tokens:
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
        final_state = final_k_first.transpose(-1, -2).contiguous() if state_v_first else final_k_first
        return out_bsnd, final_state

    # General varlen path: bucket active sequences by chunk-64 count so short
    # sequences are never padded to the longest sequence in the batch.
    out_bnsd = torch.empty((1, kv_heads, total_tokens, head_dim), dtype=v.dtype, device=v.device)
    if output_final_state:
        if init_k_first is not None:
            final_k_first = init_k_first.clone()
        else:
            final_k_first = torch.zeros(
                (num_seqs, kv_heads, head_dim, head_dim), dtype=torch.float32, device=v.device
            )
    else:
        final_k_first = None

    buckets: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for seq_idx in range(num_seqs):
        start = offsets[seq_idx]
        end = offsets[seq_idx + 1]
        seq_len = end - start
        if seq_len <= 0:
            continue
        chunks = (seq_len + _CHUNK_SIZE - 1) // _CHUNK_SIZE
        buckets[chunks].append((seq_idx, start, end))

    for chunks, entries in buckets.items():
        bucket_bs = len(entries)
        bucket_seq_pad = _padded_seq_len(chunks * _CHUNK_SIZE, bucket_bs, kv_heads)
        q_bucket = torch.zeros((bucket_bs, q_heads, bucket_seq_pad, head_dim), dtype=q_bnsd.dtype, device=v.device)
        k_bucket = torch.zeros((bucket_bs, q_heads, bucket_seq_pad, head_dim), dtype=k_bnsd.dtype, device=v.device)
        v_bucket = torch.zeros((bucket_bs, kv_heads, bucket_seq_pad, head_dim), dtype=v_bnsd.dtype, device=v.device)
        g_bucket = torch.zeros((bucket_bs, kv_heads, bucket_seq_pad), dtype=torch.float32, device=v.device)
        beta_bucket = torch.zeros((bucket_bs, kv_heads, bucket_seq_pad), dtype=torch.float32, device=v.device)
        h0_bucket = (
            torch.empty((bucket_bs, kv_heads, head_dim, head_dim), dtype=torch.float32, device=v.device)
            if init_k_first is not None
            else None
        )

        for local_idx, (seq_idx, start, end) in enumerate(entries):
            seq_len = end - start
            q_bucket[local_idx, :, :seq_len, :] = q_bnsd[0, :, start:end, :]
            k_bucket[local_idx, :, :seq_len, :] = k_bnsd[0, :, start:end, :]
            v_bucket[local_idx, :, :seq_len, :] = v_bnsd[0, :, start:end, :]
            g_bucket[local_idx, :, :seq_len] = g_bhs[0, :, start:end]
            beta_bucket[local_idx, :, :seq_len] = beta_bhs[0, :, start:end]
            if h0_bucket is not None and init_k_first is not None:
                h0_bucket[local_idx] = init_k_first[seq_idx]

        out_bucket, state_bucket = tla_gdn_forward(
            q_bucket,
            k_bucket,
            v_bucket,
            g_bucket,
            beta_bucket,
            initial_state=h0_bucket,
            scale=scale,
            output_final_state=output_final_state,
            cube_cores=cube_cores,
        )

        for local_idx, (seq_idx, start, end) in enumerate(entries):
            seq_len = end - start
            out_bnsd[0, :, start:end, :] = out_bucket[local_idx, :, :seq_len, :]
            if final_k_first is not None and state_bucket is not None:
                final_k_first[seq_idx] = state_bucket[local_idx]

    out_bsnd = out_bnsd.transpose(1, 2).contiguous()
    if final_k_first is None:
        return out_bsnd, None
    final_state = final_k_first.transpose(-1, -2).contiguous() if state_v_first else final_k_first
    return out_bsnd, final_state
