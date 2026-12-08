# SPDX-License-Identifier: Apache-2.0
"""Pack A2 MegaMoe and GMM weights into the same batched NZ allocation."""

import torch
import torch_npu

from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

_NZ_BLOCK_SIZE = 16
_ND_FORMATS = (0, 2)


def pack_bf16_nz_expert_weights(w13: torch.Tensor, w2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack complete [E, K, N] matrices after loading and before graph capture."""
    if (
        w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or w13.ndim != 3
        or w2.ndim != 3
        or not 1 <= w13.shape[0] <= 128
        or w13.shape[0] != w2.shape[0]
        or w13.shape[1] != w2.shape[2]
        or w13.shape[2] != 2 * w2.shape[1]
        or w13.device != w2.device
        or any(dim <= 0 or dim % _NZ_BLOCK_SIZE for dim in (*w13.shape[1:], *w2.shape[1:]))
    ):
        raise ValueError("MegaMoe BF16 NZ requires matching, 16-aligned 3D W13/W2 (1–128 experts).")

    def pack(weight: torch.Tensor) -> torch.Tensor:
        fmt = torch_npu.get_npu_format(weight)
        if fmt not in (*_ND_FORMATS, ACL_FORMAT_FRACTAL_NZ):
            raise ValueError("MegaMoe BF16 NZ requires ND or FRACTAL_NZ source weights.")
        packed = weight if fmt == ACL_FORMAT_FRACTAL_NZ else torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)
        if (
            packed.shape != weight.shape
            or packed.dtype != weight.dtype
            or packed.device != weight.device
            or not packed.is_contiguous()
            or packed.storage_offset() != 0
            or torch_npu.get_npu_format(packed) != ACL_FORMAT_FRACTAL_NZ
        ):
            raise RuntimeError("MegaMoe BF16 NZ conversion requires a complete batched format-29 tensor.")
        return packed

    return pack(w13), pack(w2)
