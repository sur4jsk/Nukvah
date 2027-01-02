"""Fused INT4 matmul in Triton.  (Week 5)

`Int4Linear` normally rebuilds the whole fp16 weight in GPU memory, then multiplies.
This kernel reads the packed weight, unpacks it in registers and multiplies straight
away, so the fp16 weight is never written to memory.

Triton needs Linux and an NVIDIA GPU, so nothing imports this file until the Triton
path is asked for. The rest of nukvah works without it.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

BYTES_PER_STEP = 256  # packed bytes (= 512 weights) each program handles per loop step


@triton.jit
def _int4_matmul_kernel(
    packed_ptr, scales_ptr, x_ptr, bias_ptr, y_ptr,
    n_in, n_out, n_bytes, n_groups,
    HALF: tl.constexpr,      # packed bytes per group = group_size / 2
    GROUPS: tl.constexpr,    # groups handled per loop step
    HAS_BIAS: tl.constexpr,
):
    # One program computes one number: y[token, row] = sum(w[row] * x[token]) + bias[row]
    token = tl.program_id(0)
    row = tl.program_id(1)
    j = tl.arange(0, HALF)                                        # [HALF]
    acc = tl.zeros([GROUPS], dtype=tl.float32)

    for first in range(0, n_groups, GROUPS):
        g = first + tl.arange(0, GROUPS)                          # [GROUPS]
        in_row = g < n_groups                                     # last step may run past the row
        col = g[:, None] * HALF + j[None, :]                      # [GROUPS, HALF] byte index in the row
        mask = in_row[:, None]

        b = tl.load(packed_ptr + row * n_bytes + col, mask=mask, other=0).to(tl.int32)
        low = ((b & 0x0F) - 8).to(tl.float32)                     # even input columns
        high = ((b >> 4) - 8).to(tl.float32)                      # odd input columns

        x_row = x_ptr + token * n_in
        x_even = tl.load(x_row + 2 * col, mask=mask, other=0.0).to(tl.float32)
        x_odd = tl.load(x_row + 2 * col + 1, mask=mask, other=0.0).to(tl.float32)

        # Every weight in a group shares one scale, so multiply by it once, after the sum.
        s = tl.load(scales_ptr + row * n_groups + g, mask=in_row, other=0.0).to(tl.float32)
        acc += tl.sum(low * x_even + high * x_odd, axis=1) * s    # [GROUPS]

    y = tl.sum(acc, axis=0)
    if HAS_BIAS:
        y += tl.load(bias_ptr + row).to(tl.float32)
    tl.store(y_ptr + token * n_out + row, y.to(y_ptr.dtype.element_ty))


def int4_matmul(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_size: int,
) -> torch.Tensor:
    """x @ W.T + bias, with W stored as packed int4.

    Args:
        x: [..., in], fp16 or fp32.
        weight_packed: uint8 [out, in / 2] from `pack_int4`.
        scales: [out, in / group_size].
        bias: [out] or None.
        group_size: input columns per scale, a power of two.

    Returns:
        [..., out] in x's dtype. Sums are done in fp32.
    """
    n_out, n_bytes = weight_packed.shape
    n_in = 2 * n_bytes
    if x.shape[-1] != n_in:
        raise ValueError(f"x has {x.shape[-1]} features, expected {n_in}")
    if group_size < 2 or group_size & (group_size - 1):
        raise ValueError(f"the Triton kernel needs a power-of-two group_size, got {group_size}")

    flat = x.reshape(-1, n_in).contiguous()                       # [M, in], M = B * T
    y = torch.empty(flat.shape[0], n_out, dtype=x.dtype, device=x.device)  # [M, out]
    half = group_size // 2
    _int4_matmul_kernel[(flat.shape[0], n_out)](
        weight_packed, scales, flat, scales if bias is None else bias, y,  # unused if no bias
        n_in, n_out, n_bytes, scales.shape[1],
        HALF=half, GROUPS=max(1, BYTES_PER_STEP // half), HAS_BIAS=bias is not None,
    )
    return y.view(*x.shape[:-1], n_out)
