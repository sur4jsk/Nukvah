"""Weight-only quantization.  (Week 3)

Goal: store Linear weights in fewer bits, dequantise on the fly, and prove with
perplexity (bench/perplexity.py) that quality held up.

Reading: LLM.int8() paper (Dettmers et al., 2022), sections 1-2.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# INT8, per-output-channel, symmetric
# ---------------------------------------------------------------------------
class Int8Linear(nn.Module):
    """Drop-in replacement for nn.Linear with int8 weights.

    Buffers (not Parameters: nothing here is trained, but .to(device) still moves them):
        weight_q: int8    [out_features, in_features]
        scale:    float   [out_features]   (one scale per output row = "per-channel")
        bias:     float   [out_features] or None

    Symmetric means: w ~= weight_q * scale, with weight_q in [-127, 127] and no zero-point.
    The largest |w| in each row maps to +-127, so scale = max|row| / 127.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_q", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.ones(out_features))
        self.register_buffer("bias", torch.zeros(out_features) if bias else None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8Linear":
        """Quantise an existing nn.Linear."""
        w = linear.weight.detach()                                 # [out, in]
        wf = w.float()                                             # do the maths in fp32
        max_abs = wf.abs().amax(dim=1)                             # [out]
        scale = max_abs.clamp_min(1e-8) / 127                      # [out], safe for all-zero rows
        weight_q = torch.round(wf / scale[:, None]).clamp(-127, 127).to(torch.int8)  # [out, in]

        q = cls(linear.in_features, linear.out_features, bias=linear.bias is not None)
        q.weight_q = weight_q
        q.scale = scale.to(w.dtype)                                # model dtype, e.g. fp16
        if linear.bias is not None:
            q.bias = linear.bias.detach().clone()
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [..., in_features] -> [..., out_features]"""
        w = self.weight_q.to(self.scale.dtype) * self.scale[:, None]  # [out, in] * [out, 1]
        return F.linear(x, w, self.bias)                              # x @ w.T + bias


# ---------------------------------------------------------------------------
# INT4, group-wise, packed two values per byte
# ---------------------------------------------------------------------------
def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack signed 4-bit values two-per-byte.

    Args:
        q: int8 tensor [..., N] with values in [-8, 7], N even
    Returns:
        uint8 tensor [..., N // 2]; even positions in the low nibble, odd in the high
    """
    u = (q + 8).to(torch.uint8)                # [..., N], signed [-8, 7] -> unsigned [0, 15]
    low, high = u[..., 0::2], u[..., 1::2]     # [..., N/2] each
    return low | (high << 4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_int4: uint8 [..., N // 2] -> int8 [..., N] in [-8, 7]."""
    low = packed & 0x0F                                    # [..., N/2]
    high = packed >> 4                                     # [..., N/2]
    u = torch.stack([low, high], dim=-1).flatten(-2)       # [..., N/2, 2] -> [..., N], interleaved
    return u.to(torch.int8) - 8


class Int4Linear(nn.Module):
    """nn.Linear replacement with group-wise int4 weights.

    Each row of the weight is split into groups of `group_size` input columns, and
    each group gets its own scale:
        weight_packed: uint8 [out_features, in_features // 2]
        scales:        float [out_features, in_features // group_size]
        bias:          float [out_features] or None
    The largest |w| in each group maps to +-7, so scale = max|group| / 7.

    Smaller groups follow the weights more closely (one outlier spoils fewer
    neighbours) but need more scales, so the model gets bigger.

    kernel="torch" rebuilds the full weight, then calls F.linear. kernel="triton" uses the
    fused GPU kernel in triton_int4.py. Same weights and same maths, up to rounding.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True, group_size: int = 128,
                 kernel: str = "torch"):
        super().__init__()
        if kernel not in ("torch", "triton"):
            raise ValueError(f"kernel must be 'torch' or 'triton', got {kernel!r}")
        if kernel == "triton":
            try:
                from . import triton_int4  # noqa: F401  fail here, not in the first forward
            except ImportError as e:
                raise ImportError("kernel='triton' needs Triton (Linux + NVIDIA GPU); use kernel='torch'") from e
        self.kernel = kernel
        if in_features % 2 or in_features % group_size:
            raise ValueError(f"in_features={in_features} must be even and divisible by group_size={group_size}")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("weight_packed", torch.zeros(out_features, in_features // 2, dtype=torch.uint8))
        self.register_buffer("scales", torch.ones(out_features, in_features // group_size))
        self.register_buffer("bias", torch.zeros(out_features) if bias else None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128, kernel: str = "torch") -> "Int4Linear":
        q = cls(linear.in_features, linear.out_features, linear.bias is not None, group_size, kernel)
        w = linear.weight.detach()                                 # [out, in]
        groups = w.float().unflatten(1, (-1, group_size))          # [out, G, group_size], G = in / group_size
        scales = groups.abs().amax(dim=-1).clamp_min(1e-8) / 7     # [out, G]
        ints = torch.round(groups / scales[..., None]).clamp(-8, 7).to(torch.int8)  # [out, G, group_size]

        q.weight_packed = pack_int4(ints.flatten(1))               # [out, in] -> [out, in/2]
        q.scales = scales.to(w.dtype)
        if linear.bias is not None:
            q.bias = linear.bias.detach().clone()
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [..., in_features] -> [..., out_features]"""
        if self.kernel == "triton":
            from .triton_int4 import int4_matmul

            return int4_matmul(x, self.weight_packed, self.scales, self.bias, self.group_size)
        ints = unpack_int4(self.weight_packed)                     # [out, in]
        groups = ints.unflatten(1, (-1, self.group_size)).to(self.scales.dtype)  # [out, G, group_size]
        w = (groups * self.scales[..., None]).flatten(1)           # * [out, G, 1] -> [out, in]
        return F.linear(x, w, self.bias)


# ---------------------------------------------------------------------------
def quantize_model(model: nn.Module, bits: int = 8, group_size: int = 128, kernel: str = "torch") -> nn.Module:
    """Replace every nn.Linear inside the transformer blocks with Int8Linear / Int4Linear.

    Leave embed_tokens alone (it is an nn.Embedding and is also the tied lm_head).
    `kernel` picks the INT4 forward: "torch" or "triton" (see Int4Linear).
    Returns the same model object, modified in place.
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    if kernel != "torch" and bits != 4:
        raise ValueError(f"kernel={kernel!r} only exists for bits=4")

    # list() because we replace modules while walking the tree.
    for parent in list(model.layers.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is nn.Linear:
                if bits == 8:
                    new = Int8Linear.from_linear(child)
                else:
                    new = Int4Linear.from_linear(child, group_size=group_size, kernel=kernel)
                setattr(parent, name, new)
    return model


def model_size_mb(model: nn.Module) -> float:
    """Total bytes of all parameters and buffers, in MB (plumbing, already written)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen:
            continue  # tied weights count once
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total / 1e6
