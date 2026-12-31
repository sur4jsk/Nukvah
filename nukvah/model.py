"""Qwen2 decoder-only transformer implemented in plain PyTorch.

Shape legend: B batch, T tokens in this call, S total tokens attended to (incl. cache),
D hidden size, H query heads, Hkv key/value heads, Dh head dim, F MLP size, V vocab.

Module and parameter names mirror Hugging Face's Qwen2 implementation so that
checkpoints load by name (see `load_from_hf`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

if TYPE_CHECKING:
    from .kv_cache import KVCache

# Attention backend: "sdpa" = F.scaled_dot_product_attention (fused kernel),
# "manual" = the hand-written softmax(QK^T/sqrt(Dh))V from Week 1. Same maths.
ATTN_IMPL = "sdpa"


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (Zhang & Sennrich, 2019).

    Normalisation is computed in float32 and cast back to the input dtype.
    Shape: [..., D] -> [..., D].
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)


def rope_cos_sin(
    positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute rotary position embedding tables (rotate-half layout).

    Args:
        positions: [B, T] absolute token positions.
        head_dim: Dh.
        theta: RoPE base frequency.
        dtype: output dtype. Angles are always computed in float32.

    Returns:
        (cos, sin), each [B, T, Dh].
    """
    i2 = torch.arange(0, head_dim, 2, device=positions.device).float()  # [Dh/2]
    freqs = 1.0 / (theta ** (i2 / head_dim))                            # [Dh/2]
    angles = positions.float()[..., None] * freqs                       # [B, T, Dh/2]
    angles = torch.cat([angles, angles], dim=-1)                        # [B, T, Dh]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to queries or keys.

    Args:
        x: [B, H, T, Dh] (H may be Hkv for keys).
        cos, sin: [B, T, Dh] from `rope_cos_sin`.

    Returns:
        [B, H, T, Dh].
    """
    cos = cos.unsqueeze(1)                     # [B, 1, T, Dh]
    sin = sin.unsqueeze(1)                     # [B, 1, T, Dh]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]      # [B, H, T, Dh/2]
    rotated = torch.cat([-x2, x1], dim=-1)     # [B, H, T, Dh]
    return x * cos + rotated * sin


def build_attn_mask(real: torch.Tensor, T: int) -> torch.Tensor:
    """Combine the causal rule with "never look at padding" for a batch of T new tokens.

    Args:
        real: bool [B, S], True where a column holds a real token, False for padding.
            Covers the cached columns and the T new ones.
        T: number of query tokens in this call (the last T of the S columns).

    Returns:
        bool [B, 1, T, S], True = query may attend to key. The 1 broadcasts over heads.
    """
    S = real.shape[1]
    ones = torch.ones(T, S, dtype=torch.bool, device=real.device)
    causal = ones.tril(diagonal=S - T)                      # [T, S]
    itself = causal & ones.triu(diagonal=S - T)             # [T, S] query i -> column S-T+i
    # A padding query has no real token to its left. Softmax over a row of all -inf is
    # NaN, and NaN * 0 is still NaN, so it would spread to real tokens in the next
    # layer. Letting every query see itself keeps padding finite; nobody reads it.
    allowed = (causal & real[:, None, :]) | itself          # [B, T, S]
    return allowed[:, None]                                 # [B, 1, T, S]


class MLP(nn.Module):
    """SwiGLU feed-forward network (Shazeer, 2020). Shape: [B, T, D] -> [B, T, D]."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    """Causal self-attention with grouped-query attention (GQA) and RoPE.

    Qwen2 uses biases on the q/k/v projections but not on the output projection.

    Args (forward):
        x: [B, T, D].
        cos, sin: [B, T, Dh] rotary tables.
        kv_cache: optional KVCache; this call's k/v are appended and attention
            runs over all S cached positions.
        layer_idx: which layer's slot in the cache to use.
        attn_mask: optional bool [B, 1, T, S] from `build_attn_mask`, True = may attend.
            It must already include causality. None means plain causal attention.

    Returns:
        [B, T, D].
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        D = config.hidden_size
        self.q_proj = nn.Linear(D, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(D, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(D, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, D, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional["KVCache"] = None,
        layer_idx: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, Hkv, Dh = self.num_heads, self.num_kv_heads, self.head_dim

        q = self.q_proj(x).view(B, T, H, Dh).transpose(1, 2)      # [B, H, T, Dh]
        k = self.k_proj(x).view(B, T, Hkv, Dh).transpose(1, 2)    # [B, Hkv, T, Dh]
        v = self.v_proj(x).view(B, T, Hkv, Dh).transpose(1, 2)    # [B, Hkv, T, Dh]

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            # Store this call's (already rotated) k/v; get back all S = S_old + T positions.
            k, v = kv_cache.update(layer_idx, k, v)               # [B, Hkv, S, Dh]

        # Share each kv head across n_rep query heads.
        k = k.repeat_interleave(self.n_rep, dim=1)                # [B, H, S, Dh]
        v = v.repeat_interleave(self.n_rep, dim=1)                # [B, H, S, Dh]
        S = k.shape[2]

        if ATTN_IMPL == "sdpa":
            if attn_mask is not None:  # padded batch: causal + padding, built once in Model
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            elif T == S:  # prefill / no cache: plain causal triangle
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            elif T == 1:  # decode: the single new token sees every key, no mask
                out = F.scaled_dot_product_attention(q, k, v)
            else:         # chunk on top of a cache: is_causal would align top-left (wrong)
                causal = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal)
        else:
            scores = (q @ k.transpose(-2, -1)) / (Dh ** 0.5)      # [B, H, T, S]
            allowed = attn_mask
            if allowed is None:
                # Query i is at absolute position S - T + i.
                allowed = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            scores = scores.masked_fill(~allowed, float("-inf"))
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # [B, H, T, S]
            out = probs @ v                                        # [B, H, T, Dh]
        out = out.transpose(1, 2).reshape(B, T, H * Dh)           # [B, T, H*Dh]
        return self.o_proj(out)                                    # [B, T, D]


class Block(nn.Module):
    """Pre-norm decoder layer: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional["KVCache"] = None,
        layer_idx: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache, layer_idx, attn_mask)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Model(nn.Module):
    """Qwen2 causal language model with tied input/output embeddings.

    Args (forward):
        input_ids: [B, T] token ids.
        positions: [B, T] token positions. Defaults to S..S+T-1, where S is the
            number of tokens already in kv_cache (0 without a cache). With attn_mask,
            each row instead counts only its own real tokens.
        kv_cache: optional KVCache, filled in place and advanced by T.
        attn_mask: optional bool [B, S + T], True = real token, False = padding. Covers
            cached and new columns. None means no row has padding. A 4-D bool mask
            [B, 1, T, S] is used as it is, and then `positions` is required (SlotCache
            does this, because its rows are filled to different columns).

    Returns:
        Logits [B, T, V].
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        kv_cache: Optional["KVCache"] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T = input_ids.shape
        S = kv_cache.seq_len if kv_cache is not None else 0
        mask = None
        if attn_mask is not None and attn_mask.dim() == 4:
            if positions is None:
                raise ValueError("a 4-D attn_mask needs explicit positions")
            mask = attn_mask
        elif attn_mask is not None:
            if attn_mask.shape != (B, S + T):
                raise ValueError(f"attn_mask is {tuple(attn_mask.shape)}, expected {(B, S + T)}")
            attn_mask = attn_mask.bool()
            mask = build_attn_mask(attn_mask, T)                   # [B, 1, T, S + T]
            if positions is None:
                # Count real tokens so far, minus 1: [0,0,1,1,1] -> [.,.,0,1,2].
                positions = (attn_mask.cumsum(dim=1) - 1).clamp(min=0)[:, -T:]  # [B, T]
        elif positions is None:
            positions = torch.arange(S, S + T, device=input_ids.device).expand(B, T)

        x = self.embed_tokens(input_ids)                           # [B, T, D]
        cos, sin = rope_cos_sin(
            positions, self.config.head_dim, self.config.rope_theta, dtype=x.dtype
        )                                                          # [B, T, Dh]
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, kv_cache, i, mask)
        if kv_cache is not None:
            kv_cache.advance(T)  # once per forward pass, after every layer has written
        x = self.norm(x)
        return x @ self.embed_tokens.weight.T                      # [B, T, V]


def load_from_hf(hf_model, dtype: Optional[torch.dtype] = None, device=None) -> Model:
    """Build a Model from a transformers Qwen2ForCausalLM and copy its weights."""
    config = ModelConfig.from_hf(hf_model.config)
    model = Model(config)

    state = {}
    for name, tensor in hf_model.state_dict().items():
        if "rotary_emb" in name:
            continue  # RoPE tables are computed, not learned
        if name == "lm_head.weight" and config.tie_word_embeddings:
            continue  # tied to embed_tokens
        if name.startswith("model."):
            name = name[len("model.") :]
        state[name] = tensor

    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            "Checkpoint parameter names do not match the model.\n"
            f"  Missing from checkpoint: {result.missing_keys[:8]}\n"
            f"  Unexpected in checkpoint: {result.unexpected_keys[:8]}"
        )
    if dtype is not None or device is not None:
        model = model.to(device=device, dtype=dtype)
    return model.eval()


def from_pretrained(
    name: str = "Qwen/Qwen2.5-0.5B-Instruct", dtype: torch.dtype = torch.float32, device="cpu"
) -> Model:
    """Download a Hugging Face checkpoint and load it into a Model."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model = load_from_hf(hf, dtype=dtype, device=device)
    del hf
    return model
