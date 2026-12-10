"""Qwen2 forward pass, written from scratch.  (Week 1, extended in weeks 2 and 4.)

You write everything marked TODO. Work top to bottom and re-run
`pytest tests -x -q` after each piece:

    RMSNorm -> rope_cos_sin / apply_rope -> MLP -> Attention -> Block -> Model

Shape legend (see config.py): B batch, T tokens in this call, S total tokens incl.
cache, D hidden, H query heads, Hkv kv heads, Dh head dim, F mlp size, V vocab.

IMPORTANT: the attribute names listed in each docstring must match exactly.
`load_from_hf` copies Hugging Face weights into your modules by name, e.g.
HF's `model.layers.3.self_attn.q_proj.weight` -> your `layers[3].self_attn.q_proj.weight`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

if TYPE_CHECKING:
    from .kv_cache import KVCache


# ---------------------------------------------------------------------------
# 1. RMSNorm
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root-mean-square layer norm.

    Required attributes:
        weight: nn.Parameter of shape [dim]

    forward: x [..., dim] -> [..., dim]

    Reading: "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019), eq. 4.
    Hint: unlike LayerNorm there is no mean subtraction and no bias.
    Hint: compute the normalisation in float32, then cast back to the input dtype
          (this matters once you run in fp16 on the GPU).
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


# ---------------------------------------------------------------------------
# 2. Rotary position embeddings (RoPE)
# ---------------------------------------------------------------------------
def rope_cos_sin(
    positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute the RoPE rotation for each position.

    Args:
        positions: LongTensor [B, T] - absolute position of every token.
                   (Week 1: just arange(T) for every row. Week 2: offset by the cache
                   length. Week 4: different per row.)
        head_dim:  Dh
        theta:     base frequency (config.rope_theta, 1e6 for Qwen2.5)

    Returns:
        cos, sin: each [B, T, Dh], in `dtype`.

    Reading: RoFormer paper, section 3.2 (eq. 15) - one frequency per pair of dims.
    Hint: there are Dh/2 distinct frequencies. Qwen2 (like Llama in HF) uses the
          "rotate-half" layout: dimension i is paired with dimension i + Dh/2,
          NOT with i+1. So cos/sin of width Dh are the Dh/2 frequencies repeated twice.
    Hint: compute the angles in float32 even if the model runs in fp16.
    """
    i2 = torch.arange(0, head_dim, 2, device=positions.device).float()           # [Dh/2]  0,2,4,...  the "2i" values
    freqs = 1.0 / (theta ** (i2 / head_dim))            # [Dh/2]  one speed per pair: fast to slow
    angles = positions.float()[..., None] * freqs       # [B,T,1]*[Dh/2] -> [B,T,Dh/2]  angle = pos x speed
    angles = torch.cat([angles, angles], dim=-1)        # [B,T,Dh]  repeat, because dim i pairs with i+Dh/2
    return angles.cos().to(dtype), angles.sin().to(dtype)   # each [B,T,Dh]



def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate queries or keys by their position.

    Args:
        x:   [B, H or Hkv, T, Dh]
        cos: [B, T, Dh]
        sin: [B, T, Dh]
    Returns:
        [B, H or Hkv, T, Dh]

    Guiding question: cos/sin have no head dimension. Where do you need to insert one
    so they broadcast against x?
    """
    cos = cos.unsqueeze(1)                     # [B, T, Dh] -> [B, 1, T, Dh]  broadcast over heads
    sin = sin.unsqueeze(1)                     # [B, 1, T, Dh]
    half = x.shape[-1] // 2                    # Dh/2
    x1, x2 = x[..., :half], x[..., half:]      # each [B, H, T, Dh/2]
    rotated = torch.cat([-x2, x1], dim=-1)     # rotate_half(x): [B, H, T, Dh]
    return x * cos + rotated * sin             # [B, H, T, Dh]


# ---------------------------------------------------------------------------
# 3. MLP (SwiGLU)
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """SwiGLU feed-forward block.

    Required attributes (all nn.Linear, bias=False):
        gate_proj: D -> F
        up_proj:   D -> F
        down_proj: F -> D

    forward: x [B, T, D] -> [B, T, D]

    Reading: "GLU Variants Improve Transformer" (Shazeer, 2020), the SwiGLU row.
    Hint: SiLU is applied to exactly one of the two D->F projections.
    """

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)   # D -> F
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)     # D -> F
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)   # F -> D

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x [B, T, D] -> gate, up [B, T, F] -> product [B, T, F] -> out [B, T, D]
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# 4. Attention (grouped-query, causal)
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    """Multi-head causal self-attention with grouped-query attention (GQA).

    Required attributes:
        q_proj: nn.Linear  D -> H*Dh    (bias=True  - Qwen2 has q/k/v biases)
        k_proj: nn.Linear  D -> Hkv*Dh  (bias=True)
        v_proj: nn.Linear  D -> Hkv*Dh  (bias=True)
        o_proj: nn.Linear  H*Dh -> D    (bias=False)

    forward:
        x:          [B, T, D]
        cos, sin:   [B, T, Dh]       from rope_cos_sin
        kv_cache:   None in week 1. Week 2: write this layer's new k/v into the cache
                    and attend over everything stored so far ([B, Hkv, S, Dh]).
        layer_idx:  which layer this is (to index the cache)
        attn_mask:  None in weeks 1-3. Week 4: [B, S] with 1 for real tokens and 0
                    for padding, so padded positions are never attended to.
        returns     [B, T, D]

    The shape journey you need to get right:
        q: [B, T, H*Dh]   -> [B, H, T, Dh]
        k: [B, T, Hkv*Dh] -> [B, Hkv, T, Dh]   (then RoPE on q and k, not v)
        scores = q @ k^T / sqrt(Dh) -> [B, H, T, S]
        causal mask, softmax, @ v   -> [B, H, T, Dh] -> [B, T, H*Dh] -> o_proj

    Guiding questions:
      * q has H heads but k/v only have Hkv. Each k/v head is shared by H // Hkv query
        heads. How do you make the shapes line up? (look at torch.repeat_interleave)
      * Week 2: with a cache, T (queries) != S (keys). Query i sits at absolute
        position S - T + i. Which keys may it see?
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads        # H
        self.num_kv_heads = config.num_key_value_heads     # Hkv
        self.head_dim = config.head_dim                    # Dh
        self.n_rep = self.num_heads // self.num_kv_heads   # query heads per kv head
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
        if kv_cache is not None or attn_mask is not None:
            raise NotImplementedError("Week 2/4: KV cache and padding mask not written yet")
        B, T, _ = x.shape
        H, Hkv, Dh = self.num_heads, self.num_kv_heads, self.head_dim

        # 1. project, then split the last dim into heads and move heads before time
        q = self.q_proj(x).view(B, T, H, Dh).transpose(1, 2)      # [B, H, T, Dh]
        k = self.k_proj(x).view(B, T, Hkv, Dh).transpose(1, 2)    # [B, Hkv, T, Dh]
        v = self.v_proj(x).view(B, T, Hkv, Dh).transpose(1, 2)    # [B, Hkv, T, Dh]

        # 2. RoPE on q and k only (v carries content, not position)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 3. GQA: each kv head serves n_rep query heads -> copy it n_rep times
        k = k.repeat_interleave(self.n_rep, dim=1)                # [B, H, S, Dh]
        v = v.repeat_interleave(self.n_rep, dim=1)                # [B, H, S, Dh]
        S = k.shape[2]

        # 4. scaled dot-product scores
        scores = (q @ k.transpose(-2, -1)) / (Dh ** 0.5)          # [B, H, T, S]

        # 5. causal mask: query i (absolute pos S-T+i) may see keys 0..S-T+i
        causal = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
        scores = scores.masked_fill(~causal, float("-inf"))       # [B, H, T, S]

        # 6. softmax in float32 for stability, then weight the values
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # [B, H, T, S]
        out = probs @ v                                            # [B, H, T, Dh]

        # 7. merge heads back and project out
        out = out.transpose(1, 2).reshape(B, T, H * Dh)           # [B, T, H*Dh]
        return self.o_proj(out)                                    # [B, T, D]


# ---------------------------------------------------------------------------
# 5. Transformer block
# ---------------------------------------------------------------------------
class Block(nn.Module):
    """One pre-norm decoder layer.

    Required attributes:
        input_layernorm:          RMSNorm(D)
        self_attn:                Attention
        post_attention_layernorm: RMSNorm(D)
        mlp:                      MLP(D, F)

    forward: x [B, T, D] -> [B, T, D]   (same extra args as Attention, passed through)

    Hint: "pre-norm" means the norm is applied to the input of each sub-layer, and the
    residual connection adds the sub-layer output back onto the un-normalised x.
    """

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
        # 1. "talk to friends": attention on the normalised x, add the result back
        h = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache, layer_idx, attn_mask)
        x = x + h                                                  # [B, T, D]
        # 2. "think alone": MLP on the normalised x, add the result back
        x = x + self.mlp(self.post_attention_layernorm(x))         # [B, T, D]
        return x


# ---------------------------------------------------------------------------
# 6. The full model
# ---------------------------------------------------------------------------
class Model(nn.Module):
    """Qwen2 decoder-only language model.

    Required attributes:
        config:       the ModelConfig
        embed_tokens: nn.Embedding(V, D)
        layers:       nn.ModuleList of config.num_hidden_layers Blocks
        norm:         RMSNorm(D)      (final norm)
    Do NOT create a separate lm_head: Qwen2.5-0.5B ties it to embed_tokens.weight.

    forward:
        input_ids: LongTensor [B, T]
        positions: LongTensor [B, T] or None. If None, use 0..T-1 for every row
                   (week 2: start from kv_cache length instead of 0).
        kv_cache:  None or a KVCache (week 2)
        attn_mask: None or [B, S] padding mask (week 4)
        returns    logits [B, T, V]

    Guiding question: the output projection reuses embed_tokens.weight ([V, D]).
    Which matmul turns h [B, T, D] into logits [B, T, V] with it?
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)   # [V, D]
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
        if positions is None:
            # Week 1: 0..T-1 for every row. (Week 2: start from the cache length.)
            positions = torch.arange(T, device=input_ids.device).expand(B, T)   # [B, T]

        x = self.embed_tokens(input_ids)                           # [B, T, D]
        # one cos/sin table, shared by all layers
        cos, sin = rope_cos_sin(
            positions, self.config.head_dim, self.config.rope_theta, dtype=x.dtype
        )                                                          # each [B, T, Dh]
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, kv_cache, i, attn_mask)         # [B, T, D]
        x = self.norm(x)                                           # [B, T, D]
        # tied LM head: reuse the embedding matrix [V, D] -> x @ W^T
        return x @ self.embed_tokens.weight.T                      # [B, T, V]


# ---------------------------------------------------------------------------
# Weight loading (plumbing, already written)
# ---------------------------------------------------------------------------
def load_from_hf(hf_model, dtype: Optional[torch.dtype] = None, device=None) -> Model:
    """Build your Model from a transformers Qwen2ForCausalLM and copy its weights."""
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
            "Weight names don't line up with your modules. Check the 'Required attributes' "
            "in model.py docstrings.\n"
            f"  In your model but not in HF (missing):  {result.missing_keys[:8]}\n"
            f"  In HF but not in your model (unexpected): {result.unexpected_keys[:8]}"
        )
    if dtype is not None or device is not None:
        model = model.to(device=device, dtype=dtype)
    return model.eval()


def from_pretrained(
    name: str = "Qwen/Qwen2.5-0.5B-Instruct", dtype: torch.dtype = torch.float32, device="cpu"
) -> Model:
    """Download a Hugging Face checkpoint and load it into your Model."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model = load_from_hf(hf, dtype=dtype, device=device)
    del hf
    return model
