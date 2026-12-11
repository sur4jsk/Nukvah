"""Key/value cache.  (Week 2)

Without a cache, generating token t recomputes k and v for all t previous tokens.
The cache stores them once so each decode step only computes k/v for the new token.

Memory per token = 2 (k and v) x layers x Hkv x Dh x bytes_per_element.
Work out this number for Qwen2.5-0.5B in fp16 and write it in your notes.
"""

from __future__ import annotations

import torch


class KVCache:
    """Preallocated per-layer key/value storage.

    Storage layout (one k and one v tensor per layer):
        k[layer]: [B, Hkv, max_seq_len, Dh]
        v[layer]: [B, Hkv, max_seq_len, Dh]

    Preallocate everything in __init__ and write into slices. Do NOT grow the
    tensors with torch.cat every step. (Why is torch.cat in a loop slow? Think about
    how many bytes get copied over N steps.)
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ):
        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)  # [B, Hkv, Smax, Dh]
        self.k = [torch.empty(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.v = [torch.empty(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.max_seq_len = max_seq_len
        self._pos = 0  # positions filled so far (the "bookmark")

    @classmethod
    def for_model(cls, model, batch_size: int, max_seq_len: int) -> "KVCache":
        """Convenience constructor (plumbing): sizes the cache from a Model."""
        cfg = model.config
        p = next(model.parameters())
        return cls(
            num_layers=cfg.num_hidden_layers,
            batch_size=batch_size,
            num_kv_heads=cfg.num_key_value_heads,
            max_seq_len=max_seq_len,
            head_dim=cfg.head_dim,
            dtype=p.dtype,
            device=p.device,
        )

    @property
    def seq_len(self) -> int:
        """Number of positions already stored (S before this forward call)."""
        return self._pos

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new keys/values for one layer and return everything stored so far.

        Args:
            k, v: [B, Hkv, T, Dh] for the T new tokens
        Returns:
            k_all, v_all: [B, Hkv, S + T, Dh]  (views into the storage, no copy)

        Careful: every layer calls update() during the same forward pass, but the
        sequence length should only advance once per forward pass. Where do you
        advance it? (One option: an explicit `advance(T)` called by Model.forward.)
        """
        S, T = self._pos, k.shape[2]
        if S + T > self.max_seq_len:
            raise ValueError(f"KV cache full: {S} + {T} > {self.max_seq_len}")
        self.k[layer_idx][:, :, S : S + T] = k
        self.v[layer_idx][:, :, S : S + T] = v
        return self.k[layer_idx][:, :, : S + T], self.v[layer_idx][:, :, : S + T]

    def advance(self, T: int) -> None:
        """Move the fill counter by T. Call once per forward pass, after all layers."""
        self._pos += T

    def reset(self) -> None:
        """Forget everything (reuse the buffers for a new prompt)."""
        self._pos = 0  # old data stays in the buffers but is never read past seq_len
