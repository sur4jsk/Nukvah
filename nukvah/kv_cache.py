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


class SlotCache:
    """KV storage for continuous batching: N slots, each filled to its own length.  (Week 4)

    Storage is the same as KVCache, [N, Hkv, Smax, Dh] per layer, but KVCache has one
    bookmark for the whole batch and this has one per row:

        slot 0   a b c d e . . .     lengths[0] = 5
        slot 1   f g . . . . . .     lengths[1] = 2   <- next token goes in column 2

    Two ways to use it with Model.forward:
      * prefill one slot:   model(prompt, kv_cache=cache.start_slot(i, T0))
      * decode every slot:  model(tokens, positions, kv_cache=cache, attn_mask=mask)
        with (positions, mask) from decode_inputs(), then grow(i) for the slots in use.
    """

    def __init__(self, model, num_slots: int, max_seq_len: int):
        self._full = KVCache.for_model(model, batch_size=num_slots, max_seq_len=max_seq_len)
        # KVCache starts as torch.empty, i.e. leftover memory that may hold NaN. That is safe
        # there because it only reads columns it has written. Here a short slot next to a
        # long one is read past its end, and the mask can't help: 0 * NaN is still NaN.
        for buf in self._full.k + self._full.v:
            buf.zero_()
        self.max_seq_len = max_seq_len
        self.lengths = [0] * num_slots
        self.device = self._full.k[0].device
        self._rows = torch.arange(num_slots, device=self.device)   # [N]
        self._cols = self._rows * 0                                # [N], set by decode_inputs

    def start_slot(self, slot: int, prompt_len: int) -> KVCache:
        """Hand slot `slot` to a new request. Returns an empty one-row KVCache that shares
        this slot's memory, so a normal prefill writes straight into it."""
        if prompt_len > self.max_seq_len:
            raise ValueError(f"prompt of {prompt_len} tokens > max_seq_len {self.max_seq_len}")
        view = KVCache.__new__(KVCache)
        view.k = [k[slot : slot + 1] for k in self._full.k]        # [1, Hkv, Smax, Dh] views
        view.v = [v[slot : slot + 1] for v in self._full.v]
        view.max_seq_len = self.max_seq_len
        view._pos = 0            # the previous owner's k/v get overwritten or masked out
        self.lengths[slot] = prompt_len
        return view

    def decode_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions [N, 1] and mask [N, 1, 1, S] for decoding one token in every slot,
        where S = longest slot + 1. Row i may see columns 0..lengths[i]."""
        self._cols = torch.tensor(self.lengths, device=self.device)        # [N]
        S = max(self.lengths) + 1
        mask = torch.arange(S, device=self.device) <= self._cols[:, None]  # [N, S]
        return self._cols[:, None], mask[:, None, None, :]

    @property
    def seq_len(self) -> int:
        return max(self.lengths)

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor):
        """Write k/v [N, Hkv, 1, Dh] at each row's own column, return the first S columns."""
        if self.seq_len + 1 > self.max_seq_len:
            raise ValueError(f"a slot is full ({self.max_seq_len} tokens)")
        K, V, S = self._full.k[layer_idx], self._full.v[layer_idx], self.seq_len + 1
        K[self._rows, :, self._cols] = k[:, :, 0]                  # [N, Hkv, Dh]
        V[self._rows, :, self._cols] = v[:, :, 0]
        return K[:, :, :S], V[:, :, :S]                            # [N, Hkv, S, Dh]

    def advance(self, T: int) -> None:
        """Called by Model.forward. Does nothing: only slots in use may move (see grow)."""

    def grow(self, slot: int) -> None:
        """Count the token just written to this slot. Unused slots are never grown, so
        whatever was written there is simply overwritten next time."""
        self.lengths[slot] += 1

    def free(self, slot: int) -> None:
        """The request in this slot is finished. No memory needs clearing."""
        self.lengths[slot] = 0
