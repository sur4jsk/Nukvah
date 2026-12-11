"""Greedy text generation."""

from __future__ import annotations

from typing import Optional

import torch

from .model import Model


@torch.no_grad()
def generate_naive(
    model: Model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Greedy decoding without a KV cache (recomputes the full sequence each step).

    Args:
        model: the language model.
        input_ids: [1, T0] prompt token ids.
        max_new_tokens: maximum number of tokens to generate.
        eos_token_id: if given, stop after this token is generated (it is kept).

    Returns:
        [1, T0 + n] token ids, n <= max_new_tokens.
    """
    ids = input_ids
    for _ in range(max_new_tokens):
        logits = model(ids)                                      # [1, T, V]
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [1, 1]
        ids = torch.cat([ids, next_id], dim=1)
        if eos_token_id is not None and next_id.item() == eos_token_id:
            break
    return ids


@torch.no_grad()
def generate_cached(
    model: Model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Greedy generation WITH a KV cache.  (Week 2)

    Same contract as generate_naive, and the output must be identical
    (tests/test_parity.py::test_cached_equals_naive checks this).

    Two phases:
      1. prefill: run the whole prompt [1, T0] once, filling the cache.
      2. decode:  feed only the newest token [1, 1] each step.

    Hint: create the cache with max_seq_len = T0 + max_new_tokens.
    Hint: during decode, what position does the new token have?
    """
    from .kv_cache import KVCache

    T0 = input_ids.shape[1]
    cache = KVCache.for_model(model, batch_size=1, max_seq_len=T0 + max_new_tokens)

    logits = model(input_ids, kv_cache=cache)                    # prefill: [1, T0, V]
    ids = input_ids
    for step in range(max_new_tokens):
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [1, 1]
        ids = torch.cat([ids, next_id], dim=1)
        if eos_token_id is not None and next_id.item() == eos_token_id:
            break
        if step < max_new_tokens - 1:                            # skip a wasted last forward
            logits = model(next_id, kv_cache=cache)              # decode: [1, 1, V]
    return ids
