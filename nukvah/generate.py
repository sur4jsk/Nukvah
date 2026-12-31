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


@torch.no_grad()
def generate_batch(
    model: Model,
    prompts: list[list[int]],
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
    pad_token_id: int = 0,
) -> list[list[int]]:
    """Greedy generation for several prompts of different lengths at once.  (Week 4)

    This is static batching: all rows start together and the loop runs until the
    slowest one is done. Each row's output equals generate_cached on that prompt alone.

    Prompts are padded on the LEFT, so every row's newest token is in the last column:
        [ . . . a b ]
        [ c d e f g ]

    Args:
        prompts: B lists of token ids, each non-empty.
        max_new_tokens: maximum number of tokens to generate per row.
        eos_token_id: if given, a row stops after generating this token (it is kept).
        pad_token_id: filler id. Its value never matters, because it is masked out.

    Returns:
        B lists of token ids: prompt + generated tokens, without padding.
    """
    from .kv_cache import KVCache

    if not prompts or any(len(p) == 0 for p in prompts):
        raise ValueError("prompts must be a non-empty list of non-empty token lists")
    device = next(model.parameters()).device
    B, T0 = len(prompts), max(len(p) for p in prompts)
    Smax = T0 + max_new_tokens

    ids = torch.full((B, T0), pad_token_id, dtype=torch.long, device=device)  # [B, T0]
    real = torch.ones(B, Smax, dtype=torch.bool, device=device)               # [B, Smax]
    for i, p in enumerate(prompts):
        ids[i, T0 - len(p) :] = torch.tensor(p, device=device)
        real[i, : T0 - len(p)] = False  # generated columns stay True

    outputs = [list(p) for p in prompts]
    done = [False] * B
    cache = KVCache.for_model(model, batch_size=B, max_seq_len=Smax)
    next_ids = ids  # the first forward pass is the prefill
    for S in range(T0, Smax):  # S = columns filled after this forward pass
        logits = model(next_ids, kv_cache=cache, attn_mask=real[:, :S])       # [B, T, V]
        next_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)              # [B, 1]
        for i, token in enumerate(next_ids[:, 0].tolist()):
            if done[i]:
                continue  # a finished row still costs compute; its tokens are dropped
            outputs[i].append(token)
            done[i] = token == eos_token_id
        if all(done):
            break
    return outputs
