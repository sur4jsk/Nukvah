"""Text generation loops.  (generate_naive: week 1, generate_cached: week 2.)

Both functions do greedy decoding (always pick the argmax token) so that the output
is deterministic and can be compared token-for-token against Hugging Face.
"""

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
    """Greedy generation WITHOUT a KV cache.

    Args:
        input_ids:      LongTensor [1, T0] (the prompt)
        max_new_tokens: number of tokens to generate
        eos_token_id:   stop early once this token is produced (it is kept in the output)
    Returns:
        LongTensor [1, T0 + n] with n <= max_new_tokens

    Every step re-runs the whole sequence through the model and only uses the logits
    of the LAST position ([1, T, V] -> [1, V]).

    Question to answer in your notes: if the prompt is T0 tokens, how many token
    positions in total does this loop push through the model to generate N tokens?
    """
    ids = input_ids                                     # [1, T0]
    for _ in range(max_new_tokens):
        logits = model(ids)                             # [1, T, V]  re-runs EVERY token
        next_logits = logits[:, -1, :]                  # [1, V]     only the last position
        next_id = next_logits.argmax(dim=-1, keepdim=True)  # [1, 1]  greedy: highest score
        ids = torch.cat([ids, next_id], dim=1)          # [1, T+1]   append and go again
        if eos_token_id is not None and next_id.item() == eos_token_id:
            break                                       # EOS is kept in the output
    return ids                                          # [1, T0 + n]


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
    # TODO
    raise NotImplementedError("TODO: generate_cached")
