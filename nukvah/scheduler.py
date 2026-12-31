"""Continuous batching scheduler.  (Week 4)

Static batching: start B requests together, wait until the LONGEST finishes, then
start the next B. Short requests sit idle inside the batch.

Continuous batching (Orca, vLLM): after every decode step, retire finished requests
and admit waiting ones into the free slots, so the GPU batch stays full.

Reading: vLLM / PagedAttention paper (Kwon et al., 2023) sections 1-4, and the
Anyscale blog post "How continuous batching enables 23x throughput in LLM inference".

Get batched decode working FIRST (padding + per-row positions + attn_mask in
Model.forward), and only then build the Scheduler on top of it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import torch

from .kv_cache import SlotCache
from .model import Model


@dataclass
class Request:
    """One generation request (plumbing)."""

    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    eos_token_id: Optional[int] = None
    output_ids: list[int] = field(default_factory=list)
    done: bool = False


class Scheduler:
    """Admit -> decode one step for every running request -> retire. Repeat.

    Invariant to test (tests/test_scheduler.py): every request's output must equal
    what generate_cached produces for that request alone.
    """

    def __init__(self, model: Model, max_batch_size: int = 8, max_seq_len: int = 1024):
        self.model = model
        self.cache = SlotCache(model, max_batch_size, max_seq_len)
        self.waiting: deque[Request] = deque()                         # first come, first served
        self.running: list[Optional[Request]] = [None] * max_batch_size  # slot -> request

    # ------------------------------------------------------------- queue (plumbing)
    def add_request(self, request: Request) -> None:
        """Queue a request. It starts running at the next step() with a free slot."""
        if not request.prompt_ids or request.max_new_tokens < 1:
            raise ValueError("a request needs a non-empty prompt and max_new_tokens >= 1")
        # The last generated token is never fed back, so it needs no cache column.
        need = len(request.prompt_ids) + request.max_new_tokens - 1
        if need > self.cache.max_seq_len:
            raise ValueError(f"request needs {need} cache columns, slots have {self.cache.max_seq_len}")
        self.waiting.append(request)

    def has_work(self) -> bool:
        return bool(self.waiting) or any(r is not None for r in self.running)

    # ---------------------------------------------------- model calls (plumbing)
    @torch.no_grad()
    def _prefill(self, slot: int, request: Request) -> int:
        """Run the whole prompt in `slot` and return the request's first new token.

        Does not touch request.output_ids, self.running or self.waiting.
        """
        ids = torch.tensor([request.prompt_ids], device=self.cache.device)       # [1, T0]
        logits = self.model(ids, kv_cache=self.cache.start_slot(slot, ids.shape[1]))
        return int(logits[0, -1].argmax())                                       # [1, T0, V]

    @torch.no_grad()
    def _decode(self) -> dict[int, int]:
        """One forward pass for all running requests. Returns {slot: next token}.

        Feeds each running request's output_ids[-1], so that list must be up to date.
        Needs at least one running request. Does not touch output_ids, running or waiting.
        """
        slots = [i for i, r in enumerate(self.running) if r is not None]
        if not slots:
            raise RuntimeError("_decode() was called with no running requests")
        tokens = torch.zeros(len(self.running), 1, dtype=torch.long, device=self.cache.device)
        for i in slots:
            tokens[i, 0] = self.running[i].output_ids[-1]                        # [N, 1]
        positions, mask = self.cache.decode_inputs()                  # [N, 1], [N, 1, 1, S]
        logits = self.model(tokens, positions, kv_cache=self.cache, attn_mask=mask)  # [N, 1, V]
        best = logits[:, -1].argmax(dim=-1).tolist()                             # N ints
        for i in slots:
            self.cache.grow(i)
        return {i: best[i] for i in slots}

    # ---------------------------------------------------------------- scheduling
    def _add_token(self, slot: int, token: int) -> bool:
        """Give `token` to the request in `slot`. If that finishes it, free the slot.
        Returns True if the request finished."""
        request = self.running[slot]
        request.output_ids.append(token)
        hit_limit = len(request.output_ids) >= request.max_new_tokens
        hit_eos = token == request.eos_token_id
        if hit_limit or hit_eos:
            request.done = True
            self.running[slot] = None
            self.cache.free(slot)
        return request.done

    def step(self) -> list[Request]:
        """Run one scheduling iteration: admit, decode once, retire.

        Returns the requests that finished during this step.
        """
        finished: list[Request] = []

        # 1. Admit: fill every free slot from the front of the queue.
        for slot in range(len(self.running)):
            # `while`, not `if`: a request that wants 1 token is finished by its prefill,
            # so the slot is free again and the next request can have it right away.
            while self.running[slot] is None and self.waiting:
                request = self.waiting.popleft()
                self.running[slot] = request
                if self._add_token(slot, self._prefill(slot, request)):
                    finished.append(request)

        # 2. Decode: one forward pass gives every running request one more token.
        if any(r is not None for r in self.running):
            for slot, token in self._decode().items():
                request = self.running[slot]
                # 3. Retire: _add_token frees the slot, so the next step() can refill it.
                if self._add_token(slot, token):
                    finished.append(request)

        return finished

    def run_until_done(self) -> list[Request]:
        """Drive step() until all requests are finished (plumbing)."""
        finished: list[Request] = []
        while self.has_work():
            finished.extend(self.step())
        return sorted(finished, key=lambda r: r.request_id)
