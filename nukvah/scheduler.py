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

from dataclasses import dataclass, field
from typing import Optional

import torch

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
        # TODO: queues for waiting / running requests, and your KV storage
        raise NotImplementedError("TODO: Scheduler.__init__")

    def add_request(self, request: Request) -> None:
        """Queue a request. It starts running at the next step() with a free slot."""
        # TODO
        raise NotImplementedError("TODO: Scheduler.add_request")

    def step(self) -> list[Request]:
        """Run one scheduling iteration. Returns the requests that finished this step.

        Guiding questions:
          * A newly admitted request needs a prefill of its whole prompt, while the
            running ones need one decode token each. Do you do them in the same
            forward call or separately? (Simplest correct answer first.)
          * When a request in slot i finishes, what happens to its rows in the cache?
        """
        # TODO
        raise NotImplementedError("TODO: Scheduler.step")

    def has_work(self) -> bool:
        # TODO
        raise NotImplementedError("TODO: Scheduler.has_work")

    def run_until_done(self) -> list[Request]:
        """Drive step() until all requests are finished (plumbing)."""
        finished: list[Request] = []
        while self.has_work():
            finished.extend(self.step())
        return sorted(finished, key=lambda r: r.request_id)
