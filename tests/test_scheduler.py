"""Week 4: continuous batching must not change anyone's output.

test_helpers_* check the slot cache and model calls. test_step_* check Scheduler.step(),
one behaviour at a time.
"""

import pytest
import torch

from nukvah.generate import generate_cached
from nukvah.scheduler import Request, Scheduler
from tests.conftest import REAL, REAL_MODEL


def make_requests(specs, seed=3):
    """specs: (prompt length, max_new_tokens) per request."""
    g = torch.Generator().manual_seed(seed)
    return [
        Request(i, torch.randint(0, 512, (n,), generator=g).tolist(), max_new_tokens=m)
        for i, (n, m) in enumerate(specs)
    ]


def alone(model, r, eos=None):
    out = generate_cached(model, torch.tensor([r.prompt_ids]), r.max_new_tokens, eos_token_id=eos)
    return out[0, len(r.prompt_ids):].tolist()


def run(sched, limit=500):
    """Like run_until_done, but a step() that never finishes fails instead of hanging."""
    finished, steps = [], 0
    while sched.has_work():
        assert steps < limit, "step() is not making progress"
        finished.extend(sched.step())
        steps += 1
    return finished, steps


def test_helpers_slots_do_not_disturb_each_other(tiny_model):
    """Three slots of different lengths decode together, then slot 1 is reused."""
    a, b, c, d = make_requests([(5, 8), (17, 3), (2, 8), (4, 6)])
    want = {r.request_id: alone(tiny_model, r) for r in (a, b, c, d)}
    sched = Scheduler(tiny_model, max_batch_size=4, max_seq_len=24)  # slot 3 stays empty
    for slot, r in enumerate((a, b, c)):
        r.output_ids.append(sched._prefill(slot, r))
        sched.running[slot] = r
    for n in range(7):
        if n == 2:  # b has its 3 tokens: hand slot 1 to d
            assert b.output_ids == want[b.request_id]
            sched.cache.free(1)
            d.output_ids.append(sched._prefill(1, d))
            sched.running[1] = d
        for slot, token in sched._decode().items():
            sched.running[slot].output_ids.append(token)
    for r in (a, c, d):
        assert r.output_ids[: r.max_new_tokens] == want[r.request_id]


def test_helpers_unwritten_cache_columns_are_harmless(tiny_model, monkeypatch):
    """torch.empty returns whatever was in memory, which can be NaN. A short slot next to a
    long one exposes columns nobody wrote, and masking can't hide NaN (0 * NaN is NaN)."""
    real_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: real_empty(*a, **k).fill_(float("nan")))
    requests = make_requests([(20, 6), (3, 6)])
    sched = Scheduler(tiny_model, max_batch_size=3, max_seq_len=64)
    monkeypatch.undo()
    for r in requests:
        sched.add_request(r)
    run(sched)
    for r in requests:
        assert r.output_ids == alone(tiny_model, r), f"request {r.request_id} differs"


def test_helpers_reject_requests_that_cannot_fit(tiny_model):
    sched = Scheduler(tiny_model, max_batch_size=1, max_seq_len=10)
    sched.add_request(Request(0, [1] * 6, max_new_tokens=5))  # exactly fits
    with pytest.raises(ValueError):
        sched.add_request(Request(1, [1] * 6, max_new_tokens=6))


def test_step_1_one_request(tiny_model):
    (r,) = make_requests([(5, 6)])
    sched = Scheduler(tiny_model, max_batch_size=1, max_seq_len=64)
    sched.add_request(r)
    finished, _ = run(sched)
    assert finished == [r] and r.done
    assert r.output_ids == alone(tiny_model, r)


def test_step_2_only_one_new_token(tiny_model):
    (r,) = make_requests([(5, 1)])
    sched = Scheduler(tiny_model, max_batch_size=2, max_seq_len=64)
    sched.add_request(r)
    finished, _ = run(sched)
    assert finished == [r] and r.done
    assert r.output_ids == alone(tiny_model, r)


def test_step_3_stops_at_eos(tiny_model):
    requests = make_requests([(5, 10), (9, 10)])
    eos = alone(tiny_model, requests[0])[2]
    sched = Scheduler(tiny_model, max_batch_size=2, max_seq_len=64)
    for r in requests:
        r.eos_token_id = eos
        sched.add_request(r)
    run(sched)
    for r in requests:
        assert r.output_ids == alone(tiny_model, r, eos), f"request {r.request_id} differs"


def test_step_4_refills_free_slots(tiny_model):
    """One long request and four short ones in 2 slots. Static batching needs about 36
    steps; refilling the second slot as it frees up needs about 30."""
    requests = make_requests([(5, 30), (4, 3), (6, 3), (3, 3), (7, 3)])
    sched = Scheduler(tiny_model, max_batch_size=2, max_seq_len=64)
    for r in requests:
        sched.add_request(r)
    finished, steps = run(sched)
    assert len(finished) == 5
    assert steps <= 32, f"{steps} steps: are freed slots refilled while others still run?"


def test_scheduler_matches_single_request(tiny_model):
    g = torch.Generator().manual_seed(3)
    specs = [(5, 12), (17, 3), (9, 20), (2, 7), (11, 15), (20, 1), (6, 9)]  # (prompt len, new tokens)
    requests = [
        Request(i, torch.randint(0, 512, (n,), generator=g).tolist(), max_new_tokens=m)
        for i, (n, m) in enumerate(specs)
    ]

    expected = {}
    for r in requests:
        out = generate_cached(tiny_model, torch.tensor([r.prompt_ids]), r.max_new_tokens)
        expected[r.request_id] = out[0, len(r.prompt_ids):].tolist()

    sched = Scheduler(tiny_model, max_batch_size=3, max_seq_len=64)
    for r in requests:
        sched.add_request(r)
    finished = sched.run_until_done()

    assert len(finished) == len(requests)
    for r in finished:
        assert r.done
        assert r.output_ids == expected[r.request_id], f"request {r.request_id} differs"


@pytest.mark.real
@pytest.mark.skipif(not REAL, reason="set NUKVAH_REAL=1 to run against the real checkpoint")
def test_real_model_scheduler_matches_alone():
    """5 prompts through 2 slots on the real model, in fp32."""
    from transformers import AutoTokenizer

    from nukvah.model import from_pretrained

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(REAL_MODEL)
    model = from_pretrained(REAL_MODEL, dtype=torch.float32, device=device)
    texts = ["The capital of France is", "Hello", "List three prime numbers:",
             "Water boils at", "A KV cache makes text generation faster because"]
    sched = Scheduler(model, max_batch_size=2, max_seq_len=128)
    for i, (text, n) in enumerate(zip(texts, [32, 4, 16, 1, 24])):
        sched.add_request(Request(i, tok(text).input_ids, max_new_tokens=n))
    finished = sched.run_until_done()
    assert len(finished) == len(texts)
    for r in finished:
        print("\n---", texts[r.request_id], "->", tok.decode(r.output_ids))
        ids = torch.tensor([r.prompt_ids], device=device)
        ref = generate_cached(model, ids, r.max_new_tokens)[0, len(r.prompt_ids):]
        assert r.output_ids == ref.tolist()
