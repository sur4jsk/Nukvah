"""Week 4, stage 1: a row in a padded batch must behave as if it were alone."""

import pytest
import torch

import nukvah.model as m
from nukvah.generate import generate_batch, generate_cached
from nukvah.kv_cache import KVCache
from tests.conftest import REAL, REAL_MODEL

ATOL = 1e-4
LENGTHS = [5, 12, 1, 9]


@pytest.fixture
def prompts():
    g = torch.Generator().manual_seed(2)
    return [torch.randint(0, 512, (n,), generator=g).tolist() for n in LENGTHS]


def left_pad(prompts, pad_id):
    T = max(len(p) for p in prompts)
    ids = torch.tensor([[pad_id] * (T - len(p)) + p for p in prompts])
    real = torch.tensor([[False] * (T - len(p)) + [True] * len(p) for p in prompts])
    return ids, real


def alone(model, prompt, n, eos=None):
    return generate_cached(model, torch.tensor([prompt]), n, eos_token_id=eos)[0].tolist()


def test_attn_mask_by_hand():
    """Row 0 has 2 padding columns, row 1 has none."""
    real = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]]).bool()
    prefill = m.build_attn_mask(real, T=4)
    assert prefill.shape == (2, 1, 4, 4)
    assert prefill[0, 0].int().tolist() == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]
    assert prefill[1, 0].int().tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]
    decode = m.build_attn_mask(real, T=1)
    assert decode[:, 0, 0].int().tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]]


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
def test_padded_batch_logits_match_alone(tiny_model, prompts, impl, monkeypatch):
    """Prefill, then two decode steps. Every row's logits must match running it alone."""
    monkeypatch.setattr(m, "ATTN_IMPL", impl)
    B, T0 = len(prompts), max(LENGTHS)
    steps = torch.randint(0, 512, (B, 2), generator=torch.Generator().manual_seed(4))
    ids, real = left_pad(prompts, pad_id=0)
    real = torch.cat([real, torch.ones(B, 2, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        cache = KVCache.for_model(tiny_model, batch_size=B, max_seq_len=T0 + 2)
        pieces = [tiny_model(ids, kv_cache=cache, attn_mask=real[:, :T0])]
        for t in range(2):
            pieces.append(tiny_model(steps[:, t : t + 1], kv_cache=cache, attn_mask=real[:, : T0 + t + 1]))
        batched = torch.cat(pieces, dim=1)
        assert batched.isfinite().all()  # padding rows included: no NaN anywhere
        for i, p in enumerate(prompts):
            ref = tiny_model(torch.tensor([p + steps[i].tolist()]))[0]
            torch.testing.assert_close(batched[i, T0 - len(p) :], ref, atol=ATOL, rtol=0)


@pytest.mark.parametrize("n_new", [1, 25])
def test_generate_batch_matches_alone(tiny_model, prompts, n_new):
    out = generate_batch(tiny_model, prompts, max_new_tokens=n_new)
    assert out == [alone(tiny_model, p, n_new) for p in prompts]


def test_pad_token_value_is_irrelevant(tiny_model, prompts):
    a = generate_batch(tiny_model, prompts, max_new_tokens=10, pad_token_id=0)
    b = generate_batch(tiny_model, prompts, max_new_tokens=10, pad_token_id=511)
    assert a == b


def test_rows_stop_at_eos_independently(tiny_model, prompts):
    eos = alone(tiny_model, prompts[0], 10)[len(prompts[0]) + 2]  # row 0's 3rd new token
    out = generate_batch(tiny_model, prompts, max_new_tokens=10, eos_token_id=eos)
    assert out == [alone(tiny_model, p, 10, eos) for p in prompts]
    assert len({len(o) - len(p) for o, p in zip(out, prompts)}) > 1  # they really differ


@pytest.mark.real
@pytest.mark.skipif(not REAL, reason="set NUKVAH_REAL=1 to run against the real checkpoint")
def test_real_model_batch_matches_alone():
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(REAL_MODEL)
    model = m.from_pretrained(REAL_MODEL, dtype=torch.float32, device=device)
    texts = [
        "The capital of France is",
        "List three prime numbers and explain briefly why each of them is prime:",
        "Hello",
    ]
    prompts = [tok(t).input_ids for t in texts]
    out = generate_batch(model, prompts, max_new_tokens=32)
    for o, p in zip(out, prompts):
        print("\n---", tok.decode(o))
        ref = generate_cached(model, torch.tensor([p], device=device), 32)
        assert o == ref[0].tolist()
