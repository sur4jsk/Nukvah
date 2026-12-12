"""Week 1 and 2 correctness tests: your model must match Hugging Face.

Run after each component:   pytest tests -x -q
Run one test:               pytest tests -q -k rmsnorm
The tests are ordered in the same order you should write the code.
"""

import pytest
import torch

from tests.conftest import REAL, REAL_MODEL, tiny_hf_config

ATOL = 1e-4


# ----------------------------------------------------------------- week 1: parts
def test_rmsnorm_matches_hf():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

    from nukvah.model import RMSNorm

    torch.manual_seed(0)
    ref = Qwen2RMSNorm(64, eps=1e-6)
    ref.weight.data.normal_(1.0, 0.1)
    mine = RMSNorm(64, eps=1e-6)
    mine.load_state_dict(ref.state_dict())
    x = torch.randn(2, 5, 64)
    assert mine(x).shape == (2, 5, 64)
    torch.testing.assert_close(mine(x), ref(x), atol=ATOL, rtol=0)


def _rope(positions, head_dim=16, theta=10_000.0):
    from nukvah.model import rope_cos_sin

    return rope_cos_sin(positions, head_dim, theta)


def test_rope_shapes_and_position_zero_is_identity():
    from nukvah.model import apply_rope

    B, H, T, Dh = 2, 4, 6, 16
    pos = torch.arange(T).expand(B, T)
    cos, sin = _rope(pos, Dh)
    assert cos.shape == (B, T, Dh) and sin.shape == (B, T, Dh)
    x = torch.randn(B, H, T, Dh)
    out = apply_rope(x, cos, sin)
    assert out.shape == (B, H, T, Dh)
    # position 0 means "rotate by angle 0", which changes nothing
    torch.testing.assert_close(out[:, :, 0], x[:, :, 0], atol=ATOL, rtol=0)


def test_rope_is_a_rotation():
    """Rotations never change a vector's length."""
    from nukvah.model import apply_rope

    pos = torch.arange(10).expand(1, 10)
    cos, sin = _rope(pos)
    x = torch.randn(1, 3, 10, 16)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=ATOL, rtol=1e-5)


def test_rope_dot_product_depends_only_on_relative_position():
    """The whole point of RoPE: <rope(q, m), rope(k, n)> depends only on m - n."""
    from nukvah.model import apply_rope

    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def score(m, n):
        cm, sm = _rope(torch.tensor([[m]]))
        cn, sn = _rope(torch.tensor([[n]]))
        return (apply_rope(q, cm, sm) * apply_rope(k, cn, sn)).sum()

    torch.testing.assert_close(score(7, 3), score(107, 103), atol=1e-4, rtol=1e-4)
    assert not torch.allclose(score(7, 3), score(3, 7), atol=1e-4)


def test_mlp_matches_hf():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

    from nukvah.model import MLP

    torch.manual_seed(0)
    cfg = tiny_hf_config()
    ref = Qwen2MLP(cfg)
    mine = MLP(cfg.hidden_size, cfg.intermediate_size)
    mine.load_state_dict(ref.state_dict())
    x = torch.randn(2, 5, cfg.hidden_size)
    torch.testing.assert_close(mine(x), ref(x), atol=ATOL, rtol=0)


def test_attention_output_shape():
    from nukvah.config import ModelConfig
    from nukvah.model import Attention

    cfg = ModelConfig.from_hf(tiny_hf_config())
    attn = Attention(cfg)
    B, T = 2, 7
    cos, sin = _rope(torch.arange(T).expand(B, T), cfg.head_dim, cfg.rope_theta)
    out = attn(torch.randn(B, T, cfg.hidden_size), cos, sin)
    assert out.shape == (B, T, cfg.hidden_size)


def test_attention_is_causal():
    """Changing a later token must not change the output at earlier positions."""
    from nukvah.config import ModelConfig
    from nukvah.model import Attention

    torch.manual_seed(0)
    cfg = ModelConfig.from_hf(tiny_hf_config())
    attn = Attention(cfg).eval()
    T = 6
    cos, sin = _rope(torch.arange(T).expand(1, T), cfg.head_dim, cfg.rope_theta)
    x = torch.randn(1, T, cfg.hidden_size)
    x2 = x.clone()
    x2[:, -1] += 1.0
    with torch.no_grad():
        a, b = attn(x, cos, sin), attn(x2, cos, sin)
    torch.testing.assert_close(a[:, :-1], b[:, :-1], atol=ATOL, rtol=0)


# ----------------------------------------------------------------- week 1: whole model
def test_logits_match(tiny_model, tiny_hf, prompt_ids):
    with torch.no_grad():
        mine = tiny_model(prompt_ids)
        ref = tiny_hf(prompt_ids).logits
    assert mine.shape == ref.shape == (1, prompt_ids.shape[1], 512)
    torch.testing.assert_close(mine.float(), ref.float(), atol=ATOL, rtol=0)


def test_logits_match_batched(tiny_model, tiny_hf):
    ids = torch.randint(0, 512, (3, 9), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        torch.testing.assert_close(tiny_model(ids), tiny_hf(ids).logits, atol=ATOL, rtol=0)


def _hf_greedy(hf, ids, n):
    out = hf.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=n,
        min_new_tokens=n,
        do_sample=False,
        # Qwen2.5-Instruct ships a generation_config with repetition_penalty > 1, which
        # HF applies even when do_sample=False. Turn it off so this is pure argmax.
        repetition_penalty=1.0,
        pad_token_id=0,
    )
    return out


def test_greedy_generation_matches(tiny_model, tiny_hf, prompt_ids):
    from nukvah.generate import generate_naive

    ref = _hf_greedy(tiny_hf, prompt_ids, 20)
    mine = generate_naive(tiny_model, prompt_ids, max_new_tokens=20)
    assert mine.tolist() == ref.tolist()


def test_generation_stops_at_eos(tiny_model, prompt_ids):
    from nukvah.generate import generate_naive

    full = generate_naive(tiny_model, prompt_ids, max_new_tokens=10)
    eos = int(full[0, prompt_ids.shape[1] + 3])  # pretend the 4th generated token is EOS
    stopped = generate_naive(tiny_model, prompt_ids, max_new_tokens=10, eos_token_id=eos)
    first = full[0, prompt_ids.shape[1]:].tolist().index(eos)
    assert stopped.shape[1] == prompt_ids.shape[1] + first + 1


# ----------------------------------------------------------------- week 2: KV cache
def test_cache_logits_match_full_forward(tiny_model, prompt_ids):
    """Prefill 8 tokens, then feed the rest one at a time. Logits must match a single
    full forward pass. This is the test that catches the T_query != T_key mask bug."""
    from nukvah.kv_cache import KVCache

    T = prompt_ids.shape[1]
    with torch.no_grad():
        full = tiny_model(prompt_ids)
        cache = KVCache.for_model(tiny_model, batch_size=1, max_seq_len=T)
        pieces = [tiny_model(prompt_ids[:, :8], kv_cache=cache)]
        for t in range(8, T):
            pieces.append(tiny_model(prompt_ids[:, t : t + 1], kv_cache=cache))
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, atol=ATOL, rtol=0)


@pytest.mark.parametrize("n_new", [1, 5, 40])
def test_cached_equals_naive(tiny_model, prompt_ids, n_new):
    from nukvah.generate import generate_cached, generate_naive

    naive = generate_naive(tiny_model, prompt_ids, max_new_tokens=n_new)
    cached = generate_cached(tiny_model, prompt_ids, max_new_tokens=n_new)
    assert cached.tolist() == naive.tolist()


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
def test_attention_backends_agree(tiny_model, prompt_ids, impl, monkeypatch):
    """SDPA and the hand-written attention must give the same logits, with and without
    a cache (prefill 8 tokens, a 3-token chunk, then 1-token decode steps)."""
    import nukvah.model as m
    from nukvah.kv_cache import KVCache

    T = prompt_ids.shape[1]
    monkeypatch.setattr(m, "ATTN_IMPL", "manual")
    with torch.no_grad():
        ref = tiny_model(prompt_ids)
    monkeypatch.setattr(m, "ATTN_IMPL", impl)
    with torch.no_grad():
        full = tiny_model(prompt_ids)
        cache = KVCache.for_model(tiny_model, batch_size=1, max_seq_len=T)
        pieces = [tiny_model(prompt_ids[:, :8], kv_cache=cache),
                  tiny_model(prompt_ids[:, 8:11], kv_cache=cache)]
        for t in range(11, T):
            pieces.append(tiny_model(prompt_ids[:, t : t + 1], kv_cache=cache))
    torch.testing.assert_close(full, ref, atol=ATOL, rtol=0)
    torch.testing.assert_close(torch.cat(pieces, dim=1), ref, atol=ATOL, rtol=0)


# ----------------------------------------------------------------- real model (Kaggle)
@pytest.mark.real
@pytest.mark.skipif(not REAL, reason="set NUKVAH_REAL=1 to run against the real checkpoint")
def test_real_model_matches_hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from nukvah.generate import generate_naive
    from nukvah.model import load_from_hf

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(REAL_MODEL)
    hf = AutoModelForCausalLM.from_pretrained(REAL_MODEL, dtype=torch.float32).to(device).eval()
    mine = load_from_hf(hf, device=device)

    msgs = [{"role": "user", "content": "Explain what a KV cache is in one sentence."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(device)

    with torch.no_grad():
        torch.testing.assert_close(mine(ids), hf(ids).logits, atol=2e-3, rtol=1e-3)

    ref = _hf_greedy(hf, ids, 24)
    out = generate_naive(mine, ids, max_new_tokens=24)
    print("\nnukvah says:", tok.decode(out[0, ids.shape[1]:]))
    assert out.tolist() == ref.tolist()
