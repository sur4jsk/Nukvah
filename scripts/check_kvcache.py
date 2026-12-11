"""Quick sanity check for KVCache (Day 5). Run: python scripts/check_kvcache.py"""
import torch
from nukvah.kv_cache import KVCache

L, B, Hkv, Smax, Dh = 2, 1, 2, 8, 4
c = KVCache(L, B, Hkv, Smax, Dh)
assert c.seq_len == 0, f"fresh cache should have seq_len 0, got {c.seq_len}"


def step(T):
    """One fake forward pass: every layer calls update(), then the counter moves once."""
    ks = [torch.randn(B, Hkv, T, Dh) for _ in range(L)]
    vs = [torch.randn(B, Hkv, T, Dh) for _ in range(L)]
    S = c.seq_len
    outs = [c.update(i, ks[i], vs[i]) for i in range(L)]
    if hasattr(c, "advance"):
        c.advance(T)
    for i, (k_all, v_all) in enumerate(outs):
        assert k_all.shape == (B, Hkv, S + T, Dh), f"layer {i}: k_all shape {tuple(k_all.shape)}"
        assert v_all.shape == (B, Hkv, S + T, Dh), f"layer {i}: v_all shape {tuple(v_all.shape)}"
        assert torch.equal(k_all[:, :, S:], ks[i]), f"layer {i}: new keys not at positions {S}..{S+T-1}"
    assert c.seq_len == S + T, f"seq_len should be {S+T} after this pass, got {c.seq_len}"
    return ks


first = step(3)          # prefill, T=3
k0_before = first[0].clone()
step(1)                  # decode, T=1
k_all, _ = c.update(0, torch.zeros(B, Hkv, 0, Dh), torch.zeros(B, Hkv, 0, Dh))
assert torch.equal(k_all[:, :, :3], k0_before), "old keys were overwritten"
print("update/seq_len OK: shapes", (B, Hkv, 3, Dh), "->", (B, Hkv, 4, Dh))

c.reset()
assert c.seq_len == 0, "reset should bring seq_len back to 0"
step(2)
print("reset OK\nAll KVCache checks passed.")
