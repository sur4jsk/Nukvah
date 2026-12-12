# Week 1: the forward pass

**Goal:** write the Qwen2.5-0.5B forward pass in PyTorch and get exactly the same logits as Hugging Face.
**Status:** done. 11 laptop tests pass, the real 0.5B model's logits match HF on a Kaggle T4, and greedy generation matches HF token for token.

Shapes used throughout: `B` batch, `T` tokens in this call, `S` keys seen (`S = T` without a cache), `D` hidden (896), `H` query heads (14), `Hkv` KV heads (2), `Dh` head dim (64), `F` MLP size (4864), `V` vocab (151,936), 24 layers.

## The model in one paragraph

Text is cut into tokens, and each token becomes a vector of 896 numbers (its embedding). Those go through 24 identical blocks. In each block every token first looks at earlier tokens and borrows useful information (attention), then processes what it now knows on its own (MLP). Each sub-layer's output is *added* to its input (the residual), so nothing is lost. At the end, the final vector is scored against every token in the vocabulary to predict the next one. Generation repeats: pick the top token, append, ask again.

```mermaid
flowchart TD
    ids["input_ids [B, T]"] --> emb["embed_tokens → [B, T, D]"]
    emb --> rope["rope_cos_sin(positions) → cos, sin [B, T, Dh]<br/>(computed once, shared by all layers)"]
    rope --> blocks
    subgraph blocks["× 24 Blocks"]
        direction TB
        n1["input_layernorm (RMSNorm)"] --> attn["self_attn (GQA + RoPE + causal mask)"]
        attn --> add1(("+ residual"))
        add1 --> n2["post_attention_layernorm (RMSNorm)"]
        n2 --> mlp["mlp (SwiGLU)"]
        mlp --> add2(("+ residual"))
    end
    blocks --> norm["final norm → [B, T, D]"]
    norm --> head["x @ embed_tokens.weight.T (tied LM head)<br/>→ logits [B, T, V]"]
```

## Components

### RMSNorm (Day 2)

Rescales each token vector to size ≈1, then applies a learned per-dimension weight. LayerNorm without mean subtraction or bias.

```python
def forward(self, x):                                  # x [B, T, D]
    input_dtype = x.dtype
    x = x.to(torch.float32)                            # maths in fp32 (fp16 overflows)
    variance = x.pow(2).mean(dim=-1, keepdim=True)     # [B, T, 1]
    x = x * torch.rsqrt(variance + self.eps)           # [B, T, D]
    return self.weight * x.to(input_dtype)             # weight [D] broadcasts
```

`keepdim=True` keeps `[B, T, 1]` so it broadcasts against `[B, T, D]`.

### RoPE (Day 2)

Position is encoded by rotating pairs of dimensions in q and k by `angle = position × freq_i`, with `freq_i = theta^(-2i/Dh)` (RoFormer eq. 15). Fast rotation for early pairs, slow for later ones.

- `rope_cos_sin`: angles `[B, T, Dh/2]`, duplicated with `cat([angles, angles])` to `[B, T, Dh]` (dim `i` pairs with `i + Dh/2`). **No minus sign here.**
- `apply_rope`: `cos/sin.unsqueeze(1)` → `[B, 1, T, Dh]` to broadcast across heads; `rotate_half(x) = cat([-x2, x1])`; return `x * cos + rotate_half(x) * sin`.
- Why it gives relative position: for a 2-D pair `(a, b)`, rotation by `t` is `(a cos t − b sin t, b cos t + a sin t)`. The dot product of q rotated by `m` and k rotated by `n` depends only on `m − n`.

### MLP, SwiGLU (Day 2)

```python
return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))   # D → F (×2) → D
```

The SiLU'd gate decides how much of each `up` feature passes. Three matmuls instead of two, which is why `F ≈ 5.4 × D` instead of 4×: parameter count stays similar to a classic MLP.

### Attention: GQA + causal mask (Day 2)

```mermaid
flowchart LR
    x["x [B, T, D]"] --> q["q_proj → [B, H, T, Dh]"]
    x --> k["k_proj → [B, Hkv, T, Dh]"]
    x --> v["v_proj → [B, Hkv, T, Dh]"]
    q --> rq["RoPE"]
    k --> rk["RoPE"]
    rk --> rep["repeat_interleave ×7 → [B, H, S, Dh]"]
    v --> repv["repeat_interleave ×7 → [B, H, S, Dh]"]
    rq --> sc["q @ kᵀ / √Dh → scores [B, H, T, S]"]
    rep --> sc
    sc --> mask["mask: tril(diagonal = S − T)"]
    mask --> sm["softmax (fp32)"]
    sm --> pv["probs @ v → [B, H, T, Dh]"]
    repv --> pv
    pv --> o["reshape [B, T, H·Dh] → o_proj → [B, T, D]"]
```

Things that matter for parity:
1. **Biases:** q/k/v have biases, `o_proj` does not (Qwen2 quirk).
2. **RoPE on q and k only:** position should affect who attends to whom, not the content mixed in (v).
3. **`repeat_interleave`, not `repeat`:** gives `k0,k0,…,k1,k1,…` so query head `h` uses KV head `h // n_rep`, matching HF's `repeat_kv`.
4. **`/ √Dh`:** keeps dot products from growing with `Dh` so softmax doesn't saturate.
5. **`tril(diagonal=S−T)`:** query `i` sits at absolute position `S−T+i`. Without a cache it's the normal triangle; it already handles Week 2 decode.
6. **Softmax in fp32**, cast back after.
7. **`reshape`, not `view`**, after the transpose (non-contiguous).

| Tensor (B=1, T=10) | Shape |
|---|---|
| x | `[1, 10, 896]` |
| q | `[1, 14, 10, 64]` |
| k, v before repeat | `[1, 2, 10, 64]` |
| k, v after repeat | `[1, 14, 10, 64]` |
| scores / probs | `[1, 14, 10, 10]` |
| out before o_proj | `[1, 10, 896]` |

### Block and Model (Day 3)

- **Block:** `x = x + attn(norm1(x))`, then `x = x + mlp(norm2(x))`. Pre-norm: the residual stream itself is never normalised, so there's a clean straight path through all 24 layers. Module names match HF so weights load by name.
- **Model:** `nn.Embedding(V, D)`, `nn.ModuleList` of 24 blocks (a plain list would hide them from `.to()` and weight loading), final `RMSNorm`.
- **Tied LM head:** `logits = x @ embed_tokens.weight.T`, `[B, T, D] @ [D, V] → [B, T, V]`. Saves `V × D` = 136M parameters (~27% of the model).
- `rope_cos_sin` runs once per forward and is shared by every layer.

| Step (B=1, T=10) | Shape |
|---|---|
| input_ids | `[1, 10]` |
| embed | `[1, 10, 896]` |
| cos, sin | `[1, 10, 64]` |
| after each block | `[1, 10, 896]` |
| logits | `[1, 10, 151936]` (~6 MB in fp32) |

### `generate_naive` (Day 4)

```python
ids = input_ids                                         # [1, T0]
for _ in range(max_new_tokens):
    logits = model(ids)                                 # [1, T, V]  re-runs EVERY token
    next_id = logits[:, -1, :].argmax(-1, keepdim=True) # [1, 1]
    ids = torch.cat([ids, next_id], dim=1)              # [1, T+1]
    if eos_token_id is not None and next_id.item() == eos_token_id:
        break                                           # EOS stays in the output
return ids
```

**Cost:** turn `t` processes `T0 + t` positions, so total = `N·T0 + N(N−1)/2`. For `T0 = 30, N = 512` that's ~146,000 positions when only 542 were new. Quadratic, which is what Week 2 fixes.

## Bugs and what they taught

| Bug | Cause | Lesson |
|---|---|---|
| One-character RoPE bug | `cat([angles, -angles])` flipped `sin` for half the dims | The minus belongs in `rotate_half`. Property tests (rotation keeps length, depends only on relative position) catch this. |
| `IndentationError` | Stray space before a line | Python whitespace is syntax; one level = 4 spaces. |
| cuda vs cpu mismatch | `torch.arange` defaults to CPU; positions were on GPU | Create every new tensor with `device=input.device`. CPU-only laptop tests can't catch it. |
| Real-model tokens differed from HF | Qwen's `generation_config` has `repetition_penalty=1.1`, applied even in greedy mode | Check a library's hidden defaults. Logits matched, so the model was right all along. |
| Setup | `git init` in the wrong folder; `Nukvah` vs `nukvah`; git run outside the folder with `pyproject.toml` | A repo is just a folder with `.git`. Linux paths are case-sensitive. |

## Benchmark: Kaggle T4, fp16, 47-token prompt

| Impl | 32 new | 128 new | 512 new | Peak memory |
|---|---|---|---|---|
| naive (mine) | 33.4 tok/s | 33.3 tok/s | 26.3 tok/s | 1053 → 1347 MB |
| HF `generate` | 30.0 tok/s | 30.2 tok/s | 30.0 tok/s | ~1012 → 1021 MB |

How to read it:
1. **Naive slows with length:** step `t` re-runs all `47 + t` tokens. Memory grows too (the `[T, T]` scores and `[T, V]` logits).
2. **HF is flat** because it uses a KV cache.
3. **Both are ~10× below the hardware limit.** One token reads all ~1 GB of fp16 weights; a T4 reads ~320 GB/s, so the bandwidth limit is ~300 tok/s. We're overhead-bound: Python and hundreds of tiny kernel launches per token.
4. **Naive beats HF at short lengths:** less Python bookkeeping per step.

## Interview Q&A

- **RMSNorm vs LayerNorm?** RMSNorm skips mean subtraction and bias, dividing only by the root-mean-square. Cheaper, trains just as well (Llama, Qwen, Mistral).
- **Why does RoPE give relative position?** q and k are rotated by angles proportional to position, so `q·k` depends only on `m − n`.
- **Why does GQA shrink the KV cache?** The cache stores k and v per layer per token: `2 × layers × Hkv × Dh`. Qwen2.5-0.5B has 2 KV heads instead of 14, so 7× smaller (12 KiB/token in fp16 instead of 84 KiB).
- **Why pre-norm?** The residual path is a straight line, so gradients flow through deep stacks. Needs one final norm because the residual stream is never normalised otherwise.
- **Why tie embeddings?** Reusing the `[V, D]` embedding as the output layer saves 136M parameters.
- **Why is decode memory-bandwidth bound?** ~2 flops per weight, but every weight must be read once per token, so the GPU waits on memory. Batching shares each weight read.
- **Why does naive tok/s drop at 512 while HF stays flat?** Without a cache each step re-processes the whole sequence (linear per token, quadratic total). With a cache each step is ~constant cost.

## How real systems do it

HF `generate`, vLLM and llama.cpp all use a KV cache and usually sample (temperature, top-p) for chat. vLLM applies the LM head only to the last position of each sequence, skipping the `[T, V]` work naive generation throws away.
