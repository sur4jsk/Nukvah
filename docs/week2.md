# Week 2: KV cache

**Goal:** stop recomputing the past. Build a KV cache, thread it through the model, write cached generation, and measure it.
**Status:** done. 17 laptop tests pass (the 8 failures are Week 3/4 TODOs), all cache and attention-backend tests pass on the T4, and the engine runs at **42.1 tok/s flat from 32 to 2048 tokens, 1.36× Hugging Face**.

Shapes: `S` = positions already cached before this call (`seq_len`), `T` = new tokens this call (`T0` in prefill, 1 in decode). Others as in [Week 1](week1.md).

## The idea in one paragraph

To pick each next token, every layer compares the new token's query with the keys of all earlier tokens and mixes their values. Those keys and values never change once computed, so Week 1 was redoing the same work every step. The KV cache is a notebook per layer: write each token's k and v once, on the next empty line, and read the whole notebook at each step. Generation now has two phases: **prefill** (read the whole prompt once, fill the cache; compute-heavy) and **decode** (one token in, one line written, everything read; memory-bandwidth bound). GQA keeps the notebook small: 2 KV heads instead of 14.

![Prefill once over the prompt, then decode one token at a time](img/w2-prefill-decode.png)

```mermaid
sequenceDiagram
    participant G as generate_cached
    participant M as Model
    participant C as KVCache
    G->>C: KVCache.for_model(max_seq_len = T0 + N)
    G->>M: prefill: model(input_ids [1, T0])
    M->>C: each layer: update(i, k, v) at rows 0..T0-1
    M->>C: advance(T0)
    M-->>G: logits [1, T0, V]
    loop each new token
        G->>G: next_id = argmax(logits[:, -1]) → [1, 1]
        G->>M: decode: model(next_id [1, 1])
        M->>C: each layer: update(i, k, v) at row S
        M->>C: advance(1)
        M-->>G: logits [1, 1, V]
    end
```

## `KVCache` (Day 5)

![Each pass writes T rows at the bookmark S, then the bookmark moves to S+T](img/w2-cache-filling.png)

- **Preallocate** `[B, Hkv, max_seq_len, Dh]` per layer, once. `torch.cat` every step re-copies the whole cache: O(N²) bytes over N steps.
- **`update(layer_idx, k, v)`** writes `k, v [B, Hkv, T, Dh]` into rows `S..S+T-1` in place and returns **views** `[:, :, :S+T]` (no copy).
- **`advance(T)`** moves the bookmark `_pos`. Called **once per forward pass** in `Model.forward`, not inside `update()`, because all 24 layers write at the same `S`.
- **`reset()`** just rewinds the bookmark; old data is overwritten before it's read again. `torch.empty` (not `zeros`) is safe for the same reason.

### Memory math

```
bytes/token = 2 (k, v) × 24 layers × 2 Hkv × 64 Dh × 2 bytes (fp16) = 12,288 B = 12 KiB
32k context = 12 KiB × 32,768 = 384 MiB
plain MHA (Hkv = 14) = 84 KiB/token → 2.6 GiB for 32k (7× more)
```

The fp16 weights are ~1 GB, so with MHA one 32k context would need over twice the model's size just for its cache.

## Wiring it into the model (Day 6)

![Inside Attention.forward: the cache sits after RoPE and before the GQA repeat](img/w2-cache-in-attention.png)

1. **Cache after RoPE:** a key's position never changes, so its rotation is final. Decode only rotates the one new q and k.
2. **Cache before `repeat_interleave`:** store `Hkv = 2` heads, not 14. The 7× repeat happens on the fly.
3. **After `update()`, k/v have `S_old + T` positions.** Scores `[B, H, T, S]` and `probs @ v` already used `S`, so nothing else changes.
4. **The mask `tril(diagonal=S−T)` is unchanged from Week 1.** Prefill (`T = S`): ordinary triangle. Decode (`T = 1`): the whole row is visible.
5. **Positions default to `arange(S, S+T)`.** Without the `S` offset every decode token would get RoPE position 0 and the logits would drift silently. `test_cache_logits_match_full_forward` catches exactly this.

![Why positions start at S: the new token must get the same RoPE position it had in the naive run](img/w2-positions-start-at-s.png)

```mermaid
flowchart LR
    A["Model.forward(x [B, T])"] --> B{"positions given?"}
    B -- no --> C["S = kv_cache.seq_len<br/>positions = arange(S, S+T)"]
    B -- yes --> D["use them"]
    C --> E["24 × layer(x, cos, sin, kv_cache, i)"]
    D --> E
    E --> F["kv_cache.advance(T)<br/>(once, after all layers)"]
```

## SDPA backend (Day 7)

`F.scaled_dot_product_attention` does scale → mask → softmax → `@ v` in one fused call and can avoid materialising the `[T, S]` score matrix. The manual attention stays as the reference (`ATTN_IMPL = "manual"`), and `test_attention_backends_agree` checks they match.

![Same maths, fewer trips to GPU memory](img/w2-sdpa-fused.png)

| Case | Mask passed to SDPA |
|---|---|
| `T == S` (prefill / no cache) | `is_causal=True` |
| `T == 1` (decode) | none: the new token may see every key |
| otherwise (chunk on top of a cache) | explicit `tril(diagonal=S−T)` boolean mask |

![The three mask cases. The rightmost is what is_causal=True would do on a chunk: wrong, it hides cached keys](img/w2-mask-cases.png)

`is_causal=True` aligns the triangle **top-left** (diagonal 0). A chunk on top of a cache needs it **bottom-right** (`diagonal = S−T`). They agree only when `T = S`.

## Traps and what they taught

| Trap | What goes wrong | Lesson |
|---|---|---|
| Moving the bookmark inside `update()` | 24 layers call it per forward, so the length jumps 24·T | Per-layer state ≠ per-pass state. Advance once, in `Model.forward`. |
| Positions starting at 0 during decode | Every new token gets RoPE position 0; logits drift silently | Decode token's position = cache length `S`. |
| `torch.cat` to grow the cache | Re-copies the whole cache every step: O(N²) bytes | Preallocate and write into slices (like HF `StaticCache`, llama.cpp). |
| SDPA `is_causal` on a chunk | Query 0 of the chunk sees only key 0 | Use the bottom-right `tril(diagonal=S−T)` mask. |
| Running pytest without `-x` | 12 failures looked scary | Count failures against TODOs; use `-k` to run just today's tests. |

## Benchmark: Kaggle T4, fp16, 47-token prompt (tok/s)

| Impl | 32 | 128 | 512 | 2048 | Peak memory |
|---|---|---|---|---|---|
| naive + manual (Week 1) | 33.4 | 33.3 | 26.3 | – | 1053 → 1347 MB |
| naive + SDPA | 41.6 | 40.5 | 36.2 | – | 1053 → 1347 MB |
| cached + manual | 35.4 | 35.0 | 34.8 | 34.9 | 1022 → 1047 MB |
| **cached + SDPA** | **42.4** | **42.6** | **42.1** | **42.1** | 1022 → 1047 MB |
| HF `generate` | 30.0 | 30.2 | 30.0 | 31.0 | ~1020 MB |

Naive at 2048 skipped (quadratic, takes minutes).

![Cached lines stay flat with length; naive lines fall. SDPA lifts both.](img/w2-bench-t4.png)

How to read it:
1. **The cache makes speed and memory flat in length.** Cached: 42.4 → 42.1 tok/s and +25 MB (the cache itself, 12 KiB × ~2100 tokens) from 32 to 2048 tokens.
2. **SDPA: +21%** (34.9 → 42.1). One fused kernel instead of ~6, and no `[T, S]` score tensor.
3. **Still overhead-bound.** 42 tok/s ≈ 24 ms/token. Reading ~1 GB of weights at ~300 GB/s takes ~3.3 ms, so ~85% of each token's time is Python and kernel launches. That's why the cache's win over naive is modest at these lengths.
4. **1.36× HF:** same algorithm, less Python per step (HF runs logits processors, stopping criteria, cache bookkeeping).
5. **Next lever:** CUDA graphs / `torch.compile` on the decode step (Week 5), which replays the whole step as one launch.

![~85% of each token's time is overhead, not maths or memory](img/w2-overhead.png)

## Interview Q&A

- **Why is decode memory-bandwidth bound but prefill compute bound?** Prefill processes `T0` tokens per weight read (big matmul, many flops per byte). Decode processes 1 token per weight read (~2 flops per weight). Batching (Week 4) shares each weight read.
- **KV-cache memory per token for Qwen2.5-0.5B?** `2 × 24 × 2 × 64 × 2 bytes` = 12 KiB in fp16. 384 MiB for 32k; 2.6 GiB with plain MHA.
- **Why preallocate instead of `torch.cat`?** `cat` allocates and copies everything every step (O(N²) bytes plus allocator churn). Fixed shapes also make CUDA graphs / `torch.compile` possible.
- **Cache keys before or after RoPE?** After: the rotation is final. And before the GQA repeat, so you store `Hkv` heads, not `H`.
- **Why is `is_causal` wrong with a cache?** It aligns top-left; new queries on top of `S−T` cached tokens need bottom-right `tril(diagonal=S−T)`.
- **What does vLLM do differently?** PagedAttention: the cache lives in fixed-size blocks with a block table (like OS virtual memory), so many requests share GPU memory without each reserving `max_len`, and prefixes can be shared.

## How real systems do it

- **HF Transformers:** `DynamicCache` grows with `torch.cat`; `StaticCache` preallocates like this one so `torch.compile` sees fixed shapes. `cache_position` plays the role of the `S` offset. `attn_implementation="sdpa"` is the default.
- **llama.cpp:** one preallocated KV buffer per context; `n_past` is `S`; stores post-RoPE keys.
- **vLLM:** prefill and decode scheduled separately; the cache write is a fused kernel (`reshape_and_cache`) into paged blocks; FlashAttention / FlashInfer read straight from those blocks.
- **FlashAttention** (Dao et al., 2022): tiles Q, K, V into on-chip SRAM with an online softmax, so the `[T, S]` matrix never touches GPU main memory. SDPA dispatches to this kind of kernel when it can.
