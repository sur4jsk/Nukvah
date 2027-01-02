# Dev log

One entry per working day, 3 to 5 lines: what I did, what broke, the numbers, what's next.
Link issues (`#12`) and commits (`abc1234`) so the log points straight at the code.
Concept write-ups live in [`docs/`](docs/); the headline numbers live in the [README](README.md#results).

Template:

```
## YYYY-MM-DD · Week N, Day M: <one-line title>
- Did:
- Broke / learned:
- Numbers:
- Next:
```

---

## Week 5: go faster ([notes](docs/week5.md))

### 2027-01-02: Triton kernel on the T4 ([#16](https://github.com/sur4jsk/nukvah/issues/16))
- Did: ran the kernel tests and benchmark on Kaggle. All 15 tests pass on the real GPU.
- Numbers (T4, fp16, 512 new tokens): INT4 19.8 → **33.0 tok/s** (1.66x, 50.4 → 30.3 ms per token). Perplexity unchanged at 22.69. fp16 is still ahead at 41.9 tok/s.
- Learned: INT4 was slow because it rebuilt the full weight, not because 4-bit is slow.
- Next: Week 6, the API server. Tuning the kernel is optional and needs a profile first.

### 2027-01-01: fused INT4 kernel in Triton ([#16](https://github.com/sur4jsk/nukvah/issues/16))
- Did: `nukvah/triton_int4.py` unpacks the int4 weight in registers and multiplies straight away, for `[B, T, in]` with bias, fp16 or fp32. Switch it on with `kernel="triton"` or `--kernel triton`.
- Numbers: matches the PyTorch INT4 layer in Triton's CPU interpreter. Speed on the T4 not measured yet.
- Next: T4 benchmark against 54 ms per token (INT4, group 32) and 24 ms (fp16).

## Week 4: continuous batching ([notes](docs/week4.md))

### 2026-12-31: static vs continuous benchmark ([#10](https://github.com/sur4jsk/nukvah/issues/10))
- Did: `bench/bench_batching.py` (64 mixed requests, batch sizes 1 to 32) and its plot. The benchmark check also exposed the NaN bug below, fixed in [#27](https://github.com/sur4jsk/nukvah/pull/27).
- Learned: a decode step costs about 30 ms for 1 row or 32, so batching is nearly free here. Continuous wins by filling seats, and loses that edge when the queue is short and prompts are prefilled one by one.
- Numbers (T4, fp16, static / continuous): batch 8 138.1 / **209.0 tok/s** (1.51x), batch 32 **497.6** / 476.9 tok/s. Mean latency at batch 32 is 6.0 / 4.2 s, peak memory 2.45 / 1.24 GB.
- Next: Week 5, speculative decoding or a Triton kernel.

### 2026-12-31: scheduler ([#9](https://github.com/sur4jsk/nukvah/issues/9))
- Did: `SlotCache` (one length per slot) and `Scheduler` (admit, decode once, retire).
- Learned: the prefill already gives the first token, so "is it finished?" has to be checked there too, not only after decode.
- Broke: 2 of 64 requests came out wrong at batch 32. The slot cache started as `torch.empty`, and leftover NaN gets through the attention mask. Fixed by zeroing it.
- Numbers: 7 mixed-length requests through 3 slots give the same tokens as running each alone. Suite 39 passed, 3 skipped (real model, for Kaggle).
- Next: static vs continuous benchmark ([#10](https://github.com/sur4jsk/nukvah/issues/10)).

### 2026-12-30: batched decode ([#8](https://github.com/sur4jsk/nukvah/issues/8))
- Did: `build_attn_mask` (causal + padding, `[B, 1, T, S]`), per-row positions, and `generate_batch` with left padding. Tests in `tests/test_batching.py`.
- Learned: the mask is what keeps rows correct (logit error 4.4 without it). Column positions turned out harmless, because RoPE only sees distances. A fully masked padding row gives NaN in the manual softmax.
- Numbers: each row matches running alone within 1e-4, same greedy tokens. Suite 31 passed, 1 failed (scheduler TODO), 2 skipped (real model, for Kaggle).
- Next: the `Scheduler` ([#9](https://github.com/sur4jsk/nukvah/issues/9)).

## Week 3: quantization ([notes](docs/week3.md))

### 2026-12-30: INT4 and the Week 3 benchmark ([#4](https://github.com/sur4jsk/nukvah/issues/4), [#5](https://github.com/sur4jsk/nukvah/issues/5))
- Did: `pack_int4` / `unpack_int4` and `Int4Linear` (one scale per group of 32/64/128 columns). Commit `0dfd79c`. T4 sweep over the three group sizes.
- Learned: quantization is a memory win first. It only becomes a speed win when the kernel reads the packed weights directly instead of rebuilding fp16 first.
- Numbers (T4, group 32 / 64 / 128): 474 / 463 / 457 MB, perplexity 22.69 / 23.91 / 26.66 (fp16 18.90), 18.5 / 19.2 / 19.2 tok/s at 512 tokens (fp16 41.8). Laptop suite 24 passed, 1 failed (Week 4 TODO), 1 skipped.
- Next: Week 4, continuous batching.

### 2026-12-30: int8 weights ([#2](https://github.com/sur4jsk/nukvah/issues/2))
- Did: `Int8Linear` (one scale per output row, `max|row| / 127`) and `quantize_model`, which swaps every `nn.Linear` in the blocks. Commit `da1a395`.
- Broke: `load_dataset("wikitext")` fails on newer `huggingface_hub`, which needs `Salesforce/wikitext`. Fixed in `4267349`.
- Learned: fewer bytes per weight doesn't mean faster decode. Dequantize-then-matmul reads the int8 weight, then writes and re-reads a full fp16 copy for every token, so int8 saves memory but costs speed until the two steps are fused into one kernel.
- Numbers (T4, fp16 vs int8): 988 → 631 MB, perplexity 18.90 → 18.84 (no measurable loss), 41.8 → 32.1 tok/s at 512 tokens (23% slower).
- Next: INT4, group-wise, two values per byte.

## Week 2: KV cache ([notes](docs/week2.md))

### Day 7: SDPA backend and the Week 2 benchmark
- Did: added `F.scaled_dot_product_attention` beside the manual attention (`ATTN_IMPL` switch), `test_attention_backends_agree`, `--attn` bench flag. Commits `521174b`, `1b82a9b`.
- Learned: `is_causal=True` is aligned top-left, so it's wrong for a chunk on top of a cache. A chunk needs the bottom-right `tril(diagonal=S-T)` mask.
- Numbers (T4, fp16): cached + SDPA **42.1 tok/s**, flat from 32 to 2048 tokens, **1.36x HF**. SDPA alone gives +21% over manual (34.9 → 42.1).
- Next: Week 3, quantization. Still overhead-bound (~24 ms/token vs a ~3.3 ms bandwidth floor).

### Day 6: cache wired into the model
- Did: `Attention` writes/reads the cache (after RoPE, before the GQA repeat), positions start at `S`, `Model.forward` calls `advance(T)` once, `generate_cached` = prefill + decode loop. Commit `cc6c082`.
- Learned: positions must start at the cache length, or every decode token gets RoPE position 0 and the logits drift silently.
- Numbers: all 4 cache tests green. Laptop suite 15 passed, 8 failed (Week 3/4 TODOs), 1 skipped.
- Next: SDPA and benchmark.

### Day 5: `KVCache` class
- Did: preallocated `[B, Hkv, max_len, Dh]` buffers per layer, `update()` writes in place and returns views, `advance()`, `reset()`. Passes `scripts/check_kvcache.py`.
- Learned: the bookmark moves once per forward pass, not per layer (otherwise it jumps 24·T).
- Numbers: 12 KiB/token in fp16 → 384 MiB for 32k context (2.6 GiB with plain MHA).
- Next: wire the cache through Attention and Model.

## Week 1: the forward pass ([notes](docs/week1.md))

### Day 4: `generate_naive` and the first T4 benchmark
- Did: greedy loop matching HF token for token. Real 0.5B model running on Kaggle.
- Broke: `torch.arange` defaulted to CPU while positions were on GPU (fix: `device=positions.device`). HF tokens differed because Qwen's `generation_config` sets `repetition_penalty=1.1`, even in greedy mode.
- Numbers (T4, fp16): naive 33.4 / 33.3 / 26.3 tok/s at 32 / 128 / 512 new tokens. HF ~30 flat.
- Next: Week 2, KV cache.

### Day 3: `Block` and `Model.forward`
- Did: pre-norm blocks, `nn.ModuleList` of 24 layers, final norm, tied LM head.
- Numbers: `test_logits_match` and `test_logits_match_batched` pass (9 passed).
- Next: `generate_naive`.

### Day 2: RMSNorm, RoPE, SwiGLU MLP, GQA attention
- Did: all four components, matching HF's Qwen2 (attention max diff 0.0).
- Broke: one-character RoPE bug, `cat([angles, -angles])`. The minus belongs in `rotate_half`, not in the tables.
- Next: `Block` and `Model`.

### Day 1 (2026-12-07): setup
- Did: scaffold, venv with CPU torch, GitHub repo, Kaggle T4 notebook.
- Broke: `git init` in the wrong folder (fix: delete that `.git`). Kaggle GPU greyed out until phone verification. `Nukvah` ≠ `nukvah` on Linux. Ran git from the wrong folder (no `pyproject.toml`).
- Next: RMSNorm.
