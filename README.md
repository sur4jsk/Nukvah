# Nukvah

A from-scratch LLM inference engine in PyTorch, targeting **Qwen2.5-0.5B-Instruct**.

The model (RMSNorm, rotary embeddings, grouped-query attention, SwiGLU MLP, tied embeddings) is implemented directly in PyTorch without `transformers` modelling code. Hugging Face is used only to download weights and as a reference in tests.

## Status

- Full Qwen2 forward pass; logits match Hugging Face on the real 0.5B checkpoint (atol 2e-3, fp32).
- Greedy generation; output matches Hugging Face `generate` token for token.
- Preallocated KV cache and `F.scaled_dot_product_attention` backend; cached output matches uncached exactly.
- Weight-only int8 quantization (per-channel, symmetric): 36% smaller, perplexity unchanged within 0.3%.
- Weight-only INT4 quantization (group-wise, packed two per byte): 52-54% smaller, perplexity up 20-41% depending on group size.
- Optional fused INT4 kernel in Triton (`kernel="triton"`), 1.66x faster decode than the PyTorch INT4 layer at the same perplexity.
- Batched greedy decoding for prompts of different lengths (left padding + attention mask); each row matches running it alone.
- Continuous batching scheduler with a fixed number of cache slots; every request's output matches running it alone.
- Work in progress: everything beyond the above.

## Results

Kaggle Tesla T4, fp16, 47-token prompt, greedy decoding.

| Implementation | 32 new tokens | 128 new tokens | 512 new tokens | Peak memory |
|---|---|---|---|---|
| nukvah, no KV cache | 33.4 tok/s | 33.3 tok/s | 26.3 tok/s | 1.05 – 1.35 GB |
| nukvah, KV cache + SDPA | 42.4 tok/s | 42.6 tok/s | 42.1 tok/s | 1.02 – 1.05 GB |
| HF Transformers `generate` | 30.0 tok/s | 30.2 tok/s | 30.0 tok/s | ~1.02 GB |

Without a cache every step recomputes the whole sequence, so throughput falls as the output grows. Both implementations are well below the T4's memory-bandwidth limit for this model (~300 tok/s), which indicates per-token Python and kernel-launch overhead dominates at this size.

With the KV cache, throughput stays flat out to 2048 new tokens (42.1 tok/s, 1.36x HF). Full write-ups: [Week 1](docs/week1.md), [Week 2](docs/week2.md).

### Quantization

Same T4 setup, KV cache + SDPA. Perplexity on the first 40k tokens of the WikiText-2 test split, 512-token windows (lower is better).

| Weights | Model size | Decode, 512 new tokens | Peak memory | Perplexity |
|---|---|---|---|---|
| fp16 | 988 MB | 41.8 tok/s | 1.03 GB | 18.90 |
| int8, per-channel | 631 MB | 32.1 tok/s | 0.68 GB | 18.84 |
| INT4, group 32 | 474 MB | 18.5 tok/s | 0.53 GB | 22.69 |
| INT4, group 64 | 463 MB | 19.2 tok/s | 0.52 GB | 23.91 |
| INT4, group 128 | 457 MB | 19.2 tok/s | 0.51 GB | 26.66 |

Int8 keeps fp16 quality at 64% of the size. INT4 is smaller again but loses quality, least with small groups. Both decode slower than fp16 because each step rebuilds the full fp16 weight before the matmul; the fused kernel below avoids that. The embedding (272 MB, tied to the LM head) stays in fp16. Full write-up: [Week 3](docs/week3.md).

### Fused INT4 kernel

fp16 against INT4 (group size 32) with and without the kernel, on the same T4 setup. All speeds are from one session. Speed is at 512 new tokens.

| Weights and kernel | Decode | Time per token | Peak memory | Perplexity |
|---|---|---|---|---|
| fp16 | 41.9 tok/s | 23.9 ms | 1.03 GB | 18.90 (Week 3) |
| INT4, PyTorch | 19.8 tok/s | 50.4 ms | 0.53 GB | 22.69 (Week 3) |
| INT4, fused Triton kernel | 33.0 tok/s | 30.3 ms | 0.50 GB | 22.69 |

The Triton kernel unpacks the weight in registers during the matmul, so the full fp16 weight is never written to memory. That makes INT4 1.66x faster with the same perplexity. It is still 21% slower than fp16 in tok/s. Full write-up: [Week 5](docs/week5.md).

### Batching

Same T4, fp16. 64 requests with 16–128 token prompts and 8–128 new tokens each, all queued at the start.

| Batch size | Static batching | Continuous batching | Mean latency (static / continuous) |
|---|---|---|---|
| 1 | 34.2 tok/s | 33.5 tok/s | 60.9 / 62.2 s |
| 2 | 52.7 tok/s | 64.9 tok/s | 39.5 / 31.6 s |
| 4 | 82.1 tok/s | 118.4 tok/s | 26.2 / 16.9 s |
| 8 | 138.1 tok/s | 209.0 tok/s | 16.3 / 9.4 s |
| 16 | 261.9 tok/s | 342.8 tok/s | 9.6 / 5.8 s |
| 32 | 497.6 tok/s | 476.9 tok/s | 6.0 / 4.2 s |

![Throughput and mean latency against batch size](docs/img/w4-batching-t4.png)

Continuous batching refills a slot as soon as its request finishes, which gives up to 1.51x the throughput of static batching. At batch size 32, 64 requests are only two rounds, so there is little left to refill, and prefilling prompts one at a time costs more than it saves. Full write-up: [Week 4](docs/week4.md).

## How I track progress

- **Tasks:** each step of the plan is a [GitHub issue](https://github.com/sur4jsk/nukvah/issues), grouped into one [milestone](https://github.com/sur4jsk/nukvah/milestones) per week. Commits close them with `Closes #N`.
- **Daily log:** [`LOG.md`](LOG.md), a few lines per working day: what I did, what broke, the numbers, what's next.
- **Concepts:** [`docs/`](docs/) has one write-up per week, with diagrams.
- **Numbers:** every benchmark run is appended to [`results/bench.jsonl`](results/bench.jsonl); the table above holds the headline results.

## Layout

```
nukvah/
  config.py     model hyperparameters
  model.py      Qwen2 transformer
  generate.py   generation loops
  quant.py      int8 and INT4 layers
  triton_int4.py  fused INT4 matmul (Linux + NVIDIA GPU only)
  kv_cache.py   KV cache, and per-slot cache for the scheduler
  scheduler.py  continuous batching
tests/          parity tests against Hugging Face (tiny random model; real model opt-in)
bench/          throughput and perplexity benchmarks
results/        bench.jsonl, one row per benchmark run
docs/           weekly write-ups and diagrams
LOG.md          daily dev log
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch                  # CPU-only: --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

## Usage

```bash
pytest tests/test_parity.py -q -k "not cache"   # parity tests on a tiny model (CPU, seconds)
NUKVAH_REAL=1 pytest tests -k real -s           # real 0.5B checkpoint (GPU recommended)
python bench/bench_generate.py --impl naive     # throughput, appended to results/bench.jsonl
python bench/bench_generate.py --impl hf        # Hugging Face baseline
python bench/bench_generate.py --impl cached --quant int4 --group-size 32 --kernel triton   # fused INT4 kernel (GPU)
```
