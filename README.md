# Nukvah

An LLM inference engine, written from scratch in PyTorch, running **Qwen2.5-0.5B-Instruct**.
Built step by step: forward pass → KV cache → quantization → continuous batching → speedups → an OpenAI-compatible server.

## Results

All numbers from one Kaggle **Tesla T4**, fp16, same prompt, greedy decoding.

| Milestone | What changed | Tokens/s (128 new) | Memory / size | Quality check |
|---|---|---|---|---|
| Week 1 | Naive loop (no cache) | – | – | logits match HF ✅ |
| Week 2 | KV cache | – | – | cached == naive ✅ |
| Week 3 | INT8 / INT4 weights | – | – MB | perplexity – |
| Week 4 | Continuous batching | – (aggregate) | – | batched == single ✅ |
| Week 5 | – | – | – | – |
| HF Transformers | reference | – | – | – |

## Layout

```
nukvah/        the engine (you write the TODOs here)
  config.py       model sizes (hidden size, heads, layers...)        [done]
  model.py        the transformer itself                              [week 1]
  generate.py     the loop that produces text token by token          [week 1-2]
  kv_cache.py     memory of past keys/values so we don't redo work    [week 2]
  quant.py        storing weights in 8 or 4 bits                      [week 3]
  scheduler.py    serving many requests at once                       [week 4]
  server.py       HTTP API that the openai client can talk to         [week 6]
tests/            automatic checks that your code matches Hugging Face
bench/            scripts that measure speed and quality
results/          bench.jsonl, the lab notebook of every measurement
```

## Setup

Windows (CPU), in **cmd** inside the `nukvah` folder:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
pytest tests -x -q
```

Kaggle (GPU T4, Internet on), first notebook cell:

```python
!git clone https://github.com/sur4jsk/nukvah.git
%cd nukvah
!pip install -q -e .
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

## Commands

```bash
pytest tests -x -q                          # stops at the first unfinished piece = your to-do list
pytest tests -q -k rmsnorm                  # run one test
NUKVAH_REAL=1 pytest tests -k real -s    # real 0.5B model (Kaggle)
python bench/bench_generate.py --impl naive # speed, appended to results/bench.jsonl
python bench/perplexity.py --impl ours      # quality
python bench/plot.py                        # chart -> results/generate.png
```
