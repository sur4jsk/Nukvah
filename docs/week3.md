# Week 3: quantization

**Goal:** a smaller model, with perplexity to show what it costs in quality.
**Status:** done. All quantization tests pass (the 1 remaining failure is the Week 4 scheduler TODO). On the T4, **int8 is 36% smaller with no measurable quality loss; INT4 is 52–54% smaller but perplexity rises 20–41%**. Both are slower than fp16, which is the motivation for Week 5.

Shapes: a linear layer's weight is `[out, in]`. `g` = group size, `G = in / g` = groups per row.

## The idea in one paragraph

Store each weight as a small integer plus a shared scale: `w ≈ q × scale`. The scale is chosen so the largest weight it covers lands on the largest integer, and everything else is rounded to the nearest step. This is *weight-only* and *symmetric* (no zero-point): activations stay fp16, and the weight is rebuilt in fp16 just before each matmul.

## Int8: one scale per output row

| Step | Code | Shape |
|---|---|---|
| Scale | `max\|row\| / 127` | `[out]` |
| Quantize | `round(w / scale[:, None])` | int8 `[out, in]` |
| Forward | `weight_q * scale[:, None]`, then `F.linear` | `[B, T, in]` → `[B, T, out]` |

**Why per row?** One large weight stretches the scale for everything that shares it. In a random matrix with one row made 40x bigger, the error on the other rows was 0.7% with per-row scales and 32% with a single scale.

## INT4: one scale per group, two weights per byte

Four bits give only 16 values, so a whole row on one scale is too coarse. Each row is split into groups of 32, 64 or 128 columns, each with its own scale.

| Step | Code | Shape |
|---|---|---|
| Group | `unflatten(1, (-1, g))` | `[out, G, g]` |
| Scale | `max\|group\| / 7` | `[out, G]` |
| Pack | `low \| (high << 4)` after adding 8 | int8 `[out, in]` → uint8 `[out, in/2]` |
| Forward | unpack, multiply by `scales[..., None]`, `F.linear` | back to `[out, in]` |

**Cost of the scales:** each is 2 bytes in fp16, so they add `16 / g` bits per weight: 4.5 bits at `g = 32`, 4.125 at `g = 128`. Four times as many scales adds only 17 MB.

## What gets quantized

`quantize_model` swaps every `nn.Linear` inside the 24 blocks (358M weights). The embedding (136M weights, 272 MB in fp16) is left alone because it is also the LM head. That is why int8 gives 36% rather than 50%.

## Benchmark: Kaggle T4, KV cache + SDPA, 47-token prompt

Perplexity: first 40k tokens of the WikiText-2 test split, 512-token windows, lower is better.

| Weights | Size | tok/s at 32 | 128 | 512 | ms/token at 512 | Peak memory at 512 | Perplexity |
|---|---|---|---|---|---|---|---|
| fp16 | 988.1 MB | 42.2 | 42.3 | 41.8 | 24.0 | 1028 MB | 18.90 |
| int8 | 630.8 MB | 32.0 | 32.1 | 32.1 | 31.2 | 680 MB | 18.84 |
| INT4, g = 32 | 473.7 MB | 18.4 | 18.7 | 18.5 | 54.2 | 527 MB | 22.69 |
| INT4, g = 64 | 462.5 MB | 19.7 | 19.3 | 19.2 | 52.1 | 516 MB | 23.91 |
| INT4, g = 128 | 456.9 MB | 19.3 | 19.4 | 19.2 | 52.2 | 510 MB | 26.66 |

How to read it:
1. **Int8 quality is equal to fp16.** The 0.3% gap is too small to call int8 better.
2. **INT4 loses real quality:** perplexity is up 20% / 27% / 41% at g = 32 / 64 / 128. This is plain round-to-nearest, with no calibration.
3. **g = 32 is the best INT4 setting here.** Compared with g = 128 it costs 17 MB and about 4% speed, and recovers about half of the perplexity loss.
4. **Fewer bytes stored, but slower decode.** See below.

### Why quantized decode is slower than fp16

Fewer bytes per weight should help a step limited by memory bandwidth. Two things cancel that here:

- **Week 2 showed decode is limited by overhead, not bandwidth.** Reading the weights is only ~3 of the 24 ms per token, so shrinking them can save very little.
- **Dequantize-then-matmul adds work.** Int8 runs 2 extra ops (cast, multiply) in each of 168 linear layers. INT4 runs about 7 (mask, shift, stack, cast, subtract, cast, multiply), over 1,100 extra ops per token. Each writes a full-size temporary to GPU memory that the next one reads back, ending with the same fp16 weight the unquantized model starts with.

These are counted from the code, not profiled; `torch.profiler` in Week 5 can split the time between launches and memory traffic. The fix is a **fused kernel** that dequantizes in registers inside the matmul, so the fp16 weight is never written to memory.

## Traps and what they taught

| Trap | What goes wrong | Lesson |
|---|---|---|
| Computing scales in fp16 | Extra rounding error on top of quantization | Do the maths in fp32, store the scale in the model dtype |
| All-zero row or group | Scale is 0, so `w / scale` is NaN | `clamp_min(1e-8)` |
| Packing signed values directly | The sign bits of the low value leak into the high nibble | Shift to unsigned `[0, 15]` first |
| `load_dataset("wikitext")` | Newer `huggingface_hub` rejects names without an owner | Use `Salesforce/wikitext` |
| Speed rows without the group size | INT4 runs can't be told apart in `bench.jsonl` | Record every setting that changes the result |

## What I learned

- Quantization is a memory win first. It becomes a speed win only when the kernel reads the small format directly; dequantizing to fp16 before the matmul made int8 23% slower and INT4 more than 50% slower than fp16.

## Interview Q&A

- **Why per-channel scales instead of one per matrix?** Rows have different ranges. One scale lets the largest row set the step size for all of them.
- **Why does INT4 need groups when int8 doesn't?** Int8 has 255 levels, so a row's outlier still leaves fine steps. INT4 has about 15, so an outlier wipes out its neighbours; small groups limit how many it affects.
- **Why is the int8 model not half the size?** The tied embedding / LM head stays fp16 and is 272 MB of the 988 MB.
- **Why measure perplexity instead of parity?** Quantization changes the outputs on purpose. Perplexity measures how well the model still predicts real text.
- **What are outlier features (LLM.int8())?** A few *activation* dimensions with very large magnitudes in bigger models. They break int8 matmuls that quantize activations too, so LLM.int8() keeps them in fp16. Weight-only quantization leaves activations alone.

## How real systems do it

- **llama.cpp:** `Q8_0` and `Q4_0` use blocks of 32 weights with one scale each, close to g = 32 here. Its kernels work on the packed blocks directly. The `Q4_K` formats use nested blocks and a better scale search.
- **GPTQ / AWQ:** calibrate on sample text to choose better 4-bit weights than round-to-nearest, commonly at g = 128. vLLM and TensorRT-LLM can serve such checkpoints.
- **bitsandbytes:** `LLM.int8()` and 4-bit NF4 in HF Transformers. NF4 spaces its 16 levels for normally distributed weights.
