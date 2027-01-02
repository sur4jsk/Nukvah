# Week 5: a fused INT4 kernel

**Goal:** make INT4 decode faster without changing its output.
**Status:** done. On the T4, **INT4 decode goes from 19.8 to 33.0 tok/s (1.66x) with the same perplexity**. fp16 is still faster at 41.9 tok/s.

Shapes: the weight is `[out, in]`, the input is `[M, in]` with `M = B * T`. `g` = group size.

## The problem

The PyTorch `Int4Linear` unpacks `[out, in/2]` bytes into a full fp16 weight `[out, in]`, writes it to GPU memory, then reads it back for the matmul. It does this in all 168 linear layers, for every token.

## The idea in one paragraph

Unpack a few weights in registers, multiply them by the input straight away, add to a running sum, and move on. The full fp16 weight is never written to memory. This is called a *fused* kernel, and it is written in Triton (`nukvah/triton_int4.py`).

## How the kernel works

| Step | What happens | Shape |
|---|---|---|
| Grid | one program per output number | `(M, out)` |
| Loop | 256 bytes (512 weights) of the row at a time | 2 steps for 896 inputs, 10 for 4864 |
| Load | packed bytes, laid out by scale group | `[256 / (g/2), g/2]` |
| Unpack | low nibble = even column, high = odd, minus 8 | same |
| Multiply | `sum(w * x)` per group, then times that group's scale | `[256 / (g/2)]` |
| Finish | add the groups, add the bias, round to fp16 | one number |

Sums are done in fp32. The scale is shared by a whole group, so it is applied once after the sum instead of once per weight.

## Benchmark: Kaggle T4, KV cache + SDPA, 47-token prompt

fp16 activations, group size 32, all from one session. Best of 3 runs each.

| Weights and kernel | tok/s at 32 | 128 | 512 | ms/token at 512 | Peak memory at 512 | Perplexity |
|---|---|---|---|---|---|---|
| fp16 | 42.3 | 40.7 | 41.9 | 23.9 | 1028 MB | 18.90 (Week 3) |
| INT4, PyTorch | 19.4 | 19.6 | 19.8 | 50.4 | 527 MB | 22.69 (Week 3) |
| INT4, Triton | 27.5 | 32.1 | 33.0 | 30.3 | 504 MB | 22.69 |

How to read it:
1. **The kernel removes 20 ms per token.** That is most of the 26.6 ms that INT4 was losing to fp16.
2. **Quality is unchanged.** Perplexity is 22.69 both ways, as it should be: the weights are the same.
3. **INT4 is now a fair trade.** It uses half the peak memory of fp16 and is 21% slower, instead of 53% slower.
4. **Short outputs gain less** (27.5 tok/s at 32 new tokens). The likely reason is the prompt: the kernel reads the weights again for every prompt token. Prompt time was not measured on its own.

### What is left (not profiled)

The kernel is still 6.5 ms per token behind fp16. Reading the weights should take only a few ms in every row of the table, so memory bandwidth is not the limit. **Hypothesis:** the cost of launching the kernel from Python in each of 168 layers. `torch.profiler` would confirm or rule that out, and should come before any tuning.

## What I learned

- INT4 was slow because of how I ran it, not because of the format. Rebuilding the full fp16 weight for every token cost about 20 ms. Unpacking inside the matmul made the same weights 1.66x faster with identical perplexity.

## How real systems do it

- **llama.cpp** also multiplies straight from packed 4-bit blocks, without building the full weight first.
