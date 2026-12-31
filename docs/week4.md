# Week 4: continuous batching

**Goal:** serve many requests at once without changing anyone's output.
**Status:** stage 1 (batched decode) done. Next: the `Scheduler` (stage 2), then the static vs continuous benchmark (stage 3).

Shapes: `B` rows (requests), `T` tokens in this call, `S` columns attended to (cached + new), `H` heads, `V` vocab.

## The idea in one paragraph

A bus costs the same fuel with 1 passenger or 32. A decode step is the bus: it reads all the weights whether it produces 1 token or 32. So we put many requests in one step.

- **Static batching:** everyone boards together, and nobody new boards until the last passenger gets off. If one request wants 500 tokens and seven want 20, seven seats ride empty for 480 steps.
- **Continuous batching** (Orca, vLLM): at every stop, finished passengers get off and waiting ones get on. The seats stay full.
- **Paged KV cache** (vLLM's own contribution, PagedAttention): don't reserve a max-length row of cache per request. Hand out small fixed-size blocks as the text grows and keep a table of who owns which, like an operating system's memory pages. Less waste means more requests fit.

Stage 1 builds the bus: several requests of different lengths in one tensor.

## Batched decode

Prompts have different lengths but a tensor is a rectangle, so short prompts are padded on the left:

```
columns      0  1  2  3  4
row 0        .  .  a  b  c      real = 0 0 1 1 1
row 1        d  e  f  g  h      real = 1 1 1 1 1
```

**Why left?** Each row's newest token is then in the last column, so `logits[:, -1]` is right for every row and all rows append at the same cache column.

Two things are now per row:

| Piece | Code | Shape | Without it |
|---|---|---|---|
| Positions | `(real.cumsum(1) - 1).clamp(min=0)[:, -T:]` | `[B, T]` | `a` is numbered 2, not 0 (harmless here, see below) |
| Mask | `(causal & real[:, None, :]) \| itself` | `[B, 1, T, S]` | real tokens read padding as if it were text |

### What happens if you remove each piece

Largest logit error against running each prompt alone, on the tiny test model (CPU, fp32):

| Change | Manual attention | SDPA |
|---|---|---|
| Nothing removed | 1.5e-06 | 1.5e-06 |
| No mask | **4.4** | **4.4** |
| No `itself` | **NaN** | 1.5e-06 |
| Positions counted by column | 1.5e-06 | 1.5e-06 |

- **The mask is what makes the output correct.**
- **Column positions do no harm here**, because RoPE only depends on the distance between two tokens, and left padding shifts a whole row equally. Counting real tokens is still the right habit: a model with learned absolute positions would break, and so would any layout with a gap between a row's tokens.
- **This CPU build's SDPA handles an all-masked row itself**, the hand-written softmax doesn't. `itself` means we don't depend on that.

### `build_attn_mask`, line by line

1. `causal`, `[T, S]`: the Week 2 rule. Query `i` sits in column `S - T + i` and sees that column and everything before it.
2. `real[:, None, :]`, `[B, 1, S]`: which columns hold real tokens. `&` broadcasts it, so each row gets its own `[T, S]` table.
3. `| itself`: every query may always see its own column (the NaN trap below).
4. `[:, None]`: a head dimension of 1, giving `[B, 1, T, S]`, which broadcasts over `H`.

For row 0 above, prefill (`x` = may look):

```
              keys  .  .  a  b  c
query .             x
query .                x
query a                   x
query b                   x  x
query c                   x  x  x
```

### `generate_batch`, line by line

1. Fill `ids [B, T0]` with padding, then write each prompt at the right-hand end.
2. `real [B, T0 + max_new_tokens]` is built once. Generated columns are already True, so each step takes `real[:, :S]`.
3. The first pass feeds all of `ids` (prefill), later ones feed `[B, 1]` (decode).
4. A row that hits EOS is marked done and its later tokens are dropped, but it stays in the batch until all rows finish. That waste is what the scheduler removes.

## Traps and what they taught

| Trap | What goes wrong | Lesson |
|---|---|---|
| A padding query with nothing to look at | Softmax over a row of all `-inf` is NaN, and `0 × NaN` is NaN, so it reaches real tokens in the next layer even though they mask it (seen with the manual backend) | Let every query see itself. The padding result is garbage but finite, and nobody reads it |
| Assuming wrong positions would show up in tests | RoPE hides a constant shift, so the logits still match | Remove a safeguard and measure before claiming it matters |
| `is_causal=True` with padding | It knows nothing about padding | Pass one mask that holds both rules |

## Interview Q&A

- **Why does batching raise throughput?** Decode is limited by per-step costs (reading weights, launching kernels) that don't grow with the batch. Sharing one step among B requests spreads them out.
- **Why pad on the left for generation?** Every row's next-token logits and next cache column line up.
- **How do you know batching didn't change the output?** Each row's logits are compared with running that prompt alone, within 1e-4, and the greedy tokens must be equal.
- **Could batched output still differ on a GPU in fp16?** Yes. Different batch shapes can use different kernels and round differently, which can flip a near-tie argmax. So the real-model check runs in fp32.

## How real systems do it

- **HF Transformers:** same approach, with `padding_side="left"` and a `[B, S]` `attention_mask`.
- **vLLM:** no padding. Tokens of all requests are packed together and each request finds its own KV blocks through a block table.
- **TensorRT-LLM:** calls continuous batching "in-flight batching".
