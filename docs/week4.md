# Week 4: continuous batching

**Goal:** serve many requests at once without changing anyone's output.
**Status:** done. On the T4, **continuous batching serves up to 1.51x more tokens per second than static batching (batch 8), and requests come back sooner at every batch size from 2 up**. At batch 32 static is 4% faster on throughput. Batching itself took Nukvah from 34 to about 480–500 tok/s.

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

## The scheduler

### One cache row per slot

`KVCache` has one bookmark for the whole batch. With passengers boarding at different times, each row needs its own, so `SlotCache` keeps `lengths[i]` per slot:

```
slot 0   a b c d e . . .     lengths[0] = 5
slot 1   f g . . . . . .     lengths[1] = 2   <- next token goes in column 2
```

In a decode step row `i` writes its k/v at column `lengths[i]` and may look at columns `0..lengths[i]`. That gives positions `[N, 1]` and a mask `[N, 1, 1, S]`. Reusing a slot only resets its length: the old text is overwritten or masked, never cleared.

### `step()`: board, move, get off

1. **Board (admit).** For each free slot, take the oldest waiting request and run its prompt `[1, T0]`. The prefill already produces the first new token.
2. **Move (decode).** One forward pass on `[N, 1]` gives every running request one more token.
3. **Get off (retire).** A request that reached `max_new_tokens` or EOS leaves, and its slot is free for the next `step()`.

`_add_token` does the "store the token, is it finished?" check for both 1 and 2, because a request that wants one token finishes at boarding.

Prefill and decode are separate forward passes here, which is the simplest correct choice. The cost is that running requests wait while a new prompt is processed. vLLM and others reduce that by cutting long prompts into chunks and mixing them with decode tokens (chunked prefill).

## Benchmark: Kaggle T4, fp16, 64 requests

`python bench/bench_batching.py`: 64 requests all waiting at time 0, prompts of 16–128 tokens, outputs of 8–128 tokens, 3,986 new tokens in total. One run per setting.

![Throughput and mean latency against batch size](img/w4-batching-t4.png)

| Batch | Static tok/s | Continuous tok/s | Speedup | Useful seats (static / cont.) | Mean latency (static / cont.) | Peak memory (static / cont.) |
|---|---|---|---|---|---|---|
| 1 | 34.2 | 33.5 | 0.98x | 100% / 100% | 60.9 / 62.2 s | 1.05 / 1.05 GB |
| 2 | 52.7 | 64.9 | 1.23x | 76% / 98% | 39.5 / 31.6 s | 1.10 / 1.06 GB |
| 4 | 82.1 | 118.4 | 1.44x | 61% / 93% | 26.2 / 16.9 s | 1.19 / 1.07 GB |
| 8 | 138.1 | 209.0 | **1.51x** | 51% / 86% | 16.3 / 9.4 s | 1.37 / 1.10 GB |
| 16 | 261.9 | 342.8 | 1.31x | 49% / 76% | 9.6 / 5.8 s | 1.73 / 1.14 GB |
| 32 | **497.6** | 476.9 | 0.96x | 49% / 58% | 6.0 / 4.2 s | 2.45 / 1.24 GB |

- **Useful seats:** share of row-steps that produced a token somebody asked for.
- **Mean latency:** time from the start until a request is returned. A static batch returns everything when its longest request is done.

### How to read it

**1. A step costs about 30 ms at any batch size.** Dividing time by steps gives 29.9 ms for one row and 31.2 ms for 32 (continuous, prefill excluded). 32 times the work for 4% more time means the GPU still has room, so throughput grows almost for free. It fits the Week 2 finding that per-step overhead, not compute, sets the speed.

**2. Continuous wins by filling seats.** At batch 8 it needs 571 decode steps where static needs 981 passes.

**3. At batch 32 the win disappears**, for two reasons:
- *Few steps left to save.* 64 requests are only two rounds of 32. Once the queue is empty, freed slots stay empty, so useful seats fall to 58%. Continuous takes 212 decode steps against 254 passes, a saving of about 1.3 s.
- *Prefill one at a time.* Continuous runs 64 separate prefills, 1.75 s in total. Static does the same prompts in 2 batched prefills, already counted in its 254 passes.

A longer queue should bring the lead back, because the slots would stay full for longer. That has not been measured. Batching the prefills would cut the other cost.

**4. Memory.** Static peaks higher because it prefills all rows at once, and the model returns logits for every prompt position: `[32, 128, 151936]` in fp16 is 1.24 GB, which matches the gap at batch 32 (1.22 GB). Only the last position is needed, so computing just that one is an easy future saving.

**5. Batch 1 is slower than `generate_cached`** (34 against 42 tok/s in Weeks 2 and 3). The batched path always builds and passes a mask, which `generate_cached` skips. That is the likely cause, but it was not profiled.

## Traps and what they taught

| Trap | What goes wrong | Lesson |
|---|---|---|
| A padding query with nothing to look at | Softmax over a row of all `-inf` is NaN, and `0 × NaN` is NaN, so it reaches real tokens in the next layer even though they mask it (seen with the manual backend) | Let every query see itself. The padding result is garbage but finite, and nobody reads it |
| Assuming wrong positions would show up in tests | RoPE hides a constant shift, so the logits still match | Remove a safeguard and measure before claiming it matters |
| Starting the slot cache with `torch.empty` | Leftover memory can be NaN. A short slot beside a long one is read past its end, and the mask turns that into `0 × NaN = NaN`, so argmax returns token 0. It showed up only sometimes, in 2 of 64 requests at batch 32 | Zero the storage. A mask hides numbers, not NaN |
| Dropping the token from the prefill | The request loses its first token and `_decode` has nothing to feed | The prefill's last logits are the first new token |
| Checking "finished?" only after decode | A 1-token request gets 2 tokens | Check after every token, wherever it came from |
| Refilling only when all slots are empty | It is static batching again | Refill at the start of every step |
| `is_causal=True` with padding | It knows nothing about padding | Pass one mask that holds both rules |

## What I learned

- Batching is nearly free until the GPU is busy: a decode step took about 30 ms for 1 request or 32. Continuous batching then wins by keeping slots full, up to 1.51x over static, and that lead disappears when the queue runs dry and prompts are prefilled one at a time.

## Interview Q&A

- **When does continuous batching not help?** When outputs have similar lengths, or when the queue is short compared with the batch size. In my run, 64 requests at batch 32 were 4% slower than static on throughput, but still 1.43x better on mean latency.

- **Why does batching raise throughput?** Decode is limited by per-step costs (reading weights, launching kernels) that don't grow with the batch. Sharing one step among B requests spreads them out.
- **What does the scheduler do in one step?** Fills free slots from the queue (prefill), decodes one token for all running requests, and removes the finished ones.
- **Static vs continuous batching?** Static waits for the longest request before starting new ones. Continuous refills a slot as soon as its request finishes.
- **What happens to the KV cache when a request finishes?** Nothing is cleared. The slot's length is reset and the next request overwrites it.
- **What is the weakness of this design?** Every slot reserves `max_seq_len` columns even for short requests. PagedAttention fixes that with small blocks.
- **Why pad on the left for generation?** Every row's next-token logits and next cache column line up.
- **How do you know batching didn't change the output?** Each row's logits are compared with running that prompt alone, within 1e-4, and the greedy tokens must be equal.
- **Could batched output still differ on a GPU in fp16?** Yes. Different batch shapes can use different kernels and round differently, which can flip a near-tie argmax. So the real-model check runs in fp32.

## How real systems do it

- **HF Transformers:** same approach, with `padding_side="left"` and a `[B, S]` `attention_mask`.
- **vLLM:** no padding. Tokens of all requests are packed together and each request finds its own KV blocks through a block table.
- **TensorRT-LLM:** calls continuous batching "in-flight batching".
