# Week 4: continuous batching

**Goal:** serve many requests at once without changing anyone's output.
**Status:** batched decode (stage 1) and the `Scheduler` (stage 2) are done. Next: the static vs continuous benchmark (stage 3).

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

## Interview Q&A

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
