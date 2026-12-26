# How a language model works

This lesson is for anyone who wants the idea, not a product demo. You can stop after Level 1, Level 2, or Level 3. Everyday words come first. The matching technical word comes after.

The tiny model that goes with this lesson is a microscope. It is not a chatbot, and it does not understand language the way a person does.

---

## The one-sentence version

A language model looks at the text so far, **combines information from earlier pieces**, and asks: **what is the most likely next piece?** Then it can add that piece and ask again.

---

## Level 1 — Basic understanding

### Tokens: the pieces the model actually sees

People read words and letters. A model reads **tokens**: small pieces of text.

A token might be a whole word (`cat`), a piece of a word (`ing`), a letter (`c`), or a punctuation mark (`.`).

Before training, we build a **tokenizer**: a fixed list of allowed pieces, plus a rule for splitting text into those pieces. That list lives in a **vocabulary file**. In this project the file is `vocab.txt`. Line 0 is the first token, line 1 is the next, and so on. The line number is the **token ID**.

The model never sees the original sentence as letters on a page. It sees a list of token IDs.

**Teaching example.** The sentence `The cat sat.` becomes word tokens:

`<bos>` `the` `cat` `sat` `.` `<eos>`

- `<bos>` means “the text starts here.”
- `<eos>` means “the text ends here.”
- `Cat` and `cat` share one token, because the tokenizer lowercases the text.
- `.` is its own token, so the model can learn when a sentence ends.

This teaching model uses **whole-word tokens** from a limited vocabulary file. A next-token guess then reads as a word, such as “the next word is *sat*.” That is an educational simplification. A real product LLM often uses **subword** tokens, pieces of words, so a rare word can still be spelled from parts.

The vocabulary file is the list of tokens the model can represent and generate. It is not the model’s knowledge.

A few lines from this project’s `vocab.txt`:

```text
0  <pad>
1  <bos>
2  <eos>
3  the
4  .
5  is
6  in
7  on
```

If a word is not in the file, this teaching model cannot read it. The demo highlights the unknown words and asks you to replace or remove them. It never silently deletes them, because that can change the meaning. A real LLM usually does not ask someone to remove an unfamiliar word. Asking you to fix the input is another teaching simplification.

### Next-token prediction: the only job

Training and using the model both come down to one question:

> Given the tokens so far, which token is most likely next?

If the text so far is `the cat`, a decent model might give high scores to `sat`, `is`, or `ran`, and a very low score to `purple`.

The model first produces raw vocabulary scores, called **logits**. Softmax turns those logits into probabilities, one per token. The model can:

- pick the top token (a **greedy** guess), or
- sample from the likely tokens, so the same prompt can continue in more than one way.

This demo shows the top 5 word guesses with probabilities, and continues by always picking the top token.

Repeating “guess, add, guess again” is how the model writes a longer stretch of text. Generation stops at `<eos>` or after 12 tokens. The model must not generate `<pad>` or `<bos>`.

### Training: learning from examples, not from rules

Nobody writes a rule like “after *the cat*, prefer *sat*.” The model starts with random **parameters**. Training repeats a simple loop:

1. Take an example from the training text.
2. Ask the model to predict the next token at each position.
3. Compare each prediction with the true next token and compute a **loss**.
4. Adjust the parameters so the true next token becomes more likely.
5. Do this many times, across many examples.

**Loss** is a score of how surprised the model was by the true next token. Training tries to make that surprise smaller.

The model can improve even when its top guess is already correct, because the probability of the true token can still go up.

**One example makes many training targets.** For `the cat sat on the mat.`:

| Input context | Expected next token |
| --- | --- |
| `<bos>` | the |
| `<bos>` the | cat |
| `<bos>` the cat | sat |
| `<bos>` the cat sat | on |
| `<bos>` the cat sat on | the |
| `<bos>` the cat sat on the | mat |
| `<bos>` the cat sat on the mat | . |
| `<bos>` the cat sat on the mat . | `<eos>` |

**Training** and **inference** are different:

- During **training**, the correct next token is known, so loss can be measured.
- During **inference**, the correct next token is unknown, so the model uses its own guess.

### Why 500 examples are enough to see the idea

A product LLM is trained on a huge amount of text. That is not required to **see** how the idea works.

This project uses 500 short controlled examples. Only 400 of them train the model. 50 validation examples decide when to stop. 50 test examples stay unused until the final check.

With repeated patterns and a small word list, a tiny attention model can still:

- learn which words tend to follow which others
- combine information from earlier words
- finish a short in-domain prompt in a way that looks a bit like the training examples
- fail in ways that are easy to explain

The model can also produce new combinations of words it has seen, including wrong or made-up combinations. It does not look up facts.

The teaching point: **the core prediction job stays similar.** Architecture, data quality, scale, and later training also change what a real system can do.

---

## Level 2 — How it works internally

### Embeddings: from an ID to learned numbers

A token ID is only a name tag. The number `14` does not mean that `cat` is “more” than `the`.

An **embedding** is a learned list of numbers that stands for that token. In this model, each token becomes **32 learned numbers**. Nearby uses can end up with similar lists, because training adjusts those numbers. You do not need to know what each of the 32 numbers means.

The model also adds a **position embedding**, so it knows whether `cat` is the first word or the fifth. Attention needs that order signal. Without it, `dog bites man` and `man bites dog` would look too much alike.

```text
Word: cat
    |
Token ID: 14
    |
Embedding: 32 learned numbers
    |
Add position embedding
    |
Calculate Query, Key and Value
```

Embeddings and position information come **before** attention.

### Attention: how earlier tokens contribute

When the model guesses the next token, it combines information from the tokens it can see.

**Attention** is that combining step. For each token, the model builds three small lists of numbers:

| Name | Beginner meaning |
| --- | --- |
| Query | What information am I looking for? |
| Key | What information can I be matched with? |
| Value | What information can I contribute? |

Inside attention there are two intermediate results:

```text
Compare Query with Keys
    |
Raw attention scores
    |
Apply causal mask (and padding mask where needed) and softmax
    |
Normalized attention weights
    (sum to 1 across allowed tokens)
    |
Weighted combination of Values
```

The demo displays the **normalized attention weights** after softmax, not the raw Query-Key scores. Those weights can be shown as percentages.

A high attention weight means that head took more information from that token’s Value. It does **not** fully explain why the model made the final prediction. Attention weights are a useful window, not a complete reason.

Keep two kinds of numbers apart:

- **Parameters** are the learned numbers stored in the trained model. Training changes them. Using the model does not.
- **Attention weights** are the look-back for the current prompt. They can change with every prompt.

The model may look at the current token and tokens **already seen**. It may not look at future tokens. That rule is called a **causal mask**. The mask is applied before softmax. Padding tokens must receive zero attention when they are used as keys.

### Two heads: two look-backs

This tiny model uses **one Transformer block** so the weights can be printed and shown. That block uses **two heads**. A head is one look-back. Different heads **can** learn different patterns, but that is not guaranteed. The honest thing is to show both heads and let the weights speak.

Each token starts as **32 numbers**. Each head does **not** simply take half of those numbers. Each head uses learned projections to make its own 16-dimensional Query, Key, and Value. The two head results are joined and projected back to 32 numbers.

### Worked example from the trained model

Prompt typed into the demo:

`the cat sat on the`

The tokenizer prepends `<bos>` and does not append `<eos>`, because we are asking the model to continue:

| Token | ID |
| --- | --- |
| `<bos>` | 1 |
| `the` | 3 |
| `cat` | 14 |
| `sat` | 85 |
| `on` | 7 |
| `the` | 3 |

Each ID becomes 32 learned numbers, plus a position embedding. The two heads then look back from the final active token, `the`.

Normalized attention weights from the restored best checkpoint, for that final `the`:

| Token | Head 1 | Head 2 |
| --- | --- | --- |
| `<bos>` | 51.1% | 0.0% |
| `the` | 10.4% | 0.2% |
| `cat` | 1.4% | 0.1% |
| `sat` | 7.1% | 0.1% |
| `on` | 13.9% | 99.6% |
| `the` | 16.2% | 0.0% |

Head 2 put almost all of its weight on `on`. Head 1 spread its weight more widely, including a large share on `<bos>`. That shows where each head looked. It is not a full proof of the guess.

The trained model’s top next-word guesses for this prompt were:

1. `bed` — 18.9%
2. `floor` — 18.2%
3. `shelf` — 12.7%
4. `table` — 9.7%
5. `box` — 8.2%

The greedy continuation was `bed.` and then `<eos>`. A person might have hoped for `mat`, because `the cat sat on the mat` is a familiar sentence. The tiny model follows the places that actually followed `sat on the` in its 400 training examples, such as `bed`, `floor`, and `chair`. That is the mechanism working, not a claim that the model knows the children’s story.

### Try this

1. Start the local page described in the README.
2. Type `the cat sat on the` and press **Guess**.
3. Read the token IDs, the top 5 guesses, and both heads’ normalized attention weights.
4. Press **Continue** and watch the greedy continuation stop at `<eos>` or after 12 tokens.
5. Press **Compare untrained vs trained** to see random guesses next to trained guesses.
6. Type a word that is not in `vocab.txt`, such as `the cat sat on the rug`. The page highlights `rug` and asks you to replace or remove it. It does not guess.

The journey view uses the trained model’s real numbers. The attention weights are not hard-coded.

---

## Level 3 — Technical details

### The tiny Transformer block

The real model in this project is a one-block decoder-only Transformer:

```text
Input text
    |
Tokenizer -> token IDs
    |
Token embeddings + position embeddings (32 dimensions)
    |
One Transformer block
    |
    +-- Layer normalization
    +-- Causal multi-head self-attention (2 heads, 16-dimensional Q/K/V each)
    |       mask before softmax
    |       Head 1 + Head 2 -> concatenate -> output projection
    +-- Residual connection
    +-- Layer normalization
    +-- Feed-forward network (32 -> 128 -> 32) with GELU
    +-- Residual connection
    |
Final layer normalization
    |
Vocabulary projection -> logits
    |
Softmax -> next-token probabilities
```

A **residual connection** adds the block input back in, so the original signal is not thrown away. **Layer normalization** keeps the numbers in a stable range. **GELU** is the nonlinear step inside the feed-forward network.

The context window is **16 tokens**. A complete training example may contain up to **17 tokens**, including `<bos>` and `<eos>`. Training then shifts that sequence by one token, so the input and the target each have at most 16 tokens. Some training examples use all 16 input positions, so learned position embedding 15 receives a training signal.

If a user prompt is longer than 16 tokens, the model keeps the most recent 16. The page shows both the full tokenized prompt and the active context, because truncation can remove `<bos>`. During a long continuation, the window slides forward.

### Loss, backpropagation, gradient descent

Training uses the raw logits with **cross-entropy loss**. Cross-entropy is large when the true next token received a low probability, and small when that token received a high probability. Padding tokens are ignored in the loss.

**Backpropagation** computes how each parameter contributed to the loss. **Gradient descent**, here with the Adam optimizer, nudges the parameters so the true next token becomes more likely.

The detailed calculus is optional. The useful picture is: measure surprise, then change the stored parameters a little so the same example would be less surprising next time.

The demo converts logits to probabilities only for display.

### What this run actually measured

These numbers come from the restored best validation-loss checkpoint, not from a hand-written example.

- Training examples: 400. Validation: 50. Test: 50.
- Vocabulary: 148 content tokens plus `<pad>`, `<bos>`, and `<eos>`.
- CPU training time: about 2.1 seconds. Early stopping ran 61 epochs and restored epoch 53.
- Training loss fell from 4.865 to 1.077. Validation loss fell from 4.599 to 1.980.
- Test loss: 1.993. A token-frequency baseline counted only on the training set scored 3.859 on the same test tokens. Lower is better, so the attention model beat that baseline.
- Test top-1 next-token accuracy: 55.5%. Top-5: 70.8%.
- Reloading the saved checkpoint produced the same greedy guess for `the cat`: `sat`.

Several unseen in-domain prompts received plausible completions, such as `the dog is thirsty . it wants` → `water.` Perfect grammar on every prompt is not required.

### One honest failure

Prompt: `the cat is hungry . it wants`

Training often continued this pattern with `fish`. The restored model’s top guess was `bread` (26.3%), then `water`, then `rice`. The greedy continuation was `bread.`

The earlier word `hungry` did not reliably control the next food. A one-block model trained on 400 examples can miss that context and copy a more frequent local pattern. Attention weights can show where a head looked. They still do not give a complete reason for the mistake, and they do not mean the model understood hunger.

### What a real LLM still adds

A real LLM keeps the same core loop — next-token prediction with attention — and adds a lot around it:

| Tiny teaching model | Real LLM |
| --- | --- |
| 500 controlled examples | Huge text collections |
| Whole-word tokens from a small vocabulary file | Subword tokens from a huge vocabulary |
| 32 numbers per token | Thousands of numbers per token |
| 16-token context | A long context window |
| One Transformer block, two heads | Many blocks, each with many heads |
| Seconds of training on a CPU | Large clusters, long training runs |
| Continues in the style of the tiny data | Follows instructions, uses tools, chats |

**Fine-tuning and chat** come after the base next-token model. A chat model is still guessing the next token with attention. It has been trained further so that the next tokens look like a helpful reply.

This tiny attention model is the real model for the lesson. Subword tokens, depth, data size, and chat training are what a product model still adds.

The tiny model is a microscope for the idea. It is not a chatbot, and it does not understand language like a person.
