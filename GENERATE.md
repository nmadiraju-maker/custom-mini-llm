# Generate this tiny LLM project from scratch

Paste everything below this line into a coding model. The prompt is self-contained. Rebuild the project from these requirements. Do not assume this repository, a saved checkpoint, or any other local files already exist.

---

You are building a complete, runnable educational mini-LLM project. Create every file listed at the end. Use Python 3.12, PyTorch, and Flask. CPU is enough. Do not initialize a git repository unless asked. After you finish, the project must train on a laptop CPU, save a checkpoint, and serve a local beginner playground.

## Teaching goal

The main goal is to teach how a language model works. The tiny model is a microscope for that lesson. It is not a chatbot, and it does not understand language the way a person does.

Write one beginner lesson in `lesson.md` with progressive levels:

1. Basic understanding: tokens, next-token prediction, training.
2. How it works internally: embeddings, position information, Query / Key / Value, attention heads.
3. Technical details: Transformer block, causal masking, cross-entropy, backpropagation.

Everyday words come first. The matching technical word comes after. No math is required for Level 1.

The one-sentence version: a language model looks at the text so far, combines information from earlier pieces, and asks what is the most likely next piece. Then it can add that piece and ask again.

The lesson must:

- Explain tokens, token IDs, a limited vocabulary file, and whole-word tokens as an educational simplification. A real LLM often uses subword tokens.
- Explain embeddings and position embeddings before attention. A token ID is a name tag. An embedding is 32 learned numbers.
- Teach Query as “what am I looking for?”, Key as “what can I be matched with?”, and Value as “what can I contribute?”
- Distinguish learned parameters from attention weights, and raw attention scores from normalized attention weights after softmax.
- Say that a high attention weight shows where a head looked. It does not fully explain the prediction.
- Show one example as several next-token training targets, and distinguish training from inference.
- Say why 500 designed examples are enough to see the mechanism.
- Say what a real LLM still adds: more data, subword tokens, more dimensions, longer context, many stacked blocks with many heads, instruction training.
- Present “replace or remove unknown words” as a teaching simplification.
- Include one worked walk-through from text to a next-word guess.
- Point the reader to the playground after the model exists.
- Avoid claiming the tiny model is a chatbot or that it understands like a person.

## What to build

Build these pieces, in this order:

1. A controlled corpus of 500 short English examples.
2. A 400 / 50 / 50 train / validation / test split.
3. A word tokenizer and `vocab.txt` built from the training split only.
4. A one-block decoder-only Transformer.
5. CPU training that restores the best validation-loss checkpoint.
6. Test-set evaluation against a training-only frequency baseline.
7. A beginner playground web page that shows the live forward pass.
8. Acceptance tests that reload the saved checkpoint.

A count-based next-word guesser is not the real model and is not part of this build.

## Dataset

Design a small controlled language with recurring patterns and variation. Do not fill the set with hundreds of near-copies of one template.

Use patterns such as:

- Animal actions: `the cat drinks milk .` / `the dog drinks water .`
- Food: `i like apples .` / `she likes bananas .`
- Places: `the book is on the table .` / `the cup is on the shelf .`
- Weather: `today is sunny .` / `today is cold .`
- Activities: `he reads a book .` / `she writes a letter .`
- Two-sentence context, so attention can use earlier words: `the dog is thirsty . it wants water .`

Rules:

- Exactly 500 examples in `data/corpus.txt`. An example may be one sentence or two short sentences.
- Exactly 400 train, 50 validation, 50 test. Only the 400 training examples update the model.
- One example per line. Lowercase. End each example with `.` or `?`.
- No duplicate or near-duplicate examples across train, validation, and test.
- Validation and test must contain new combinations of known patterns. Every validation and test word must still appear in training.
- A complete training example, including `<bos>` and `<eos>`, may have at most 17 tokens. After the one-token shift, input and target each have at most 16 tokens.
- Include some training examples that use all 16 input positions, so learned position embedding 15 receives a training signal. Example full-length lines: `the small red cat sat on the big blue chair and the dog sleeps .`
- Include the teaching walk-through line `the cat sat on the mat .` in training.
- Include hungry-wants training lines for several animals, such as:
  - `the fish is hungry . it wants bread .`
  - `the mouse is hungry . it wants bread .`
  - `the duck is hungry . it wants bread .`
  - `the dog is hungry . it wants meat .`
  - `the bird is hungry . it wants rice .`
  - `the horse is hungry . it wants apples .`
  - `the cow is hungry . it wants rice .`
- Do **not** put `the cat is hungry . it wants fish .` in the training split, and do not put any training line containing `wants fish`. The only hungry-cat continuation in the corpus is the validation line `the cat is hungry . it wants meat .`. This matters for the honest-failure card.
- Use seed 42 when shuffling or trimming the split.
- After writing the files, validate the dataset before training. If any check fails, fix the dataset. Do not silently drop evaluation examples, and do not add validation-only or test-only words to the vocabulary.

Dataset validation must check:

- Split sizes 400 / 50 / 50 and corpus size 500.
- Every example tokenizes with `vocab.txt`.
- No unknown tokens in any split.
- Every example is at most 17 tokens including `<bos>` and `<eos>`.
- Shifted training input and target each have at most 16 tokens.
- Some training examples use all 16 input positions.
- Content vocabulary is in the target range 100–150 if possible, and never above the hard cap of 200.
- No duplicates inside a split or across splits.
- Important words such as `the`, `cat`, `dog`, `is`, `on`, `wants`, `hungry`, `thirsty`, `likes`, `today`, `book`, and `.` repeat in training.
- Validation and test contain enough new combinations of known patterns.

Write `data/corpus.txt`, `data/train.txt`, `data/val.txt`, `data/test.txt`, and `data/vocab_table.txt`. The vocab table has columns `id`, `token`, and `train_count`.

## Tokenizer and unknown words

Use whole-word tokens.

`vocab.txt` rules:

- One token per line.
- Line number is the token ID, starting at 0.
- The first three lines must be `<pad>`, `<bos>`, `<eos>`.
- Remaining tokens are content tokens from the **training split only**, most common first.
- Target 100–150 content tokens. Hard cap 200.
- No duplicate tokens.
- Also copy the same vocabulary to `checkpoints/vocab.txt` after training, and write `checkpoints/tokenizer.json` with the vocab and special tokens.

Tokenization rules:

- Lowercase the text.
- Split with a regex that keeps special tokens, lowercase words, digit runs, `.` `,` `?`, and any other non-whitespace character as its own token.
- A training example is `<bos>` + content tokens + `<eos>`.
- A user prompt is `<bos>` + content tokens. Do not append `<eos>`.
- Decode by skipping special tokens when asked, and attach `.` `,` `?` to the previous word.

Unknown-word behavior:

- If a prompt contains a token that is not in `vocab.txt`, highlight those words and ask the user to replace or remove them.
- Do not guess until every word is known.
- Never silently delete unknown words.
- Do not add an `<unk>` token.
- Example refusal prompt: `the cat sat on the rug`. `rug` is unknown.

Show a vocabulary table on the page: token ID, token, and training count.

## Model architecture

The real model is a tiny decoder-only Transformer. Use these defaults from the approved checkpoint config:

| Setting | Value |
| --- | --- |
| `vocab_size` | length of `vocab.txt` (151 in the reference build: 148 content tokens plus 3 special tokens) |
| `d_model` | 32 |
| `n_heads` | 2 |
| `n_layers` | 1 |
| `d_ff` | 128 |
| `context` | 16 |
| `pad_id` | 0 |
| head dimension | 16 (`d_model / n_heads`) |

Forward path:

```text
Input text
    |
Tokenizer -> token IDs
    |
Token embeddings + learned position embeddings (32 dimensions)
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

Implementation requirements:

- `TinyTransformer.forward()` returns `(logits, weights)`.
- Keep exactly one forward implementation. Training, evaluation, Guess, Continue, and inspection must use that same path.
- Add an optional capture path on that same forward pass. When capture is on, record token embeddings, position embeddings, summed embeddings, first layer-norm output, Query, Key, Value, raw scores, blocked positions, mixed and projected attention, feed-forward hidden and output, final layer-norm output, and logits.
- Apply the causal mask before softmax. A token may look at itself and earlier tokens. It may not look at the future.
- Padding keys must receive zero attention.
- Each head uses learned projections to make its own 16-dimensional Query, Key, and Value. Do not describe a head as taking half of the original 32 numbers.
- The language-model head has no bias and projects to `vocab_size`.
- Reject sequences longer than 16 tokens inside `forward()`. Truncation happens before the model call.
- Count parameters from the loaded module. In the reference build the total is 22,944. Show a live breakdown: token embeddings, position embeddings, attention QKV, attention output projection, feed-forward, layer norms, vocabulary projection, and total. Do not type those counts into the page as constants.

Prompt and generation rules:

- If a prompt is longer than 16 tokens, keep the most recent 16. Show both the full tokenized prompt and the active context, because truncation can remove `<bos>`.
- During generation, slide the 16-token window forward.
- Stop at `<eos>` or after 12 generated tokens.
- Never emit `<pad>` or `<bos>`.
- Greedy decoding is the default. Do not add sampling in this build.

## Training defaults

Train on CPU. Use these current code defaults:

| Setting | Value |
| --- | --- |
| Device | CPU |
| Seed | 42 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Max epochs | 100 |
| Early stopping | 8 epochs with no validation-loss improvement of more than `1e-6` |
| Loss | cross-entropy on raw logits, ignore `<pad>` |
| Saved checkpoint | lowest validation loss |

Training procedure:

1. Validate the dataset.
2. Encode each example as shifted input and target, pad to 16, and build a padding mask.
3. Shuffle training batches with a generator seeded at 42.
4. Print train and validation loss after each epoch.
5. Save `checkpoints/best.pt` whenever validation loss improves.
6. After training, restore the best checkpoint, then rewrite `best.pt` with the restored weights, config, and extra fields: epoch, val loss, train loss, restored flag, CPU train seconds, and history.
7. Save `checkpoints/config.json`, `checkpoints/history.json`, `checkpoints/train_summary.json`, `checkpoints/vocab.txt`, and `checkpoints/tokenizer.json`.
8. Record actual CPU training time.

`best.pt` must contain `model_state`, `config`, and `extra`.

Use validation only to decide when to stop and which checkpoint to keep. Use the test set only for the final report.

On the playground, label optimizer, learning rate, batch size, seed, max epochs, patience, and device as **current code defaults**. Those values live in `train.py`. They are not stored in `config.json` or `best.pt` extra. Do not present them as verified historical settings unless a saved record supports that.

## Evaluation

Reload `checkpoints/best.pt` in evaluation mode.

Report:

- Test loss, top-1 accuracy, and top-5 accuracy.
- A token-frequency baseline counted on the **training** set only, with add-one smoothing, scored on the same test tokens.
- Whether test loss beats that baseline. Lower is better.
- Reload consistency: two fresh loads must give the same greedy guess for `the cat`.
- A few in-domain probe completions, including `the cat sat on the` and `the cat is hungry . it wants`.
- Untrained versus trained top guesses for `the cat`. Build the untrained model with seed 42 and the same architecture.

Write `checkpoints/eval_summary.json`. Training and validation loss must both decrease from their starting values. Test loss must beat the frequency baseline.

Do not hard-code the expected next word. Record whatever the restored model actually predicts.

## Beginner playground

Serve a small local Flask page at `http://127.0.0.1:8765`. Start it with `python3 demo.py`.

The page is a microscope, not a chatbot. Keep it beginner-first: one plain sentence at each stage, with “Show the numbers” closed until asked.

Keep these controls:

- Prompt box, default text `the cat sat on the`
- Guess
- Generate Next Token
- Continue
- Compare untrained vs trained

Keep these existing behaviors:

- Show full tokens and IDs, including the prepended `<bos>`.
- If truncation happens, also show the active 16-token context.
- Show top 5 next-word guesses with probabilities.
- Show normalized attention weights for the final active token, separately for each head, as percentages. Allow a toggle for raw 0–1 weights.
- Continue generates a short greedy continuation, stops at `<eos>` or 12 tokens, and never emits `<pad>` or `<bos>`.
- Unknown words are highlighted, and the model does not guess until they are gone.
- Compare shows untrained versus trained guesses for the same prompt.
- The vocabulary table stays on the page.
- The page still says a high attention weight does not fully explain the prediction.

### Model facts with provenance

Add a Model facts panel. Every group of values must show where it came from:

- Architecture from the checkpoint / `config.json`.
- Recorded metrics from saved artifacts: `best.pt` extra, `train_summary.json`, `history.json`.
- Dataset counts from `data/*.txt`.
- Parameter count and breakdown computed from the loaded model.
- Optimizer, learning rate, batch size, seed, max epochs, and patience labeled as current code defaults from `train.py`.

Do not retrain just to fill missing metadata.

### Pipeline

Add a ten-stage stepper. On a narrow screen, stack it vertically. Each stage has one beginner sentence, then optional live numbers:

| Stage | Beginner sentence |
| --- | --- |
| Input text | You typed words. |
| Tokenization | The tokenizer splits the text into known pieces and adds `<bos>` once, at the start of a new prompt. |
| Token IDs | Each piece becomes a number from `vocab.txt`. After that, generation uses those IDs. |
| Embeddings | Each ID becomes 32 learned numbers. |
| Position embeddings | Position numbers are added so order matters. |
| Multi-head attention | Each head looks back at earlier tokens and mixes their Values. |
| Feed-forward network | Each token’s 32 numbers go through a small 32 → 128 → 32 network. |
| Output projection | The last token’s numbers become one raw score, or logit, per vocabulary token. |
| Softmax | Softmax turns those logits into probabilities. |
| Next-token prediction | Greedy generation picks the top remaining token. |

Mention residual connections and layer norm as short notes inside the attention and feed-forward stages.

### Embeddings

Show clickable token blocks for the active context. Default to the final active token. For the selected token, show token embedding, position embedding, and their sum. Preview the first 8 of 32 numbers, with a control to show all 32. These numbers must come from the trained checkpoint, not from sample values.

### Mandatory Q/K/V table

Keep the default final-token, per-head normalized weights.

The Q/K/V inspector is mandatory. For the final active token as query, each head must show:

- Plain-language Query / Key / Value
- The Query vector of the final active token
- The Key and Value vectors of the available context tokens
- Raw scores for that query against those keys
- Masked scores, shown as `masked` when a future or padding position is blocked
- Normalized weights

A simple expandable numerical table is enough. Do not make a 16×16 heatmap the first view. Preview 4 of 16 Q/K/V numbers, with a control to show all 16.

Masked scores must be JSON-safe. Use `null` plus a masked flag, or the string `masked`. Do not send `NaN` or `Infinity`.

### Generate Next Token

Generate Next Token appends one live greedy token and refreshes the inspect view. Continue means “keep doing that until `<eos>` or the shared 12-token limit.”

Generation state rules:

- After a new prompt is tokenized, token IDs are authoritative.
- Prepend `<bos>` only when initializing a new prompt. Do not prepend `<bos>` again on later steps.
- Keep original prompt IDs and generated IDs separately.
- Generate Next Token and Continue share one 12-token budget.
- Keep the most recent 16 tokens as active context.
- Stop at `<eos>`.
- Reset generation state when the prompt text changes.
- After a step, show both the prediction that produced the newest token and the refreshed next-token prediction.
- Recompute active context, attention, and probabilities from the live model after each step.

Label every probability list. The default top-5 list is the generation distribution: softmax after `<pad>` and `<bos>` are excluded. If the page also shows raw logits or full-vocabulary softmax, those lists need their own labels.

### Honest-failure card

Keep one honest-failure card. Prompt: `the cat is hungry . it wants`

The card must:

- Load live top guesses from the restored checkpoint. Do not paste saved percentages as if they were a fresh prediction.
- Quote only training lines that are actually in `data/train.txt`. Use the verified hungry-wants lines listed in the dataset section.
- Say that the saved training split does not contain a hungry-cat line that continues with fish.
- Explain that the tiny model can copy a frequent local pattern, and that it does not understand hunger.
- Never claim that training taught `cat` + `hungry` → `fish`.
- Never invent training examples or model behavior.

### Live data rule

Displayed predictions, embeddings, attention rows, Q/K/V values, logits, and probabilities must come from the live model API. Instructional words, stage names, and example prompts such as `the cat sat on the` may appear in static files. Hard-coded model outputs are not allowed. Do not paste embedding values such as a remembered first coordinate of `cat` into HTML or JavaScript.

Round numbers only for display. Tests compare full-precision values first.

Suggested API routes:

- `GET /` page
- `GET /api/config` model facts
- `POST /api/guess`
- `POST /api/compare`
- `POST /api/inspect`
- `POST /api/step`
- `POST /api/continue`

Inspection must refuse unknown words the same way Guess does. Inspection logits and attention must match ordinary `forward()` within numerical tolerance.

## Files to create

Create this project layout:

```text
README.md
GENERATE.md
lesson.md
requirements.txt
.gitignore
demo.py
model.py
tokenizer.py
generate_data.py
prepare.py
validate_data.py
train.py
evaluate.py
infer.py
test_p0.py
vocab.txt
data/corpus.txt
data/train.txt
data/val.txt
data/test.txt
data/vocab_table.txt
checkpoints/best.pt
checkpoints/config.json
checkpoints/vocab.txt
checkpoints/tokenizer.json
checkpoints/history.json
checkpoints/train_summary.json
checkpoints/eval_summary.json
templates/index.html
static/app.js
static/style.css
```

File roles:

- `generate_data.py`: build the 500-example corpus and the 400/50/50 split.
- `prepare.py`: generate data, validate it, write `vocab.txt` from training only, write `data/vocab_table.txt`.
- `validate_data.py`: dataset checks.
- `tokenizer.py`: split, encode, decode, unknown-word detection, vocab table.
- `model.py`: the one-block Transformer and optional capture.
- `train.py`: CPU training and checkpoint save.
- `evaluate.py`: test scores, baseline, reload check, probe completions.
- `infer.py`: load checkpoint, next-token info, inspect, generation state.
- `demo.py`: Flask playground.
- `test_p0.py`: acceptance checks against a fresh reload of `best.pt`.
- `templates/index.html`, `static/app.js`, `static/style.css`: the page.
- `README.md`: setup, run, optional retrain, tests.
- `lesson.md`: the beginner lesson.
- `requirements.txt`: pin PyTorch CPU and Flask. The reference build used `torch==2.16.0+cpu` and `Flask==3.1.3`. Install PyTorch from the CPU wheel index if needed.

Suggested commands after the files exist:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python3 prepare.py
python3 train.py
python3 evaluate.py
python3 test_p0.py
python3 demo.py
```

## Acceptance checks

The project is done only if all of these are true. Compare full-precision values with tolerances before display rounding. Use about `1e-5` absolute and relative tolerance unless a check says otherwise.

### Dataset and tokenizer

- `data/corpus.txt` has 500 examples. Train / val / test are 400 / 50 / 50.
- `python3 validate_data.py` passes.
- `vocab.txt` starts with `<pad>`, `<bos>`, `<eos>` and was built from training only.
- `the cat sat on the rug` is refused because `rug` is unknown. No guess is shown.

### Training and checkpoint

- Training runs on CPU and finishes quickly.
- Train loss and validation loss both decrease from their starting values.
- `checkpoints/best.pt` is the best validation-loss checkpoint, restored after training.
- `checkpoints/config.json` matches the architecture defaults: 32 dimensions, 2 heads, 1 block, feed-forward 128, context 16.
- Reloading the checkpoint twice gives the same greedy guess for `the cat`.
- Test loss beats the training-only frequency baseline.
- Top-1 and top-5 test accuracy are reported.

### Live model data

- Inspection logits match ordinary `forward()` logits.
- Inspection attention weights match ordinary `forward()` attention weights.
- Token embeddings match the checkpoint embedding table for the prompt IDs.
- Position embeddings match the checkpoint position table for the active positions.
- Summed embeddings equal token embeddings plus position embeddings.
- Raw attention scores match scaled Query-Key dots.
- Normalized weights for each head and query sum to about 1.
- Future keys receive zero attention.
- Padding keys receive zero attention.
- Inspect JSON contains no `NaN` or `Infinity`.
- Changing the prompt changes the numbers.
- Every embedding, score, weight, logit, and probability used by the page matches a fresh reload of `best.pt` for the same token-ID sequence.
- Displayed predictions, embeddings, and attention rows come from the API, not from pasted model outputs.
- Static files may contain instructional words and example prompts. Tests must not fail merely because words such as `bed`, `on`, or `the cat sat on the` appear as teaching text.
- Tests must fail if the page hard-codes model outputs or remembered embedding values.

### Playground

- A beginner can click through the ten pipeline stages in order.
- Each stage has one plain sentence before any 32-d table.
- The selected token shows actual token, position, and summed embeddings from the checkpoint.
- Attention defaults to the final active token and two heads.
- The mandatory Q/K/V table shows the final active token Query, the available context Keys and Values, raw scores, and normalized weights from that same run.
- Masked scores are shown as masked.
- Probability lists are labeled as raw logits, full softmax, or generation probabilities.
- Model facts label architecture, recorded metrics, dataset counts, and current code defaults with their sources.
- Guess, Generate Next Token, Continue, Compare, unknown-word highlighting, and the vocab table work.
- After a new prompt is tokenized, later steps use token IDs and do not prepend `<bos>` again.
- Generate Next Token adds exactly one live greedy token.
- The page distinguishes the prediction that produced the newest token from the refreshed next-token prediction.
- Repeated Generate Next Token matches the greedy continuation that Continue would produce from the same starting IDs, or stops earlier at `<eos>`.
- Generate Next Token and Continue share one 12-token limit.
- A sequence longer than 16 tokens keeps the most recent 16 tokens as active context.
- Generation stops at `<eos>`.
- Changing the prompt resets generation state.
- The honest-failure card quotes only verified training lines and live predictions, and does not claim a trained cat-to-fish example.

### Suggested unit checks

- Inspect `the cat sat on the` returns 6 active tokens, 2 heads, embedding width 32, and weights that sum to about 1.
- Twelve one-token steps match one greedy continuation from the same start IDs, or stop earlier at `<eos>`.
- A long prompt keeps 16 active tokens and can drop `<bos>`.
- Unknown word `rug` is refused.
- Config architecture matches the checkpoint. Recorded metrics match saved artifacts. Dataset counts match the split files.

Do not use retraining as a playground test after the checkpoint is saved. The saved checkpoint is the source of truth for the demo.

## Out of scope

Do not add RAG, agents, GPU support, extra Transformer blocks, a subword tokenizer, chat fine-tuning, sampling, a loss chart, or a product chatbot. Do not replace the attention model with a count model.

Build the files, train the model, run the acceptance checks, and leave the playground ready to start with `python3 demo.py`.
