# Tiny educational LLM

A beginner lesson plus a one-block attention model trained on 400 short examples. The model is a microscope for the lesson, not a chatbot.

Read the lesson: [lesson.md](lesson.md)

To rebuild this project from a coding-model prompt, see [GENERATE.md](GENERATE.md).

This package already includes the trained checkpoint, vocabulary, and data splits. You can run the demo without retraining.

## Requirements

- Python 3.12
- CPU is enough; no GPU is required
- Packages pinned to the versions used to build this copy:
  - `torch==2.16.0+cpu`
  - `Flask==3.1.3`

## Setup

From the unpacked project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The PyTorch CPU index is required for the `+cpu` wheel. Flask comes from PyPI.

## Run the demo

```bash
python3 demo.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765).

Try `the cat sat on the`, then Guess, Generate Next Token, Continue, or Compare untrained vs trained. For an unknown word, try `the cat sat on the rug`. For the honest-failure prompt, try `the cat is hungry . it wants`.

If a word is missing from `vocab.txt`, the page highlights it and asks you to replace or remove it. The model does not guess until every word is known.

## Optional: rebuild data, train, and score

The saved checkpoint is enough to run the demo. Retrain only if you want to reproduce training from the included scripts:

```bash
python3 prepare.py
python3 train.py
python3 evaluate.py
```

`prepare.py` writes the 500-example corpus, the 400/50/50 split, and `vocab.txt` from the training split only. `train.py` trains on CPU with seed 42 and saves the best validation-loss checkpoint in `checkpoints/`. `evaluate.py` reloads that checkpoint, scores the test set against a training-only frequency baseline, and writes `checkpoints/eval_summary.json`.

Retraining replaces `checkpoints/best.pt`. Keep a copy of the shipped checkpoint if you want to return to the original demo weights.

## Tests

```bash
python3 test_p0.py
```

These checks reload `checkpoints/best.pt` and compare inspect values with a fresh forward pass. They do not retrain.

## Saved files

- `data/corpus.txt`, `data/train.txt`, `data/val.txt`, `data/test.txt`
- `vocab.txt`
- `checkpoints/best.pt`
- `checkpoints/config.json`
- `checkpoints/vocab.txt`
- `checkpoints/tokenizer.json`
- `checkpoints/history.json`
- `checkpoints/train_summary.json`
- `checkpoints/eval_summary.json`
