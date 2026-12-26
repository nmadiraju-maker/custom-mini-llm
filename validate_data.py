"""Validate the teaching corpus before training."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from tokenizer import (
    SPECIAL_TOKENS,
    WordTokenizer,
    build_vocab_from_training,
    split_text,
    training_token_counts,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MAX_EXAMPLE_TOKENS = 17
CONTEXT = 16
VOCAB_HARD_CAP = 200
VOCAB_TARGET = (100, 150)


def read_examples(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def normalize(example: str) -> str:
    return " ".join(split_text(example))


def validate() -> dict:
    train = read_examples(DATA / "train.txt")
    val = read_examples(DATA / "val.txt")
    test = read_examples(DATA / "test.txt")
    corpus = read_examples(DATA / "corpus.txt")

    errors: list[str] = []
    if len(train) != 400:
        errors.append(f"train size {len(train)} != 400")
    if len(val) != 50:
        errors.append(f"val size {len(val)} != 50")
    if len(test) != 50:
        errors.append(f"test size {len(test)} != 50")
    if len(corpus) != 500:
        errors.append(f"corpus size {len(corpus)} != 500")

    vocab_tokens = build_vocab_from_training(train, max_content=VOCAB_HARD_CAP)
    content = [tok for tok in vocab_tokens if tok not in SPECIAL_TOKENS]
    tokenizer = WordTokenizer(vocab_tokens)

    splits = {"train": train, "val": val, "test": test}
    keys = {name: [normalize(ex) for ex in examples] for name, examples in splits.items()}

    for name, examples in splits.items():
        if len(keys[name]) != len(set(keys[name])):
            errors.append(f"duplicate examples inside {name}")
        for ex in examples:
            unknown = tokenizer.unknown_tokens(ex)
            if unknown:
                errors.append(f"{name} unknown tokens {unknown} in: {ex}")
            ids = tokenizer.encode_example(ex)
            if len(ids) > MAX_EXAMPLE_TOKENS:
                errors.append(f"{name} example longer than 17 tokens: {ex}")
            shifted_in = ids[:-1]
            shifted_tgt = ids[1:]
            if len(shifted_in) > CONTEXT or len(shifted_tgt) > CONTEXT:
                errors.append(f"{name} shifted length exceeds 16: {ex}")

    all_keys = keys["train"] + keys["val"] + keys["test"]
    if len(all_keys) != len(set(all_keys)):
        errors.append("duplicate or near-duplicate examples across splits")

    full_length_train = [
        ex for ex in train if len(tokenizer.encode_example(ex)) - 1 == CONTEXT
    ]
    if not full_length_train:
        errors.append("no training example uses all 16 input positions")

    train_counts = training_token_counts(train)
    rare = [tok for tok, n in train_counts.items() if n < 2]
    # Function words and pattern words should repeat; a few rare content words are reported.
    important = [
        "the", "cat", "dog", "is", "on", "wants", "hungry", "thirsty",
        "likes", "today", "book", ".",
    ]
    missing_important = [tok for tok in important if train_counts.get(tok, 0) < 3]
    if missing_important:
        errors.append(f"important tokens do not repeat in training: {missing_important}")

    val_test_keys = set(keys["val"] + keys["test"])
    train_keys = set(keys["train"])
    new_combos = [k for k in val_test_keys if k not in train_keys]
    if len(new_combos) < 100:
        errors.append("validation and test do not contain enough new combinations")

    if not (VOCAB_TARGET[0] <= len(content) <= VOCAB_HARD_CAP):
        errors.append(
            f"content vocabulary size {len(content)} is outside 100–{VOCAB_HARD_CAP}"
        )

    report = {
        "ok": not errors,
        "errors": errors,
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "content_vocab": len(content),
        "vocab_with_special": len(vocab_tokens),
        "full_length_train": len(full_length_train),
        "rare_train_tokens": rare,
        "target_range_note": (
            "within 100-150 target"
            if VOCAB_TARGET[0] <= len(content) <= VOCAB_TARGET[1]
            else "outside 100-150 target but within hard cap"
            if len(content) <= VOCAB_HARD_CAP
            else "over hard cap"
        ),
        "vocab_tokens": vocab_tokens,
        "train_counts": dict(train_counts),
    }
    return report


def main() -> None:
    report = validate()
    print(f"train/val/test: {report['train']}/{report['val']}/{report['test']}")
    print(f"content vocab: {report['content_vocab']} ({report['target_range_note']})")
    print(f"full-length training examples: {report['full_length_train']}")
    if report["rare_train_tokens"]:
        print("tokens appearing once in training:", ", ".join(report["rare_train_tokens"]))
    if report["ok"]:
        print("dataset validation passed")
    else:
        print("dataset validation FAILED")
        for err in report["errors"]:
            print(" -", err)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
