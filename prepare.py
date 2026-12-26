"""Generate the corpus, validate it, and write vocab.txt from training only."""

from __future__ import annotations

from pathlib import Path

from generate_data import main as generate_main
from tokenizer import (
    WordTokenizer,
    build_vocab_from_training,
    save_vocab,
    training_token_counts,
    vocab_table,
)
from validate_data import read_examples, validate

ROOT = Path(__file__).resolve().parent


def write_vocab_table(path: Path, rows: list[dict]) -> None:
    lines = ["id\ttoken\ttrain_count"]
    for row in rows:
        lines.append(f"{row['id']}\t{row['token']}\t{row['train_count']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    generate_main()
    report = validate()
    if not report["ok"]:
        raise SystemExit("dataset validation failed")
    train = read_examples(ROOT / "data" / "train.txt")
    vocab = build_vocab_from_training(train)
    save_vocab(vocab, ROOT / "vocab.txt")
    tokenizer = WordTokenizer(vocab)
    counts = training_token_counts(train)
    write_vocab_table(ROOT / "data" / "vocab_table.txt", vocab_table(tokenizer, counts))
    print(f"wrote {ROOT / 'vocab.txt'} with {len(vocab)} tokens")
    print("first lines of vocab.txt:")
    for i, tok in enumerate(vocab[:8]):
        print(f"  {i}: {tok}")


if __name__ == "__main__":
    main()
