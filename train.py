"""Train the tiny attention model on the 400 training examples."""

from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import ModelConfig, TinyTransformer, count_parameters
from tokenizer import WordTokenizer, load_vocab
from validate_data import read_examples, validate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
SEED = 42
BATCH_SIZE = 32
LR = 0.001
MAX_EPOCHS = 100
PATIENCE = 8
CONTEXT = 16


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class ExampleDataset(Dataset):
    def __init__(self, examples: list[str], tokenizer: WordTokenizer):
        self.rows = []
        for text in examples:
            ids = tokenizer.encode_example(text)
            if len(ids) > CONTEXT + 1:
                raise ValueError(f"example too long: {text}")
            inp = ids[:-1]
            tgt = ids[1:]
            pad_len = CONTEXT - len(inp)
            pad_mask = [False] * len(inp) + [True] * pad_len
            inp = inp + [tokenizer.pad_id] * pad_len
            tgt = tgt + [tokenizer.pad_id] * pad_len
            self.rows.append(
                (
                    torch.tensor(inp, dtype=torch.long),
                    torch.tensor(tgt, dtype=torch.long),
                    torch.tensor(pad_mask, dtype=torch.bool),
                )
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        return self.rows[idx]


def collate(batch):
    inp, tgt, pad = zip(*batch)
    return torch.stack(inp), torch.stack(tgt), torch.stack(pad)


def run_epoch(model, loader, optimizer=None) -> float:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_tokens = 0
    for inp, tgt, pad_mask in loader:
        logits, _ = model(inp, pad_mask=pad_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=model.config.pad_id,
            reduction="sum",
        )
        n = int((tgt != model.config.pad_id).sum().item())
        if train:
            optimizer.zero_grad()
            (loss / max(n, 1)).backward()
            optimizer.step()
        total_loss += float(loss.item())
        total_tokens += n
    return total_loss / max(total_tokens, 1)


def save_checkpoint(path: Path, model: TinyTransformer, config: ModelConfig, extra: dict) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config.to_dict(),
            "extra": extra,
        },
        path,
    )


def main() -> None:
    set_seed(SEED)
    report = validate()
    if not report["ok"]:
        raise SystemExit("dataset validation failed; fix the corpus before training")

    vocab = load_vocab(ROOT / "vocab.txt")
    tokenizer = WordTokenizer(vocab)
    train_ex = read_examples(DATA / "train.txt")
    val_ex = read_examples(DATA / "val.txt")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(SEED)
    train_loader = DataLoader(
        ExampleDataset(train_ex, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        ExampleDataset(val_ex, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )

    config = ModelConfig(vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id)
    model = TinyTransformer(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CKPT_DIR / "best.pt"
    history = []
    best_val = float("inf")
    stale = 0
    start = time.perf_counter()

    print(f"parameters: {count_parameters(model)}")
    print(f"device: cpu  seed: {SEED}  batch: {BATCH_SIZE}  lr: {LR}")

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, optimizer)
        with torch.no_grad():
            val_loss = run_epoch(model, val_loader, optimizer=None)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch {epoch:03d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            stale = 0
            save_checkpoint(
                best_path,
                model,
                config,
                extra={"epoch": epoch, "val_loss": val_loss, "train_loss": train_loss},
            )
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"early stopping after {epoch} epochs; best val_loss {best_val:.4f}")
                break

    elapsed = time.perf_counter() - start
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    # Save restored weights, config, tokenizer vocabulary, and training record together.
    save_checkpoint(
        best_path,
        model,
        config,
        extra={
            **checkpoint["extra"],
            "restored": True,
            "cpu_train_seconds": elapsed,
            "history": history,
        },
    )
    shutil.copy2(ROOT / "vocab.txt", CKPT_DIR / "vocab.txt")
    (CKPT_DIR / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    (CKPT_DIR / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (CKPT_DIR / "tokenizer.json").write_text(
        json.dumps({"vocab": vocab, "special_tokens": ["<pad>", "<bos>", "<eos>"]}, indent=2) + "\n",
        encoding="utf-8",
    )

    start_train = history[0]["train_loss"]
    start_val = history[0]["val_loss"]
    end_train = history[-1]["train_loss"]
    end_val = min(row["val_loss"] for row in history)
    summary = {
        "cpu_train_seconds": elapsed,
        "epochs_run": len(history),
        "best_epoch": checkpoint["extra"]["epoch"],
        "start_train_loss": start_train,
        "start_val_loss": start_val,
        "best_val_loss": end_val,
        "final_train_loss": end_train,
        "train_loss_decreased": end_train < start_train,
        "val_loss_decreased": end_val < start_val,
        "parameters": count_parameters(model),
    }
    (CKPT_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
