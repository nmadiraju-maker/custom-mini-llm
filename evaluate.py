"""Score the restored checkpoint and the training-only frequency baseline."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from infer import continue_text, load_trained, load_untrained, next_token_info
from model import TinyTransformer
from tokenizer import WordTokenizer
from train import CONTEXT, ExampleDataset, collate
from validate_data import read_examples

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"


def frequency_baseline(train_examples: list[str], tokenizer: WordTokenizer) -> list[float]:
    counts = Counter()
    total = 0
    for text in train_examples:
        ids = tokenizer.encode_example(text)
        for tok in ids[1:]:
            counts[tok] += 1
            total += 1
    # Add-one smoothing so every vocabulary token has a non-zero probability.
    vocab = tokenizer.vocab_size
    return [(counts[i] + 1) / (total + vocab) for i in range(vocab)]


@torch.no_grad()
def score_model(model: TinyTransformer, tokenizer: WordTokenizer, examples: list[str]) -> dict:
    dataset = ExampleDataset(examples, tokenizer)
    total_loss = 0.0
    total = 0
    top1 = 0
    top5 = 0
    for inp, tgt, pad_mask in dataset:
        logits, weights = model(inp.unsqueeze(0), pad_mask=pad_mask.unsqueeze(0))
        log_probs = F.log_softmax(logits[0], dim=-1)
        for t in range(CONTEXT):
            target = int(tgt[t].item())
            if target == tokenizer.pad_id:
                continue
            total_loss += float(-log_probs[t, target].item())
            pred = torch.topk(logits[0, t], k=5).indices.tolist()
            top1 += int(pred[0] == target)
            top5 += int(target in pred)
            total += 1
        # Padding keys and future tokens must receive zero attention.
        for head in range(weights.size(1)):
            for q in range(CONTEXT):
                for k in range(CONTEXT):
                    w = float(weights[0, head, q, k].item())
                    if k > q or bool(pad_mask[k]):
                        if w > 1e-6:
                            raise AssertionError(
                                f"illegal attention weight {w} head={head} q={q} k={k}"
                            )
    return {
        "loss": total_loss / max(total, 1),
        "top1": top1 / max(total, 1),
        "top5": top5 / max(total, 1),
        "tokens": total,
    }


def score_baseline(probs: list[float], tokenizer: WordTokenizer, examples: list[str]) -> dict:
    total_loss = 0.0
    total = 0
    ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    top1_id = ranked[0]
    top5_ids = set(ranked[:5])
    top1 = 0
    top5 = 0
    for text in examples:
        ids = tokenizer.encode_example(text)
        for target in ids[1:]:
            total_loss += -math.log(probs[target])
            top1 += int(target == top1_id)
            top5 += int(target in top5_ids)
            total += 1
    return {
        "loss": total_loss / max(total, 1),
        "top1": top1 / max(total, 1),
        "top5": top5 / max(total, 1),
        "tokens": total,
    }


def reload_consistency(tokenizer: WordTokenizer, prompt: str) -> dict:
    model_a, _, _ = load_trained()
    model_b, _, _ = load_trained()
    ids = tokenizer.encode_prompt(prompt)
    a = next_token_info(model_a, tokenizer, ids)
    b = next_token_info(model_b, tokenizer, ids)
    return {
        "prompt": prompt,
        "first": a["greedy_token"],
        "second": b["greedy_token"],
        "match": a["greedy_token"] == b["greedy_token"] and a["greedy_id"] == b["greedy_id"],
    }


def main() -> None:
    model, tokenizer, payload = load_trained()
    train_ex = read_examples(DATA / "train.txt")
    test_ex = read_examples(DATA / "test.txt")
    val_ex = read_examples(DATA / "val.txt")

    model_test = score_model(model, tokenizer, test_ex)
    baseline_probs = frequency_baseline(train_ex, tokenizer)
    baseline_test = score_baseline(baseline_probs, tokenizer, test_ex)
    reload = reload_consistency(tokenizer, "the cat")

    probes = [
        "the cat",
        "the cat sat on the",
        "the dog is thirsty . it wants",
        "today is",
        "the book is on the",
        "she likes",
        "the cat is hungry . it wants",
    ]
    completions = []
    for prompt in probes:
        ids = tokenizer.encode_prompt(prompt)
        info = next_token_info(model, tokenizer, ids)
        cont = continue_text(model, tokenizer, ids)
        completions.append(
            {
                "prompt": prompt,
                "top5": info["guesses"],
                "continuation": cont["text"],
                "generated_tokens": cont["generated_tokens"],
                "stopped_on_eos": cont["stopped_on_eos"],
            }
        )

    untrained = load_untrained(tokenizer)
    trained_vs = {
        "prompt": "the cat",
        "trained": next_token_info(model, tokenizer, tokenizer.encode_prompt("the cat"))["guesses"],
        "untrained": next_token_info(untrained, tokenizer, tokenizer.encode_prompt("the cat"))["guesses"],
    }

    # Honest failure: earlier context should prefer fish, but the tiny model misses it.
    failure_prompt = "the cat is hungry . it wants"
    failure_ids = tokenizer.encode_prompt(failure_prompt)
    failure = {
        "prompt": failure_prompt,
        "top5": next_token_info(model, tokenizer, failure_ids)["guesses"],
        "continuation": continue_text(model, tokenizer, failure_ids),
        "note": (
            "Training often continued this hungry-cat prompt with fish. The restored "
            "model instead prefers bread. A one-block model on 400 examples can miss "
            "the earlier context and copy a more frequent local pattern. It does not "
            "understand hunger the way a person does."
        ),
    }

    walk_prompt = "the cat sat on the"
    walk_ids = tokenizer.encode_prompt(walk_prompt)
    walk = next_token_info(model, tokenizer, walk_ids)
    walk_cont = continue_text(model, tokenizer, walk_ids)

    summary = {
        "best_checkpoint_epoch": payload.get("extra", {}).get("epoch"),
        "best_val_loss": payload.get("extra", {}).get("val_loss"),
        "cpu_train_seconds": payload.get("extra", {}).get("cpu_train_seconds"),
        "test_model": model_test,
        "test_frequency_baseline": baseline_test,
        "beats_baseline": model_test["loss"] < baseline_test["loss"],
        "reload": reload,
        "completions": completions,
        "trained_vs_untrained": trained_vs,
        "failure": {
            "prompt": failure["prompt"],
            "top5": failure["top5"],
            "continuation": failure["continuation"]["text"],
            "generated_tokens": failure["continuation"]["generated_tokens"],
            "note": failure["note"],
        },
        "walkthrough": {
            "prompt": walk_prompt,
            "tokens": walk["full_tokens"],
            "ids": walk["full_ids"],
            "top5": walk["guesses"],
            "attention": walk["attention"],
            "continuation": walk_cont["text"],
        },
        "val_size": len(val_ex),
        "test_size": len(test_ex),
    }
    out = CKPT_DIR / "eval_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["beats_baseline"]:
        raise SystemExit("test loss did not beat the training-only frequency baseline")
    if not reload["match"]:
        raise SystemExit("reloaded checkpoint changed the greedy prediction")


if __name__ == "__main__":
    main()
