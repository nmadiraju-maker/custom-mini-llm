"""Load the saved model and run next-token guesses."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from model import ModelConfig, TinyTransformer, count_parameters, parameter_breakdown
from tokenizer import WordTokenizer
from train import BATCH_SIZE, LR, MAX_EPOCHS, PATIENCE, SEED
from validate_data import read_examples

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CONTEXT = 16
MAX_NEW_TOKENS = 12
TOLERANCE = 1e-5


def load_trained(device: str = "cpu") -> tuple[TinyTransformer, WordTokenizer, dict]:
    tokenizer = WordTokenizer.from_file(CKPT_DIR / "vocab.txt")
    payload = torch.load(CKPT_DIR / "best.pt", map_location=device, weights_only=False)
    config = ModelConfig.from_dict(payload["config"])
    model = TinyTransformer(config)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, tokenizer, payload


def load_untrained(tokenizer: WordTokenizer, seed: int = 42) -> TinyTransformer:
    torch.manual_seed(seed)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id)
    model = TinyTransformer(config)
    model.eval()
    return model


def active_context(prompt_ids: list[int]) -> tuple[list[int], bool]:
    if len(prompt_ids) <= CONTEXT:
        return list(prompt_ids), False
    return list(prompt_ids[-CONTEXT:]), True


def forbidden_generation_ids(tokenizer: WordTokenizer) -> set[int]:
    return {tokenizer.pad_id, tokenizer.bos_id}


def _tolist(tensor: torch.Tensor) -> list:
    return tensor.detach().cpu().tolist()


def _head_rows(weights_row: list[float], tokens: list[str], ids: list[int]) -> list[dict]:
    return [
        {
            "token": tokens[i],
            "id": int(ids[i]),
            "weight": float(weights_row[i]),
            "percent": round(100.0 * float(weights_row[i]), 1),
        }
        for i in range(len(ids))
    ]


def _score_cell(raw: float, blocked: bool) -> dict:
    if blocked:
        return {"value": None, "masked": True, "label": "masked"}
    return {"value": float(raw), "masked": False, "label": None}


@torch.no_grad()
def next_token_info(
    model: TinyTransformer,
    tokenizer: WordTokenizer,
    prompt_ids: list[int],
    top_k: int = 5,
) -> dict:
    context_ids, truncated = active_context(prompt_ids)
    idx = torch.tensor([context_ids], dtype=torch.long)
    logits, weights = model(idx)
    raw_last = logits[0, -1]
    full_probs = F.softmax(raw_last, dim=-1)
    gen_logits = raw_last.clone()
    for bad in forbidden_generation_ids(tokenizer):
        gen_logits[bad] = float("-inf")
    gen_probs = F.softmax(gen_logits, dim=-1)
    top_probs, top_ids = torch.topk(gen_probs, k=min(top_k, tokenizer.vocab_size))
    guesses = []
    for prob, tok_id in zip(top_probs.tolist(), top_ids.tolist()):
        guesses.append(
            {
                "token": tokenizer.id_to_token[int(tok_id)],
                "id": int(tok_id),
                "probability": float(prob),
            }
        )

    head_weights = []
    last = len(context_ids) - 1
    tokens = tokenizer.tokens_from_ids(context_ids)
    for head in range(weights.size(1)):
        head_weights.append(_head_rows(weights[0, head, last].tolist(), tokens, context_ids))

    greedy_id = int(torch.argmax(gen_probs).item())
    top_logits = torch.topk(raw_last, k=min(top_k, tokenizer.vocab_size))
    top_full = torch.topk(full_probs, k=min(top_k, tokenizer.vocab_size))
    return {
        "full_ids": list(prompt_ids),
        "full_tokens": tokenizer.tokens_from_ids(prompt_ids),
        "context_ids": context_ids,
        "context_tokens": tokens,
        "truncated": truncated,
        "guesses": guesses,
        "guess_distribution": "generation_probabilities",
        "guess_distribution_label": (
            "Generation probabilities after <pad> and <bos> are excluded. "
            "Greedy decoding uses this distribution."
        ),
        "greedy_id": greedy_id,
        "greedy_token": tokenizer.id_to_token[greedy_id],
        "attention": head_weights,
        "raw_logits_top": [
            {
                "token": tokenizer.id_to_token[int(tok_id)],
                "id": int(tok_id),
                "logit": float(logit),
            }
            for logit, tok_id in zip(top_logits.values.tolist(), top_logits.indices.tolist())
        ],
        "full_softmax_top": [
            {
                "token": tokenizer.id_to_token[int(tok_id)],
                "id": int(tok_id),
                "probability": float(prob),
            }
            for prob, tok_id in zip(top_full.values.tolist(), top_full.indices.tolist())
        ],
    }


@torch.no_grad()
def inspect_ids(
    model: TinyTransformer,
    tokenizer: WordTokenizer,
    full_ids: list[int],
    *,
    include_ffn: bool = False,
) -> dict:
    info = next_token_info(model, tokenizer, full_ids)
    context_ids = info["context_ids"]
    idx = torch.tensor([context_ids], dtype=torch.long)
    capture: dict = {}
    logits, weights = model(idx, capture=capture)
    plain_logits, plain_weights = model(idx)
    if not torch.allclose(logits, plain_logits, atol=TOLERANCE, rtol=TOLERANCE):
        raise RuntimeError("inspection logits do not match ordinary forward()")
    if not torch.allclose(weights, plain_weights, atol=TOLERANCE, rtol=TOLERANCE):
        raise RuntimeError("inspection attention does not match ordinary forward()")

    tokens = info["context_tokens"]
    last = len(context_ids) - 1
    heads = []
    query = capture["query"][0]
    key = capture["key"][0]
    value = capture["value"][0]
    raw_scores = capture["raw_scores"][0]
    blocked = capture["blocked"][0]
    for head in range(weights.size(1)):
        key_rows = []
        for pos in range(len(context_ids)):
            key_rows.append(
                {
                    "token": tokens[pos],
                    "id": int(context_ids[pos]),
                    "position": pos,
                    "key": _tolist(key[head, pos]),
                    "value": _tolist(value[head, pos]),
                    "raw_score": float(raw_scores[head, last, pos]),
                    "masked_score": _score_cell(
                        float(raw_scores[head, last, pos]),
                        bool(blocked[head, last, pos]),
                    ),
                    "weight": float(weights[0, head, last, pos]),
                    "percent": round(100.0 * float(weights[0, head, last, pos]), 1),
                }
            )
        heads.append(
            {
                "head": head + 1,
                "query_token": tokens[last],
                "query_id": int(context_ids[last]),
                "query": _tolist(query[head, last]),
                "rows": key_rows,
            }
        )

    raw_last = logits[0, -1]
    full_probs = F.softmax(raw_last, dim=-1)
    inspect = {
        **info,
        "input_ids": list(full_ids),
        "token_embeddings": _tolist(capture["token_embeddings"][0]),
        "position_embeddings": _tolist(capture["position_embeddings"][0]),
        "summed_embeddings": _tolist(capture["summed_embeddings"][0]),
        "ln1": _tolist(capture["ln1"][0]),
        "attention_heads": heads,
        "attn_projected_last": _tolist(capture["attn_projected"][0, last]),
        "ln_f_last": _tolist(capture["ln_f"][0, last]),
        "raw_logits": _tolist(raw_last),
        "full_softmax": _tolist(full_probs),
        "raw_logits_label": "Raw vocabulary logits, one score per token in vocab.txt.",
        "full_softmax_label": "Full-vocabulary softmax probabilities, including special tokens.",
        "generation_probabilities_label": info["guess_distribution_label"],
    }
    if include_ffn:
        inspect["ff_hidden_last"] = _tolist(capture["ff_hidden"][0, last])
        inspect["ff_out_last"] = _tolist(capture["ff_out"][0, last])
        inspect["ff_hidden_label"] = "Feed-forward hidden values for the final active token, width 128."
    return inspect


def start_generation(tokenizer: WordTokenizer, text: str) -> dict:
    prompt_ids = tokenizer.encode_prompt(text)
    return {
        "prompt_text": text,
        "prompt_ids": prompt_ids,
        "generated_ids": [],
        "full_ids": list(prompt_ids),
    }


def generation_view(tokenizer: WordTokenizer, state: dict) -> dict:
    prompt_ids = [int(i) for i in state["prompt_ids"]]
    generated_ids = [int(i) for i in state.get("generated_ids", [])]
    full_ids = prompt_ids + generated_ids
    context_ids, truncated = active_context(full_ids)
    stopped = bool(generated_ids) and generated_ids[-1] == tokenizer.eos_id
    remaining = max(0, MAX_NEW_TOKENS - len(generated_ids))
    return {
        "prompt_text": state.get("prompt_text", ""),
        "prompt_ids": prompt_ids,
        "prompt_tokens": tokenizer.tokens_from_ids(prompt_ids),
        "generated_ids": generated_ids,
        "generated_tokens": tokenizer.tokens_from_ids(generated_ids),
        "full_ids": full_ids,
        "full_tokens": tokenizer.tokens_from_ids(full_ids),
        "context_ids": context_ids,
        "context_tokens": tokenizer.tokens_from_ids(context_ids),
        "truncated": truncated,
        "generated_count": len(generated_ids),
        "remaining_budget": remaining,
        "stopped_on_eos": stopped,
        "limit_reached": len(generated_ids) >= MAX_NEW_TOKENS,
        "done": stopped or len(generated_ids) >= MAX_NEW_TOKENS,
    }


@torch.no_grad()
def step_generation(
    model: TinyTransformer,
    tokenizer: WordTokenizer,
    state: dict,
) -> dict:
    view = generation_view(tokenizer, state)
    producing = inspect_ids(model, tokenizer, view["full_ids"], include_ffn=True)
    if view["done"]:
        return {
            "ok": True,
            "stepped": False,
            "reason": "already stopped at <eos>" if view["stopped_on_eos"] else "12-token limit reached",
            "producing_prediction": {
                "token": producing["greedy_token"],
                "id": producing["greedy_id"],
                "guesses": producing["guesses"],
                "label": producing["guess_distribution_label"],
            },
            "state": view,
            "inspect": producing,
            "refreshed_prediction": {
                "token": producing["greedy_token"],
                "id": producing["greedy_id"],
                "guesses": producing["guesses"],
                "label": producing["guess_distribution_label"],
            },
        }

    next_id = producing["greedy_id"]
    if next_id in forbidden_generation_ids(tokenizer):
        view["done"] = True
        return {
            "ok": True,
            "stepped": False,
            "reason": "model proposed a forbidden token",
            "producing_prediction": {
                "token": producing["greedy_token"],
                "id": producing["greedy_id"],
                "guesses": producing["guesses"],
                "label": producing["guess_distribution_label"],
            },
            "state": view,
            "inspect": producing,
            "refreshed_prediction": None,
        }

    new_state = {
        "prompt_text": view["prompt_text"],
        "prompt_ids": view["prompt_ids"],
        "generated_ids": view["generated_ids"] + [next_id],
    }
    new_view = generation_view(tokenizer, new_state)
    refreshed = inspect_ids(model, tokenizer, new_view["full_ids"], include_ffn=True)
    return {
        "ok": True,
        "stepped": True,
        "new_token": tokenizer.id_to_token[next_id],
        "new_id": next_id,
        "producing_prediction": {
            "token": producing["greedy_token"],
            "id": producing["greedy_id"],
            "guesses": producing["guesses"],
            "label": producing["guess_distribution_label"],
        },
        "state": new_view,
        "inspect": refreshed,
        "refreshed_prediction": {
            "token": refreshed["greedy_token"],
            "id": refreshed["greedy_id"],
            "guesses": refreshed["guesses"],
            "label": refreshed["guess_distribution_label"],
        },
        "reason": (
            "stopped at <eos>"
            if new_view["stopped_on_eos"]
            else "12-token limit reached"
            if new_view["limit_reached"]
            else None
        ),
    }


@torch.no_grad()
def continue_generation(
    model: TinyTransformer,
    tokenizer: WordTokenizer,
    state: dict,
) -> dict:
    current = {
        "prompt_text": state.get("prompt_text", ""),
        "prompt_ids": [int(i) for i in state["prompt_ids"]],
        "generated_ids": [int(i) for i in state.get("generated_ids", [])],
    }
    steps = []
    last = None
    while True:
        last = step_generation(model, tokenizer, current)
        if not last["stepped"]:
            break
        steps.append(
            {
                "token": last["new_token"],
                "id": last["new_id"],
            }
        )
        current = {
            "prompt_text": last["state"]["prompt_text"],
            "prompt_ids": last["state"]["prompt_ids"],
            "generated_ids": last["state"]["generated_ids"],
        }
        if last["state"]["done"]:
            break
    generated_ids = current["generated_ids"]
    return {
        "ok": True,
        "steps": steps,
        "state": generation_view(tokenizer, current),
        "inspect": last["inspect"] if last else inspect_ids(model, tokenizer, current["prompt_ids"], include_ffn=True),
        "producing_prediction": last["producing_prediction"] if last else None,
        "refreshed_prediction": last["refreshed_prediction"] if last else None,
        "continuation_tokens": tokenizer.tokens_from_ids(generated_ids),
        "continuation_text": tokenizer.decode(generated_ids, skip_special=True),
        "stopped_on_eos": bool(generated_ids) and generated_ids[-1] == tokenizer.eos_id,
    }


@torch.no_grad()
def continue_text(
    model: TinyTransformer,
    tokenizer: WordTokenizer,
    prompt_ids: list[int],
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict:
    ids = list(prompt_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        info = next_token_info(model, tokenizer, ids, top_k=5)
        next_id = info["greedy_id"]
        if next_id in forbidden_generation_ids(tokenizer):
            break
        generated.append(next_id)
        ids.append(next_id)
        if next_id == tokenizer.eos_id:
            break
    return {
        "generated_ids": generated,
        "generated_tokens": tokenizer.tokens_from_ids(generated),
        "text": tokenizer.decode(generated, skip_special=True),
        "stopped_on_eos": bool(generated) and generated[-1] == tokenizer.eos_id,
    }


def prompt_payload(tokenizer: WordTokenizer, text: str) -> dict:
    from tokenizer import split_text

    unknown = tokenizer.unknown_tokens(text)
    pieces = []
    for tok in split_text(text):
        pieces.append({"token": tok, "unknown": tok not in tokenizer.token_to_id})
    return {
        "unknown": unknown,
        "pieces": pieces,
        "ok": not unknown,
    }


def verified_failure_examples() -> list[str]:
    wanted = [
        "the fish is hungry . it wants bread .",
        "the mouse is hungry . it wants bread .",
        "the duck is hungry . it wants bread .",
        "the dog is hungry . it wants meat .",
        "the bird is hungry . it wants rice .",
        "the horse is hungry . it wants apples .",
        "the cow is hungry . it wants rice .",
    ]
    train = set(read_examples(ROOT / "data" / "train.txt"))
    missing = [line for line in wanted if line not in train]
    if missing:
        raise RuntimeError("verified failure examples missing from train.txt: " + "; ".join(missing))
    if any("wants fish" in line for line in train):
        raise RuntimeError("train.txt unexpectedly contains 'wants fish'")
    return wanted


def config_payload(model: TinyTransformer, tokenizer: WordTokenizer, payload: dict) -> dict:
    extra = payload.get("extra", {})
    summary = json.loads((CKPT_DIR / "train_summary.json").read_text(encoding="utf-8"))
    history = json.loads((CKPT_DIR / "history.json").read_text(encoding="utf-8"))
    checkpoint_config = json.loads((CKPT_DIR / "config.json").read_text(encoding="utf-8"))
    splits = {
        name: len(read_examples(ROOT / "data" / f"{name}.txt"))
        for name in ("corpus", "train", "val", "test")
    }
    return {
        "architecture": {
            "source": "checkpoint config.json and best.pt",
            "values": checkpoint_config,
        },
        "recorded_metrics": {
            "source": "best.pt extra, train_summary.json, history.json",
            "best_epoch": extra.get("epoch", summary.get("best_epoch")),
            "best_val_loss": extra.get("val_loss", summary.get("best_val_loss")),
            "cpu_train_seconds": extra.get("cpu_train_seconds", summary.get("cpu_train_seconds")),
            "epochs_run": summary.get("epochs_run", len(history)),
            "start_train_loss": summary.get("start_train_loss"),
            "start_val_loss": summary.get("start_val_loss"),
            "final_train_loss": summary.get("final_train_loss"),
            "parameters_recorded": summary.get("parameters"),
        },
        "dataset": {
            "source": "data/*.txt",
            "corpus": splits["corpus"],
            "train": splits["train"],
            "val": splits["val"],
            "test": splits["test"],
            "vocab_size": tokenizer.vocab_size,
        },
        "current_code_defaults": {
            "source": "train.py constants; not stored in the checkpoint",
            "label": "current code defaults, not verified historical settings",
            "optimizer": "Adam",
            "learning_rate": LR,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "device": "cpu",
        },
        "parameters_live": count_parameters(model),
        "parameter_breakdown": parameter_breakdown(model),
        "checkpoint_path": str(CKPT_DIR / "best.pt"),
        "head_dim": model.config.head_dim,
        "scale": math.sqrt(model.config.head_dim),
    }
