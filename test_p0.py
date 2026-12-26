"""P0 acceptance checks against a fresh reload of best.pt."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from infer import (
    CKPT_DIR,
    MAX_NEW_TOKENS,
    ROOT,
    TOLERANCE,
    active_context,
    config_payload,
    continue_generation,
    continue_text,
    inspect_ids,
    load_trained,
    next_token_info,
    start_generation,
    step_generation,
    verified_failure_examples,
)
from tokenizer import WordTokenizer
from train import BATCH_SIZE, LR, MAX_EPOCHS, PATIENCE, SEED
from validate_data import read_examples

BEST_SHA256 = "2ad97a813a5ed2ed9e76cf72ba5daec873b6cfb16561963de7869df62d8a7760"


def close(a, b, tol=TOLERANCE) -> bool:
    return abs(float(a) - float(b)) <= tol


def tensor_close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.allclose(a, b, atol=TOLERANCE, rtol=TOLERANCE))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    results = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"{status}: {name}" + (f" — {detail}" if detail else ""))

    ckpt = CKPT_DIR / "best.pt"
    check("checkpoint hash unchanged", sha256(ckpt) == BEST_SHA256, sha256(ckpt))

    model, tokenizer, payload = load_trained()
    model_b, tokenizer_b, payload_b = load_trained()
    config = json.loads((CKPT_DIR / "config.json").read_text(encoding="utf-8"))
    check(
        "architecture unchanged",
        config == {
            "vocab_size": 151,
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 128,
            "context": 16,
            "pad_id": 0,
        },
        str(config),
    )

    prompt = "the cat sat on the"
    ids = tokenizer.encode_prompt(prompt)
    inspect = inspect_ids(model, tokenizer, ids, include_ffn=True)
    inspect_b = inspect_ids(model_b, tokenizer_b, tokenizer_b.encode_prompt(prompt), include_ffn=True)

    check("inspect token count", len(inspect["context_ids"]) == 6, str(inspect["context_tokens"]))
    check("inspect two heads", len(inspect["attention"]) == 2 and len(inspect["attention_heads"]) == 2)
    check("embedding width 32", len(inspect["token_embeddings"][0]) == 32)

    context_ids, _ = active_context(ids)
    idx = torch.tensor([context_ids], dtype=torch.long)
    with torch.no_grad():
        logits, weights = model(idx)
        logits_b, weights_b = model_b(idx)
        capture = {}
        cap_logits, cap_weights = model(idx, capture=capture)

    check("inspection logits match forward()", tensor_close(cap_logits, logits))
    check("inspection attention matches forward()", tensor_close(cap_weights, weights))
    check("fresh reload logits match", tensor_close(logits, logits_b))
    check("fresh reload attention matches", tensor_close(weights, weights_b))

    token_table = model.token_emb.weight.detach()
    pos_table = model.pos_emb.weight.detach()
    token_ok = True
    pos_ok = True
    sum_ok = True
    for pos, tok_id in enumerate(context_ids):
        got_tok = torch.tensor(inspect["token_embeddings"][pos])
        got_pos = torch.tensor(inspect["position_embeddings"][pos])
        got_sum = torch.tensor(inspect["summed_embeddings"][pos])
        token_ok = token_ok and tensor_close(got_tok, token_table[tok_id])
        pos_ok = pos_ok and tensor_close(got_pos, pos_table[pos])
        sum_ok = sum_ok and tensor_close(got_sum, got_tok + got_pos)
    check("token embeddings match checkpoint table", token_ok)
    check("position embeddings match checkpoint table", pos_ok)
    check("summed embeddings equal token plus position", sum_ok)

    last = len(context_ids) - 1
    scale = math.sqrt(model.config.head_dim)
    score_ok = True
    weight_sum_ok = True
    future_ok = True
    inspect_weight_ok = True
    for head in range(weights.size(1)):
        query = capture["query"][0, head, last]
        for pos in range(len(context_ids)):
            key = capture["key"][0, head, pos]
            expected = float(torch.dot(query, key) / scale)
            got = inspect["attention_heads"][head]["rows"][pos]["raw_score"]
            score_ok = score_ok and close(got, expected)
            inspect_weight_ok = inspect_weight_ok and close(
                inspect["attention_heads"][head]["rows"][pos]["weight"],
                float(weights[0, head, last, pos]),
            )
        row_sum = float(weights[0, head, last].sum())
        weight_sum_ok = weight_sum_ok and close(row_sum, 1.0, tol=1e-5)
        for query_pos in range(weights.size(-2)):
            for key_pos in range(query_pos + 1, weights.size(-1)):
                future_ok = future_ok and close(float(weights[0, head, query_pos, key_pos]), 0.0)
    check("raw scores match scaled Query-Key dots", score_ok)
    check("normalized weights sum to about 1", weight_sum_ok)
    check("inspect weights match forward() last-token rows", inspect_weight_ok)
    check("future keys receive zero attention", future_ok)

    pad_ids = context_ids + [tokenizer.pad_id]
    pad_idx = torch.tensor([pad_ids], dtype=torch.long)
    pad_mask = pad_idx.eq(tokenizer.pad_id)
    with torch.no_grad():
        _, pad_weights = model(pad_idx, pad_mask=pad_mask)
    pad_ok = True
    for head in range(pad_weights.size(1)):
        for query_pos in range(pad_weights.size(-2)):
            pad_ok = pad_ok and close(float(pad_weights[0, head, query_pos, -1]), 0.0)
    check("padding keys receive zero attention", pad_ok)

    dumped = json.dumps(inspect)
    check("inspect JSON has no NaN or Infinity", "NaN" not in dumped and "Infinity" not in dumped)
    masked_ok = True
    for head in inspect["attention_heads"]:
        for row in head["rows"]:
            cell = row["masked_score"]
            if cell["masked"] and cell["value"] is not None:
                masked_ok = False
    check("masked scores are JSON-safe markers", masked_ok)

    other = inspect_ids(model, tokenizer, tokenizer.encode_prompt("the cat"), include_ffn=True)
    changed = inspect["token_embeddings"][-1] != other["token_embeddings"][-1] or inspect["raw_logits"] != other["raw_logits"]
    check("changing the prompt changes the numbers", changed)
    check(
        "fresh reload inspect matches",
        inspect["raw_logits"] == inspect_b["raw_logits"]
        and inspect["token_embeddings"] == inspect_b["token_embeddings"]
        and inspect["attention_heads"][0]["query"] == inspect_b["attention_heads"][0]["query"],
    )

    info = next_token_info(model, tokenizer, tokenizer.encode_prompt("the cat"))
    check("reloading checkpoint keeps greedy guess for the cat", info["greedy_token"] == "sat", info["greedy_token"])

    start = start_generation(tokenizer, prompt)
    check("new prompt prepends bos once", start["prompt_ids"][0] == tokenizer.bos_id)
    check("bos is not prepended twice", start["prompt_ids"].count(tokenizer.bos_id) == 1)

    stepped_ids = []
    state = start
    producing_tokens = []
    refreshed_tokens = []
    for _ in range(MAX_NEW_TOKENS):
        step = step_generation(model, tokenizer, state)
        if not step["stepped"]:
            break
        stepped_ids.append(step["new_id"])
        producing_tokens.append(step["producing_prediction"]["token"])
        refreshed_tokens.append(step["refreshed_prediction"]["token"])
        check(
            "step uses token IDs without a second bos",
            step["state"]["full_ids"][0] == tokenizer.bos_id
            and step["state"]["full_ids"].count(tokenizer.bos_id) == 1,
        )
        state = {
            "prompt_text": step["state"]["prompt_text"],
            "prompt_ids": step["state"]["prompt_ids"],
            "generated_ids": step["state"]["generated_ids"],
        }
        if step["state"]["done"]:
            break

    continued = continue_text(model, tokenizer, ids)
    check(
        "twelve one-token steps match greedy continuation",
        stepped_ids == continued["generated_ids"],
        f"steps={stepped_ids} continue={continued['generated_ids']}",
    )
    if producing_tokens:
        check(
            "producing prediction is the generated token",
            producing_tokens[0] == tokenizer.id_to_token[stepped_ids[0]],
        )

    shared = start_generation(tokenizer, prompt)
    first = step_generation(model, tokenizer, shared)
    rest = continue_generation(
        model,
        tokenizer,
        {
            "prompt_text": first["state"]["prompt_text"],
            "prompt_ids": first["state"]["prompt_ids"],
            "generated_ids": first["state"]["generated_ids"],
        },
    )
    shared_ids = first["state"]["generated_ids"] + [
        tok_id for tok_id in rest["state"]["generated_ids"][len(first["state"]["generated_ids"]) :]
    ]
    # continue_generation starts from the already-stepped state, so generated_ids already include the first token.
    check(
        "Generate Next Token and Continue share one budget",
        rest["state"]["generated_ids"][:1] == first["state"]["generated_ids"]
        and len(rest["state"]["generated_ids"]) <= MAX_NEW_TOKENS
        and rest["state"]["generated_ids"] == continued["generated_ids"],
        str(rest["state"]["generated_ids"]),
    )

    long_prompt = "the cat sat on the bed . the dog sat on the mat . the bird sat on the"
    long_ids = tokenizer.encode_prompt(long_prompt)
    long_inspect = inspect_ids(model, tokenizer, long_ids)
    check("long prompt keeps 16 active tokens", len(long_inspect["context_ids"]) == 16 and long_inspect["truncated"])
    check("truncation can drop bos", tokenizer.bos_id not in long_inspect["context_ids"] or long_ids[0] != long_inspect["context_ids"][0])

    eos_prompt = "the cat sat on the bed"
    eos_state = start_generation(tokenizer, eos_prompt)
    eos_run = continue_generation(model, tokenizer, eos_state)
    check(
        "generation stops at eos or the 12-token limit",
        eos_run["stopped_on_eos"] or len(eos_run["state"]["generated_ids"]) == MAX_NEW_TOKENS,
        str(eos_run["state"]["generated_tokens"]),
    )
    if eos_run["stopped_on_eos"]:
        extra = step_generation(model, tokenizer, eos_run["state"])
        check("no extra token after eos", extra["stepped"] is False)

    unknown = tokenizer.unknown_tokens("the cat sat on the rug")
    check("unknown word rug is refused", unknown == ["rug"], str(unknown))

    cfg = config_payload(model, tokenizer, payload)
    check("config architecture matches checkpoint", cfg["architecture"]["values"]["d_model"] == config["d_model"])
    summary = json.loads((CKPT_DIR / "train_summary.json").read_text(encoding="utf-8"))
    extra = payload.get("extra", {})
    check("recorded epoch matches saved artifact", cfg["recorded_metrics"]["best_epoch"] == extra.get("epoch", summary.get("best_epoch")))
    check("dataset train count matches file", cfg["dataset"]["train"] == len(read_examples(ROOT / "data" / "train.txt")))
    check(
        "current code defaults are labeled",
        "current code defaults" in cfg["current_code_defaults"]["label"]
        and cfg["current_code_defaults"]["learning_rate"] == LR
        and cfg["current_code_defaults"]["batch_size"] == BATCH_SIZE
        and cfg["current_code_defaults"]["seed"] == SEED
        and cfg["current_code_defaults"]["max_epochs"] == MAX_EPOCHS
        and cfg["current_code_defaults"]["patience"] == PATIENCE,
    )
    check("live parameter count is 22944", cfg["parameters_live"] == 22944, str(cfg["parameters_live"]))

    examples = verified_failure_examples()
    train_text = (ROOT / "data" / "train.txt").read_text(encoding="utf-8")
    check("verified failure examples are in train.txt", all(line in train_text for line in examples))
    check("train.txt has no wants fish line", "wants fish" not in train_text)
    failure = inspect_ids(model, tokenizer, tokenizer.encode_prompt("the cat is hungry . it wants"))
    check("live failure prompt returns guesses", bool(failure["guesses"]), failure["guesses"][0]["token"])

    html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    check("honest-failure card no longer claims cat to fish", "wants fish" not in html and "cat→fish" not in html and "cat + hungry" not in html)
    check("page still warns attention is not a full explanation", "does not fully explain the prediction" in html)
    check("static JS does not paste embedding values", "-1.187" not in js and "-1.187" not in html)
    check("Q/K/V table is on the page", "qkv-0" in html and "Show Query, Key, Value" in html)
    check("Generate Next Token is on the page", "Generate Next Token" in html)

    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
