"""Small local web page for next-word guesses."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from infer import (
    ROOT,
    config_payload,
    continue_generation,
    continue_text,
    inspect_ids,
    load_trained,
    load_untrained,
    next_token_info,
    prompt_payload,
    start_generation,
    step_generation,
    verified_failure_examples,
)
from tokenizer import split_text, training_token_counts, vocab_table
from validate_data import read_examples

app = Flask(__name__)

TRAINED, TOKENIZER, PAYLOAD = load_trained()
UNTRAINED = load_untrained(TOKENIZER)
TRAIN_COUNTS = training_token_counts(read_examples(ROOT / "data" / "train.txt"))
VOCAB_ROWS = vocab_table(TOKENIZER, TRAIN_COUNTS)
FAILURE_EXAMPLES = verified_failure_examples()
FAILURE_PROMPT = "the cat is hungry . it wants"


def unknown_result(text: str, which: str = "trained") -> dict | None:
    check = prompt_payload(TOKENIZER, text)
    result = {
        "input": text,
        "pieces": check["pieces"],
        "unknown": check["unknown"],
        "ok": check["ok"],
        "model": which,
    }
    if not check["ok"]:
        result["message"] = (
            "These words are not in vocab.txt. Replace or remove them. "
            "The model will not guess until every word is known."
        )
        return result
    if not split_text(text):
        result["ok"] = False
        result["message"] = "Type a short prompt, such as: the cat"
        return result
    return None


def analyze(text: str, which: str = "trained") -> dict:
    blocked = unknown_result(text, which=which)
    if blocked is not None:
        return blocked

    model = TRAINED if which == "trained" else UNTRAINED
    prompt_ids = TOKENIZER.encode_prompt(text)
    info = next_token_info(model, TOKENIZER, prompt_ids)
    cont = continue_text(model, TOKENIZER, prompt_ids)
    result = {
        "input": text,
        "ok": True,
        "model": which,
        "full_tokens": info["full_tokens"],
        "full_ids": info["full_ids"],
        "context_tokens": info["context_tokens"],
        "context_ids": info["context_ids"],
        "truncated": info["truncated"],
        "guesses": info["guesses"],
        "guess_distribution_label": info["guess_distribution_label"],
        "attention": info["attention"],
        "continuation_tokens": cont["generated_tokens"],
        "continuation_text": cont["text"],
        "stopped_on_eos": cont["stopped_on_eos"],
        "state": start_generation(TOKENIZER, text),
    }
    if which == "trained":
        result["inspect"] = inspect_ids(TRAINED, TOKENIZER, prompt_ids, include_ffn=True)
    return result


def state_from_request(data: dict) -> tuple[dict | None, dict | None]:
    text = str(data.get("text", data.get("prompt_text", "")))
    blocked = unknown_result(text)
    if blocked is not None:
        return None, blocked
    incoming = data.get("state") or {}
    prompt_ids = incoming.get("prompt_ids")
    generated_ids = incoming.get("generated_ids") or []
    if prompt_ids and incoming.get("prompt_text") == text:
        state = {
            "prompt_text": text,
            "prompt_ids": [int(i) for i in prompt_ids],
            "generated_ids": [int(i) for i in generated_ids],
        }
    else:
        state = start_generation(TOKENIZER, text)
    return state, None


@app.get("/")
def index():
    extra = PAYLOAD.get("extra", {})
    failure = inspect_ids(TRAINED, TOKENIZER, TOKENIZER.encode_prompt(FAILURE_PROMPT), include_ffn=False)
    return render_template(
        "index.html",
        vocab_rows=VOCAB_ROWS,
        best_epoch=extra.get("epoch"),
        best_val=extra.get("val_loss"),
        train_seconds=extra.get("cpu_train_seconds"),
        failure_prompt=FAILURE_PROMPT,
        failure_examples=FAILURE_EXAMPLES,
        failure_guesses=failure["guesses"],
        failure_label=failure["guess_distribution_label"],
        config=config_payload(TRAINED, TOKENIZER, PAYLOAD),
    )


@app.get("/api/config")
def api_config():
    return jsonify(config_payload(TRAINED, TOKENIZER, PAYLOAD))


@app.post("/api/guess")
def guess():
    data = request.get_json(force=True) or {}
    text = str(data.get("text", ""))
    which = str(data.get("model", "trained"))
    if which not in {"trained", "untrained"}:
        which = "trained"
    return jsonify(analyze(text, which=which))


@app.post("/api/compare")
def compare():
    data = request.get_json(force=True) or {}
    text = str(data.get("text", ""))
    return jsonify(
        {
            "trained": analyze(text, which="trained"),
            "untrained": analyze(text, which="untrained"),
        }
    )


@app.post("/api/inspect")
def api_inspect():
    data = request.get_json(force=True) or {}
    text = str(data.get("text", ""))
    blocked = unknown_result(text)
    if blocked is not None:
        return jsonify(blocked)
    state, error = state_from_request(data)
    if error is not None:
        return jsonify(error)
    inspect = inspect_ids(
        TRAINED,
        TOKENIZER,
        state["prompt_ids"] + state.get("generated_ids", []),
        include_ffn=bool(data.get("include_ffn", True)),
    )
    return jsonify({"ok": True, "input": text, "state": state, "inspect": inspect})


@app.post("/api/step")
def api_step():
    data = request.get_json(force=True) or {}
    state, error = state_from_request(data)
    if error is not None:
        return jsonify(error)
    return jsonify(step_generation(TRAINED, TOKENIZER, state))


@app.post("/api/continue")
def api_continue():
    data = request.get_json(force=True) or {}
    state, error = state_from_request(data)
    if error is not None:
        return jsonify(error)
    return jsonify(continue_generation(TRAINED, TOKENIZER, state))


def main() -> None:
    app.run(host="127.0.0.1", port=8765, debug=False)


if __name__ == "__main__":
    main()
