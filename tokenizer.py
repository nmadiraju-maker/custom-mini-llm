"""Word tokenizer for the tiny teaching LLM.

The vocabulary file is the fixed list of tokens this model can read or write.
Token IDs are line numbers in vocab.txt, starting at 0.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]
TOKEN_RE = re.compile(r"<pad>|<bos>|<eos>|[a-z]+|[0-9]+|[.,?]|[^ \t\n]")


def load_vocab(path: str | Path) -> list[str]:
    tokens = Path(path).read_text(encoding="utf-8").splitlines()
    tokens = [tok for tok in tokens if tok != ""]
    if tokens[:3] != SPECIAL_TOKENS:
        raise ValueError("vocab.txt must start with <pad>, <bos>, <eos>")
    if len(tokens) != len(set(tokens)):
        raise ValueError("vocab.txt contains duplicate tokens")
    return tokens


def save_vocab(tokens: list[str], path: str | Path) -> None:
    Path(path).write_text("\n".join(tokens) + "\n", encoding="utf-8")


def split_text(text: str) -> list[str]:
    """Lowercase, then split words and punctuation into tokens."""
    return TOKEN_RE.findall(text.lower())


class WordTokenizer:
    def __init__(self, vocab: list[str]):
        self.vocab = list(vocab)
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        self.id_to_token = {i: tok for i, tok in enumerate(self.vocab)}
        self.pad_id = self.token_to_id["<pad>"]
        self.bos_id = self.token_to_id["<bos>"]
        self.eos_id = self.token_to_id["<eos>"]

    @classmethod
    def from_file(cls, path: str | Path) -> "WordTokenizer":
        return cls(load_vocab(path))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def unknown_tokens(self, text: str) -> list[str]:
        seen = []
        for tok in split_text(text):
            if tok not in self.token_to_id and tok not in seen:
                seen.append(tok)
        return seen

    def encode_content(self, text: str) -> list[int]:
        tokens = split_text(text)
        unknown = [tok for tok in tokens if tok not in self.token_to_id]
        if unknown:
            raise ValueError("unknown tokens: " + ", ".join(unknown))
        return [self.token_to_id[tok] for tok in tokens]

    def encode_example(self, text: str) -> list[int]:
        """Training example: <bos> + words + <eos>."""
        return [self.bos_id] + self.encode_content(text) + [self.eos_id]

    def encode_prompt(self, text: str) -> list[int]:
        """User prompt: prepend <bos>, do not append <eos>."""
        return [self.bos_id] + self.encode_content(text)

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        pieces: list[str] = []
        for idx in ids:
            tok = self.id_to_token[int(idx)]
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            if tok in {".", ",", "?"} and pieces:
                pieces[-1] = pieces[-1] + tok
            else:
                pieces.append(tok)
        return " ".join(pieces)

    def tokens_from_ids(self, ids: list[int]) -> list[str]:
        return [self.id_to_token[int(i)] for i in ids]


def build_vocab_from_training(examples: list[str], max_content: int = 200) -> list[str]:
    counts: Counter[str] = Counter()
    for example in examples:
        counts.update(split_text(example))
    content = [tok for tok, _ in counts.most_common()]
    if len(content) > max_content:
        raise ValueError(
            f"training vocabulary has {len(content)} content tokens; hard cap is {max_content}"
        )
    return SPECIAL_TOKENS + content


def training_token_counts(examples: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for example in examples:
        counts.update(["<bos>", "<eos>"])
        counts.update(split_text(example))
    counts["<pad>"] = 0
    return counts


def vocab_table(tokenizer: WordTokenizer, counts: Counter[str]) -> list[dict]:
    rows = []
    for idx, tok in enumerate(tokenizer.vocab):
        rows.append(
            {
                "id": idx,
                "token": tok,
                "train_count": int(counts.get(tok, 0)),
            }
        )
    return rows
