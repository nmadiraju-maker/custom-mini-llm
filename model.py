"""One-block decoder-only Transformer for the teaching demo."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 1
    d_ff: int = 128
    context: int = 16
    pad_id: int = 0

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(**data)


def _store(capture: dict | None, key: str, value: torch.Tensor) -> None:
    if capture is not None:
        capture[key] = value.detach()


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        capture: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, channels = x.shape
        n_heads = self.config.n_heads
        head_dim = self.config.head_dim

        qkv = self.qkv(x)
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.view(batch, time, n_heads, head_dim).transpose(1, 2)
        key = key.view(batch, time, n_heads, head_dim).transpose(1, 2)
        value = value.view(batch, time, n_heads, head_dim).transpose(1, 2)

        # Raw attention scores: Query compared with Keys.
        raw_scores = query @ key.transpose(-2, -1) / math.sqrt(head_dim)
        scores = raw_scores.clone()

        # Causal mask before softmax: a token may not look at the future.
        causal = torch.triu(
            torch.ones(time, time, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))

        # Padding keys must receive zero attention.
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)

        mixed = weights @ value
        mixed = mixed.transpose(1, 2).contiguous().view(batch, time, channels)
        projected = self.proj(mixed)

        if capture is not None:
            blocked = causal[None, None, :, :].expand(batch, n_heads, time, time).clone()
            if pad_mask is not None:
                blocked = blocked | pad_mask[:, None, None, :]
            _store(capture, "query", query)
            _store(capture, "key", key)
            _store(capture, "value", value)
            _store(capture, "raw_scores", raw_scores)
            capture["blocked"] = blocked.detach()
            _store(capture, "attn_mixed", mixed)
            _store(capture, "attn_projected", projected)

        return projected, weights


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
        )

    def forward(self, x: torch.Tensor, capture: dict | None = None) -> torch.Tensor:
        hidden = self.net[0](x)
        activated = self.net[1](hidden)
        out = self.net[2](activated)
        _store(capture, "ff_hidden", hidden)
        _store(capture, "ff_gelu", activated)
        _store(capture, "ff_out", out)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ff = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        capture: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ln1 = self.ln1(x)
        _store(capture, "ln1", ln1)
        attn_out, weights = self.attn(ln1, pad_mask=pad_mask, capture=capture)
        x = x + attn_out
        _store(capture, "after_attn_residual", x)
        ln2 = self.ln2(x)
        _store(capture, "ln2", ln2)
        x = x + self.ff(ln2, capture=capture)
        _store(capture, "after_ff_residual", x)
        return x, weights


class TinyTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.n_layers != 1:
            raise ValueError("this teaching model uses exactly one Transformer block")
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.context, config.d_model)
        self.block = TransformerBlock(config)
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        capture: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time = idx.shape
        if time > self.config.context:
            raise ValueError(f"sequence length {time} exceeds context {self.config.context}")
        positions = torch.arange(time, device=idx.device)
        token_embeddings = self.token_emb(idx)
        position_embeddings = self.pos_emb(positions)[None, :, :].expand_as(token_embeddings)
        x = token_embeddings + position_embeddings
        _store(capture, "token_embeddings", token_embeddings)
        _store(capture, "position_embeddings", position_embeddings)
        _store(capture, "summed_embeddings", x)
        x, weights = self.block(x, pad_mask=pad_mask, capture=capture)
        x = self.ln_f(x)
        _store(capture, "ln_f", x)
        logits = self.lm_head(x)
        _store(capture, "logits", logits)
        return logits, weights


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def parameter_breakdown(model: nn.Module) -> list[dict]:
    groups = [
        ("Token embeddings", ["token_emb.weight"]),
        ("Position embeddings", ["pos_emb.weight"]),
        ("Attention QKV", ["block.attn.qkv.weight", "block.attn.qkv.bias"]),
        ("Attention output projection", ["block.attn.proj.weight", "block.attn.proj.bias"]),
        (
            "Feed-forward",
            [
                "block.ff.net.0.weight",
                "block.ff.net.0.bias",
                "block.ff.net.2.weight",
                "block.ff.net.2.bias",
            ],
        ),
        (
            "Layer norms",
            [
                "block.ln1.weight",
                "block.ln1.bias",
                "block.ln2.weight",
                "block.ln2.bias",
                "ln_f.weight",
                "ln_f.bias",
            ],
        ),
        ("Vocabulary projection", ["lm_head.weight"]),
    ]
    named = dict(model.named_parameters())
    rows = []
    for label, keys in groups:
        count = sum(named[key].numel() for key in keys)
        shape = tuple(named[keys[0]].shape)
        rows.append({"piece": label, "shape": list(shape), "count": int(count)})
    rows.append({"piece": "Total", "shape": [], "count": count_parameters(model)})
    return rows
