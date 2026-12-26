"""Clean-room PyTorch implementation of the Daughter (EIM-1) architecture.

Implemented independently from the mathematical specification in PAPER_I_REPORT.md
Section 2.3 (factored embeddings, parameter-free RMSNorm, split-key attention with
Toeplitz positional buffers, ReLU residual MLPs, and joint vocabulary-pointer softmax).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free root-mean-square normalization over the last dimension."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class Daughter:
    """Reference PyTorch evaluator for the Daughter (EIM-1) character model."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        config_obj: dict[str, Any],
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.W: dict[str, torch.Tensor] = {k: v.to(dtype) for k, v in weights.items()}
        self.c: dict[str, Any] = dict(config_obj["config"])
        self.vocab: list[str] = list(config_obj["vocab"])
        self.id: dict[str, int] = {ch: idx for idx, ch in enumerate(self.vocab)}

        # Factored input/output embedding matrices: [V, D]
        self.embed = (self.W["input.word"] + self.W["input.meaning"] @ self.W["descriptors"]).T
        self.unembed = (self.W["output.word"] + self.W["output.meaning"] @ self.W["descriptors"]).T

    @classmethod
    def load(cls, folder: str | Path = ".", dtype: torch.dtype = torch.float64) -> "Daughter":
        base = Path(folder)
        cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
        weights = load_file(str(base / "model.safetensors"))
        return cls(weights, cfg, dtype=dtype)

    def encode(self, text: str) -> list[int]:
        return [self.id.get(ch, 1) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids)

    def _split_key_scores(
        self,
        hidden: torch.Tensor,
        prefix: str,
        pos_idx: int,
    ) -> torch.Tensor:
        """Compute causal attention logits with half-shifted keys and positional bias."""
        seq_len = hidden.shape[1]
        width = int(self.c["width"])
        half = width // 2

        q = hidden @ self.W[f"{prefix}.q"].T
        k = hidden @ self.W[f"{prefix}.k"].T

        # First half of key comes from previous position (zero-padded at t=0)
        k_prev = F.pad(k[:, :-1, :half], (0, 0, 1, 0))
        k_shifted = torch.cat([k_prev, k[:, :, half:]], dim=-1)

        scores = (q @ k_shifted.transpose(1, 2)) / math.sqrt(width)
        scores = scores + self.W[f"position.{pos_idx}"][:seq_len, :seq_len]
        causal_mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden.device).tril()
        return scores.masked_fill(~causal_mask, -torch.inf)

    # Alias kept for backward compatibility with instrumentation subclasses
    _scores = _split_key_scores

    def forward(
        self,
        ids: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run forward pass on token IDs [B, T <= 128] -> next-token log-probabilities [B, T, V]."""
        seq_len = ids.shape[1]
        period = int(self.c["period"])
        if seq_len > period:
            raise ValueError(f"Sequence length {seq_len} exceeds context window {period}")

        x = self.embed[ids]
        n_layers = int(self.c["layers"])
        n_heads = int(self.c["heads"])

        for layer_idx in range(n_layers):
            h = rms_norm(x)
            attn_sum = torch.zeros_like(x)
            for head_idx in range(n_heads):
                name = f"layers.{layer_idx}.heads.{head_idx}"
                attn_probs = self._split_key_scores(h, name, head_idx).softmax(dim=-1)
                v = h @ self.W[f"{name}.v"].T
                attn_sum = attn_sum + (attn_probs @ v) @ self.W[f"{name}.o"].T
                if cache is not None:
                    cache[name] = attn_probs
            x = x + attn_sum

            mlp_in = rms_norm(x)
            mlp_act = (mlp_in @ self.W[f"layers.{layer_idx}.first"].T).relu()
            if cache is not None:
                cache[f"layers.{layer_idx}.mlp"] = mlp_act
            x = x + mlp_act @ self.W[f"layers.{layer_idx}.second"].T

        x_final = rms_norm(x)
        vocab_logits = x_final @ self.unembed.T + self.W["bias"][:seq_len]
        ptr_logits = self._split_key_scores(x_final, "pointer", n_heads)

        joint_probs = torch.cat([vocab_logits, ptr_logits], dim=-1).softmax(dim=-1)
        vocab_size = int(self.c["vocab"])
        p_vocab = joint_probs[..., :vocab_size]
        p_copy = joint_probs[..., vocab_size:]

        # Scatter-add pointer copy mass onto vocabulary indices matching context tokens
        copied = torch.zeros_like(p_vocab).scatter_add_(
            2, ids[:, None, :].expand(-1, seq_len, -1), p_copy
        )
        if cache is not None:
            cache["copy"] = p_copy
        return (p_vocab + copied).log()

    def _push_window(self, window: list[int], tok_id: int) -> list[int]:
        period = int(self.c["period"])
        if len(window) == period:
            window = window[-(period // 2) :]
        return window + [tok_id]

    @torch.no_grad()
    def generate(
        self,
        text: str = "~",
        n: int = 80,
        temperature: float = 0.85,
        seed: int | None = None,
    ) -> str:
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        ids = self.encode(text)
        window: list[int] = []
        for tok in ids[:-1]:
            window = self._push_window(window, tok)
        nxt = ids[-1]
        for _ in range(n):
            window = self._push_window(window, nxt)
            lp = self.forward(torch.tensor([window]))[0, -1].clone()
            lp[1] = -torch.inf  # mask <unk>
            probs = (lp / temperature).softmax(dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=gen).item())
            ids.append(nxt)
        return self.decode(ids)
