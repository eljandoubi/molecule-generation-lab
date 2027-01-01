"""Pre-norm Transformer with tied embeddings, causal or bidirectional."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

D_MODEL, N_LAYERS, N_HEADS, D_FF = 96, 4, 4, 384

Past = tuple[Tensor, Tensor]


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(
        self, x: Tensor, causal: bool, past: Past | None = None
    ) -> tuple[Tensor, Past]:
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.n_heads, width // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        attended = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal and past is None
        )
        merged = attended.transpose(1, 2).reshape(batch, length, width)
        return self.out(merged), (k, v)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = Attention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )

    def forward(
        self, x: Tensor, causal: bool, past: Past | None = None
    ) -> tuple[Tensor, Past]:
        attended, present = self.attention(self.norm1(x), causal, past)
        x = x + attended
        return x + self.mlp(self.norm2(x)), present


class Transformer(nn.Module):
    """Token ids in, logits over the vocabulary out, one row per position."""

    def __init__(
        self,
        vocab_size: int,
        length: int,
        causal: bool,
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        n_heads: int = N_HEADS,
        d_ff: int = D_FF,
    ):
        super().__init__()
        self.causal = causal
        self.tokens = nn.Embedding(vocab_size, d_model)
        self.positions = nn.Embedding(length, d_model)
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, d_ff) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def step(
        self, ids: Tensor, past: list[Past] | None = None, start: int = 0
    ) -> tuple[Tensor, list[Past]]:
        """Logits for ids at positions start onwards, plus the key-value cache."""
        if self.causal and past is not None and ids.shape[1] > 1:
            raise ValueError("a cached causal step takes one token at a time")
        positions = torch.arange(start, start + ids.shape[1], device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        present = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, self.causal, None if past is None else past[i])
            present.append(kv)
        return self.norm(x) @ self.tokens.weight.T, present

    def forward(self, ids: Tensor) -> Tensor:
        return self.step(ids)[0]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
