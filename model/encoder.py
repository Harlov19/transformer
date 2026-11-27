"""Transformer encoder components."""

import math

from torch import nn

from .attention import MultiHeadAttention
from .layers import FeedForward, PositionalEncoding

EPS = 1e-6


class EncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.dropout)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model, eps=EPS)
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=EPS)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, src_mask)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, cfg, embedding: nn.Embedding):
        super().__init__()
        self.embedding = embedding
        self.scale = math.sqrt(cfg.d_model)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.num_layers))

    def forward(self, src, src_mask):
        x = self.pos(self.embedding(src) * self.scale)
        for layer in self.layers:
            x = layer(x, src_mask)
        return x  # (B, S, D)
