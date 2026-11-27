"""Transformer decoder components."""

import math

from torch import nn

from .attention import MultiHeadAttention
from .encoder import EPS
from .layers import FeedForward, PositionalEncoding


class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.dropout)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model, eps=EPS)
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=EPS)
        self.norm3 = nn.LayerNorm(cfg.d_model, eps=EPS)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.norm1(
            x + self.drop(self.self_attn(x, x, x, tgt_mask))
        )  # masked self-attn
        x = self.norm2(
            x + self.drop(self.cross_attn(x, memory, memory, src_mask))
        )  # Q from decoder, K/V from encoder
        x = self.norm3(x + self.drop(self.ffn(x)))
        return x


class Decoder(nn.Module):
    def __init__(self, cfg, embedding: nn.Embedding):
        super().__init__()
        self.embedding = embedding
        self.scale = math.sqrt(cfg.d_model)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_layers))

    def forward(self, tgt, memory, src_mask, tgt_mask):
        x = self.pos(self.embedding(tgt) * self.scale)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x  # (B, T, D)
