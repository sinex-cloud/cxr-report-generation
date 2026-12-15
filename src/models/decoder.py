"""Autoregressive Transformer decoder with cross-attention over image tokens."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import DecoderBlock, init_weights


class ReportDecoder(nn.Module):
    def __init__(self, vocab_size, dim=384, depth=3, heads=6, mlp_ratio=4.0, dropout=0.1, max_len=62, pad_id=0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([DecoderBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        self.apply(init_weights)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, tokens, memory, mem_pad=None, return_attn=False):
        """tokens (B,T) -> logits (B,T,V). Output projection is tied to the token embedding."""
        T = tokens.shape[1]
        x = self.drop(self.tok(tokens) + self.pos[:, :T])
        attns = []
        for blk in self.blocks:
            x, w = blk(x, memory, mem_pad, return_attn)
            if return_attn:
                attns.append(w)
        x = self.norm(x)
        return x @ self.tok.weight.t() + self.out_bias, attns
