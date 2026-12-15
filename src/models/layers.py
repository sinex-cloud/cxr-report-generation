"""Transformer building blocks written explicitly (no nn.MultiheadAttention / nn.TransformerEncoder).

softmax(Q K^T / sqrt(d_head)) V is computed by hand so that the attention weights are available for the
cross-attention overlays.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.h, self.dh = heads, dim // heads
        self.scale = self.dh ** -0.5
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x, ctx=None, key_pad_mask=None, causal=False, return_attn=False):
        """x: (B,Tq,D); ctx: (B,Tk,D) or None (self-attention); key_pad_mask: (B,Tk) True = ignore."""
        ctx = x if ctx is None else ctx
        B, Tq, D = x.shape
        Tk = ctx.shape[1]
        q = self.q(x).view(B, Tq, self.h, self.dh).transpose(1, 2)      # (B,H,Tq,dh)
        k = self.k(ctx).view(B, Tk, self.h, self.dh).transpose(1, 2)
        v = self.v(ctx).view(B, Tk, self.h, self.dh).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * self.scale                    # (B,H,Tq,Tk)
        neg = torch.finfo(att.dtype).min
        if key_pad_mask is not None:
            att = att.masked_fill(key_pad_mask[:, None, None, :], neg)
        if causal:
            cm = torch.ones(Tq, Tk, dtype=torch.bool, device=x.device).triu(1)
            att = att.masked_fill(cm[None, None], neg)
        w = att.softmax(-1)
        out = self.attn_drop(w) @ v
        out = out.transpose(1, 2).reshape(B, Tq, D)
        return self.o(out), (w if return_attn else None)


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hid = int(dim * ratio)
        self.net = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, dim))

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    """Pre-LayerNorm Transformer encoder block."""

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, heads, dropout)
        self.mlp = MLP(dim, mlp_ratio, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_pad_mask=None, return_attn=False):
        h, w = self.attn(self.ln1(x), key_pad_mask=key_pad_mask, return_attn=return_attn)
        x = x + self.drop(h)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x, w


class DecoderBlock(nn.Module):
    """Masked self-attention -> cross-attention over image tokens -> MLP (all pre-LN)."""

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attn = MultiHeadAttention(dim, heads, dropout)
        self.cross_attn = MultiHeadAttention(dim, heads, dropout)
        self.mlp = MLP(dim, mlp_ratio, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, mem_pad=None, return_attn=False):
        h, _ = self.self_attn(self.ln1(x), causal=True)
        x = x + self.drop(h)
        h, w = self.cross_attn(self.ln2(x), ctx=mem, key_pad_mask=mem_pad, return_attn=return_attn)
        x = x + self.drop(h)
        x = x + self.drop(self.mlp(self.ln3(x)))
        return x, w


def init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, std=0.02)
