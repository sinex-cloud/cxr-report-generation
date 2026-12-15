"""Compact Vision Transformer encoder (randomly initialised) with multi-view support.

Tokens = [CLS] + frontal patches + lateral patches. Each patch token gets a learned positional embedding
(shared by both views) plus a learned *view* embedding, so the model knows which view it is looking at.
A missing view is simply masked out of attention (key padding mask).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import EncoderBlock, init_weights


class ViTEncoder(nn.Module):
    def __init__(self, img_size=224, patch=16, in_ch=1, dim=384, depth=6, heads=6, mlp_ratio=4.0,
                 dropout=0.1, n_views=2):
        super().__init__()
        assert img_size % patch == 0
        self.img_size, self.patch, self.dim, self.n_views = img_size, patch, dim, n_views
        self.grid = img_size // patch
        self.n_patches = self.grid ** 2
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)   # = linear projection of flattened patches
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, dim))                # learned positional embedding
        self.view_embed = nn.Embedding(n_views, dim)
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.apply(init_weights)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.xavier_uniform_(self.patch_embed.weight.view(dim, -1))

    # ------------------------------------------------------------------ helpers
    def embed_patches(self, x, view: int):
        """x: (B,1,H,W) -> (B,N,D) with positional + view embedding."""
        p = self.patch_embed(x).flatten(2).transpose(1, 2)
        return p + self.pos + self.view_embed.weight[view]

    # ------------------------------------------------------------------ main forward
    def forward(self, images, view_mask, return_attn=False):
        """images: (B,V,1,H,W); view_mask: (B,V) 1 = present.

        Returns dict: memory (B,1+V*N,D), pad (B,1+V*N) True=ignore, feat (B,2D) = [CLS ; mean patch], attns.
        """
        B, V = images.shape[:2]
        toks = [self.embed_patches(images[:, v], v) for v in range(V)]
        x = torch.cat([self.cls.expand(B, -1, -1)] + toks, dim=1)
        x = self.pos_drop(x)
        absent = (view_mask < 0.5)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device)] +
                        [absent[:, v:v + 1].expand(B, self.n_patches) for v in range(V)], dim=1)
        attns = []
        for blk in self.blocks:
            x, w = blk(x, pad, return_attn)
            if return_attn:
                attns.append(w)
        x = self.norm(x)
        valid = (~pad[:, 1:]).unsqueeze(-1).to(x.dtype)
        mean = (x[:, 1:] * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        return {"memory": x, "pad": pad, "feat": torch.cat([x[:, 0], mean], dim=-1), "attns": attns}

    # ------------------------------------------------------------------ MAE support
    def forward_masked(self, x, view_idx, mask_ratio: float):
        """MAE encoder pass on ONE view with random patch masking (only visible patches are encoded).

        x: (B,1,H,W); view_idx: (B,) long. Returns latent (B,1+n_keep,D), mask (B,N) 1=masked, ids_restore (B,N).
        """
        B = x.shape[0]
        p = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos + self.view_embed(view_idx)[:, None]
        n_keep = max(1, int(self.n_patches * (1 - mask_ratio)))
        noise = torch.rand(B, self.n_patches, device=x.device)
        ids_shuffle = noise.argsort(1)
        ids_restore = ids_shuffle.argsort(1)
        keep = ids_shuffle[:, :n_keep]
        p = torch.gather(p, 1, keep[..., None].expand(-1, -1, self.dim))
        mask = torch.ones(B, self.n_patches, device=x.device)
        mask[:, :n_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        h = torch.cat([self.cls.expand(B, -1, -1), p], dim=1)
        for blk in self.blocks:
            h, _ = blk(h)
        return self.norm(h), mask, ids_restore
