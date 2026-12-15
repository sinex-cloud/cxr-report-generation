"""Masked autoencoder (He et al., CVPR 2022) for self-supervised pre-training of our own ViT on
unlabeled chest X-rays. No external weights are used: the encoder starts random and learns to
reconstruct 75 % masked patches. Afterwards only the encoder is kept."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import EncoderBlock, init_weights
from .vit import ViTEncoder


class MAE(nn.Module):
    def __init__(self, encoder: ViTEncoder, dec_dim=192, dec_depth=2, dec_heads=4, mask_ratio=0.75, in_ch=1):
        super().__init__()
        self.enc = encoder
        self.mask_ratio = mask_ratio
        self.patch, self.in_ch = encoder.patch, in_ch
        self.proj = nn.Linear(encoder.dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_pos = nn.Parameter(torch.zeros(1, 1 + encoder.n_patches, dec_dim))
        self.blocks = nn.ModuleList([EncoderBlock(dec_dim, dec_heads, 4.0, 0.0) for _ in range(dec_depth)])
        self.norm = nn.LayerNorm(dec_dim)
        self.pred = nn.Linear(dec_dim, encoder.patch ** 2 * in_ch)
        self.apply(init_weights)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.dec_pos, std=0.02)

    def patchify(self, x):
        p, B, C = self.patch, x.shape[0], x.shape[1]
        g = x.shape[-1] // p
        x = x.reshape(B, C, g, p, g, p).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(B, g * g, p * p * C)

    def unpatchify(self, t):
        p, B = self.patch, t.shape[0]
        g = int(t.shape[1] ** 0.5)
        t = t.reshape(B, g, g, p, p, self.in_ch).permute(0, 5, 1, 3, 2, 4)
        return t.reshape(B, self.in_ch, g * p, g * p)

    def forward(self, x, view_idx):
        latent, mask, ids_restore = self.enc.forward_masked(x, view_idx, self.mask_ratio)
        h = self.proj(latent)
        B, n_vis = h.shape[0], h.shape[1] - 1
        n_mask = ids_restore.shape[1] - n_vis
        h_vis = torch.cat([h[:, :1], torch.cat([h[:, 1:], self.mask_token.expand(B, n_mask, -1)], 1)
                           .gather(1, ids_restore[..., None].expand(-1, -1, h.shape[-1]))], 1)
        h = h_vis + self.dec_pos
        for blk in self.blocks:
            h, _ = blk(h)
        pred = self.pred(self.norm(h))[:, 1:]                          # (B,N,p*p*C)
        target = self.patchify(x)
        mu, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
        target = (target - mu) / (var + 1e-6).sqrt()                   # per-patch normalised pixels
        loss = (((pred.float() - target) ** 2).mean(-1) * mask).sum() / mask.sum()   # masked patches only
        return loss, pred, mask, (mu, var)

    @torch.no_grad()
    def reconstruct(self, x, view_idx):
        """Returns (original, masked-input, reconstruction) images for visual inspection."""
        loss, pred, mask, (mu, var) = self.forward(x, view_idx)
        rec = self.unpatchify(pred * (var + 1e-6).sqrt() + mu)
        m = self.unpatchify(mask[..., None].expand(-1, -1, self.patch ** 2 * self.in_ch))
        return x, x * (1 - m), x * (1 - m) + rec * m
