"""Core model: ViT encoder + Transformer decoder + auxiliary multi-label head (+ conditioning token).

Shared interface used by training, decoding, evaluation and the demo (CNN-LSTM implements the same):
    encode(images, view_mask)      -> enc dict {memory, mem_pad, cls_logits, feat}
    forward(images, view_mask, tokens) -> {logits (B,T-1,V), cls_logits (B,K)|None}   # teacher forcing
    next_logprobs(enc, prefix)     -> (B,V) log-probabilities of the next token
    attention_maps(images, view_mask, tokens) -> (T,V,g,g) per-token cross-attention on the image grid
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import ReportDecoder
from .vit import ViTEncoder


class ViTReportModel(nn.Module):
    kind = "vit"

    def __init__(self, vocab_size, n_labels, img_size, seq_len, vit: dict, dec: dict,
                 aux_head=True, cond_token=True, pad_id=0, cond_hard=False, cond_gt_prob=0.0):
        super().__init__()
        dim = vit["dim"]
        self.encoder = ViTEncoder(img_size=img_size, patch=vit["patch"], dim=dim, depth=vit["depth"],
                                  heads=vit["heads"], mlp_ratio=vit["mlp_ratio"], dropout=vit["dropout"])
        self.decoder = ReportDecoder(vocab_size, dim=dim, depth=dec["depth"], heads=dec["heads"],
                                     mlp_ratio=dec["mlp_ratio"], dropout=dec["dropout"], max_len=seq_len,
                                     pad_id=pad_id)
        self.aux_head, self.cond_token = aux_head, aux_head and cond_token
        if aux_head:
            self.cls_head = nn.Sequential(nn.LayerNorm(2 * dim), nn.Dropout(vit["dropout"]), nn.Linear(2 * dim, n_labels))
        if self.cond_token:
            # embedding of the predicted finding probabilities, prepended to the memory as one extra token
            self.cond_proj = nn.Sequential(nn.Linear(n_labels, dim), nn.LayerNorm(dim))
        # findings-guided mode: the conditioning token holds a 0/1 vector (the finding is present or not).
        # While training, the true labels replace the predicted ones with probability cond_gt_prob.
        self.cond_hard, self.cond_gt_prob = bool(cond_hard and self.cond_token), cond_gt_prob
        if self.cond_hard:
            self.register_buffer("cond_thr", torch.full((n_labels,), 0.5))     # per-label thresholds, tuned on val after training

    # ------------------------------------------------------------------ encoder side
    def encode(self, images, view_mask, return_attn=False, labels=None):
        e = self.encoder(images, view_mask, return_attn)
        mem, pad = e["memory"], e["pad"]
        cls_logits = self.cls_head(e["feat"]) if self.aux_head else None
        if self.cond_token:
            p = torch.sigmoid(cls_logits.float())
            if self.cond_hard:
                p = (p >= self.cond_thr).float()
                if self.training and labels is not None and self.cond_gt_prob > 0:
                    use_gt = torch.rand(p.shape[0], 1, device=p.device) < self.cond_gt_prob
                    p = torch.where(use_gt, labels.float(), p)
            c = self.cond_proj(p.to(mem.dtype))[:, None]
            mem = torch.cat([c, mem], 1)
            pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
        return {"memory": mem, "mem_pad": pad, "cls_logits": cls_logits, "feat": e["feat"], "attns": e["attns"]}

    def embed(self, images, view_mask):
        return self.encoder(images, view_mask)["feat"]

    # ------------------------------------------------------------------ teacher forcing
    def forward(self, images, view_mask, tokens, labels=None):
        enc = self.encode(images, view_mask, labels=labels)
        logits, _ = self.decoder(tokens[:, :-1], enc["memory"], enc["mem_pad"])
        return {"logits": logits, "cls_logits": enc["cls_logits"]}

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def next_logprobs(self, enc, prefix):
        logits, _ = self.decoder(prefix, enc["memory"], enc["mem_pad"])
        return F.log_softmax(logits[:, -1].float(), dim=-1)

    # ------------------------------------------------------------------ explainability
    @torch.no_grad()
    def attention_maps(self, images, view_mask, tokens, last_layers: int = 2):
        """Cross-attention of each generated token over the image grid.

        images (1,V,1,H,W); tokens (1,T) starting with <bos>. Returns (T,V,g,g) averaged over heads and the
        last `last_layers` decoder layers (deepest layers are the most semantically specific).
        """
        enc = self.encode(images, view_mask)
        _, attns = self.decoder(tokens, enc["memory"], enc["mem_pad"], return_attn=True)
        a = torch.stack([w[0].float().mean(0) for w in attns[-last_layers:]]).mean(0)   # (T, S)
        V, g = images.shape[1], self.encoder.grid
        a = a[:, -V * g * g:].reshape(-1, V, g, g)                                       # drop cond/CLS columns
        return a * view_mask[0][None, :, None, None]
