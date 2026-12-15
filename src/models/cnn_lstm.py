"""Baseline: ResNet-style CNN (trained from scratch) + LSTM decoder with soft (Bahdanau) attention,
in the spirit of "Show, Attend and Tell" (Xu et al., ICML 2015). Same interface as ViTReportModel."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class ResNetEncoder(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), blocks=(2, 2, 2, 2), in_ch=1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, widths[0], 7, 2, 3, bias=False), nn.BatchNorm2d(widths[0]),
                                  nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        layers, cin = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            for j in range(n):
                layers.append(ResBlock(cin, w, 2 if (j == 0 and i > 0) else 1))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.out_ch = widths[-1]

    def forward(self, x):
        return self.layers(self.stem(x))      # (B,C,g,g)


class SoftAttention(nn.Module):
    def __init__(self, mem_dim, hid, attn_dim):
        super().__init__()
        self.wm, self.wh, self.v = nn.Linear(mem_dim, attn_dim), nn.Linear(hid, attn_dim, bias=False), nn.Linear(attn_dim, 1)

    def forward(self, mem_proj, mem, h, pad):
        e = self.v(torch.tanh(mem_proj + self.wh(h)[:, None])).squeeze(-1)      # (B,S)
        e = e.masked_fill(pad, torch.finfo(e.dtype).min)
        a = e.softmax(-1)
        return (a[..., None] * mem).sum(1), a


class CNNLSTMModel(nn.Module):
    kind = "cnn_lstm"

    def __init__(self, vocab_size, n_labels, img_size, seq_len, cfg: dict, aux_head=False, pad_id=0):
        super().__init__()
        dim, E, H = cfg["dim"], cfg["embed_dim"], cfg["hidden"]
        self.cnn = ResNetEncoder(cfg["widths"], cfg["blocks"])
        self.proj = nn.Linear(self.cnn.out_ch, dim)
        self.view_embed = nn.Embedding(2, dim)
        self.emb = nn.Embedding(vocab_size, E, padding_idx=pad_id)
        self.attn = SoftAttention(dim, H, cfg["attn_dim"])
        self.mem_proj = nn.Linear(dim, cfg["attn_dim"])
        self.lstm = nn.LSTMCell(E + dim, H)
        self.init_h, self.init_c = nn.Linear(dim, H), nn.Linear(dim, H)
        self.f_beta = nn.Linear(H, dim)                                 # gating scalar of the context (SAT)
        self.deep = nn.Linear(H + dim, E)
        self.drop = nn.Dropout(cfg["dropout"])
        self.out = nn.Linear(E, vocab_size)
        self.aux_head = aux_head
        if aux_head:
            self.cls_head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(cfg["dropout"]), nn.Linear(dim, n_labels))
        self.dim, self.H = dim, H

    # ------------------------------------------------------------------ encoder side
    def encode(self, images, view_mask, return_attn=False):
        B, V = images.shape[:2]
        regs = []
        for v in range(V):
            f = self.cnn(images[:, v])                                  # (B,C,g,g)
            self.grid = f.shape[-1]
            regs.append(self.proj(f.flatten(2).transpose(1, 2)) + self.view_embed.weight[v])
        mem = torch.cat(regs, 1)                                        # (B,V*g*g,D)
        S = regs[0].shape[1]
        pad = torch.cat([(view_mask[:, v] < 0.5)[:, None].expand(B, S) for v in range(V)], 1)
        valid = (~pad).unsqueeze(-1).to(mem.dtype)
        feat = (mem * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        cls_logits = self.cls_head(feat) if self.aux_head else None
        return {"memory": mem, "mem_pad": pad, "cls_logits": cls_logits, "feat": feat,
                "mem_proj": self.mem_proj(mem)}

    def embed(self, images, view_mask):
        return self.encode(images, view_mask)["feat"]

    # ------------------------------------------------------------------ decoding loop
    def _run(self, enc, tokens, want_alpha=False):
        mem, pad, mp, feat = enc["memory"], enc["mem_pad"], enc["mem_proj"], enc["feat"]
        h, c = torch.tanh(self.init_h(feat)), torch.tanh(self.init_c(feat))
        emb = self.drop(self.emb(tokens))
        outs, alphas = [], []
        for t in range(tokens.shape[1]):
            ctx, a = self.attn(mp, mem, h, pad)
            ctx = torch.sigmoid(self.f_beta(h)) * ctx
            h, c = self.lstm(torch.cat([emb[:, t], ctx], -1), (h, c))
            z = torch.tanh(self.deep(torch.cat([self.drop(h), ctx], -1)))
            outs.append(self.out(self.drop(z)))
            if want_alpha:
                alphas.append(a)
        logits = torch.stack(outs, 1)
        return (logits, torch.stack(alphas, 1)) if want_alpha else logits

    def forward(self, images, view_mask, tokens, labels=None):
        enc = self.encode(images, view_mask)
        return {"logits": self._run(enc, tokens[:, :-1]), "cls_logits": enc["cls_logits"]}

    @torch.no_grad()
    def next_logprobs(self, enc, prefix):
        return F.log_softmax(self._run(enc, prefix)[:, -1].float(), dim=-1)

    @torch.no_grad()
    def attention_maps(self, images, view_mask, tokens, **_):
        enc = self.encode(images, view_mask)
        _, al = self._run(enc, tokens, want_alpha=True)                  # (1,T,S)
        V, g = images.shape[1], self.grid
        return (al[0].reshape(-1, V, g, g) * view_mask[0][None, :, None, None]).float()
