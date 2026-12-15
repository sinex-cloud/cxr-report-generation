"""Interpretability figures: per-sentence cross-attention overlays (decoder -> image)."""
from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import BOS

VIEW_NAMES = ["frontal", "lateral"]


def denorm(x: torch.Tensor, norm: dict) -> np.ndarray:
    return (x[0].float().cpu() * norm["std"] + norm["mean"]).clamp(0, 1).numpy()


def _heat(h: torch.Tensor, size: int) -> np.ndarray:
    h = F.interpolate(h[None, None].float().cpu(), size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    return h.numpy()


def _overlay(ax, img, heat, title=None, alpha=0.45):
    ax.imshow(img, cmap="gray")
    ax.imshow(heat, cmap="jet", alpha=alpha)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=7, loc="left")


def pretty(words: list[str]) -> str:
    """['no', 'acute', '.', 'heart', ...] -> 'No acute. Heart ...' (display only)."""
    s = " ".join(words).replace(" .", ".").replace(" ,", ",")
    out, cap = [], True
    for ch in s:
        out.append(ch.upper() if cap and ch.isalpha() else ch)
        if ch.isalpha():
            cap = False
        elif ch == ".":
            cap = True
    return "".join(out)


def sentence_groups(words: list[str]) -> list[list[int]]:
    groups, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if w == ".":
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


@torch.no_grad()
def attention_figure(model, images, view_mask, gen_ids, vocab, norm, max_sentences=3):
    """images (1,V,1,H,W) on the model's device; gen_ids = generated token ids (no <bos>/<eos>).

    Row 0 = attention averaged over the whole report, then one row per sentence.
    Works for ViTReportModel (cross-attention) and CNNLSTMModel (soft attention).
    """
    if not gen_ids:
        return None
    dev = images.device
    toks = torch.tensor([[BOS] + list(gen_ids)], device=dev)
    maps = model.attention_maps(images, view_mask, toks)[: len(gen_ids)]       # position t -> word t
    words = [vocab[i] for i in gen_ids]
    keep = [i for i, w in enumerate(words) if w not in (".", ",")]
    rows = [("whole report", keep)] + [(pretty([words[i] for i in g]), [i for i in g if i in keep])
                                       for g in sentence_groups(words)[:max_sentences]]
    views = [v for v in range(images.shape[1]) if view_mask[0, v] > 0.5]
    crop = images.shape[-1]
    fig, axes = plt.subplots(len(rows), len(views), figsize=(3.2 * len(views), 3.0 * len(rows)), squeeze=False)
    for r, (title, idx) in enumerate(rows):
        if not idx:
            idx = keep or list(range(len(words)))
        for c, v in enumerate(views):
            heat = _heat(maps[idx, v].mean(0), crop)
            _overlay(axes[r, c], denorm(images[0, v], norm), heat,
                     title=(title[:70] + ("..." if len(title) > 70 else "")) if c == 0 else None)
            if r == 0:
                axes[r, c].set_xlabel(VIEW_NAMES[v])
    plt.tight_layout()
    return fig


def fig_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
