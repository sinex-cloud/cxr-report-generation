"""Draft report + cross-attention overlays for the example images (same code path as the demo).
    python -m scripts.make_attention_figs --ckpt runs/vit_mae/best.pt --out ../report/figs
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from src.checkpoint import load_checkpoint
from src.data import preprocess_pil
from src.decode import generate
from src.visualize import attention_figure, pretty

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--examples", default="app/examples")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, ck = load_checkpoint(a.ckpt, dev)
vocab, norm, cfg = ck["vocab"], ck["norm"], ck["cfg"]
punct = [i for i, w in enumerate(vocab) if w in (".", ",")]
for f in sorted(Path(a.examples).glob("*.png")):
    lat = Path(a.examples + "_lateral") / f.name
    views = [preprocess_pil(Image.open(f), norm), preprocess_pil(Image.open(lat), norm)]
    images = torch.stack(views)[None].to(dev)
    vm = torch.ones(1, 2, device=dev)
    ids = generate(model, images, vm, ck["seq_len"], cfg["decode"], punct)[0]
    print(f.stem, "|", pretty([vocab[i] for i in ids]))
    fig = attention_figure(model, images, vm, ids, vocab, norm)
    fig.savefig(Path(a.out) / f"attn_{f.stem}.pdf", bbox_inches="tight")
