"""Create a tiny SYNTHETIC dataset in exactly the format notebook 01 writes (images_*.npy, tokens.npy, ...).
Purpose: dry-run / unit-test the whole pipeline in seconds (no download, no GPU). Images are noise plus
bright blobs whose position encodes the findings, and reports are templated from the findings, so a working
model must be able to learn the image->text mapping. NOT real data; never report results from it.

    python scripts/make_synthetic_data.py --out /tmp/synth
    python -m src.train --model vit --name smoke --data_dir /tmp/synth --set vit.dim=64 ...   (see tests/)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["normal", "cardiomegaly", "opacity", "effusion", "nodule", "spine"]
SENT = {
    "cardiomegaly": "the heart is enlarged .",
    "opacity": "there is a left lower lobe opacity .",
    "effusion": "there is a small pleural effusion .",
    "nodule": "a small nodule is seen in the right upper lung .",
    "spine": "there are degenerative changes of the thoracic spine .",
}
NORMAL = "the heart is normal in size . the lungs are clear . no acute cardiopulmonary abnormality ."
BLOB = {"cardiomegaly": (0.5, 0.5, 0.22), "opacity": (0.7, 0.3, 0.14), "effusion": (0.85, 0.5, 0.12),
        "nodule": (0.25, 0.7, 0.08), "spine": (0.5, 0.5, 0.05)}
PAD, BOS, EOS, UNK = 0, 1, 2, 3


def make(out, n=240, store=72, crop=64, max_tokens=24, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    Y = np.zeros((n, len(LABELS)), np.float32)
    reports = []
    for i in range(n):
        k = rng.choice(len(LABELS) - 1, size=rng.integers(0, 3), replace=False) + 1 if rng.random() > 0.35 else []
        Y[i, k] = 1
        Y[i, 0] = float(len(k) == 0)
        reports.append(NORMAL if len(k) == 0 else " ".join(SENT[LABELS[j]] for j in sorted(k)))
    yy, xx = np.mgrid[0:store, 0:store] / store
    IMG = np.zeros((n, 2, store, store), np.uint8)
    HAS = np.ones((n, 2), bool)
    HAS[rng.random(n) < 0.1, 1] = False
    for i in range(n):
        for v in range(2):
            if not HAS[i, v]:
                continue
            im = rng.normal(90, 12, (store, store))
            for j, name in enumerate(LABELS):
                if name != "normal" and Y[i, j]:
                    cx, cy, r = BLOB[name]
                    cx = cx if v == 0 else 1 - cx          # different geometry on the lateral view
                    im += 90 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2)))
            IMG[i, v] = np.clip(im, 0, 255).astype(np.uint8)
    split = np.array(["train"] * n, dtype=object)
    perm = rng.permutation(n)
    split[perm[: int(0.2 * n)]] = "test"
    split[perm[int(0.2 * n): int(0.3 * n)]] = "val"
    cnt = Counter(w for r, s in zip(reports, split) if s == "train" for w in r.split())
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(cnt, key=lambda w: (-cnt[w], w))
    w2i = {w: i for i, w in enumerate(vocab)}
    seq = max_tokens + 2
    TOK = np.zeros((n, seq), np.int64); LEN = np.zeros(n, np.int64)
    for i, r in enumerate(reports):
        ids = [BOS] + [w2i.get(w, UNK) for w in r.split()[:max_tokens]] + [EOS]
        TOK[i, :len(ids)] = ids; LEN[i] = len(ids)
    tr = split == "train"
    pix = IMG[tr][:, 0].astype(np.float64) / 255
    cfg = dict(SEED=42, HF_DATASET="synthetic", IMG_STORE=store, IMG_CROP=crop, MIN_WORD_FREQ=1, MAX_TOKENS=max_tokens,
               N_FINDINGS=len(LABELS) - 1, SPLIT=dict(train=0.7, val=0.1, test=0.2), MEAN=float(pix.mean()), STD=float(pix.std()))
    np.save(out / f"images_{store}.npy", IMG); np.save(out / "view_mask.npy", HAS)
    np.save(out / "tokens.npy", TOK); np.save(out / "lengths.npy", LEN); np.save(out / "labels.npy", Y)
    pd.DataFrame({"uid": np.arange(n), "split": split, "report": reports, "normal": Y[:, 0] > 0,
                  "n_words": [len(r.split()) for r in reports]}).to_csv(out / "records.csv", index=False)
    json.dump({"vocab": vocab, "label_names": LABELS}, open(out / "vocab_and_labels.json", "w"))
    json.dump(cfg, open(out / "config.json", "w"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/synth")
    ap.add_argument("--n", type=int, default=240)
    a = ap.parse_args()
    print("wrote", make(a.out, a.n))
