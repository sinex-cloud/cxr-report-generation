"""Training-free reference baselines scored on the SAME references/labeler as the trained models:
 - most_frequent : always output the most common train report
 - random        : a random train report
 - retrieval     : nearest-neighbour train report in an embedding space (cosine)
                   embeddings = downsampled pixels (default) or the pooled features of a trained run (--embed_run)

    python -m src.baselines --data_dir /content/work
    python -m src.baselines --data_dir /content/work --embed_run runs/vit_mae
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint
from .data import Artifacts, CXRDataset
from .evaluate import fit_labeler, references, score_texts
from .utils import get_device, load_config, save_json


@torch.no_grad()
def embeddings(art: Artifacts, split: str, model=None, device="cpu"):
    ds = CXRDataset(art, split, False)
    outs = []
    for b in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        im, vm = b["images"], b["view_mask"]
        if model is not None:
            e = model.embed(im.to(device), vm.to(device)).float().cpu()
        else:                                            # pixel embedding: 32x32 average-pooled, both views
            B, V = im.shape[:2]
            e = F.adaptive_avg_pool2d(im.flatten(0, 1), 32).view(B, -1)
        outs.append(F.normalize(e, dim=-1))
    return torch.cat(outs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--embed_run", default=None, help="run dir whose encoder provides retrieval embeddings")
    ap.add_argument("--labeler", default="learned")
    ap.add_argument("--runs_dir", default="runs")
    a = ap.parse_args(argv)
    cfg = load_config()
    art = Artifacts(a.data_dir or cfg["data"]["dir"])
    labeler = fit_labeler(art, a.labeler)
    train_reports = art.reports("train")
    rng = random.Random(cfg["seed"])
    n = len(art.split_idx(a.split))

    systems = {
        "baseline_most_frequent": [Counter(train_reports).most_common(1)[0][0]] * n,
        "baseline_random": [rng.choice(train_reports) for _ in range(n)],
    }
    device, model, tag = get_device(), None, "pixels"
    if a.embed_run:
        model, _ = load_checkpoint(Path(a.embed_run) / "best.pt", device)
        tag = Path(a.embed_run).name
    sim = embeddings(art, a.split, model, device) @ embeddings(art, "train", model, device).T
    nn_idx = sim.argmax(1).tolist()
    systems[f"baseline_retrieval_{tag}"] = [train_reports[j] for j in nn_idx]

    for name, hyps in systems.items():
        res, refs = score_texts(art, a.split, hyps, labeler, "full")
        res.update({"run": name, "split": a.split, "labeler": labeler.name, "reference": "full"})
        d = Path(a.runs_dir) / name
        d.mkdir(parents=True, exist_ok=True)
        save_json(res, d / f"results_{a.split}.json")
        pd.DataFrame({"reference": refs, "generated": hyps}).to_csv(d / f"predictions_{a.split}.csv", index=False)
        print(f"{name:34s}", res["language"], "| clinical micro-F1", res["clinical"]["micro_f1"])


if __name__ == "__main__":
    main()
