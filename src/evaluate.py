"""Evaluate a trained run (beam-search generation + all metrics) on val or test.

    python -m src.evaluate --run runs/vit_mae --split test
Writes runs/<name>/results_<split>.json and predictions_<split>.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .checkpoint import load_checkpoint
from .data import Artifacts, CXRDataset
from .decode import generate
from .metrics import (classification_metrics, clinical_efficacy, make_labeler, text_metrics, tune_thresholds)
from .utils import get_device, save_json


def fit_labeler(art: Artifacts, kind: str):
    tr = art.split_idx("train")
    return make_labeler(kind, art.label_names, art.records.loc[tr, "report"].tolist(), art.labels[tr])


def references(art: Artifacts, split: str, ref: str = "full"):
    """'full' = whole cleaned report (what notebook 01's baselines used); 'truncated' = first 60 words."""
    idx = art.split_idx(split)
    if ref == "truncated":
        return [art.decode(art.tokens[i]) for i in idx]
    return art.records.loc[idx, "report"].tolist()


@torch.no_grad()
def predict_split(model, art, split, dec_cfg, device, batch_size=64, num_workers=2, desc=""):
    """Returns generated texts, aux-head probabilities (or None), and dataset row indices."""
    loader = DataLoader(CXRDataset(art, split, False), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    punct = [i for i, w in enumerate(art.vocab) if w in (".", ",")]
    texts, probs, rows = [], [], []
    for b in tqdm(loader, desc=desc or f"generate {split}", leave=False):
        im, vm = b["images"].to(device), b["view_mask"].to(device)
        if dec_cfg is not None:
            texts += [art.decode(g) for g in generate(model, im, vm, art.seq_len, dec_cfg, punct)]
        cl = model.encode(im, vm)["cls_logits"]
        if cl is not None:
            probs.append(torch.sigmoid(cl.float()).cpu().numpy())
        rows += b["row"].tolist()
    return texts, (np.concatenate(probs) if probs else None), rows


def score_texts(art, split, hyps, labeler, ref="full"):
    refs = references(art, split, ref)
    idx = art.split_idx(split)
    out = {"language": text_metrics(refs, hyps)}
    out["clinical"] = clinical_efficacy(labeler, refs, hyps, art.label_names, art.labels[idx])
    out["avg_words_generated"] = float(np.mean([len(h.split()) for h in hyps]))
    out["avg_words_reference"] = float(np.mean([len(r.split()) for r in refs]))
    out["distinct_reports"] = len(set(hyps))
    return out, refs


def evaluate_run(run_dir, split="test", ckpt="best.pt", data_dir=None, beam=None, ref="full", labeler_kind=None):
    device = get_device()
    run_dir = Path(run_dir)
    model, ck = load_checkpoint(run_dir / ckpt, device)
    cfg = ck["cfg"]
    if data_dir:
        cfg["data"]["dir"] = data_dir
    art = Artifacts(cfg["data"]["dir"])
    dec_cfg = dict(cfg["decode"])
    if beam:
        dec_cfg["beam"] = beam
    labeler = fit_labeler(art, labeler_kind or cfg["eval"]["labeler"])

    hyps, probs, rows = predict_split(model, art, split, dec_cfg, device, num_workers=cfg["data"]["num_workers"])
    res, refs = score_texts(art, split, hyps, labeler, ref)
    res.update({"run": run_dir.name, "split": split, "epoch": ck.get("epoch"), "decode": dec_cfg, "reference": ref,
                "labeler": labeler.name})

    if probs is not None:                                         # auxiliary-head quality
        _, vprobs, vrows = predict_split(model, art, "val", None, device, num_workers=0, desc="aux head on val")
        th = tune_thresholds(vprobs, art.labels[vrows])
        y = art.labels[rows]
        res["classification_t0.5"] = classification_metrics(probs, y, art.label_names)
        res["classification_val_tuned"] = classification_metrics(probs, y, art.label_names, th)
        res["thresholds"] = dict(zip(art.label_names, th.round(2).tolist()))

    save_json(res, run_dir / f"results_{split}.json")
    yp = labeler.predict(hyps)
    pd.DataFrame({
        "uid": art.records.loc[rows, "uid"].values, "reference": refs, "generated": hyps,
        "expert_tags": ["; ".join(n for n, v in zip(art.label_names, art.labels[i]) if v > 0.5) for i in rows],
        "generated_tags": ["; ".join(n for n, v in zip(art.label_names, r) if v > 0.5) for r in yp],
    }).to_csv(run_dir / f"predictions_{split}.csv", index=False)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--ref", default="full", choices=["full", "truncated"])
    ap.add_argument("--labeler", default=None, choices=["learned", "rules"])
    a = ap.parse_args(argv)
    r = evaluate_run(a.run, a.split, a.ckpt, a.data_dir, a.beam, a.ref, a.labeler)
    print(json.dumps({k: r[k] for k in ("run", "split", "language", "clinical") if k in r}, indent=1))
    if "classification_t0.5" in r:
        print("aux head macro AUROC:", r["classification_t0.5"]["auroc_macro"])


if __name__ == "__main__":
    main()
