"""Collect results_<split>.json of several runs into one Markdown/CSV table for the report.
    python -m src.compare runs/baseline_random runs/cnn_lstm runs/vit_mae --out runs/results_table.md"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def collect(run_dirs, split="test"):
    rows = []
    for d in run_dirs:
        f = Path(d) / f"results_{split}.json"
        if not f.exists():
            print("missing", f)
            continue
        r = json.load(open(f))
        row = {"model": r["run"], **{k: v for k, v in r["language"].items()},
               "clin_P": r["clinical"]["micro_precision"], "clin_R": r["clinical"]["micro_recall"],
               "clin_F1(micro)": r["clinical"]["micro_f1"], "clin_F1(macro)": r["clinical"]["macro_f1"]}
        if "classification_t0.5" in r:
            row["AUROC"] = r["classification_t0.5"]["auroc_macro"]
            row["cls_F1(macro,tuned)"] = r["classification_val_tuned"]["macro_f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    df = collect(a.runs, a.split)
    shown = df.round(3).fillna("-")
    try:
        md = shown.to_markdown(index=False)
    except ImportError:                                   # tabulate not installed
        md = shown.to_string(index=False)
    print(md)
    if a.out:
        Path(a.out).write_text(md + "\n")
        df.round(4).to_csv(Path(a.out).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
