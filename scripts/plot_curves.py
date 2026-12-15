"""Training curves (val NLL, aux AUROC, val CIDEr) of several runs in one figure.
    python -m scripts.plot_curves --runs runs/vit_mae runs/vit_scratch runs/cnn_lstm --out curves.pdf
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for r in a.runs:
    h = pd.read_csv(Path(r) / "history.csv")
    name = Path(r).name
    ax[0].plot(h["epoch"], h["val_nll"], label=name)
    if "val_auroc" in h and h["val_auroc"].notna().any():
        ax[1].plot(h["epoch"], h["val_auroc"], label=name)
    ax[2].plot(h["epoch"], h["val_cider"], label=name)
for x, t in zip(ax, ["Validation NLL per word", "Validation AUROC (finding head)", "Validation CIDEr (greedy)"]):
    x.set_title(t, fontsize=10)
    x.set_xlabel("epoch")
    x.grid(alpha=0.3)
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(a.out)
