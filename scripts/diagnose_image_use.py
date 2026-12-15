"""Does the model use the image? Compare validation/test NLL with the real image vs. an image of another study.
If NLL(real) ~= NLL(shuffled), the decoder ignores the image (pure language model).
    python -m scripts.diagnose_image_use --run runs/vit_mae --data_dir ../data [--split val]
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checkpoint import load_checkpoint  # noqa: E402
from src.data import PAD, Artifacts, make_loaders  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(Path(a.run) / "best.pt", dev)
    art = Artifacts(a.data_dir)
    _, val, test = make_loaders(art, 32, 4)
    loader = val if a.split == "val" else test
    torch.manual_seed(0)
    tot = {"real": 0.0, "shuffled": 0.0, "blank": 0.0}
    n = 0
    for b in loader:
        im, vm, tok = b["images"].to(dev), b["view_mask"].to(dev), b["tokens"].to(dev)
        perm = torch.randperm(im.shape[0], device=dev)
        for name, (i2, v2) in {"real": (im, vm), "shuffled": (im[perm], vm[perm]), "blank": (torch.zeros_like(im), vm)}.items():
            lg = model(i2, v2, tok)["logits"].float()
            tot[name] += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tok[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum").item()
        n += (tok[:, 1:] != PAD).sum().item()
    print(f"{a.run} [{a.split}] per-token NLL:", {k: round(v / n, 4) for k, v in tot.items()})
    print("gap shuffled-real:", round((tot["shuffled"] - tot["real"]) / n, 4), "(about 0 = image ignored)")


if __name__ == "__main__":
    main()
