"""Data layer: loads the artifacts written by notebook 01 (Deliverable 2) and exposes the exact
PyTorch Dataset / DataLoader interface validated in that notebook:

    images (2, 1, crop, crop) | view_mask (2,) | tokens (SEQ_LEN,) | length | labels (K,) | row

Artifacts expected in `data.dir`:
    images_<store>.npy  view_mask.npy  tokens.npy  lengths.npy  labels.npy
    records.csv         vocab_and_labels.json       config.json
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from .utils import seed_worker

PAD, BOS, EOS, UNK = 0, 1, 2, 3


class Artifacts:
    """Everything produced by the data-preparation notebook, loaded once."""

    def __init__(self, root: str | Path):
        root = Path(root)
        files = sorted(glob.glob(str(root / "images_*.npy")))
        if not files:
            raise FileNotFoundError(
                f"No images_*.npy in {root}. Run notebook 01 first (or scripts/make_synthetic_data.py "
                "for a dry run), then set data.dir in configs/config.yaml."
            )
        self.root = root
        self.images = np.load(files[0], mmap_mode="r")          # (N, 2, store, store) uint8
        self.view_mask = np.load(root / "view_mask.npy")        # (N, 2) bool
        self.tokens = np.load(root / "tokens.npy")              # (N, SEQ_LEN) int64
        self.lengths = np.load(root / "lengths.npy")            # (N,)
        self.labels = np.load(root / "labels.npy")              # (N, K) float32
        self.records = pd.read_csv(root / "records.csv")        # uid, split, report, normal, ...
        vl = json.load(open(root / "vocab_and_labels.json"))
        self.vocab: list[str] = vl["vocab"]
        self.label_names: list[str] = vl["label_names"]
        self.prep_cfg: dict = json.load(open(root / "config.json"))
        self.mean = float(self.prep_cfg["MEAN"])
        self.std = float(self.prep_cfg["STD"])
        self.crop = int(self.prep_cfg["IMG_CROP"])
        self.store = int(self.prep_cfg["IMG_STORE"])
        self.seq_len = int(self.tokens.shape[1])
        n = len(self.records)
        assert self.images.shape[0] == n == self.tokens.shape[0] == self.labels.shape[0], "artifact length mismatch"

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def n_labels(self) -> int:
        return len(self.label_names)

    def split_idx(self, split: str) -> np.ndarray:
        return np.where(self.records["split"].values == split)[0]

    def reports(self, split: str) -> list[str]:
        return self.records.loc[self.records["split"] == split, "report"].tolist()

    def decode(self, ids) -> str:
        return " ".join(self.vocab[int(i)] for i in ids if int(i) not in (PAD, BOS, EOS))


def make_transforms(crop: int):
    """Same mild, medically-safe augmentation as notebook 01 (no horizontal flips: laterality matters)."""
    train_tf = v2.Compose([
        v2.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        v2.RandomCrop(crop),
    ])
    eval_tf = v2.CenterCrop(crop)
    return train_tf, eval_tf


class CXRDataset(Dataset):
    """One item = one study (both views, report tokens, finding labels)."""

    def __init__(self, art: Artifacts, split: str, train: bool):
        self.art = art
        self.idx = art.split_idx(split)
        self.train = train
        self.train_tf, self.eval_tf = make_transforms(art.crop)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int) -> dict:
        a, i = self.art, int(self.idx[k])
        tf = self.train_tf if self.train else self.eval_tf
        views = []
        for v in range(2):
            if a.view_mask[i, v]:
                x = torch.from_numpy(np.array(a.images[i, v])).unsqueeze(0)       # uint8 (1,S,S)
                x = (tf(x).float() / 255.0 - a.mean) / a.std
            else:
                x = torch.zeros(1, a.crop, a.crop)
            views.append(x)
        return {
            "images": torch.stack(views),
            "view_mask": torch.from_numpy(a.view_mask[i].astype(np.float32)),
            "tokens": torch.from_numpy(a.tokens[i]),
            "length": int(a.lengths[i]),
            "labels": torch.from_numpy(a.labels[i]),
            "row": i,
        }


class SingleViewDataset(Dataset):
    """Unlabeled single-view images (train split only) for masked-autoencoder pre-training."""

    def __init__(self, art: Artifacts, split: str = "train"):
        self.art = art
        self.items = [(int(i), v) for i in art.split_idx(split) for v in range(2) if art.view_mask[i, v]]
        self.train_tf, _ = make_transforms(art.crop)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        i, v = self.items[k]
        a = self.art
        x = torch.from_numpy(np.array(a.images[i, v])).unsqueeze(0)
        x = (self.train_tf(x).float() / 255.0 - a.mean) / a.std
        return x, v


def make_loaders(art: Artifacts, batch_size: int = 32, num_workers: int = 2, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=num_workers, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available(),
              persistent_workers=num_workers > 0)
    train = DataLoader(CXRDataset(art, "train", True), batch_size=batch_size, shuffle=True,
                       generator=g, drop_last=True, **kw)
    val = DataLoader(CXRDataset(art, "val", False), batch_size=batch_size * 2, shuffle=False, **kw)
    test = DataLoader(CXRDataset(art, "test", False), batch_size=batch_size * 2, shuffle=False, **kw)
    return train, val, test


def pos_weights(art: Artifacts, cap: float = 10.0) -> torch.Tensor:
    """Class weights for the multi-label BCE: (1-p)/p from the TRAIN split, capped."""
    y = art.labels[art.split_idx("train")]
    p = np.clip(y.mean(0), 1e-3, 1 - 1e-3)
    return torch.tensor(np.minimum((1 - p) / p, cap), dtype=torch.float32)


def preprocess_pil(img, art_or_norm: dict, store: int | None = None) -> torch.Tensor:
    """Used by the demo: PIL image -> normalised (1, crop, crop) tensor, identical to the eval pipeline.

    art_or_norm: dict(mean=..., std=..., store=..., crop=...)
    """
    from PIL import Image

    n = art_or_norm
    im = img.convert("L").resize((n["store"], n["store"]), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).unsqueeze(0)
    x = v2.CenterCrop(n["crop"])(x)
    return (x.float() / 255.0 - n["mean"]) / n["std"]
