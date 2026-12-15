"""Self-contained checkpoints: weights + config + vocabulary + normalisation stats, so the demo and the
evaluation script never need the data artifacts to rebuild a model."""
from __future__ import annotations

import torch

from .data import Artifacts
from .models import build_model


def save_checkpoint(path, model, cfg: dict, art: Artifacts, **extra) -> None:
    torch.save({
        "model": model.state_dict(), "kind": model.kind, "cfg": cfg,
        "vocab": art.vocab, "label_names": art.label_names, "seq_len": art.seq_len,
        "norm": {"mean": art.mean, "std": art.std, "store": art.store, "crop": art.crop},
        **extra,
    }, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["kind"], ck["cfg"], len(ck["vocab"]), len(ck["label_names"]),
                        ck["norm"]["crop"], ck["seq_len"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
