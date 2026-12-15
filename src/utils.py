"""Small helpers shared by every script: seeding, config loading/overrides, logging."""
from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _parse_value(raw: str):
    """YAML-parse a CLI value; YAML 1.1 reads '1e-4' as a string, so retry as float."""
    v = yaml.safe_load(raw)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def load_config(path: str | os.PathLike | None = None, overrides: list[str] | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got: {item}")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(raw)
    return cfg


def save_yaml(obj: dict, path: str | os.PathLike) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def save_json(obj, path: str | os.PathLike) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Logger:
    """print() + append to a log file, with elapsed-time stamps."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.t0 = time.time()
        self.f = open(path, "a") if path else None

    def __call__(self, *args) -> None:
        msg = " ".join(str(a) for a in args)
        line = f"[{time.time() - self.t0:7.0f}s] {msg}"
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()


def deep_copy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
