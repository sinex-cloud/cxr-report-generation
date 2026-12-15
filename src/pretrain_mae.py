"""Self-supervised masked-autoencoder pre-training of the ViT encoder on the TRAIN images only (no labels,
no reports, no external weights).   python -m src.pretrain_mae --name mae"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm

from .data import Artifacts, SingleViewDataset
from .models.mae import MAE
from .models.vit import ViTEncoder
from .train import cosine_with_warmup
from .utils import Logger, count_params, get_device, load_config, save_yaml, seed_everything, seed_worker


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mae")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.data_dir:
        cfg["data"]["dir"] = a.data_dir
    mc, vc = cfg["mae"], cfg["vit"]
    run = Path(cfg["paths"]["runs"]) / a.name
    run.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, run / "config.yaml")
    log = Logger(run / "log.txt")
    seed_everything(cfg["seed"])
    device = get_device()

    art = Artifacts(cfg["data"]["dir"])
    ds = SingleViewDataset(art, "train")
    loader = DataLoader(ds, batch_size=mc["batch_size"], shuffle=True, drop_last=True, num_workers=cfg["data"]["num_workers"],
                        worker_init_fn=seed_worker, pin_memory=device.type == "cuda")
    enc = ViTEncoder(art.crop, vc["patch"], 1, vc["dim"], vc["depth"], vc["heads"], vc["mlp_ratio"], vc["dropout"])
    mae = MAE(enc, mc["decoder_dim"], mc["decoder_depth"], mc["decoder_heads"], mc["mask_ratio"]).to(device)
    log(f"MAE pre-training on {len(ds)} unlabeled train images | params={count_params(mae) / 1e6:.1f}M | device={device}")

    opt = torch.optim.AdamW(mae.parameters(), lr=mc["lr"], weight_decay=mc["weight_decay"], betas=(0.9, 0.95))
    spe = len(loader)
    sched = LambdaLR(opt, cosine_with_warmup(mc["epochs"] * spe, mc["warmup_epochs"] * spe))
    use_amp = device.type == "cuda"
    dt = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dt == torch.float16)

    hist = []
    for ep in range(mc["epochs"]):
        mae.train()
        tot = 0.0
        for x, v in tqdm(loader, leave=False, desc=f"mae epoch {ep + 1}"):
            x, v = x.to(device), v.to(device)
            with torch.autocast(device.type, dtype=dt, enabled=use_amp):
                loss, *_ = mae(x, v)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mae.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        hist.append({"epoch": ep + 1, "mae_loss": tot / spe})
        log(f"epoch {ep + 1}/{mc['epochs']} masked-patch MSE = {tot / spe:.4f}")
        pd.DataFrame(hist).to_csv(run / "history.csv", index=False)
        if True:  # saved every epoch (Colab stop used to lose the encoder)
            torch.save(enc.state_dict(), run / "encoder.pt")           # only the encoder is kept for fine-tuning

    # qualitative check: original | masked input | reconstruction
    mae.eval()
    x, v = next(iter(loader))
    with torch.no_grad():
        o, m, r = mae.reconstruct(x[:4].to(device), v[:4].to(device))
    fig, ax = plt.subplots(3, 4, figsize=(8, 6))
    for j in range(4):
        for i, im in enumerate((o, m, r)):
            ax[i, j].imshow(im[j, 0].float().cpu(), cmap="gray"); ax[i, j].axis("off")
    for i, t in enumerate(["original", "masked (75%)", "reconstruction"]):
        ax[i, 0].set_title(t, fontsize=8, loc="left")
    plt.tight_layout(); plt.savefig(run / "mae_reconstructions.png", dpi=120); plt.close()
    log(f"saved {run / 'encoder.pt'} and reconstruction figure")


if __name__ == "__main__":
    main()
