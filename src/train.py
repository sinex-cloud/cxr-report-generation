"""Train the core ViT report model or the CNN-LSTM baseline.

Examples
    python -m src.train --model cnn_lstm --name cnn_lstm
    python -m src.pretrain_mae --name mae
    python -m src.train --model vit --name vit_mae --init_encoder runs/mae/encoder.pt
    python -m src.train --model vit --name vit_scratch                      # ablation: no MAE
    python -m src.train --model vit --name vit_noaux --set model.aux_head=false
Loss:  L = L_text (cross-entropy) + lambda * L_cls (class-weighted BCE)
Training trick: token dropout (decoder input words randomly replaced by UNK) forces the decoder to look at the image.
Best checkpoint = highest greedy CIDEr on the validation set.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm

from .checkpoint import save_checkpoint
from .data import BOS, PAD, UNK, Artifacts, make_loaders, pos_weights
from .decode import generate
from .metrics import cider_d, classification_metrics, corpus_bleu_n, rouge_l, tune_thresholds
from .models import build_model
from .utils import Logger, count_params, get_device, load_config, save_yaml, seed_everything


def compute_loss(out, tokens, labels, tc, pos_w):
    logits = out["logits"].float()
    tgt = tokens[:, 1:]
    l_text = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=PAD)
    l_cls = torch.zeros((), device=l_text.device)
    if out["cls_logits"] is not None:
        cl = out["cls_logits"].float()
        l_cls = F.binary_cross_entropy_with_logits(cl, labels, pos_weight=pos_w)
        total = l_text + tc["lambda_cls"] * l_cls
    else:
        total = l_text
    return total, l_text.detach(), l_cls.detach()


def make_param_groups(model, lr, wd, enc_mult):
    decay, no_decay, enc_decay, enc_nodecay = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nd = p.ndim < 2 or n.split(".")[-1] in ("cls", "pos", "dec_pos", "mask_token") or n.endswith("tok.weight")
        is_enc = n.startswith("encoder.") or n.startswith("cnn.")
        (enc_nodecay if (is_enc and nd) else enc_decay if is_enc else no_decay if nd else decay).append(p)
    groups = [{"params": decay, "weight_decay": wd, "lr": lr}, {"params": no_decay, "weight_decay": 0.0, "lr": lr},
              {"params": enc_decay, "weight_decay": wd, "lr": lr * enc_mult},
              {"params": enc_nodecay, "weight_decay": 0.0, "lr": lr * enc_mult}]
    return [g for g in groups if g["params"]]


def cosine_with_warmup(total_steps, warmup_steps, min_ratio=0.01):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


@torch.no_grad()
def run_validation(model, loader, device, tc, pos_w, amp_ctx):
    model.eval()
    tot_t = tot_c = n = 0
    probs, ys = [], []
    for b in loader:
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        with amp_ctx():
            out = model(b["images"], b["view_mask"], b["tokens"])
        _, lt, lc = compute_loss(out, b["tokens"], b["labels"], tc, pos_w)
        k = b["tokens"].shape[0]
        tot_t += lt.item() * k
        tot_c += lc.item() * k
        n += k
        if out["cls_logits"] is not None:
            probs.append(torch.sigmoid(out["cls_logits"].float()).cpu().numpy())
            ys.append(b["labels"].cpu().numpy())
    res = {"val_nll": tot_t / n, "val_cls": tot_c / n}
    if probs:
        res["val_auroc"] = classification_metrics(np.concatenate(probs), np.concatenate(ys), [str(i) for i in range(ys[0].shape[1])])["auroc_macro"]
    return res


@torch.no_grad()
def quick_text_scores(model, loader, art, device, max_len, amp_ctx):
    """Greedy decode the whole val set; returns BLEU-4, ROUGE-L, CIDEr."""
    model.eval()
    punct = [i for i, w in enumerate(art.vocab) if w in (".", ",")]
    refs, hyps = [], []
    for b in loader:
        with amp_ctx():
            gen = generate(model, b["images"].to(device), b["view_mask"].to(device), max_len,
                           {"beam": 1, "no_repeat_ngram": 0}, punct)
        hyps += [art.decode(g) for g in gen]
        refs += [art.decode(t.tolist()) for t in b["tokens"]]
    return corpus_bleu_n(refs, hyps, 4), rouge_l(refs, hyps), cider_d(refs, hyps)


@torch.no_grad()
def tune_cond_thresholds(model, path, val_loader, device, amp_ctx, log):
    """Findings-guided model: set the per-label thresholds of the conditioning token on VAL, then re-save best.pt."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    probs, ys = [], []
    for b in val_loader:
        with amp_ctx():
            cl = model.encode(b["images"].to(device), b["view_mask"].to(device))["cls_logits"]
        probs.append(torch.sigmoid(cl.float()).cpu().numpy())
        ys.append(b["labels"].numpy())
    th = tune_thresholds(np.concatenate(probs), np.concatenate(ys))
    model.cond_thr.copy_(torch.tensor(th, dtype=torch.float32))
    ck["model"] = model.state_dict()
    torch.save(ck, path)
    log("conditioning thresholds tuned on val: " + " ".join(f"{t:.2f}" for t in th))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["vit", "cnn_lstm"], required=True)
    ap.add_argument("--name", required=True, help="run name -> runs/<name>/")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--init_encoder", default=None, help="MAE encoder weights (runs/mae/encoder.pt)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="config override, e.g. train.lr=1e-4")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, a.set)
    if a.data_dir:
        cfg["data"]["dir"] = a.data_dir
    tc = cfg["train"]
    run = Path(cfg["paths"]["runs"]) / a.name
    run.mkdir(parents=True, exist_ok=True)
    log = Logger(run / "log.txt")
    seed_everything(cfg["seed"])
    device = get_device()

    art = Artifacts(cfg["data"]["dir"])
    train_loader, val_loader, _ = make_loaders(art, cfg["data"]["batch_size"], cfg["data"]["num_workers"], cfg["seed"])
    model = build_model(a.model, cfg, art.vocab_size, art.n_labels, art.crop, art.seq_len).to(device)
    save_yaml(cfg, run / "config.yaml")
    log(f"run={a.name} model={a.model} device={device} params={count_params(model) / 1e6:.2f}M "
        f"train/val studies={len(train_loader.dataset)}/{len(val_loader.dataset)} vocab={art.vocab_size}")

    if a.init_encoder:
        sd = torch.load(a.init_encoder, map_location="cpu")
        missing, unexpected = model.encoder.load_state_dict(sd, strict=False)
        log(f"loaded MAE encoder from {a.init_encoder} (missing={len(missing)}, unexpected={len(unexpected)})")

    enc_mult = tc.get("encoder_lr_mult", 1.0)
    opt = torch.optim.AdamW(make_param_groups(model, tc["lr"], tc["weight_decay"], enc_mult), betas=(0.9, 0.98))
    steps_per_epoch = len(train_loader)
    sched = LambdaLR(opt, cosine_with_warmup(tc["epochs"] * steps_per_epoch, tc["warmup_epochs"] * steps_per_epoch))

    use_amp = bool(tc["amp"]) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    def amp_ctx():
        return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp)

    pos_w = pos_weights(art, tc["pos_weight_cap"]).to(device)
    start_epoch, best, bad, history = 0, -1.0, 0, []
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad, history = ck["epoch"] + 1, ck["best"], ck["bad"], ck["history"]
        log(f"resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, tc["epochs"]):
        model.train()
        t0 = time.time()
        run_t = run_c = 0.0
        for b in tqdm(train_loader, leave=False, desc=f"epoch {epoch + 1}"):
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            inp = b["tokens"]
            if tc.get("token_dropout", 0) > 0:
                drop = (torch.rand(inp.shape, device=device) < tc["token_dropout"]) & (inp > UNK)   # never BOS/EOS/PAD
                inp = torch.where(drop, torch.full_like(inp, UNK), inp)
            with amp_ctx():
                out = model(b["images"], b["view_mask"], inp, labels=b["labels"])
            loss, lt, lc = compute_loss(out, b["tokens"], b["labels"], tc, pos_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_t += lt.item()
            run_c += lc.item()

        rec = {"epoch": epoch + 1, "train_text": run_t / steps_per_epoch, "train_cls": run_c / steps_per_epoch,
               "lr": opt.param_groups[0]["lr"], **run_validation(model, val_loader, device, tc, pos_w, amp_ctx)}
        rec["val_bleu4"], rec["val_rougeL"], rec["val_cider"] = quick_text_scores(model, val_loader, art, device, art.seq_len, amp_ctx)
        history.append(rec)
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        log(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()) + f" | {time.time() - t0:.0f}s")

        if rec["val_cider"] > best + 1e-4:
            best, bad = rec["val_cider"], 0
            save_checkpoint(run / "best.pt", model, cfg, art, epoch=epoch + 1, val_cider=best)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad": bad, "history": history},
                   run / "last.pt")
        if bad >= tc["patience"]:
            log(f"early stopping (no val CIDEr improvement for {bad} epochs)")
            break
    if getattr(model, "cond_hard", False):
        tune_cond_thresholds(model, run / "best.pt", val_loader, device, amp_ctx, log)
    log(f"done. best val CIDEr = {best:.4f}  -> {run / 'best.pt'}")
    return best


if __name__ == "__main__":
    main()
