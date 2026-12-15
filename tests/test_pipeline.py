"""End-to-end smoke tests on SYNTHETIC data (CPU, ~1 min):  pytest -q
They check shapes, masking, decoding constraints, metric sanity and -- most importantly -- that the full
train -> evaluate loop actually LEARNS (loss drops, generated reports match the templates)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_synthetic_data import make  # noqa: E402
from src import metrics  # noqa: E402
from src.data import Artifacts, CXRDataset, make_loaders  # noqa: E402
from src.decode import beam_search  # noqa: E402
from src.models import build_model  # noqa: E402
from src.models.mae import MAE  # noqa: E402
from src.utils import load_config  # noqa: E402

TINY = ["vit.dim=64", "vit.depth=2", "vit.heads=4", "decoder.depth=2", "decoder.heads=4", "vit.dropout=0.0",
        "decoder.dropout=0.0", "data.num_workers=0", "data.batch_size=16",
        "cnn_lstm.widths=[8,16,16,32]", "cnn_lstm.blocks=[1,1,1,1]", "cnn_lstm.dim=32", "cnn_lstm.embed_dim=32",
        "cnn_lstm.hidden=64", "cnn_lstm.attn_dim=32", "cnn_lstm.dropout=0.0",
        "mae.decoder_dim=32", "mae.decoder_depth=1", "mae.decoder_heads=2", "mae.batch_size=16"]


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return make(tmp_path_factory.mktemp("synth"), n=240)


@pytest.fixture(scope="module")
def art(synth):
    return Artifacts(synth)


def cfg_for(synth, tmp_path, extra=()):
    return load_config(None, TINY + [f"data.dir={synth}", f"paths.runs={tmp_path}"] + list(extra))


def test_data_interface(art):
    ds = CXRDataset(art, "train", True)
    b = next(iter(make_loaders(art, 8, 0)[0]))
    assert b["images"].shape == (8, 2, 1, art.crop, art.crop)
    assert b["view_mask"].shape == (8, 2) and b["tokens"].shape == (8, art.seq_len)
    assert b["labels"].shape == (8, art.n_labels)
    assert len(ds) == len(art.split_idx("train"))
    # missing views are zeros and masked
    miss = (b["view_mask"] == 0)
    assert torch.all(b["images"][miss].abs() == 0)


@pytest.mark.parametrize("kind", ["vit", "cnn_lstm"])
def test_forward_backward_and_missing_view(art, synth, tmp_path, kind):
    cfg = cfg_for(synth, tmp_path)
    m = build_model(kind, cfg, art.vocab_size, art.n_labels, art.crop, art.seq_len)
    b = next(iter(make_loaders(art, 8, 0)[0]))
    b["view_mask"][0, 1] = 0.0                                           # force one study to be frontal-only
    out = m(b["images"], b["view_mask"], b["tokens"])
    assert out["logits"].shape == (8, art.seq_len - 1, art.vocab_size)
    out["logits"].sum().backward()
    # a masked view must not influence the output of that study
    m.eval()
    x2 = b["images"].clone(); x2[0, 1] = torch.randn_like(x2[0, 1])
    with torch.no_grad():
        a = m(b["images"], b["view_mask"], b["tokens"])["logits"][0]
        c = m(x2, b["view_mask"], b["tokens"])["logits"][0]
    assert torch.allclose(a, c, atol=1e-4)


def test_causality_of_decoder(art, synth, tmp_path):
    m = build_model("vit", cfg_for(synth, tmp_path), art.vocab_size, art.n_labels, art.crop, art.seq_len).eval()
    b = next(iter(make_loaders(art, 4, 0)[0]))
    t2 = b["tokens"].clone(); t2[:, 6:] = 5                               # change the future only
    with torch.no_grad():
        l1 = m(b["images"], b["view_mask"], b["tokens"])["logits"]
        l2 = m(b["images"], b["view_mask"], t2)["logits"]
    assert torch.allclose(l1[:, :5], l2[:, :5], atol=1e-5)


def test_mae_step(art, synth, tmp_path):
    from src.models.vit import ViTEncoder
    cfg = cfg_for(synth, tmp_path)
    enc = ViTEncoder(art.crop, 16, 1, 64, 2, 4, 4.0, 0.0)
    mae = MAE(enc, 32, 1, 2, 0.75)
    x = torch.randn(4, 1, art.crop, art.crop)
    loss, pred, mask, _ = mae(x, torch.tensor([0, 1, 0, 1]))
    loss.backward()
    assert loss.item() > 0 and mask.sum(1).tolist() == [12.0] * 4        # 16 patches, 75 % masked
    assert torch.allclose(mae.unpatchify(mae.patchify(x)), x)


def test_beam_search_constraints(art, synth, tmp_path):
    m = build_model("vit", cfg_for(synth, tmp_path), art.vocab_size, art.n_labels, art.crop, art.seq_len).eval()
    b = next(iter(make_loaders(art, 4, 0)[1]))
    for beam in (1, 3):
        outs = beam_search(m, b["images"][:4], b["view_mask"][:4], art.seq_len, beam=beam, no_repeat_ngram=2)
        for o in outs:
            assert len(o) <= art.seq_len - 1 and all(t > 3 for t in o)
            bigrams = list(zip(o, o[1:]))
            assert len(bigrams) == len(set(bigrams))                      # n-gram blocking works


def test_text_metrics():
    refs = ["the heart is normal in size .", "no acute disease .", "there is a small effusion ."]
    assert metrics.text_metrics(refs, refs)["BLEU-4"] == pytest.approx(1.0)
    assert metrics.rouge_l(refs, refs) == pytest.approx(1.0)
    bad = ["xx yy zz", "aa bb", "cc dd ee"]
    assert metrics.text_metrics(refs, bad)["BLEU-1"] == 0.0
    assert metrics.cider_d(refs, refs) > metrics.cider_d(refs, bad)


def test_rule_labeler_negation():
    lab = metrics.RuleLabeler(["normal", "cardiomegaly", "pleural effusion", "opacity"])
    y = lab.predict(["the heart is enlarged . there is a small pleural effusion .",
                     "no pleural effusion . the heart size is normal . the lungs are clear .",
                     "no focal consolidation , pleural effusion , or pneumothorax ."])
    assert y[0].tolist() == [0, 1, 1, 0]
    assert y[1].tolist() == [1, 0, 0, 0]
    assert y[2][0] == 1 and y[2][1:].sum() == 0


def test_f1_helpers():
    y = np.array([[1, 0], [1, 1], [0, 1]])
    r = metrics.prf(y, y)
    assert r["micro_f1"] == 1.0 and r["macro_f1"] == 1.0


@pytest.mark.parametrize("kind,extra", [("vit", []), ("cnn_lstm", [])])
def test_train_evaluate_learns(art, synth, tmp_path, kind, extra):
    """The real test: on a learnable toy task the pipeline must reduce loss and generate sensible reports."""
    from src import train, evaluate
    epochs = 14 if kind == "vit" else 10
    cfg_over = ["train.epochs=%d" % epochs, "train.warmup_epochs=1", "train.lr=2e-3",
                "train.patience=99", "train.amp=false", "decode.beam=2", "eval.labeler=rules"]
    args = ["--model", kind, "--name", kind, "--data_dir", str(synth)] + sum([["--set", s] for s in TINY + cfg_over + [f"paths.runs={tmp_path}"]], [])
    best = train.main(args)
    import pandas as pd
    h = pd.read_csv(tmp_path / kind / "history.csv")
    assert h["val_nll"].iloc[-1] < h["val_nll"].iloc[0] * 0.6, "validation NLL did not drop"
    res = evaluate.evaluate_run(tmp_path / kind, "test", data_dir=str(synth))
    assert res["language"]["BLEU-1"] > 0.4, res["language"]      # chance level on this toy task is far lower; margin covers CPU/GPU numerics
    assert (tmp_path / kind / "predictions_test.csv").exists()


def test_findings_guided_token(art, synth, tmp_path):
    """Guided mode: true labels may replace the prediction while training, never at inference."""
    cfg = cfg_for(synth, tmp_path, ["model.cond_hard=true", "model.cond_gt_prob=1.0"])
    model = build_model("vit", cfg, art.vocab_size, art.n_labels, art.crop, art.seq_len)
    assert "cond_thr" in dict(model.named_buffers())
    b = next(iter(make_loaders(art, 8, 0, 0)[0]))
    labels_a, labels_b = b["labels"], 1 - b["labels"]
    model.train()
    ma = model.encode(b["images"], b["view_mask"], labels=labels_a)["memory"][:, 0]
    mb = model.encode(b["images"], b["view_mask"], labels=labels_b)["memory"][:, 0]
    assert not torch.allclose(ma, mb), "training must use the true labels"
    model.eval()
    ea = model.encode(b["images"], b["view_mask"], labels=labels_a)["memory"][:, 0]
    eb = model.encode(b["images"], b["view_mask"], labels=labels_b)["memory"][:, 0]
    assert torch.allclose(ea, eb), "inference must ignore the true labels"
