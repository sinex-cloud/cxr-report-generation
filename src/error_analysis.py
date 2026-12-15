"""Honest error analysis of generated reports (feeds the 'limitations' section of the report).

    python -m src.error_analysis --run runs/vit_mae --split test
Reports: how generic/repetitive the output is, hallucinated vs. missed findings overall and per tag
(rare-class performance), and the worst cases. Writes error_analysis_<split>.json + worst_cases_<split>.csv.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from .data import Artifacts
from .utils import load_config, save_json


def _tags(s: str) -> set[str]:
    return {t for t in str(s).split("; ") if t}


def analyze(run_dir, split="test", data_dir=None):
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / f"predictions_{split}.csv").fillna("")
    art = Artifacts(data_dir or load_config()["data"]["dir"])
    train_reports = art.reports("train")
    top5 = [r for r, _ in Counter(train_reports).most_common(5)]
    exp = df["expert_tags"].map(_tags)
    gen = df["generated_tags"].map(_tags)
    prev = dict(zip(art.label_names, art.labels[art.split_idx("train")].mean(0).round(3)))

    out = {
        "n_reports": len(df),
        "distinct_generated_share": round(df["generated"].nunique() / len(df), 3),
        "share_equal_to_top5_train_reports": round(df["generated"].isin(top5).mean(), 3),
        "share_empty": round((df["generated"].str.strip() == "").mean(), 3),
        "mean_len_generated": round(df["generated"].str.split().str.len().mean(), 1),
        "mean_len_reference": round(df["reference"].str.split().str.len().mean(), 1),
    }
    finding_only = lambda s: {t for t in s if t != "normal"}
    out["share_reports_with_hallucinated_finding"] = round(
        sum(bool(finding_only(g) - e) for g, e in zip(gen, exp)) / len(df), 3)
    out["share_reports_with_missed_finding"] = round(
        sum(bool(finding_only(e) - g) for g, e in zip(gen, exp)) / len(df), 3)

    per = {}
    for n in art.label_names:
        tp = sum(n in g and n in e for g, e in zip(gen, exp))
        fp = sum(n in g and n not in e for g, e in zip(gen, exp))
        fn = sum(n not in g and n in e for g, e in zip(gen, exp))
        per[n] = {"train_prevalence": float(prev[n]), "support": tp + fn, "hallucinated(FP)": fp, "missed(FN)": fn,
                  "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3)}
    out["per_tag"] = per
    rare = [n for n in art.label_names if n != "normal" and prev[n] < 0.06]
    out["rare_tags_mean_recall"] = round(sum(per[n]["recall"] for n in rare) / max(len(rare), 1), 3)
    out["note"] = ("generated_tags come from the clinical labeler applied to generated text, expert_tags are the NLM "
                   "annotations; labeler errors inflate FP/FN slightly (see labeler_vs_expert_tags in results json).")

    err = [len(finding_only(g) ^ finding_only(e)) for g, e in zip(gen, exp)]
    worst = df.assign(n_tag_errors=err, hallucinated=[", ".join(sorted(finding_only(g) - e)) for g, e in zip(gen, exp)],
                      missed=[", ".join(sorted(finding_only(e) - g)) for g, e in zip(gen, exp)]) \
             .sort_values("n_tag_errors", ascending=False).head(20)
    worst.to_csv(run_dir / f"worst_cases_{split}.csv", index=False)
    save_json(out, run_dir / f"error_analysis_{split}.json")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args(argv)
    r = analyze(a.run, a.split, a.data_dir)
    for k, v in r.items():
        if k not in ("per_tag", "note"):
            print(f"{k:42s} {v}")
    print(pd.DataFrame(r["per_tag"]).T.to_string())


if __name__ == "__main__":
    main()
