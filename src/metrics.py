"""Evaluation metrics.

1. Language quality  : BLEU-1..4, ROUGE-L (same definitions as notebook 01), CIDEr-D.
2. Clinical efficacy : findings extracted from generated vs. reference reports by a *labeler*
                       -> micro/macro precision, recall, F1.
3. Classification    : AUROC / F1 per finding for the auxiliary head.

Clinical labelers (both fit/validated on the TRAIN split only, no external weights):
  * "learned": TF-IDF + one-vs-rest logistic regression trained on (train report -> expert tags).
  * "rules"  : negation-aware keyword lexicon, in the spirit of the rule-based CheXpert labeler.
The labeler's own agreement with the expert tags is reported so readers can judge how far to trust it.
"""
from __future__ import annotations

import math
import re
import warnings
from collections import Counter

import numpy as np


# ====================================================================== language metrics
def corpus_bleu_n(refs, hyps, n):
    clip = [0] * n
    tot = [0] * n
    rl = hl = 0
    for r, h in zip(refs, hyps):
        r, h = r.split(), h.split()
        rl += len(r)
        hl += len(h)
        for k in range(1, n + 1):
            hc = Counter(tuple(h[i:i + k]) for i in range(len(h) - k + 1))
            rc = Counter(tuple(r[i:i + k]) for i in range(len(r) - k + 1))
            clip[k - 1] += sum(min(c, rc[g]) for g, c in hc.items())
            tot[k - 1] += max(len(h) - k + 1, 0)
    if min(tot) == 0:
        return 0.0
    logp = sum(math.log(max(c, 1e-9) / t) for c, t in zip(clip, tot)) / n
    bp = 1.0 if hl > rl else math.exp(1 - rl / max(hl, 1))
    return bp * math.exp(logp)


def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(refs, hyps):
    s = []
    for r, h in zip(refs, hyps):
        r, h = r.split(), h.split()
        l = _lcs(r, h)
        p, rc = l / max(len(h), 1), l / max(len(r), 1)
        s.append(0.0 if l == 0 else 2 * p * rc / (p + rc))
    return float(np.mean(s))


def cider_d(refs, hyps, n=4, sigma=6.0):
    """CIDEr-D (Vedantam et al. 2015) with one reference per sample; document frequencies from the references."""
    def ngrams(sent):
        w = sent.split()
        return [Counter(tuple(w[i:i + k]) for i in range(len(w) - k + 1)) for k in range(1, n + 1)]

    ref_ng = [ngrams(r) for r in refs]
    hyp_ng = [ngrams(h) for h in hyps]
    df = [Counter() for _ in range(n)]
    for rn in ref_ng:
        for k in range(n):
            df[k].update(rn[k].keys())
    log_n = math.log(float(len(refs)))

    def vec(cnts, k):
        v = {g: c * (log_n - math.log(max(1.0, df[k].get(g, 0.0)))) for g, c in cnts.items()}
        return v, math.sqrt(sum(x * x for x in v.values()))

    scores = []
    for (rn, hn, r, h) in zip(ref_ng, hyp_ng, refs, hyps):
        delta = len(h.split()) - len(r.split())
        s = 0.0
        for k in range(n):
            vh, nh = vec(hn[k], k)
            vr, nr = vec(rn[k], k)
            val = sum(min(x, vr[g]) * vr[g] for g, x in vh.items() if g in vr)
            if nh != 0 and nr != 0:
                val /= nh * nr
            else:
                val = 0.0
            s += val * math.exp(-(delta ** 2) / (2 * sigma ** 2))
        scores.append(s / n * 10.0)
    return float(np.mean(scores))


def text_metrics(refs, hyps):
    out = {f"BLEU-{n}": round(corpus_bleu_n(refs, hyps, n), 4) for n in (1, 2, 3, 4)}
    out["ROUGE-L"] = round(rouge_l(refs, hyps), 4)
    out["CIDEr"] = round(cider_d(refs, hyps), 4)
    return out


# ====================================================================== clinical labelers
NEG_CUES = r"\b(no|not|without|negative for|free of|absence of|absent|clear of|resolved|neither|nor)\b"
PUNCT = {".", ","}

# lexicon for the tag names of the IU X-Ray / Problems annotation; unknown tags fall back to their own words
LEXICON = {
    "lung": [r"\bhyperinflat\w*", r"\bhypoinflat\w*", r"\bhyperlucen\w*", r"\bemphysema\w*", r"\blung volumes?\b",
             r"\bbullous\b", r"\bgranulomatous\b"],
    "opacity": [r"\bopacit\w+", r"\bopacif\w+", r"\binfiltrat\w+", r"\bconsolidat\w+", r"\bairspace disease\b",
                r"\bpneumonia\b"],
    "cardiomegaly": [r"\bcardiomegaly\b", r"\benlarged (cardiac|heart)\b", r"\bheart (is |size is )?(mildly |moderately |markedly )?enlarged\b",
                     r"\bcardiac silhouette (is )?(mildly |moderately |markedly )?enlarged\b"],
    "pulmonary atelectasis": [r"\batelecta\w+", r"\bsubsegmental collapse\b", r"\bvolume loss\b", r"\bplate-like\b"],
    "calcinosis": [r"\bcalcif\w+", r"\bcalcinosis\b", r"\bcalcium\b"],
    "calcified granuloma": [r"\bcalcified (lymph |pulmonary )?granuloma\w*", r"\bgranuloma\w*", r"\bgranulomatous\b"],
    "thoracic vertebrae": [r"\bthoracic (spine|vertebra\w*)\b", r"\bvertebra\w*", r"\bkyphosis\b", r"\bspondylosis\b", r"\bosteophyt\w+"],
    "pleural effusion": [r"\bpleural effusions?\b", r"\beffusions?\b", r"\bblunting of the (costophrenic|cp)\b", r"\bcostophrenic angles? (is |are )?blunt\w*"],
    "markings": [r"\bmarkings\b", r"\bbronchovascular\b", r"\binterstitial\b", r"\bprominent (pulmonary )?vascularity\b"],
    "diaphragm": [r"\bdiaphragm\w*", r"\bhemidiaphragm\w*", r"\beventration\b"],
    "spine": [r"\bspine\b", r"\bscolio\w+", r"\bdegenerative\b", r"\bspondyl\w+"],
    "aorta": [r"\baort\w+", r"\btortuous\b", r"\bunfold\w+"],
    "cicatrix": [r"\bscar\w*", r"\bcicatri\w+", r"\bfibrosis\b", r"\bfibrotic\b"],
    "density": [r"\bdensit\w+", r"\bnodul\w+", r"\bmass\b", r"\bmasses\b"],
    "deformity": [r"\bdeformit\w+", r"\bfracture\w*", r"\bhealed\b", r"\bpectus\b"],
}
# words that make a report "abnormal" even when none of the 15 kept tags is positive
ABNORMAL_EXTRA = [r"\bpneumothorax\b", r"\bedema\b", r"\bhernia\b", r"\bpneumonia\b", r"\bemphysema\b", r"\bmass\b",
                  r"\bfracture\w*", r"\bscolio\w+", r"\bhyperinflat\w*"]


def _sentences(text: str):
    return [s.strip() for s in re.split(r"\s\.\s?|\.\s|\.$", text.lower()) if s.strip()]


SCOPE_END = r"\b(but|however|although|though|except|which|whereas|while|there is|there are|is seen|are seen|noted|demonstrates?)\b"


def _positive_mention(sent: str, pattern: str, window: int = 12) -> bool:
    """True if `pattern` occurs in `sent` and is NOT inside the scope of a negation cue.

    A cue ("no", "without", "negative for", ...) covers everything after it up to `window` tokens, including
    coordinated lists ("no effusion, edema, or pneumothorax"), until a scope terminator ("but", "however", ...).
    """
    for m in re.finditer(pattern, sent):
        before = " ".join(sent[:m.start()].split()[-window:])
        cues = list(re.finditer(NEG_CUES, before))
        if cues and not re.search(SCOPE_END, before[cues[-1].end():]):
            continue                                   # negated
        return True
    return False


class RuleLabeler:
    """Negation-aware keyword labeler; `normal` = no finding tag positive (matches the NLM definition)."""

    name = "rules"

    def __init__(self, label_names):
        self.names = list(label_names)
        self.patterns = {n: LEXICON.get(n, [r"\b" + re.escape(n) + r"\b"]) for n in self.names if n != "normal"}

    def fit(self, *_):
        return self

    def predict(self, texts):
        out = np.zeros((len(texts), len(self.names)), dtype=np.float32)
        for i, t in enumerate(texts):
            sents = _sentences(t)
            any_pos = False
            for j, n in enumerate(self.names):
                if n == "normal":
                    continue
                pos = any(_positive_mention(s, p) for s in sents for p in self.patterns[n])
                out[i, j] = pos
                any_pos |= pos
            any_pos |= any(_positive_mention(s, p) for s in sents for p in ABNORMAL_EXTRA)
            if "normal" in self.names:
                out[i, self.names.index("normal")] = float(not any_pos)
        return out


class LearnedLabeler:
    """TF-IDF (1-2 grams) + one-vs-rest logistic regression: report text -> expert tags (train split only)."""

    name = "learned"

    def __init__(self, label_names, C=4.0):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.names = list(label_names)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.C = C
        self.models = []
        self.const = {}

    def fit(self, texts, labels):
        from sklearn.linear_model import LogisticRegression
        X = self.vec.fit_transform(texts)
        for j in range(labels.shape[1]):
            y = labels[:, j].astype(int)
            if y.min() == y.max():
                self.const[j] = float(y[0])
                self.models.append(None)
                continue
            self.models.append(LogisticRegression(C=self.C, max_iter=1000, class_weight="balanced").fit(X, y))
        return self

    def predict(self, texts):
        X = self.vec.transform(texts)
        out = np.zeros((len(texts), len(self.names)), dtype=np.float32)
        for j, m in enumerate(self.models):
            out[:, j] = self.const[j] if m is None else m.predict(X)
        return out


def make_labeler(kind, label_names, train_texts=None, train_labels=None):
    lab = RuleLabeler(label_names) if kind == "rules" else LearnedLabeler(label_names)
    return lab.fit(train_texts, train_labels) if kind != "rules" else lab


# ====================================================================== label metrics
def prf(y_true, y_pred):
    """Micro/macro precision, recall, F1 + per-label F1. Arrays (N,K) of 0/1."""
    y_true, y_pred = np.asarray(y_true) > 0.5, np.asarray(y_pred) > 0.5
    tp = (y_true & y_pred).sum(0).astype(float)
    fp = (~y_true & y_pred).sum(0).astype(float)
    fn = (y_true & ~y_pred).sum(0).astype(float)

    def f(p, r):
        return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)

    p_l, r_l = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    f_l = f(p_l, r_l)
    P, R = tp.sum() / max(tp.sum() + fp.sum(), 1), tp.sum() / max(tp.sum() + fn.sum(), 1)
    return {"micro_precision": float(P), "micro_recall": float(R), "micro_f1": float(f(P, R)),
            "macro_precision": float(p_l.mean()), "macro_recall": float(r_l.mean()), "macro_f1": float(f_l.mean()),
            "per_label_f1": f_l.tolist()}


def clinical_efficacy(labeler, refs, hyps, label_names, gt_labels=None):
    """F1 of findings extracted from GENERATED vs REFERENCE text with the same labeler.
    If gt_labels (expert tags) are given, also report how well the labeler recovers them from the references."""
    yr, yh = labeler.predict(refs), labeler.predict(hyps)
    res = prf(yr, yh)
    res["per_label"] = {n: round(f, 4) for n, f in zip(label_names, res.pop("per_label_f1"))}
    if gt_labels is not None:
        chk = prf(gt_labels, yr)
        res["labeler_vs_expert_tags"] = {k: round(v, 4) for k, v in chk.items() if k != "per_label_f1"}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}


def classification_metrics(probs, y_true, label_names, thresholds=None):
    """AUROC and F1 per finding for the auxiliary head. thresholds: per-label array (default 0.5)."""
    from sklearn.metrics import roc_auc_score
    probs, y_true = np.asarray(probs), np.asarray(y_true)
    th = np.full(probs.shape[1], 0.5) if thresholds is None else np.asarray(thresholds)
    aucs = {}
    for j, n in enumerate(label_names):
        aucs[n] = float(roc_auc_score(y_true[:, j], probs[:, j])) if 0 < y_true[:, j].sum() < len(y_true) else float("nan")
    m = prf(y_true, probs >= th)
    f1 = dict(zip(label_names, m.pop("per_label_f1")))
    valid = [v for v in aucs.values() if not math.isnan(v)]
    return {"auroc_macro": round(float(np.mean(valid)), 4) if valid else float("nan"),
            "auroc": {k: round(v, 4) for k, v in aucs.items()},
            "f1": {k: round(v, 4) for k, v in f1.items()},
            **{k: round(v, 4) for k, v in m.items()}}


def tune_thresholds(probs, y_true, grid=np.linspace(0.05, 0.95, 19)):
    """Per-label threshold maximising F1 on the VALIDATION set (rare labels need thresholds < 0.5)."""
    probs, y_true = np.asarray(probs), np.asarray(y_true) > 0.5
    best = []
    for j in range(probs.shape[1]):
        scores = []
        for t in grid:
            p = probs[:, j] >= t
            tp = (p & y_true[:, j]).sum()
            scores.append(2 * tp / max(p.sum() + y_true[:, j].sum(), 1))
        best.append(float(grid[int(np.argmax(scores))]))
    return np.array(best)
