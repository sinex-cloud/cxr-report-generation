"""Report generation: greedy decoding and batched beam search with
 - n-gram blocking (no_repeat_ngram) to stop loops,
 - length normalisation of the final beam scores.

Works with any model exposing `encode` / `next_logprobs` (ViT model and CNN-LSTM baseline).
The prefix is recomputed at each step (no KV cache): reports are <= 62 tokens, so this stays cheap and
keeps the code easy to read and verify.
"""
from __future__ import annotations

import torch

from .data import BOS, EOS, PAD, UNK


def expand_encoding(enc: dict, k: int) -> dict:
    """Repeat every per-sample tensor k times (consecutively) so each sample owns k beams."""
    return {n: (v.repeat_interleave(k, 0) if torch.is_tensor(v) else v) for n, v in enc.items() if torch.is_tensor(v)}


def _banned_ngram_tokens(seq: list[int], n: int) -> set[int]:
    """Tokens that would complete an n-gram already present in `seq`."""
    if n <= 0 or len(seq) < n:
        return set()
    prefix = tuple(seq[len(seq) - n + 1:]) if n > 1 else ()
    banned = set()
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == prefix:
            banned.add(seq[i + n - 1])
    return banned


@torch.no_grad()
def beam_search(model, images, view_mask, max_len: int, beam: int = 3, length_penalty: float = 0.8,
                no_repeat_ngram: int = 4, punct_ids=(), forbid_unk: bool = True):
    """Returns a list (len B) of generated token-id lists (without <bos>/<eos>/<pad>)."""
    model.eval()
    dev = images.device
    enc = model.encode(images, view_mask)
    B = images.shape[0]
    K = max(1, beam)
    enc = expand_encoding(enc, K)
    seqs = torch.full((B * K, 1), BOS, dtype=torch.long, device=dev)
    scores = torch.zeros(B, K, device=dev)
    scores[:, 1:] = -1e9                                           # only beam 0 is alive at t=0
    finished = torch.zeros(B * K, dtype=torch.bool, device=dev)
    lengths = torch.zeros(B * K, device=dev)

    for _ in range(max_len - 1):                                   # last position must be <eos>
        lp = model.next_logprobs(enc, seqs)                        # (B*K, V)
        V = lp.shape[-1]
        lp[:, PAD] = -float("inf")
        lp[:, BOS] = -float("inf")
        if forbid_unk:
            lp[:, UNK] = -float("inf")
        seq_lists = seqs.tolist()                                  # one device->host copy per step
        if no_repeat_ngram > 0:
            rr, cc = [], []
            for r, sq in enumerate(seq_lists):
                for t in _banned_ngram_tokens(sq, no_repeat_ngram):
                    rr.append(r); cc.append(t)
            if rr:
                lp[rr, cc] = -float("inf")
        # finished beams can only emit <pad> at zero cost (their score is frozen)
        lp[finished] = -float("inf")
        lp[finished, PAD] = 0.0

        cand = (scores.view(B * K, 1) + lp).view(B, K * V)
        top_s, top_i = cand.topk(K, dim=-1)
        beam_i = top_i // V + torch.arange(B, device=dev)[:, None] * K
        tok = (top_i % V).view(-1)
        beam_i = beam_i.view(-1)

        seqs = torch.cat([seqs[beam_i], tok[:, None]], dim=1)
        was_fin = finished[beam_i]
        lengths = lengths[beam_i] + (~was_fin).float()
        finished = was_fin | (tok == EOS)
        scores = top_s
        if finished.all():
            break

    norm = scores.view(-1) / lengths.clamp(min=1.0) ** length_penalty
    best = norm.view(B, K).argmax(-1) + torch.arange(B, device=dev) * K
    out = []
    for row in seqs[best].tolist():
        toks = []
        for t in row[1:]:
            if t in (EOS, PAD):
                break
            toks.append(t)
        out.append(toks)
    return out


@torch.no_grad()
def generate(model, images, view_mask, max_len: int, dec_cfg: dict | None = None, punct_ids=()):
    """Single entry point used by evaluate / train / demo. beam=1 -> greedy (with n-gram blocking)."""
    d = dec_cfg or {}
    return beam_search(model, images, view_mask, max_len, beam=d.get("beam", 3),
                       length_penalty=d.get("length_penalty", 0.8),
                       no_repeat_ngram=d.get("no_repeat_ngram", 4), punct_ids=punct_ids)
