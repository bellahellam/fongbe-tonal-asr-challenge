"""Leaderboard metric and diagnostics.

Leaderboard (README of the competition data, current hub version):
    WER_i = E_i / n_i on syllabify() tokens,  score = sum(sqrt(n_i) * WER_i) / sum(sqrt(n_i)),  not capped.
`weighted_wer` implements that formula directly; when the hub `score.py` (which exposes the same value as
`score`) is importable, `evaluate` also reports its numbers so the two can be cross-checked.
"""
from __future__ import annotations

import math

import asr  # noqa: F401  (puts the official scripts on sys.path)
from rapidfuzz.distance import Levenshtein
from syllabify import syllabify


def weighted_wer(refs, hyps):
    num = den = 0.0
    tot_e = tot_n = 0
    per_utt = []
    for r, h in zip(refs, hyps):
        rs, hs = syllabify(r or "").split(), syllabify(h or "").split()
        n = len(rs)
        e = Levenshtein.distance(rs, hs)
        per_utt.append((n, e))
        if n == 0:
            continue
        w = math.sqrt(n)
        num += w * e / n
        den += w
        tot_e += e
        tot_n += n
    return {"wwer": num / den if den else float("nan"), "corpus_ser": tot_e / max(1, tot_n),
            "utterances": len(per_utt), "ref_syllables": tot_n}, per_utt


def evaluate(refs, hyps):
    out, _ = weighted_wer(refs, hyps)
    try:
        import score as official
        m = official.measure(list(zip(refs, hyps)))
        for k in ("score", "TSER", "TER_conditional", "segmental_SER_without_tones", "matched_syllable_rate"):
            if k in m:
                out["official_" + k] = m[k]
    except Exception as e:  # noqa: BLE001
        out["official_error"] = f"{type(e).__name__}: {e}"[:200]
    return out
