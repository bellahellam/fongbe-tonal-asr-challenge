"""Re-tone noisy labels with a trained model: keep the label's words, take the model's tones where they agree.

The uncertain pools disagree with E01 mostly on tones (median syllable WER halves without tones), which fits the
data description ("uncertain tone annotation"). For each utterance, the label and the model output are aligned
word by word after removing tone marks; where the untoned words are identical, the model's tone-marked word replaces
the label word. Everything else (insertions, deletions, spelling differences) keeps the label. Automatic only:
no manual annotation, only provided data and our own model.

    python -m asr.relabel_tones --scores runs/E02_prep/scores.csv --data-dir DATA --out runs/E02_prep/retoned.csv
writes id,target (CTC target space, NFD) for use with `asr.train --label-override`.
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

import asr  # noqa: F401
from asr.data import load_pools

TONE_MARKS = {"̀", "́", "̂", "̌", "̄"}


def untone(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if c not in TONE_MARKS)


def retone(label: str, hyp: str):
    lw, hw = label.split(), hyp.split()
    out, changed = list(lw), 0
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes([untone(w) for w in lw], [untone(w) for w in hw]):
        if tag != "equal":
            continue
        for k in range(i2 - i1):
            if out[i1 + k] != hw[j1 + k]:
                out[i1 + k] = hw[j1 + k]
                changed += 1
    return " ".join(out), changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="scores.csv from asr.score_pool (has id, hyp)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pools", default="uncertain_p1,uncertain_p2,uncertain_p3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = pd.read_csv(a.scores, keep_default_na=False)[["id", "hyp"]]
    df = load_pools(a.data_dir, a.pools.split(","), require_audio=False)[["id", "pool", "target"]].merge(sc, on="id")
    res = [retone(t, h) for t, h in zip(df.target, df.hyp)]
    df["new_target"] = [r[0] for r in res]
    df["words_retoned"] = [r[1] for r in res]
    df[["id", "new_target"]].rename(columns={"new_target": "target"}).to_csv(a.out, index=False)
    n_words = df.target.str.split().map(len).sum()
    print(json.dumps({"utts": len(df), "words": int(n_words), "words_retoned": int(df.words_retoned.sum()),
                      "share": round(df.words_retoned.sum() / max(1, n_words), 4),
                      "by_pool": df.groupby("pool").words_retoned.sum().astype(int).to_dict()}), flush=True)


if __name__ == "__main__":
    main()
