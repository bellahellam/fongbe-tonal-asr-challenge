"""Where do the dev errors come from? Aggregates for choosing the next lever (E04 step 0b).

Per eval set, from a predictions CSV (id, transcription) against the references, on syllabify() tokens:
  - error types: substitutions split into tone-only (same syllable without its tone digit) and segmental,
    deletions, insertions; plus the WER with tones removed
  - per speaker (general sets): sqrt(n)-weighted WER, utterances, hours, share of all errors
  - by utterance duration band
  - the most frequent confusions (kept in the JSON only, not printed: the notebook is viewable by link)

    python -m asr.error_report --data-dir DATA --preds general_dev=p1.csv,religious_dev=p2.csv --out report.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

import asr  # noqa: F401
from asr.data import load_pools
from syllabify import syllabify

BANDS = [(0, 3), (3, 6), (6, 10), (10, 15), (15, 1e9)]


def untone(s: str) -> str:
    return re.sub(r"[1-5]", "", s)


def utt_errors(ref: str, hyp: str):
    rs, hs = syllabify(ref or "").split(), syllabify(hyp or "").split()
    c = Counter(n=len(rs))
    conf = []
    for op, i, j in Levenshtein.editops(rs, hs):
        if op == "replace":
            kind = "sub_tone" if untone(rs[i]) == untone(hs[j]) else "sub_seg"
            c[kind] += 1
            conf.append((kind, rs[i], hs[j]))
        elif op == "delete":
            c["del"] += 1
            conf.append(("del", rs[i], ""))
        else:
            c["ins"] += 1
            conf.append(("ins", "", hs[j]))
    c["e"] = c["sub_tone"] + c["sub_seg"] + c["del"] + c["ins"]
    c["e_notone"] = Levenshtein.distance([untone(x) for x in rs], [untone(x) for x in hs])
    return c, conf


def wwer(rows, key="e"):
    num = sum(math.sqrt(r["n"]) * r[key] / r["n"] for r in rows if r["n"])
    den = sum(math.sqrt(r["n"]) for r in rows if r["n"])
    return round(num / den, 5) if den else None


def report_set(df: pd.DataFrame):
    rows, conf = [], Counter()
    for ref, hyp, dur, spk in zip(df.transcription, df.hyp, df.duration, df.get("speaker_id", [""] * len(df))):
        c, cf = utt_errors(ref, hyp)
        rows.append({**{k: c[k] for k in ("n", "e", "e_notone", "sub_tone", "sub_seg", "del", "ins")},
                     "dur": dur, "spk": spk})
        conf.update(cf)
    tot = Counter()
    for r in rows:
        tot.update({k: r[k] for k in ("n", "e", "sub_tone", "sub_seg", "del", "ins")})
    e = max(1, tot["e"])
    out = {"utts": len(rows), "syllables": tot["n"], "wwer": wwer(rows), "wwer_notone": wwer(rows, "e_notone"),
           "error_share": {k: round(tot[k] / e, 3) for k in ("sub_tone", "sub_seg", "del", "ins")},
           "rate_per_syllable": {k: round(tot[k] / max(1, tot["n"]), 4) for k in ("sub_tone", "sub_seg", "del", "ins")}}
    out["by_duration"] = {}
    for lo, hi in BANDS:
        g = [r for r in rows if lo <= r["dur"] < hi]
        if g:
            out["by_duration"][f"{lo}-{hi if hi < 1e9 else 'max'}s"] = {
                "utts": len(g), "wwer": wwer(g), "del_share": round(sum(r["del"] for r in g) / max(1, sum(r["e"] for r in g)), 3)}
    spks = sorted({r["spk"] for r in rows if r["spk"] != ""})
    if len(spks) > 1:
        per = []
        for s in spks:
            g = [r for r in rows if r["spk"] == s]
            per.append({"speaker": s, "utts": len(g), "hours": round(sum(r["dur"] for r in g) / 3600, 2),
                        "wwer": wwer(g), "wwer_notone": wwer(g, "e_notone"),
                        "error_share": round(sum(r["e"] for r in g) / e, 3),
                        "tone_sub_share": round(sum(r["sub_tone"] for r in g) / max(1, sum(r["e"] for r in g)), 3)})
        out["by_speaker"] = sorted(per, key=lambda x: -x["wwer"])
    out["top_confusions"] = [{"type": k, "ref": r, "hyp": h, "count": n} for (k, r, h), n in conf.most_common(60)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--preds", required=True, help="set=csv pairs, comma-separated (csv columns: id, transcription)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {}
    for pair in a.preds.split(","):
        name, path = pair.split("=", 1)
        ref = load_pools(a.data_dir, [name], require_audio=False)
        hyp = pd.read_csv(path, keep_default_na=False).rename(columns={"transcription": "hyp"})[["id", "hyp"]]
        df = ref.merge(hyp, on="id", how="left").fillna({"hyp": ""})
        rep[name] = report_set(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    for name, r in rep.items():     # aggregates only
        print(f"## {name}: wWER {r['wwer']} (no tones {r['wwer_notone']}), {r['utts']} utts")
        print("  error share " + " · ".join(f"{k} {v}" for k, v in r["error_share"].items()))
        print("  by duration " + " · ".join(f"{k}: {v['wwer']} (n={v['utts']})" for k, v in r["by_duration"].items()))
        if "by_speaker" in r:
            for i, s in enumerate(r["by_speaker"], 1):
                print(f"  voice {i:2d}: wWER {s['wwer']} · no tones {s['wwer_notone']} · {s['utts']} utts "
                      f"{s['hours']} h · {s['error_share']:.0%} of errors · tone subs {s['tone_sub_share']:.0%}")


if __name__ == "__main__":
    main()
