"""Score noisy-label pools with a trained model and keep the utterances whose labels it agrees with.

Per utterance: syllable error rate of the model's greedy output against the provided label (with and without
tones). Labels the model strongly disagrees with are mostly wrong labels, silent clips or misaligned audio.

    python -m asr.score_pool --ckpt runs/E01/best --data-dir DATA --pools uncertain_p1,uncertain_p2,uncertain_p3 \
        --out runs/E02_prep --thr 0.4 --include-all reliable_train,religious_train
writes scores.csv, summary.json and ids_keep.json (all ids of --include-all pools + kept noisy ids, for --subset-ids).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch

import asr  # noqa: F401
from asr.data import load_pools
from asr.metrics import weighted_wer
from asr.train import transcribe


def strip_tones(texts):
    from syllabify import syllabify
    return [re.sub(r"[1-5]", "", syllabify(t or "")) for t in texts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pools", default="uncertain_p1,uncertain_p2,uncertain_p3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.4, help="keep utterances with syllable WER <= thr")
    ap.add_argument("--include-all", default="reliable_train,religious_train")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    scores_path = out / "scores.csv"
    if scores_path.exists():
        sc = pd.read_csv(scores_path, keep_default_na=False)
    else:
        from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = Wav2Vec2BertProcessor.from_pretrained(a.ckpt)
        model = Wav2Vec2BertForCTC.from_pretrained(a.ckpt, dtype=torch.float32).to(device)
        df = load_pools(a.data_dir, a.pools.split(","))
        t0 = time.time()
        hyps = transcribe(model, processor, df, device, workers=a.workers)
        _, per = weighted_wer(df.transcription.tolist(), hyps)
        _, per_nt = weighted_wer(strip_tones(df.transcription.tolist()), strip_tones(hyps))
        sc = pd.DataFrame({"id": df.id, "pool": df.pool, "duration": df.duration,
                           "n": [n for n, _ in per], "e": [e for _, e in per], "e_notone": [e for _, e in per_nt],
                           "hyp": hyps})
        sc["wer"] = sc.e / sc.n.clip(lower=1)
        sc["wer_notone"] = sc.e_notone / sc.n.clip(lower=1)
        sc.to_csv(scores_path, index=False)
        print(json.dumps({"event": "scored", "utts": len(sc), "minutes": round((time.time() - t0) / 60, 1)}),
              flush=True)
    sc["keep"] = (sc.wer <= a.thr) & (sc.n > 0)
    summary = {"thr": a.thr, "pools": {}}
    for pool, g in sc.groupby("pool"):
        summary["pools"][pool] = {
            "utts": len(g), "hours": round(g.duration.sum() / 3600, 1),
            "wer_quantiles": {q: round(float(g.wer.quantile(q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "wer_notone_median": round(float(g.wer_notone.median()), 3),
            "kept_utts": int(g.keep.sum()), "kept_hours": round(g[g.keep].duration.sum() / 3600, 1)}
    keep_ids = sc.loc[sc.keep, "id"].tolist()
    base = load_pools(a.data_dir, a.include_all.split(","), require_audio=False).id.tolist() if a.include_all else []
    (out / "ids_keep.json").write_text(json.dumps(base + keep_ids))
    summary["ids_total"] = len(base) + len(keep_ids)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"event": "summary", **summary}), flush=True)


if __name__ == "__main__":
    main()
