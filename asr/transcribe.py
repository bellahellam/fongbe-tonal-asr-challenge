"""Transcribe a CSV with a trained checkpoint and (for Test.csv) write a checked Zindi submission.

    python -m asr.transcribe --ckpt runs/E00/best --data-dir DATA --pool test --out-dir runs/E00/submission
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch

import asr  # noqa: F401
from asr.data import load_pools
from asr.train import transcribe
from syllabify import syllabify


def check_submission(sub: pd.DataFrame, sample: pd.DataFrame):
    problems = []
    if list(sub.columns) != ["ID", "Target"]:
        problems.append(f"columns {list(sub.columns)}")
    if sub.ID.tolist() != sample.ID.tolist():
        problems.append("IDs or order differ from SampleSubmission")
    if not sub.ID.is_unique:
        problems.append("duplicate IDs")
    bad = [t for t in sub.Target if not re.fullmatch(r"[a-zɔɖɛ1-5 ]*", t)]
    if bad:
        problems.append(f"{len(bad)} targets not syllabified")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pool", default="test")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = Wav2Vec2BertProcessor.from_pretrained(a.ckpt)
    model = Wav2Vec2BertForCTC.from_pretrained(a.ckpt).to(device)
    df = load_pools(a.data_dir, [a.pool], require_audio=False)
    missing = (~df.wav.map(lambda p: Path(p).exists())).sum()
    assert missing == 0, f"{missing} audio files missing"
    if "duration" not in df or df.duration.isna().any():
        df["duration"] = df.wav.map(lambda p: sf.info(p).duration)
    hyps = transcribe(model, processor, df, device, workers=a.workers)
    pd.DataFrame({"id": df.id, "transcription": hyps}).to_csv(out / f"{a.pool}_plain.csv", index=False)
    report = {"utterances": len(df), "empty_predictions": sum(not h.strip() for h in hyps)}
    if a.pool == "test":
        sub = pd.DataFrame({"ID": df.id, "Target": [syllabify(h) for h in hyps]})
        sub.to_csv(out / "submission.csv", index=False)
        sample = pd.read_csv(Path(a.data_dir) / "SampleSubmission.csv", keep_default_na=False)
        back = pd.read_csv(out / "submission.csv", keep_default_na=False)
        report["checks"] = check_submission(back, sample) or "all passed"
        report["empty_targets"] = int((back.Target == "").sum())
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
