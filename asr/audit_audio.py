"""Audio integrity and acoustic audit. Writes aggregates only (no transcripts, no audio).

    python -m asr.audit_audio --data-dir DATA --out audit_audio.json [--workers 18]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

FRAME = 400  # 25 ms at 16 kHz


def analyse(args):
    uid, path, csv_dur = args
    r = {"id": uid}
    p = Path(path)
    if not p.exists():
        r["status"] = "missing"; return r
    try:
        info = sf.info(str(p))
        x, sr = sf.read(str(p), dtype="float32")
    except Exception as e:  # noqa: BLE001
        r["status"] = f"unreadable:{type(e).__name__}"; return r
    if x.ndim > 1:
        x = x.mean(axis=1)
    r.update(status="ok", sr=sr, channels=info.channels, subtype=info.subtype, dur=len(x) / sr)
    r["dur_diff"] = None if csv_dur is None or csv_dur != csv_dur else r["dur"] - csv_dur
    r["md5"] = hashlib.md5(x.tobytes()).hexdigest()
    n = len(x) // FRAME
    if n < 4:
        r["status"] = "too_short"; return r
    fr = x[: n * FRAME].reshape(n, FRAME)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-10)
    speech = db > max(-50.0, np.percentile(db, 95) - 30)
    med_speech = float(np.median(db[speech])) if speech.any() else -100.0
    r.update(
        peak=float(np.max(np.abs(x))), rms_db=float(10 * np.log10(np.mean(x ** 2) + 1e-10)),
        clip_frac=float(np.mean(np.abs(x) >= 0.999)), dc=float(np.mean(x)),
        speech_frac=float(speech.mean()),
        lead_sil_s=float(np.argmax(speech) * FRAME / sr) if speech.any() else r["dur"],
        trail_sil_s=float(np.argmax(speech[::-1]) * FRAME / sr) if speech.any() else r["dur"],
        # last 300 ms still at speech level -> recording probably cut mid-speech
        ends_in_speech=bool(speech.any() and np.mean(db[-12:]) > med_speech - 10),
        snr_db=float(med_speech - np.percentile(db, 10)),
    )
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    d = Path(a.data_dir)
    frames = []
    for csv, setname in [("Train_reliable.csv", None), ("Train_uncertain.csv", "protocol"), ("Train_religious.csv", None),
                         ("Test.csv", None)]:
        df = pd.read_csv(d / csv, keep_default_na=False)
        if setname:
            df["set"] = "uncertain_" + df[setname]
        elif "recommended_validation" in df:
            df["set"] = np.where(df.recommended_validation == 1, "reliable_val", "reliable_train")
        else:
            df["set"] = csv.split(".")[0].lower().replace("train_", "")
        if "duration" not in df:
            df["duration"] = np.nan
        frames.append(df[["id", "audio_path", "set", "duration"]])
    meta = pd.concat(frames, ignore_index=True)
    jobs = [(r.id, str(d / r.audio_path), None if pd.isna(r.duration) else float(r.duration)) for r in meta.itertuples()]
    with Pool(a.workers) as pool:
        rows = pool.map(analyse, jobs, chunksize=64)
    res = meta.merge(pd.DataFrame(rows), on="id")
    res.drop(columns=["audio_path"]).to_csv(Path(a.out).with_suffix(".csv"), index=False)

    ok = res[res.status == "ok"]
    summary = {"files": len(res), "status": res.status.value_counts().to_dict(),
               "sample_rates": ok.sr.value_counts().to_dict(), "channels": ok.channels.value_counts().to_dict(),
               "subtypes": ok.subtype.value_counts().to_dict()}
    per = {}
    for s, g in ok.groupby("set"):
        per[s] = {"n": len(g), "hours": round(g.dur.sum() / 3600, 2),
                  "dur_mismatch_gt_0.1s": int((g.dur_diff.abs() > 0.1).sum()) if g.dur_diff.notna().any() else None,
                  "rms_db_median": round(g.rms_db.median(), 1), "snr_db_median": round(g.snr_db.median(), 1),
                  "clip_utts_gt_0.1pct": int((g.clip_frac > 0.001).sum()), "speech_frac_median": round(g.speech_frac.median(), 3),
                  "lead_sil_median": round(g.lead_sil_s.median(), 2), "trail_sil_median": round(g.trail_sil_s.median(), 2),
                  "ends_in_speech_share": round(g.ends_in_speech.mean(), 4),
                  "near_silent_utts": int((g.speech_frac < 0.1).sum())}
        spike = g[(g.dur > 9.9) & (g.dur < 10.6)]
        if len(spike) > 100:
            rest = g.drop(spike.index)
            per[s]["10s_spike"] = {"n": len(spike), "ends_in_speech_share": round(spike.ends_in_speech.mean(), 4),
                                   "trail_sil_median": round(spike.trail_sil_s.median(), 2),
                                   "rest_ends_in_speech_share": round(rest.ends_in_speech.mean(), 4)}
    summary["per_set"] = per
    dup = ok[ok.duplicated("md5", keep=False)]
    groups = dup.groupby("md5").set.agg(lambda x: tuple(sorted(set(x))))
    summary["exact_duplicate_audio"] = {"files": len(dup), "groups": int(groups.shape[0]),
                                        "cross_set_groups": {"|".join(k): int(v) for k, v in groups[groups.map(len) > 1].value_counts().items()},
                                        "test_involved_groups": int(groups.map(lambda t: "test" in t).sum())}
    summary["test_hours"] = round(ok[ok.set == "test"].dur.sum() / 3600, 2)
    Path(a.out).write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
