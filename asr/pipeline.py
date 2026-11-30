"""E03 end-to-end pipeline for one molab session: train -> LM tune -> test decode -> export, then a second stage.

The 2026-11-28 molab sandbox was recycled overnight and took E01, E02 and every cache with it (nothing had been
downloaded). This driver runs every stage in one background process, skips stages whose outputs exist (so a
relaunch in the same sandbox resumes), and copies a downloadable package to /marimo/export after each milestone.

Stages
  a_train  E03a: w2v-BERT 2.0 base, reliable + religious train, SpecAugment 0.05, 24k steps (E01 was still improving
           at 16k with the LR already at 0).
  a_lm     tune the word 4-gram LM on E03a dev outputs, decode Test with the best (alpha, beta), export E03a.
  b_prep   score the uncertain pools with E03a (keep syllable WER <= 0.4) and re-tone their labels from E03a.
  b_train  E03b: warm start from E03a on clean + kept uncertain data with re-toned labels, 12k steps.
  b_lm     LM-decode E03b and the E03a+E03b frame ensemble on dev, keep the best of {a, b, a+b}, decode Test, export.

    python -m asr.pipeline --data-dir DATA --runs RUNS --export /marimo/export
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

LM_POOLS = "reliable_train,religious_train"
DEV = "general_dev,religious_dev"


def log(runs: Path, **rec):
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    with open(runs / "pipeline.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def run(runs: Path, stage: str, args, logfile: Path):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", *map(str, args)]
    log(runs, event="start", stage=stage, cmd=" ".join(cmd[2:])[:400])
    t0 = time.time()
    with open(logfile, "a") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    log(runs, event="end", stage=stage, rc=rc, minutes=round((time.time() - t0) / 60, 1))
    if rc:
        tail = logfile.read_text().splitlines()[-5:]
        log(runs, event="failed", stage=stage, tail=[l[:300] for l in tail])
        sys.exit(rc)


def train_done(run_dir: Path) -> bool:
    m = run_dir / "metrics.jsonl"
    return m.exists() and any(json.loads(l).get("event") == "done" for l in m.read_text().splitlines() if l.strip())


def best_decode(results: Path, lm_tag: str, ckpt: str | None = None):
    """Lowest dev selection score among decode events of lm_results.jsonl (optionally for one --ckpt value)."""
    best = None
    for l in results.read_text().splitlines():
        r = json.loads(l)
        if r.get("event") != "decode" or r.get("select") is None or r.get("lm") != lm_tag:
            continue
        if not isinstance(r.get("general_dev"), float):     # holdout decodes are never used for selection
            continue
        if ckpt is not None and r.get("ckpt") not in (None, ckpt):
            continue
        if best is None or r["select"] < best["select"]:
            best = r
    return best


def export(run_dir: Path, dest: Path, sub_dir: Path | None, extra: dict):
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    dest.mkdir(parents=True, exist_ok=True)
    for f in ["metrics.jsonl", "args.json", "best/eval.json", "lm/lm_results.jsonl"]:
        if (run_dir / f).exists():
            shutil.copy(run_dir / f, dest / f.replace("/", "_"))
    if sub_dir is not None:
        for f in ["submission.csv", "report.json", "test_plain.csv"]:
            if (sub_dir / f).exists():
                shutil.copy(sub_dir / f, dest / f)
    if not (dest / "best_fp16" / "model.safetensors").exists():
        Wav2Vec2BertForCTC.from_pretrained(run_dir / "best").half().save_pretrained(dest / "best_fp16")
        Wav2Vec2BertProcessor.from_pretrained(run_dir / "best").save_pretrained(dest / "best_fp16")
    (dest / "chosen.json").write_text(json.dumps(extra, indent=1))
    gb = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) / 1e9
    return round(gb, 2)


def lm_test(runs, data, ckpts: str, out: Path, choice: dict, stage: str, procs: int):
    a, b = choice["alpha"], choice["beta"]
    run(runs, stage, ["asr.lm_decode", "--ckpt", ckpts, "--data-dir", data, "--out", out, "--sets", "test",
                      "--lm-pools", LM_POOLS, "--order", "4", "--alphas", a, "--betas", b,
                      "--beam", choice["beam"], "--procs", procs, "--workers", "8"], out / "stdout.log")
    return out / f"test_{LM_POOLS.replace(',', '+')}_o4_a{float(a)}_b{float(b)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--export", default="/marimo/export")
    ap.add_argument("--a-steps", type=int, default=24000)
    ap.add_argument("--b-steps", type=int, default=12000)
    ap.add_argument("--procs", type=int, default=16, help="CPU processes for beam search")
    ap.add_argument("--only", default="", help="comma-separated stages to run (default: all)")
    a = ap.parse_args()
    runs, data, exp = Path(a.runs), a.data_dir, Path(a.export)
    runs.mkdir(parents=True, exist_ok=True)
    A, B, P, AB = runs / "E03a_clean_specaug_24k", runs / "E03b_retoned_uncertain", runs / "E03b_prep", runs / "E03ab_lm"
    want = set(a.only.split(",")) if a.only else None
    do = lambda s: want is None or s in want  # noqa: E731
    tag = f"{LM_POOLS.replace(',', '+')}_o4"

    if do("a_train") and not train_done(A):
        args = ["asr.train", "--data-dir", data, "--out", A, "--train", "reliable_train,religious_train",
                "--batch-seconds", "280", "--grad-accum", "1", "--max-steps", a.a_steps, "--lr", "1e-4",
                "--warmup", "1000", "--schedule", "cosine", "--max-sec", "20", "--mask-time-prob", "0.05",
                "--eval-every", "4000", "--workers", "16"]
        if (A / "last" / "trainer_state.pt").exists():
            args.append("--resume")
        run(runs, "a_train", args, A / "stdout.log")

    if do("a_lm") and not (exp / A.name / "submission.csv").exists():
        res = A / "lm" / "lm_results.jsonl"
        if not (res.exists() and best_decode(res, tag)):
            run(runs, "a_lm_tune", ["asr.lm_decode", "--ckpt", A / "best", "--data-dir", data, "--out", A / "lm",
                                    "--sets", DEV, "--lm-pools", LM_POOLS, "--order", "4", "--alphas", "0.2,0.3,0.4",
                                    "--betas", "0.5,1,2", "--beam", "32", "--procs", a.procs, "--workers", "8"],
                A / "lm" / "stdout.log")
        ch = best_decode(res, tag)
        log(runs, event="chosen", stage="a_lm", **{k: ch[k] for k in ("alpha", "beta", "beam", "general_dev",
                                                                       "religious_dev", "select")})
        sub = lm_test(runs, data, A / "best", A / "lm", ch, "a_lm_test", a.procs)
        gb = export(A, exp / A.name, sub, {"ckpt": [A.name], **ch})
        log(runs, event="exported", stage="a_lm", dest=str(exp / A.name), gb=gb)

    if do("b_prep") and not (P / "retoned.csv").exists():
        if not (P / "ids_keep.json").exists():
            run(runs, "b_score", ["asr.score_pool", "--ckpt", A / "best", "--data-dir", data, "--out", P,
                                  "--thr", "0.4", "--workers", "16"], P / "stdout.log")
        run(runs, "b_retone", ["asr.relabel_tones", "--scores", P / "scores.csv", "--data-dir", data,
                               "--out", P / "retoned.csv"], P / "stdout.log")

    if do("b_train") and not train_done(B):
        args = ["asr.train", "--data-dir", data, "--out", B,
                "--train", "reliable_train,religious_train,uncertain_p1,uncertain_p2,uncertain_p3",
                "--subset-ids", P / "ids_keep.json", "--label-override", P / "retoned.csv",
                "--batch-seconds", "280", "--grad-accum", "1", "--max-steps", a.b_steps, "--lr", "5e-5",
                "--warmup", "500", "--schedule", "cosine", "--max-sec", "20", "--mask-time-prob", "0.05",
                "--eval-every", "2000", "--workers", "16"]
        args += ["--resume"] if (B / "last" / "trainer_state.pt").exists() else ["--init-from", A / "best"]
        run(runs, "b_train", args, B / "stdout.log")

    if do("b_lm") and not (exp / "E03_final" / "submission.csv").exists():
        cands = {"a": (str(A / "best"), A / "lm")}
        if (B / "best").exists():
            cands["b"] = (str(B / "best"), B / "lm")
            cands["a+b"] = (f"{A / 'best'},{B / 'best'}", AB)
        scores = {}
        for name, (ck, out) in cands.items():
            res = out / "lm_results.jsonl"
            if not (res.exists() and best_decode(res, tag)):
                run(runs, f"b_lm_tune_{name}", ["asr.lm_decode", "--ckpt", ck, "--data-dir", data, "--out", out,
                                                "--sets", DEV, "--lm-pools", LM_POOLS, "--order", "4",
                                                "--alphas", "0.2,0.3,0.4", "--betas", "0.5,1,2", "--beam", "32",
                                                "--procs", a.procs, "--workers", "8"], out / "stdout.log")
            scores[name] = best_decode(res, tag)
        log(runs, event="candidates", stage="b_lm",
            scores={k: {x: v[x] for x in ("alpha", "beta", "general_dev", "religious_dev", "select")}
                    for k, v in scores.items()})
        name = min(scores, key=lambda k: scores[k]["select"])
        ck, out = cands[name]
        sub = lm_test(runs, data, ck, out, scores[name], "b_lm_test", a.procs)
        run_dir = B if name != "a" else A
        gb = export(run_dir, exp / "E03_final", sub, {"chosen": name, "ckpt": ck.split(","), **scores[name]})
        if name == "a+b":
            gb += export(A, exp / "E03_final" / "member_a", None, {"ckpt": [A.name]})
        log(runs, event="exported", stage="b_lm", chosen=name, dest=str(exp / "E03_final"), gb=gb)

    log(runs, event="pipeline_done")


if __name__ == "__main__":
    main()
