"""E03c: noisy-then-clean curriculum, queued behind asr.pipeline in the same molab session.

E03b continues E03a on clean + re-toned uncertain data, so its last updates come from noisy labels. E03c fine-tunes
E03b's best briefly on the clean pools only (low LR), the usual "noisy first, clean last" order. Then it LM-tunes C
alone and the frame ensembles A+C and A+B+C on dev, compares them with every candidate the main pipeline already
scored (a, b, a+b), and exports a new package only if one of the new candidates has the lowest dev selection score.

    python -m asr.pipeline_c DATA RUNS /marimo/export      (waits for pipeline_done in RUNS/pipeline.jsonl)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from asr.pipeline import DEV, LM_POOLS, best_decode, export, lm_test, log, run, train_done


def pipeline_state(runs: Path):
    p = runs / "pipeline.jsonl"
    if not p.exists():
        return None
    ev = [json.loads(l).get("event") for l in p.read_text().splitlines() if l.strip()]
    return "failed" if "failed" in ev else "done" if "pipeline_done" in ev else None


def tune(runs, data, name, ck, out, procs, tag):
    res = out / "lm_results.jsonl"
    if not (res.exists() and best_decode(res, tag)):
        run(runs, f"c_lm_tune_{name}", ["asr.lm_decode", "--ckpt", ck, "--data-dir", data, "--out", out,
                                       "--sets", DEV, "--lm-pools", LM_POOLS, "--order", "4",
                                       "--alphas", "0.2,0.3,0.4", "--betas", "0.5,1,2", "--beam", "32",
                                       "--procs", procs, "--workers", "8"], out / "stdout.log")
    return best_decode(res, tag)


def main(data: str, runs: Path, exp: Path, steps: int = 4000, procs: int = 16, poll: int = 60):
    while (state := pipeline_state(runs)) is None:
        time.sleep(poll)
    if state == "failed":
        log(runs, event="skip", stage="c", reason="main pipeline failed")
        return
    A, B, C = runs / "E03a_clean_specaug_24k", runs / "E03b_retoned_uncertain", runs / "E03c_clean_ft"
    if not (B / "best").exists():
        log(runs, event="skip", stage="c", reason="no E03b best")
        return
    tag = f"{LM_POOLS.replace(',', '+')}_o4"
    if not train_done(C):
        args = ["asr.train", "--data-dir", data, "--out", C, "--train", "reliable_train,religious_train",
                "--batch-seconds", "280", "--grad-accum", "1", "--max-steps", steps, "--lr", "3e-5",
                "--warmup", "300", "--schedule", "cosine", "--max-sec", "20", "--mask-time-prob", "0.05",
                "--eval-every", "1000", "--workers", "16"]
        args += ["--resume"] if (C / "last" / "trainer_state.pt").exists() else ["--init-from", B / "best"]
        run(runs, "c_train", args, C / "stdout.log")

    old = {"a": (str(A / "best"), A / "lm"), "b": (str(B / "best"), B / "lm"),
           "a+b": (f"{A / 'best'},{B / 'best'}", runs / "E03ab_lm")}
    new = {"c": (str(C / "best"), C / "lm"), "a+c": (f"{A / 'best'},{C / 'best'}", runs / "E03ac_lm"),
           "a+b+c": (f"{A / 'best'},{B / 'best'},{C / 'best'}", runs / "E03abc_lm")}
    scores = {}
    for name, (ck, out) in old.items():
        res = out / "lm_results.jsonl"
        if res.exists() and best_decode(res, tag):
            scores[name] = best_decode(res, tag)
    for name, (ck, out) in new.items():
        scores[name] = tune(runs, data, name, ck, out, procs, tag)
    keys = ("alpha", "beta", "general_dev", "religious_dev", "select")
    log(runs, event="candidates", stage="c_lm", scores={k: {x: v[x] for x in keys} for k, v in scores.items()})
    name = min(scores, key=lambda k: scores[k]["select"])
    if name in old:
        log(runs, event="no_gain", stage="c_lm", best=name, select=scores[name]["select"])
        return
    ck, out = new[name]
    sub = lm_test(runs, data, ck, out, scores[name], "c_lm_test", procs)
    dest = exp / "E03c_final"
    gb = export(C, dest, sub, {"chosen": name, "ckpt": ck.split(","), **scores[name]})
    for member, d in (("a", A), ("b", B)):
        if str(d / "best") in ck.split(","):
            gb += export(d, dest / f"member_{member}", None, {"ckpt": [d.name]})
    log(runs, event="exported", stage="c_lm", chosen=name, dest=str(dest), gb=round(gb, 2))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
