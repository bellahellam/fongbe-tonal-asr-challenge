"""E03d: a second noisy-then-clean cycle, starting from E03c, sized to fit the end of a molab session.

E03c (E03a -> E03b on clean + re-toned uncertain data -> 4k clean steps) beat E03a on dev (0.0833 vs 0.0854 with LM)
and on the public LB (0.08422 vs 0.08769). E03d repeats the cycle once from E03c with the same pools, filter and
re-toned labels as E03b (no re-scoring: no time left in the session):
  d1  E03c best -> clean + kept uncertain (re-toned), 3.5k steps, lr 3e-5, one eval at the end
  d2  d1 best -> clean only, 3k steps, lr 3e-5, eval every 1k
Then LM-tune d2 alone (frame-averaged ensembles hurt, see EXPERIMENT_LOG) and export /marimo/export/E03d_final only
if its dev selection score beats E03c's best LM decode.

    python -m asr.pipeline_d DATA RUNS /marimo/export
"""
from __future__ import annotations

import sys
from pathlib import Path

from asr.pipeline import DEV, LM_POOLS, best_decode, export, lm_test, log, run, train_done

NOISY = "reliable_train,religious_train,uncertain_p1,uncertain_p2,uncertain_p3"
CLEAN = "reliable_train,religious_train"


def train(runs, data, out, init, pools, extra, steps, every, stage):
    if train_done(out):
        return
    args = ["asr.train", "--data-dir", data, "--out", out, "--train", pools, *extra,
            "--batch-seconds", "280", "--grad-accum", "1", "--max-steps", steps, "--lr", "3e-5",
            "--warmup", "300", "--schedule", "cosine", "--max-sec", "20", "--mask-time-prob", "0.05",
            "--eval-every", every, "--workers", "16"]
    args += ["--resume"] if (out / "last" / "trainer_state.pt").exists() else ["--init-from", init]
    run(runs, stage, args, out / "stdout.log")


def main(data: str, runs: Path, exp: Path, d1_steps: int = 3500, d2_steps: int = 3000, procs: int = 16):
    C, D1, D2, P = runs / "E03c_clean_ft", runs / "E03d1_noisy", runs / "E03d2_clean", runs / "E03b_prep"
    tag = f"{LM_POOLS.replace(',', '+')}_o4"
    if (exp / "E03d_final" / "submission.csv").exists():
        return
    train(runs, data, D1, C / "best", NOISY,
          ["--subset-ids", P / "ids_keep.json", "--label-override", P / "retoned.csv"], d1_steps, d1_steps, "d1_train")
    train(runs, data, D2, D1 / "best", CLEAN, [], d2_steps, 1000, "d2_train")

    res = D2 / "lm" / "lm_results.jsonl"
    if not (res.exists() and best_decode(res, tag)):
        run(runs, "d_lm_tune", ["asr.lm_decode", "--ckpt", D2 / "best", "--data-dir", data, "--out", D2 / "lm",
                                "--sets", DEV, "--lm-pools", LM_POOLS, "--order", "4", "--alphas", "0.3,0.4,0.5",
                                "--betas", "0.5,1", "--beam", "32", "--procs", procs, "--workers", "8"],
            D2 / "lm" / "stdout.log")
    d, c = best_decode(res, tag), best_decode(C / "lm" / "lm_results.jsonl", tag)
    keys = ("alpha", "beta", "beam", "general_dev", "religious_dev", "select")
    log(runs, event="candidates", stage="d_lm", scores={n: {k: v[k] for k in keys} for n, v in (("c", c), ("d", d))})
    if d["select"] >= c["select"]:
        log(runs, event="no_gain", stage="d_lm", best="c", select=c["select"])
        return
    sub = lm_test(runs, data, str(D2 / "best"), D2 / "lm", d, "d_lm_test", procs)
    gb = export(D2, exp / "E03d_final", sub, {"chosen": "d", "ckpt": [str(D2 / "best")], **d})
    log(runs, event="exported", stage="d_lm", chosen="d", dest=str(exp / "E03d_final"), gb=gb)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
