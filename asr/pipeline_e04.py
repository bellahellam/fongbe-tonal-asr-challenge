"""E04: one molab session from the uploaded E03c checkpoint (plan: reports/E04_PLAN.md).

Stages (each is skipped when its outputs exist, so a relaunch in the same sandbox resumes):
  c_join     upload parts -> RUNS/E03c/best (fp32), via asr.ckpt_tools
  c_verify   LM decode of dev at E03c's setting (alpha 0.4, beta 0.5); stop unless it is E03c
  c_report   error report on E03c's dev output (asr.error_report) -> export E04_error_report
  prep       re-score + re-tone the uncertain pools with E03c
  E04a       E03c -> noisy (E03c tones) 5k -> clean 4k; LM tune; export if it beats the best so far
  E04b       E04a noisy best -> clean 4k with speed perturbation; LM tune; export if best
  spare      B2 (third re-tone cycle) if E04a gained and E04b did not beat it, else B1 (speed perturbation on both
             stages, from E03c); skipped when it would not finish before --end
  final      the dev-best E04 recipe's clean stage again with general_dev + religious_dev added (holdouts stay out),
             checked on the holdouts against its dev-free twin and E03c; exported only if not worse than both
Every export goes to EXPORT/<name> as soon as it exists. "Beats" = dev select (with LM) lower by >= MIN_GAIN.

    python -m asr.pipeline_e04 --data-dir DATA --runs RUNS --export /marimo/export --upload UPLOAD \
        --end "2026-12-01 17:55"
"""
from __future__ import annotations

import argparse
import calendar
import json
import shutil
import sys
import time
from pathlib import Path

from asr.pipeline import DEV, LM_POOLS, best_decode, export, lm_test, log, run, train_done

NOISY = "reliable_train,religious_train,uncertain_p1,uncertain_p2,uncertain_p3"
CLEAN = "reliable_train,religious_train"
DEV_POOLS = DEV                                   # general_dev,religious_dev
HOLD = "general_holdout,religious_holdout"
SP = ["--speed-perturb", "0.9,1.0,1.1"]
TAG = f"{LM_POOLS.replace(',', '+')}_o4"
FINAL_LM = f"{LM_POOLS},{DEV_POOLS}"
FINAL_TAG = f"{FINAL_LM.replace(',', '+')}_o4"
MIN_GAIN = 0.0005
# dev scores with the LM at each system's best setting (EXPERIMENT_LOG, 2026-11-29): general_dev, religious_dev
REFS = {"E03a": (0.11075, 0.03146), "E03b": (0.11033, 0.03185), "E03c": (0.10865, 0.02953)}
E03C_SELECT = 0.08333
STEPS = {"noisy": 5000, "clean": 4000}
MINUTES = {"noisy": 75, "clean": 60, "prep": 35, "lm": 15}   # observed E03 pace + evals, rounded up


class Ctx:
    def __init__(self, a):
        self.data, self.runs, self.exp, self.procs = a.data_dir, Path(a.runs), Path(a.export), a.procs
        self.upload = a.upload
        self.end = calendar.timegm(time.strptime(a.end, "%Y-%m-%d %H:%M")) if a.end else None
        self.margin = a.margin_min * 60

    def fits(self, minutes, stage):
        if self.end is None or time.time() + minutes * 60 <= self.end - self.margin:
            return True
        log(self.runs, event="skip", stage=stage, reason=f"needs ~{minutes} min, sandbox ends before that")
        return False


def train(x: Ctx, out: Path, init: Path, pools: str, steps: int, every: int, stage: str, extra=()):
    if train_done(out):
        return
    args = ["asr.train", "--data-dir", x.data, "--out", out, "--train", pools, *extra,
            "--batch-seconds", "280", "--grad-accum", "1", "--max-steps", steps, "--lr", "3e-5",
            "--warmup", "300", "--schedule", "cosine", "--max-sec", "20", "--mask-time-prob", "0.05",
            "--eval-every", every, "--workers", "16"]
    args += ["--resume"] if (out / "last" / "trainer_state.pt").exists() else ["--init-from", init]
    run(x.runs, stage, args, out / "stdout.log")


def prep(x: Ctx, ckpt: Path, P: Path, stage: str):
    if (P / "retoned.csv").exists():
        return
    if not (P / "ids_keep.json").exists():
        run(x.runs, f"{stage}_score", ["asr.score_pool", "--ckpt", ckpt, "--data-dir", x.data, "--out", P,
                                       "--thr", "0.4", "--workers", "16"], P / "stdout.log")
    run(x.runs, f"{stage}_retone", ["asr.relabel_tones", "--scores", P / "scores.csv", "--data-dir", x.data,
                                    "--out", P / "retoned.csv"], P / "stdout.log")
    s = json.loads((P / "summary.json").read_text())
    log(x.runs, event="prep", stage=stage, ids_total=s["ids_total"],
        kept={k: [v["kept_utts"], v["kept_hours"]] for k, v in s["pools"].items()})


def lm_tune(x: Ctx, run_dir: Path, alphas: str, betas: str, stage: str):
    res = run_dir / "lm" / "lm_results.jsonl"
    if not (res.exists() and best_decode(res, TAG)):
        run(x.runs, stage, ["asr.lm_decode", "--ckpt", run_dir / "best", "--data-dir", x.data, "--out", run_dir / "lm",
                            "--sets", DEV, "--lm-pools", LM_POOLS, "--order", "4", "--alphas", alphas,
                            "--betas", betas, "--beam", "32", "--procs", x.procs, "--workers", "8"],
            run_dir / "lm" / "stdout.log")
    return best_decode(res, TAG)


def short(rec):
    return {k: rec[k] for k in ("alpha", "beta", "general_dev", "religious_dev", "select")}


class Board:
    """The best dev system so far; exports a candidate as soon as it beats it."""

    def __init__(self, x: Ctx, rec):
        self.x, self.name, self.rec = x, "E03c", rec
        self.scores = {"E03c": short(rec)}

    def consider(self, name: str, run_dir: Path, rec):
        x = self.x
        self.scores[name] = short(rec)
        gain = rec["select"] < self.rec["select"] - MIN_GAIN
        log(x.runs, event="candidate", stage=name, **short(rec), best_before=self.name,
            best_select=self.rec["select"], beats=gain)
        if not gain:
            return False
        dest = x.exp / name
        if not (dest / "submission.csv").exists():
            sub = lm_test(x.runs, x.data, str(run_dir / "best"), run_dir / "lm", rec, f"{name}_test", x.procs)
            gb = export(run_dir, dest, sub, {"system": name, "ckpt": [str(run_dir / "best")], **rec})
            log(x.runs, event="exported", stage=name, dest=str(dest), gb=gb)
        self.name, self.rec = name, rec
        return True


def holdout_scores(x: Ctx, ckpt: Path, out: Path, alpha: float, beta: float, stage: str):
    """Holdout select per LM tag. Confirmation only: these numbers never feed best_decode."""
    res = out / "lm_results.jsonl"

    def read():
        got = {}
        if res.exists():
            for l in res.read_text().splitlines():
                r = json.loads(l)
                if r.get("event") == "decode" and isinstance(r.get("general_holdout"), float):
                    got[r["lm"]] = {k: r[k] for k in ("general_holdout", "religious_holdout", "select")}
        return got

    if not {TAG, FINAL_TAG} <= set(read()):
        run(x.runs, stage, ["asr.lm_decode", "--ckpt", ckpt, "--data-dir", x.data, "--out", out, "--sets", HOLD,
                            "--lm-pools", f"{LM_POOLS};{FINAL_LM}", "--order", "4", "--alphas", alpha,
                            "--betas", beta, "--beam", "32", "--procs", x.procs, "--workers", "8"], out / "stdout.log")
    return read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--export", default="/marimo/export")
    ap.add_argument("--upload", required=True, help="folder with the checkpoint parts + manifest.json")
    ap.add_argument("--end", default="", help="sandbox end, UTC 'YYYY-MM-DD HH:MM' (skips stages that cannot finish)")
    ap.add_argument("--margin-min", type=int, default=30)
    ap.add_argument("--procs", type=int, default=16)
    x = Ctx(ap.parse_args())
    R = x.runs
    R.mkdir(parents=True, exist_ok=True)
    C = R / "E03c"

    # 0. checkpoint
    if not (C / "best" / "model.safetensors").exists():
        run(R, "c_join", ["asr.ckpt_tools", "join", x.upload, C / "best"], R / "c_join.log")
        shutil.rmtree(C / "best_fp16", ignore_errors=True)

    # 0a. is it E03c?
    c = lm_tune(x, C, "0.4", "0.5", "c_verify")
    near = min(REFS, key=lambda k: (REFS[k][0] - c["general_dev"]) ** 2 + (REFS[k][1] - c["religious_dev"]) ** 2)
    ok = near == "E03c" and abs(c["select"] - E03C_SELECT) <= 0.001
    log(R, event="verify", stage="c_verify", nearest=near, ok=ok, **short(c))
    if not ok:
        log(R, event="failed", stage="c_verify", tail=[f"uploaded checkpoint looks like {near}, select {c['select']}"])
        sys.exit(1)
    board = Board(x, c)

    # 0b. error report on E03c's dev output
    rep = R / "E04_report" / "error_report.json"
    if not rep.exists():
        preds = ",".join(f"{s}={C / 'lm' / f'pred_{s}_{TAG}_a0.4_b0.5.csv'}" for s in DEV.split(","))
        run(R, "c_report", ["asr.error_report", "--data-dir", x.data, "--preds", preds, "--out", rep],
            rep.parent / "stdout.log")
        (x.exp / "E04_error_report").mkdir(parents=True, exist_ok=True)
        shutil.copy(rep, x.exp / "E04_error_report" / rep.name)

    # 1. re-score + re-tone with E03c
    P = R / "E04_prep"
    prep(x, C / "best", P, "prep")
    noisy_args = lambda p: ["--subset-ids", p / "ids_keep.json", "--label-override", p / "retoned.csv"]  # noqa: E731

    # 2. E04a: noisy (E03c tones) -> clean
    A1, A2 = R / "E04a_noisy", R / "E04a_clean"
    train(x, A1, C / "best", NOISY, STEPS["noisy"], STEPS["noisy"], "a_noisy", noisy_args(P))
    train(x, A2, A1 / "best", CLEAN, STEPS["clean"], 1000, "a_clean")
    a = lm_tune(x, A2, "0.3,0.4,0.5", "0.5,1", "a_lm")
    board.consider("E04a", A2, a)

    # 3. E04b: same start, clean stage with speed perturbation
    B2 = R / "E04b_clean_sp"
    if train_done(B2) or x.fits(MINUTES["clean"] + MINUTES["lm"] + MINUTES["clean"] + MINUTES["lm"], "b_clean_sp"):
        train(x, B2, A1 / "best", CLEAN, STEPS["clean"], 1000, "b_clean_sp", SP)
        b = lm_tune(x, B2, "0.3,0.4,0.5", "0.5,1", "b_lm")
        board.consider("E04b", B2, b)
    recipes = {"E04a": (A2, A1 / "best", [])}
    if train_done(B2):
        recipes["E04b"] = (B2, A1 / "best", SP)

    # 4. spare time: B2 (third re-tone cycle) or B1 (speed perturbation on both stages)
    sc = board.scores
    third = sc["E04a"]["select"] < sc["E03c"]["select"] - MIN_GAIN and \
        not ("E04b" in sc and sc["E04b"]["select"] < sc["E04a"]["select"] - MIN_GAIN)
    name = "E04s2" if third else "E04s1"
    S1, S2 = (R / "E04s2_noisy", R / "E04s2_clean") if third else (R / "E04s1_noisy_sp", R / "E04s1_clean_sp")
    need = (MINUTES["prep"] if third else 0) + MINUTES["noisy"] + MINUTES["clean"] + 2 * MINUTES["lm"] + \
        MINUTES["clean"] + MINUTES["lm"]                     # + the final stage after it
    log(R, event="spare_choice", stage="spare", choice=name, reason="E04a gained, E04b did not beat it" if third
        else "speed perturbation on both stages")
    if train_done(S2) or x.fits(need, name):
        if third:
            P2 = R / "E04_prep2"
            prep(x, A2 / "best", P2, "prep2")
            train(x, S1, A2 / "best", NOISY, STEPS["noisy"], STEPS["noisy"], "s_noisy", noisy_args(P2))
            train(x, S2, S1 / "best", CLEAN, STEPS["clean"], 1000, "s_clean")
            recipes[name] = (S2, S1 / "best", [])
        else:
            train(x, S1, C / "best", NOISY, STEPS["noisy"], STEPS["noisy"], "s_noisy", noisy_args(P) + SP)
            train(x, S2, S1 / "best", CLEAN, STEPS["clean"], 1000, "s_clean", SP)
            recipes[name] = (S2, S1 / "best", SP)
        s = lm_tune(x, S2, "0.3,0.4,0.5", "0.5,1", "s_lm")
        board.consider(name, S2, s)

    # 5. final: the dev-best E04 recipe's clean stage + dev data, confirmed on the holdouts
    win = min(recipes, key=lambda k: sc[k]["select"])
    twin, init, flags = recipes[win]
    F = R / "E04_final"
    if not (x.exp / "E04_final" / "submission.csv").exists() and \
            (train_done(F) or x.fits(MINUTES["clean"] + MINUTES["lm"], "final")):
        al, be = sc[win]["alpha"], sc[win]["beta"]
        train(x, F, init, f"{CLEAN},{DEV_POOLS}", STEPS["clean"], STEPS["clean"], "final_train",
              [*flags, "--eval-sets", HOLD, "--select-weights", "general_holdout:0.68,religious_holdout:0.32"])
        H = R / "E04_holdout"
        h = {"E03c": holdout_scores(x, C / "best", H / "E03c", sc["E03c"]["alpha"], sc["E03c"]["beta"], "hold_c"),
             win: holdout_scores(x, twin / "best", H / win, al, be, "hold_twin"),
             "final": holdout_scores(x, F / "best", H / "final", al, be, "hold_final")}
        f, t, c_h = h["final"][FINAL_TAG]["select"], h[win][TAG]["select"], h["E03c"][TAG]["select"]
        ok = f <= min(t, c_h)
        log(R, event="holdout", stage="final", recipe=win, final_with_dev_lm=f, twin=t, e03c=c_h, ok=ok, all=h)
        if ok:
            ch = {"alpha": al, "beta": be, "beam": 32}
            run(R, "final_test", ["asr.lm_decode", "--ckpt", F / "best", "--data-dir", x.data, "--out", F / "lm",
                                  "--sets", "test", "--lm-pools", FINAL_LM, "--order", "4", "--alphas", al,
                                  "--betas", be, "--beam", 32, "--procs", x.procs, "--workers", "8"],
                F / "lm" / "stdout.log")
            sub = F / "lm" / f"test_{FINAL_TAG}_a{float(al)}_b{float(be)}"
            gb = export(F, x.exp / "E04_final", sub, {"system": "E04_final", "recipe": win, "lm": FINAL_TAG,
                                                       "holdout": h, **ch})
            log(R, event="exported", stage="final", dest=str(x.exp / "E04_final"), gb=gb)
    log(R, event="e04_done", best=board.name, scores=board.scores)


if __name__ == "__main__":
    main()
