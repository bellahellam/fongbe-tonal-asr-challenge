"""E04x: more soup members in the sandbox time left after E04, souped incrementally; export + push every new best.

E04abcs_soup (E04a + E04b + E03c + E04s1, dev 0.08009, public 0.08030) showed that each extra member from the
E03c lineage still helps. Three more clean fine-tunes, varied by start point, seed and SpecAugment:
  E04m1  E04s1-noisy best -> clean 4k, speed perturbation, seed 11
  E04m2  E04a-noisy best  -> clean 4k, speed perturbation, seed 12
  E04m3  E04s1-noisy best -> clean 4k, speed perturbation, SpecAugment 0.1, seed 13
After each member: soup of everything so far (dev logprobs in small batches, LM grid), and export + push to the HF
repo whenever it beats the best dev select by >= MARGIN. After the third, also a variant without E04a (the only
member without speed perturbation). A member starts only if it can finish (with its soup) before --end.

    HF_TOKEN=... python -m asr.pipeline_e04x DATA RUNS /marimo/export "2026-11-30 18:39" 0.08009
"""
from __future__ import annotations

import calendar
import os
import sys
import time
from pathlib import Path

from asr.pipeline import DEV, LM_POOLS, best_decode, export, lm_test, log, run, train_done

CLEAN = "reliable_train,religious_train"
SP = ["--speed-perturb", "0.9,1.0,1.1"]
TAG = f"{LM_POOLS.replace(',', '+')}_o4"
BASE = ["E04a_clean", "E04b_clean_sp", "E03c", "E04s1_clean_sp"]
MEMBERS = [("E04m1", "E04s1_noisy_sp", SP, 11, "0.05"),
           ("E04m2", "E04a_noisy", SP, 12, "0.05"),
           ("E04m3", "E04s1_noisy_sp", SP, 13, "0.1"),
           # added 17:15 UTC after E04m3 (SpecAugment 0.1) broke the plateau: more SpecAugment diversity
           ("E04m4", "E04s1_noisy_sp", SP, 14, "0.15")]
MARGIN = 0.0005
NEED_MIN = 52            # one member (≈ 46 min incl. its eval) + its soup (≈ 4 min) + slack
TAIL_MIN = 12            # export, test decode, push (≈ 3 min) + slack
REPO = "bellah-ellam/fongbe-e03c-ckpt"


def train(runs: Path, data: str, name: str, init: str, extra, seed: int, mask: str):
    out = runs / name
    if train_done(out):
        return
    args = ["asr.train", "--data-dir", data, "--out", out, "--train", CLEAN, *extra,
            "--batch-seconds", "280", "--grad-accum", "1", "--max-steps", "4000", "--lr", "3e-5",
            "--warmup", "300", "--schedule", "cosine", "--max-sec", "20", "--mask-time-prob", mask,
            "--eval-every", "4000", "--workers", "16", "--seed", str(seed)]
    args += ["--resume"] if (out / "last" / "trainer_state.pt").exists() else ["--init-from", runs / init / "best"]
    run(runs, f"{name}_train", args, out / "stdout.log")


def soup_eval(runs: Path, data: str, name: str, members, procs: int):
    from asr.soup import cache_logprobs, make_soup
    d = runs / name
    make_soup([runs / m / "best" for m in members], d / "best")
    cache_logprobs(data, d / "best", DEV.split(","))
    res = d / "lm" / "lm_results.jsonl"
    if not (res.exists() and best_decode(res, TAG)):
        run(runs, f"{name}_lm", ["asr.lm_decode", "--ckpt", d / "best", "--data-dir", data, "--out", d / "lm",
                                 "--sets", DEV, "--lm-pools", LM_POOLS, "--order", "4", "--alphas", "0.3,0.4,0.5",
                                 "--betas", "0.5,1", "--beam", "32", "--procs", procs, "--workers", "8"],
            d / "lm" / "stdout.log")
    return best_decode(res, TAG)


def publish(runs: Path, data: str, exp: Path, name: str, members, r, procs: int):
    from asr.soup import cache_logprobs
    d = runs / name
    if not (exp / name / "submission.csv").exists():
        cache_logprobs(data, d / "best", ["test"])
        sub = lm_test(runs, data, str(d / "best"), d / "lm", r, f"{name}_test", procs)
        gb = export(d, exp / name, sub, {"system": name, "members": members, **r})
        log(runs, event="exported", stage=name, dest=str(exp / name), gb=gb)
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import HfApi
        HfApi(token=token).upload_folder(repo_id=REPO, folder_path=str(exp / name), path_in_repo=name,
                                         repo_type="model",
                                         allow_patterns=["best_fp16/*", "chosen.json", "report.json", "submission.csv"])
        log(runs, event="pushed", stage=name, repo=REPO)


def main(data: str, runs: str, exp: str = "/marimo/export", end: str = "2026-11-30 18:39", best: str = "0.08009",
         procs: int = 16):
    runs_p, exp_p, best_sel = Path(runs), Path(exp), float(best)
    end_t = calendar.timegm(time.strptime(end, "%Y-%m-%d %H:%M"))
    members = list(BASE)

    def consider(name, mem):
        nonlocal best_sel
        r = soup_eval(runs_p, data, name, mem, procs)
        beats = r["select"] < best_sel - MARGIN
        log(runs_p, event="candidate", stage=name, members=mem, best_before=best_sel, beats=beats,
            **{k: r[k] for k in ("alpha", "beta", "general_dev", "religious_dev", "select")})
        if beats:
            publish(runs_p, data, exp_p, name, mem, r, procs)
            best_sel = r["select"]

    for name, init, extra, seed, mask in MEMBERS:
        if not train_done(runs_p / name) and time.time() + NEED_MIN * 60 > end_t - TAIL_MIN * 60:
            log(runs_p, event="skip", stage=name, reason=f"needs ~{NEED_MIN} min before the sandbox ends")
            break
        train(runs_p, data, name, init, extra, seed, mask)
        members.append(name)
        consider(f"E04x{len(members)}_soup", list(members))
    if len(members) == len(BASE) + len(MEMBERS):
        consider(f"E04x{len(members) - 1}sp_soup", [m for m in members if m != "E04a_clean"])
    log(runs_p, event="e04x_done", best=best_sel)


if __name__ == "__main__":
    main(*sys.argv[1:])
