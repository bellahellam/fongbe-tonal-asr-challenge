"""Model soup: average the weights of fine-tunes that share a parent, LM-tune on dev, export if it beats the best.

E04a-clean and E04b-clean-sp both start from E04a-noisy best, so their weights stay in one basin. Uniform weight
averaging is a single model (no CTC spike-timing problem, unlike the frame-level ensembles that failed in E03).
Runs beside the E04 pipeline while it trains, so it keeps GPU memory small: dev logprobs are computed here in
150 s batches and cached where asr.lm_decode looks for them, then lm_decode only runs the CPU beam search.

    python -m asr.soup DATA RUNS [/marimo/export]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from asr.pipeline import DEV, LM_POOLS, best_decode, export, lm_test, log, run

COMBOS = {"E04ab_soup": ["E04a_clean", "E04b_clean_sp"],
          "E04abc_soup": ["E04a_clean", "E04b_clean_sp", "E03c"],
          # round 2, once the spare stage E04s1 (speed perturbation on both stages, from E03c) exists
          "E04abs_soup": ["E04a_clean", "E04b_clean_sp", "E04s1_clean_sp"],
          "E04abcs_soup": ["E04a_clean", "E04b_clean_sp", "E03c", "E04s1_clean_sp"]}
MARGIN = 0.0005
TAG = f"{LM_POOLS.replace(',', '+')}_o4"


def make_soup(srcs, dst: Path):
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    if (dst / "model.safetensors").exists():
        return
    sds = [Wav2Vec2BertForCTC.from_pretrained(s, dtype=torch.float32).state_dict() for s in srcs]
    model = Wav2Vec2BertForCTC.from_pretrained(srcs[0], dtype=torch.float32)
    avg = {k: (sum(sd[k] for sd in sds) / len(sds)) if v.is_floating_point() else v for k, v in sds[0].items()}
    model.load_state_dict(avg)
    model.save_pretrained(dst)
    Wav2Vec2BertProcessor.from_pretrained(srcs[0]).save_pretrained(dst)


@torch.no_grad()
def cache_logprobs(data, ckpt: Path, sets):
    """Dev logprobs in small batches (the pipeline's trainer holds most of the GPU), cached for asr.lm_decode."""
    from torch.utils.data import DataLoader
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    from asr.data import load_pools
    from asr.train import SpeechSet, length_batches, make_collate
    model = processor = None
    for name in sets:
        cache = ckpt.parent / "lm" / f"logprobs_{name}.pt"
        if cache.exists():
            continue
        if model is None:
            processor = Wav2Vec2BertProcessor.from_pretrained(ckpt)
            model = Wav2Vec2BertForCTC.from_pretrained(ckpt, dtype=torch.float32).cuda().eval()
        df = load_pools(data, [name])
        if "duration" not in df or df.duration.isna().any():      # Test.csv has no duration column
            import soundfile as sf
            df["duration"] = df.wav.map(lambda p: sf.info(p).duration)
        batches = length_batches(df.duration.values, np.random.default_rng(0), batch_seconds=150.0, shuffle=False)
        loader = DataLoader(SpeechSet(df, processor, with_labels=False), batch_sampler=batches,
                            collate_fn=make_collate(processor), num_workers=4)
        out = [None] * len(df)
        for b in loader:
            am = b["attention_mask"].cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_features=b["input_features"].cuda(), attention_mask=am).logits
            lp = torch.log_softmax(logits.float(), -1)
            lens = model._get_feat_extract_output_lengths(am.sum(-1)).tolist()
            for j, (i, n) in enumerate(zip(b["idx"].tolist(), lens)):
                out[i] = lp[j, :n].cpu().numpy().astype(np.float16)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, cache)
    del model
    torch.cuda.empty_cache()


def main(data: str, runs: Path, exp: Path = Path("/marimo/export"), best: float = 0.08364, procs: int = 8):
    """best: dev select of the best exported system so far (E03c 0.08364; E04abc_soup 0.08098 after round 1)."""
    target = best - MARGIN
    results = {}
    for name, members in COMBOS.items():
        d = runs / name
        srcs = [runs / m / "best" for m in members]
        if not all((s / "model.safetensors").exists() for s in srcs):
            log(runs, event="skip", stage=name, reason="missing member")
            continue
        t0 = time.time()
        make_soup(srcs, d / "best")
        cache_logprobs(data, d / "best", DEV.split(","))
        log(runs, event="soup", stage=name, members=members, minutes=round((time.time() - t0) / 60, 1))
        res = d / "lm" / "lm_results.jsonl"
        if not (res.exists() and best_decode(res, TAG)):
            run(runs, f"{name}_lm", ["asr.lm_decode", "--ckpt", d / "best", "--data-dir", data, "--out", d / "lm",
                                     "--sets", DEV, "--lm-pools", LM_POOLS, "--order", "4", "--alphas", "0.3,0.4,0.5",
                                     "--betas", "0.5,1", "--beam", "32", "--procs", procs, "--workers", "4"],
                d / "lm" / "stdout.log")
        r = best_decode(res, TAG)
        results[name] = r
        log(runs, event="candidate", stage=name, **{k: r[k] for k in ("alpha", "beta", "general_dev", "religious_dev",
                                                                      "select")}, target=target,
            beats=r["select"] < target)
    if not results:
        return
    name = min(results, key=lambda k: results[k]["select"])
    r = results[name]
    if r["select"] >= target or (exp / name / "submission.csv").exists():
        return
    d = runs / name
    cache_logprobs(data, d / "best", ["test"])
    sub = lm_test(runs, data, str(d / "best"), d / "lm", r, f"{name}_test", procs)
    gb = export(d, exp / name, sub, {"system": name, "members": COMBOS[name], **r})
    log(runs, event="exported", stage=name, dest=str(exp / name), gb=gb)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/marimo/export"),
         float(sys.argv[4]) if len(sys.argv) > 4 else 0.08364)
