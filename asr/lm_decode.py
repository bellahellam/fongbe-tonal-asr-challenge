"""CTC beam search with the word n-gram LM: tune on dev sets, then decode any pool (Test.csv -> submission).

    # tune (logits are cached in --out, so re-runs only redo the search)
    python -m asr.lm_decode --ckpt runs/E01/best --data-dir DATA --out runs/E01/lm --sets general_dev,religious_dev \
        --lm-pools reliable_train,religious_train --alphas 0.3,0.5,0.8 --betas 0,1,2 --limit 800
    # apply
    python -m asr.lm_decode --ckpt ... --out ... --sets test --alphas 0.5 --betas 1 --lm-pools ...
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import asr  # noqa: F401
from asr.data import load_pools
from asr.lm import KneserNeyLM, ctc_labels, make_pyctc_lm
from asr.metrics import weighted_wer

_DEC = {}


@torch.no_grad()
def compute_logprobs(model, processor, df, device, workers=8):
    from torch.utils.data import DataLoader
    from asr.train import SpeechSet, length_batches, make_collate
    model.eval()
    batches = length_batches(df.duration.values, np.random.default_rng(0), batch_seconds=600.0, shuffle=False)
    loader = DataLoader(SpeechSet(df, processor, with_labels=False), batch_sampler=batches,
                        collate_fn=make_collate(processor), num_workers=workers)
    out = [None] * len(df)
    for b in loader:
        am = b["attention_mask"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_features=b["input_features"].to(device), attention_mask=am).logits
        lp = torch.log_softmax(logits.float(), -1)
        lens = model._get_feat_extract_output_lengths(am.sum(-1)).tolist()
        for j, (i, n) in enumerate(zip(b["idx"].tolist(), lens)):
            out[i] = lp[j, :n].cpu().numpy().astype(np.float16)
    return out


def _init_worker(lm_path, labels, alpha, beta, beam):
    from pyctcdecode import BeamSearchDecoderCTC, Alphabet
    lm = KneserNeyLM.load(lm_path)
    _DEC["d"] = BeamSearchDecoderCTC(Alphabet.build_alphabet(labels), make_pyctc_lm(lm, alpha, beta))
    _DEC["beam"] = beam


def _decode(lp):
    return _DEC["d"].decode(lp.astype(np.float32), beam_width=_DEC["beam"]).strip()


def average_logprobs(per_ckpt):
    """Frame-level ensemble of CTC models with the same vocabulary and frame rate: mean of probabilities."""
    out = []
    for frames in zip(*per_ckpt):
        n = min(len(f) for f in frames)
        x = np.stack([f[:n].astype(np.float32) for f in frames])
        m = x.max(0)
        out.append((m + np.log(np.exp(x - m).mean(0))).astype(np.float16))
    return out


def greedy(lps, labels):
    outs = []
    for lp in lps:
        ids = lp.argmax(-1)
        keep = [i for k, i in enumerate(ids) if (k == 0 or i != ids[k - 1])]
        outs.append(" ".join("".join(labels[i] for i in keep).split()))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint dir; comma-separated = frame-level ensemble")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="general_dev,religious_dev")
    ap.add_argument("--lm-pools", default="reliable_train,religious_train",
                    help="pools whose transcripts train the LM; ';' separates variants to compare")
    ap.add_argument("--lm-label-override", default="",
                    help="CSV id,target replacing LM text of those ids (e.g. re-toned uncertain labels); tag gets _rt")
    ap.add_argument("--lm-subset-ids", default="",
                    help="JSON id list: keep only these ids from uncertain_* pools in the LM text")
    ap.add_argument("--order", default="3", help="n-gram order(s), comma-separated")
    ap.add_argument("--alphas", default="0.3,0.5,0.8")
    ap.add_argument("--betas", default="0,1,2")
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="tune on the first N utterances of each set (0 = all)")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "lm_results.jsonl", "a")

    def emit(rec):
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    ckpts = [Path(c) for c in a.ckpt.split(",")]
    processor = Wav2Vec2BertProcessor.from_pretrained(ckpts[0])
    labels = ctc_labels(processor)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = {}
    for name in a.sets.split(","):
        df = load_pools(a.data_dir, [name])
        if "duration" not in df or df.duration.isna().any():
            import soundfile as sf
            df["duration"] = df.wav.map(lambda p: sf.info(p).duration)
        per_ckpt = []
        for ck in ckpts:
            # cache next to the run: <run>/lm/logprobs_<set>[_<ckpt>].pt (E01's existing cache is reused)
            cache = ck.parent / "lm" / (f"logprobs_{name}.pt" if ck.name == "best" else f"logprobs_{name}_{ck.name}.pt")
            if cache.exists():
                per_ckpt.append(torch.load(cache, weights_only=False))
                continue
            cache.parent.mkdir(parents=True, exist_ok=True)
            model = Wav2Vec2BertForCTC.from_pretrained(ck, dtype=torch.float32).to(device)
            t0 = time.time()
            lps = compute_logprobs(model, processor, df, device, a.workers)
            torch.save(lps, cache)
            del model
            torch.cuda.empty_cache()
            emit({"event": "logprobs", "ckpt": str(ck), "set": name, "utts": len(df),
                  "seconds": round(time.time() - t0, 1)})
            per_ckpt.append(lps)
        lps = per_ckpt[0] if len(per_ckpt) == 1 else average_logprobs(per_ckpt)
        if a.limit and name != "test":
            df, lps = df.head(a.limit), lps[:a.limit]
        sets[name] = (df, lps)

    for name, (df, lps) in sets.items():
        if name != "test":
            emit({"event": "greedy", "set": name, "utts": len(df),
                  "wwer": round(weighted_wer(df.transcription.tolist(), greedy(lps, labels))[0]["wwer"], 5)})

    alphas = [float(x) for x in a.alphas.split(",")]
    betas = [float(x) for x in a.betas.split(",")]
    ctx = mp.get_context("fork")
    for variant in a.lm_pools.split(";"):
        for order in [int(x) for x in a.order.split(",")]:
            tag = f"{variant.replace(',', '+')}{'_rt' if a.lm_label_override else ''}_o{order}"
            lm_path = out / f"lm_{tag}.pkl"
            if not lm_path.exists():
                t0 = time.time()
                tdf = load_pools(a.data_dir, variant.split(","), require_audio=False)
                if a.lm_subset_ids:
                    keep = set(json.loads(Path(a.lm_subset_ids).read_text()))
                    tdf = tdf[~tdf.pool.str.startswith("uncertain_") | tdf.id.isin(keep)]
                if a.lm_label_override:
                    ov = pd.read_csv(a.lm_label_override, keep_default_na=False).set_index("id").target
                    hit = tdf.id.isin(ov.index)
                    tdf.loc[hit, "target"] = tdf.loc[hit, "id"].map(ov)
                texts = tdf.target.tolist()
                lm = KneserNeyLM(order).fit([t for t in texts if t])
                ppl = {n: round(lm.perplexity(d.target.tolist()), 1) for n, (d, _) in sets.items() if n != "test"}
                lm.save(lm_path)
                emit({"event": "lm", "lm": tag, "sentences": len(texts), "vocab": len(lm.vocab), "dev_ppl": ppl,
                      "seconds": round(time.time() - t0, 1)})
            for alpha in alphas:
                for beta in betas:
                    t0 = time.time()
                    with ctx.Pool(a.procs, _init_worker, (str(lm_path), labels, alpha, beta, a.beam)) as pool:
                        res = {}
                        for name, (df, lps) in sets.items():
                            hyps = pool.map(_decode, lps, chunksize=8)
                            if name == "test":
                                write_submission(a.data_dir, df, hyps, out / f"test_{tag}_a{alpha}_b{beta}")
                                res[name] = "written"
                            else:
                                res[name] = round(weighted_wer(df.transcription.tolist(), hyps)[0]["wwer"], 5)
                                pd.DataFrame({"id": df.id, "transcription": hyps}).to_csv(
                                    out / f"pred_{name}_{tag}_a{alpha}_b{beta}.csv", index=False)
                    sel = None
                    for split in ("dev", "holdout"):    # holdout: final confirmation only, never for tuning
                        g, r = res.get(f"general_{split}"), res.get(f"religious_{split}")
                        if isinstance(g, float) and isinstance(r, float):
                            sel = round(0.68 * g + 0.32 * r, 5)
                            break
                    emit({"event": "decode", "lm": tag, "alpha": alpha, "beta": beta, "beam": a.beam, **res,
                          "select": sel, "seconds": round(time.time() - t0, 1)})


def write_submission(data_dir, df, hyps, out_dir):
    from asr.transcribe import check_submission
    from syllabify import syllabify
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": df.id, "transcription": hyps}).to_csv(out_dir / "test_plain.csv", index=False)
    pd.DataFrame({"ID": df.id, "Target": [syllabify(h) for h in hyps]}).to_csv(out_dir / "submission.csv", index=False)
    sample = pd.read_csv(Path(data_dir) / "SampleSubmission.csv", keep_default_na=False)
    back = pd.read_csv(out_dir / "submission.csv", keep_default_na=False)
    rep = {"utterances": len(back), "checks": check_submission(back, sample) or "all passed",
           "empty_targets": int((back.Target == "").sum())}
    (out_dir / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
