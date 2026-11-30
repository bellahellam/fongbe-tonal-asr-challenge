"""Fine-tune a w2v-BERT 2.0 CTC model on the tonal NFD character targets.

Defaults follow starter_notebook.ipynb (same model, targets, tokenizer, optimiser, schedule); every departure is a flag.

    python -m asr.train --data-dir DATA --out runs/E00 --train reliable_train --subset-ids ids.json \
        --batch-size 4 --grad-accum 4 --max-steps 2000 --lr 5e-5 --warmup 300 --max-sec 15
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from asr.data import load_pools
from asr.metrics import evaluate

DEFAULT_MODEL = "facebook/w2v-bert-2.0"
ALL_TEXT_POOLS = ["reliable_train", "religious_all", "uncertain_p1", "uncertain_p2", "uncertain_p3"]


# ---------------------------------------------------------------- tokenizer
def build_vocab(data_dir, path: Path):
    """Fixed symbol inventory over ALL training transcripts, so every experiment shares one output layer."""
    df = load_pools(data_dir, ALL_TEXT_POOLS, require_audio=False)
    chars = sorted(set("".join(df.target)) - {" "})
    vocab = {c: i for i, c in enumerate(chars)}
    vocab["|"] = len(vocab); vocab["[UNK]"] = len(vocab); vocab["[PAD]"] = len(vocab)
    path.write_text(json.dumps(vocab, ensure_ascii=False))
    return vocab


def make_processor(vocab_path: Path, model_name: str):
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertProcessor, Wav2Vec2CTCTokenizer
    tok = Wav2Vec2CTCTokenizer(str(vocab_path), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|",
                               bos_token=None, eos_token=None)
    fe = SeamlessM4TFeatureExtractor.from_pretrained(model_name)
    return Wav2Vec2BertProcessor(feature_extractor=fe, tokenizer=tok)


# ---------------------------------------------------------------- data
def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == 16000, (path, sr)
    return audio if audio.ndim == 1 else audio.mean(axis=1)


def change_speed(audio, factor: float):
    """Kaldi-style speed perturbation: resample so the clip plays `factor` times faster (tempo and pitch change)."""
    if factor == 1.0:
        return audio
    from scipy.signal import resample_poly
    r = Fraction(1 / factor).limit_denominator(100)    # output length = input length / factor
    return resample_poly(audio, r.numerator, r.denominator).astype(np.float32)


class SpeechSet(Dataset):
    def __init__(self, df, processor, with_labels=True):
        self.paths = df.wav.tolist()
        self.texts = df.target.tolist() if with_labels else None
        self.p = processor
        self.speed = None          # per-utterance factors, redrawn each epoch by the training loop (None = off)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        audio = load_audio(self.paths[i])
        if self.speed is not None:
            audio = change_speed(audio, float(self.speed[i]))
        feats = self.p.feature_extractor(audio, sampling_rate=16000).input_features[0]
        item = {"input_features": feats, "idx": i}
        if self.texts is not None:
            item["labels"] = self.p.tokenizer(self.texts[i]).input_ids
        return item


def make_collate(processor):
    def collate(items):
        batch = processor.pad([{"input_features": x["input_features"]} for x in items], padding=True,
                              return_tensors="pt")
        batch["idx"] = torch.tensor([x["idx"] for x in items])
        if "labels" in items[0]:
            lab = processor.pad(labels=[{"input_ids": x["labels"]} for x in items], padding=True, return_tensors="pt")
            batch["labels"] = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
        return batch
    return collate


def length_batches(durations, rng, batch_size=None, batch_seconds=None, shuffle=True):
    """Batches of similar length. Fixed `batch_size` (starter) or dynamic `batch_seconds` of padded audio."""
    d = np.asarray(durations, dtype=float)
    noise = rng.uniform(-0.25, 0.25, len(d)) if shuffle else 0.0
    order = np.argsort(d + noise)
    batches, cur, cur_max = [], [], 0.0
    for i in order:
        if batch_size:
            cur.append(int(i))
            if len(cur) == batch_size:
                batches.append(cur); cur = []
            continue
        m = max(cur_max, d[i])
        if cur and m * (len(cur) + 1) > batch_seconds:
            batches.append(cur); cur, m = [], d[i]
        cur.append(int(i)); cur_max = m
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------- eval
@torch.no_grad()
def transcribe(model, processor, df, device, batch_seconds=600.0, workers=8):
    model.eval()
    ds = SpeechSet(df, processor, with_labels=False)
    batches = length_batches(df.duration.values, np.random.default_rng(0), batch_seconds=batch_seconds, shuffle=False)
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=make_collate(processor), num_workers=workers)
    out = [""] * len(df)
    for b in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_features=b["input_features"].to(device),
                           attention_mask=b["attention_mask"].to(device)).logits
        # decode only each utterance's valid frames: padded frames can emit junk symbols at the end of short clips
        lens = model._get_feat_extract_output_lengths(b["attention_mask"].sum(-1)).tolist()
        ids = logits.argmax(-1).cpu()
        texts = processor.batch_decode([ids[j, :n].tolist() for j, n in enumerate(lens)], skip_special_tokens=True)
        for i, t in zip(b["idx"].tolist(), texts):
            out[i] = t
    return out


def run_eval(model, processor, eval_sets, device, out_dir, step, workers):
    res = {}
    for name, df in eval_sets.items():
        t0 = time.time()
        hyps = transcribe(model, processor, df, device, workers=workers)
        m = evaluate(df.transcription.tolist(), hyps)
        m["seconds"] = round(time.time() - t0, 1)
        res[name] = m
        pd.DataFrame({"id": df.id, "transcription": hyps}).to_csv(out_dir / f"pred_{name}_step{step}.csv", index=False)
    return res


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--train", default="reliable_train", help="comma-separated pools (see asr.data.load_pool)")
    ap.add_argument("--subset-ids", help="JSON list of ids to keep in the training pools")
    ap.add_argument("--eval-sets", default="general_dev,religious_dev")
    ap.add_argument("--max-sec", type=float, default=15.0)
    ap.add_argument("--batch-size", type=int, default=0, help="fixed utterances per batch (starter: 4)")
    ap.add_argument("--batch-seconds", type=float, default=0, help="dynamic batching by padded seconds")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--schedule", choices=["linear", "cosine"], default="linear")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--mask-time-prob", type=float, default=0.0)
    ap.add_argument("--mask-feature-prob", type=float, default=0.0)
    ap.add_argument("--speed-perturb", default="",
                    help="comma-separated speed factors drawn uniformly per utterance and epoch, e.g. 0.9,1.0,1.1")
    ap.add_argument("--layerdrop", type=float, default=0.0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-limit", type=int, default=0, help="score only the first N utterances of each eval set")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--label-override", help="CSV id,target replacing training targets (e.g. asr.relabel_tones)")
    ap.add_argument("--init-from", help="warm start: load weights (and vocab) from this checkpoint, fresh optimiser")
    ap.add_argument("--select-weights", default="general_dev:0.68,religious_dev:0.32",
                    help="model selection = weighted mean of eval wwer (≈ test share of general/religious)")
    a = ap.parse_args()
    assert bool(a.batch_size) != bool(a.batch_seconds), "use exactly one of --batch-size / --batch-seconds"

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = open(out / "metrics.jsonl", "a")

    def emit(rec):
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    vocab_path = out / "vocab.json"
    if not vocab_path.exists() and a.init_from:
        vocab_path.write_text((Path(a.init_from) / "vocab.json").read_text())
    if not vocab_path.exists():
        build_vocab(a.data_dir, vocab_path)
    processor = make_processor(vocab_path, a.model)

    overlap = set(a.train.split(",")) & set(a.eval_sets.split(","))
    assert not overlap, f"eval sets are also training pools: {overlap} (use the *_holdout sets)"
    speeds = [float(x) for x in a.speed_perturb.split(",") if x.strip()]
    train_df = load_pools(a.data_dir, a.train.split(","), a.subset_ids, a.max_sec)
    if a.label_override:
        ov = pd.read_csv(a.label_override, keep_default_na=False).set_index("id").target
        hit = train_df.id.isin(ov.index)
        before = train_df.loc[hit, "target"].copy()
        train_df.loc[hit, "target"] = train_df.loc[hit, "id"].map(ov)
        emit({"event": "label_override", "file": a.label_override, "replaced": int(hit.sum()),
              "changed": int((train_df.loc[hit, "target"] != before).sum())})
    train_df = train_df[train_df.target != ""].reset_index(drop=True)
    eval_sets = {n: load_pools(a.data_dir, [n]) for n in a.eval_sets.split(",") if n}
    if a.eval_limit:
        eval_sets = {n: d.head(a.eval_limit) for n, d in eval_sets.items()}
    emit({"event": "data", "train_utts": len(train_df), "train_hours": round(train_df.duration.sum() / 3600, 2),
          "train_pools": train_df.pool.value_counts().to_dict(),
          "eval": {n: [len(d), round(d.duration.sum() / 3600, 2)] for n, d in eval_sets.items()}})

    from transformers import Wav2Vec2BertForCTC, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
    resuming = a.resume and (out / "last").exists()
    src = out / "last" if resuming else (a.init_from or a.model)
    model = Wav2Vec2BertForCTC.from_pretrained(
        src, dtype=torch.float32, attention_dropout=0.0, hidden_dropout=0.0, feat_proj_dropout=0.0,
        mask_time_prob=a.mask_time_prob,
        mask_feature_prob=a.mask_feature_prob, layerdrop=a.layerdrop, ctc_loss_reduction="mean",
        ctc_zero_infinity=True, add_adapter=True, pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer)).to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched_fn = get_cosine_schedule_with_warmup if a.schedule == "cosine" else get_linear_schedule_with_warmup
    sched = sched_fn(opt, a.warmup, a.max_steps)
    step, best = 0, float("inf")
    if resuming and (out / "last" / "trainer_state.pt").exists():
        st = torch.load(out / "last" / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); step = st["step"]; best = st["best"]
    emit({"event": "model", "params_M": round(n_params / 1e6, 1), "resumed_step": step, "init": str(src),
          "device": str(device),
          "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None})

    weights = {k: float(v) for k, v in (x.split(":") for x in a.select_weights.split(","))}
    collate = make_collate(processor)
    train_set = SpeechSet(train_df, processor)
    rng = np.random.default_rng(a.seed + step)
    model.train()
    t0, micro, losses, audio_s, epoch = time.time(), 0, [], 0.0, 0
    while step < a.max_steps:
        durations = train_df.duration.values
        if speeds:
            train_set.speed = rng.choice(speeds, len(train_df))
            durations = durations / train_set.speed    # batch by the perturbed length
        batches = length_batches(durations, rng, a.batch_size or None, a.batch_seconds or None)
        loader = DataLoader(train_set, batch_sampler=batches, collate_fn=collate, num_workers=a.workers,
                            persistent_workers=False, prefetch_factor=4 if a.workers else None)
        for b in loader:
            audio_s += float(train_df.duration.values[b["idx"].numpy()].sum())
            b = {k: v.to(device) for k, v in b.items() if k != "idx"}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(**b).loss / a.grad_accum
            loss.backward()
            losses.append(loss.item() * a.grad_accum)
            micro += 1
            if micro % a.grad_accum:
                continue
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if step % a.log_every == 0:
                el = time.time() - t0
                emit({"event": "train", "step": step, "epoch": epoch, "loss": round(float(np.mean(losses)), 4),
                      "grad_norm": round(float(gnorm), 3), "lr": sched.get_last_lr()[0],
                      "audio_h_seen": round(audio_s / 3600, 2), "elapsed_min": round(el / 60, 1),
                      "audio_h_per_h": round(audio_s / el, 1),
                      "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if device.type == "cuda" else None})
                losses = []
            if step % a.eval_every == 0 or step >= a.max_steps:
                res = run_eval(model, processor, eval_sets, device, out, step, a.workers)
                sel = sum(w * res[k]["wwer"] for k, w in weights.items() if k in res) / \
                    max(1e-9, sum(w for k, w in weights.items() if k in res))
                emit({"event": "eval", "step": step, "select": round(sel, 5),
                      **{k: {m: (round(v, 5) if isinstance(v, float) else v) for m, v in r.items()}
                         for k, r in res.items()}})
                if sel < best:
                    best = sel
                    model.save_pretrained(out / "best"); processor.save_pretrained(out / "best")
                    (out / "best" / "eval.json").write_text(json.dumps({"step": step, "select": sel, **res}, indent=1))
                model.save_pretrained(out / "last"); processor.save_pretrained(out / "last")
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best},
                           out / "last" / "trainer_state.pt")
                model.train()
            if step >= a.max_steps:
                break
        epoch += 1
    emit({"event": "done", "step": step, "best_select": best, "elapsed_min": round((time.time() - t0) / 60, 1)})


if __name__ == "__main__":
    main()
