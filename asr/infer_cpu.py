"""CPU inference for the frugality check (one core, offline): optional int8 dynamic quantisation + word LM beam search.

    # make the int8 model once (Linear layers -> int8, the rest stays fp32)
    python -m asr.infer_cpu quantize --src runs/E04a_clean/best --out frugal/model_int8
    # the command measure_frugality.py times
    python -m asr.infer_cpu run --model frugal/model_int8 --lm frugal/lm.pkl --alpha 0.4 --beta 0.5 --beam 32 \
        --csv {csv} --root {root} --output {output}

The output has the columns id, transcription (plain text; measure_frugality.py syllabifies before scoring).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import asr  # noqa: F401


def quantize(src: Path, out: Path):
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    model = Wav2Vec2BertForCTC.from_pretrained(src, dtype=torch.float32).eval()
    q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(q, out / "model_int8.pt")
    Wav2Vec2BertProcessor.from_pretrained(src).save_pretrained(out)
    mb = sum(f.stat().st_size for f in out.iterdir() if f.is_file()) / 1e6
    print(json.dumps({"event": "quantized", "out": str(out), "mb": round(mb, 1)}), flush=True)


def load_model(path: Path):
    if (path / "model_int8.pt").exists():
        return torch.load(path / "model_int8.pt", weights_only=False).eval()
    from transformers import Wav2Vec2BertForCTC
    return Wav2Vec2BertForCTC.from_pretrained(path, dtype=torch.float32).eval()


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    from transformers import Wav2Vec2BertProcessor
    from asr.lm import ctc_labels
    from asr.lm_decode import greedy
    from asr.train import load_audio
    model_dir = Path(a.model)
    processor = Wav2Vec2BertProcessor.from_pretrained(model_dir)
    model = load_model(model_dir)
    labels = ctc_labels(processor)
    decoder = None
    if a.lm:
        from pyctcdecode import Alphabet, BeamSearchDecoderCTC
        from asr.lm import KneserNeyLM, make_pyctc_lm
        decoder = BeamSearchDecoderCTC(Alphabet.build_alphabet(labels),
                                       make_pyctc_lm(KneserNeyLM.load(a.lm), a.alpha, a.beta))
    root = Path(a.root)
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(a.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcription"])
        for r in rows:
            feats = processor.feature_extractor(load_audio(root / r["audio_path"]), sampling_rate=16000,
                                                return_tensors="pt")
            lp = torch.log_softmax(model(input_features=feats.input_features).logits[0].float(), -1).numpy()
            text = decoder.decode(lp.astype(np.float32), beam_width=a.beam).strip() if decoder else \
                greedy([lp], labels)[0]
            w.writerow([r["id"], text])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize"); q.add_argument("--src", required=True); q.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--lm", default="")
    r.add_argument("--alpha", type=float, default=0.4)
    r.add_argument("--beta", type=float, default=0.5)
    r.add_argument("--beam", type=int, default=32)
    r.add_argument("--csv", required=True)
    r.add_argument("--root", required=True)
    r.add_argument("--output", required=True)
    a = ap.parse_args()
    quantize(Path(a.src), Path(a.out)) if a.cmd == "quantize" else run(a)


if __name__ == "__main__":
    main()
