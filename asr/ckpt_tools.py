"""Move a checkpoint between the Mac and a molab sandbox in md5-checked parts, and restore it as fp32.

    # on the Mac: split the downloaded fp16 export into ~95 MB parts + manifest.json
    python -m asr.ckpt_tools split ~/Downloads checkpoints/E03c_upload --part-mb 95
    # on molab, after uploading every file of that folder: check, join, convert to fp32
    python -m asr.ckpt_tools join UPLOAD_DIR RUNS/E03c/best

The fp32 copy matters: transformers 5 loads a model in the dtype saved in config.json, and training must not start
from fp16 master weights (asr.train now forces fp32 too). `join` refuses to write anything if a part is missing or
an md5 differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

SMALL = ["config.json", "vocab.json", "tokenizer_config.json", "processor_config.json",
         "special_tokens_map.json", "added_tokens.json", "preprocessor_config.json"]
MODEL = "model.safetensors"


def md5(path: Path, chunk=1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def split(src: Path, out: Path, part_mb: int = 95):
    out.mkdir(parents=True, exist_ok=True)
    man = {"model": MODEL, "model_md5": md5(src / MODEL), "model_bytes": (src / MODEL).stat().st_size,
           "small": {}, "parts": []}
    for f in SMALL:
        if (src / f).exists():
            shutil.copy(src / f, out / f)
            man["small"][f] = md5(out / f)
    size = part_mb * 10 ** 6
    with open(src / MODEL, "rb") as f:
        for k in range(10 ** 4):
            b = f.read(size)
            if not b:
                break
            name = f"{MODEL}.part{k:03d}"
            (out / name).write_bytes(b)
            man["parts"].append({"name": name, "md5": hashlib.md5(b).hexdigest(), "bytes": len(b)})
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def check(upload: Path):
    """-> (manifest, list of problems)."""
    if not (upload / "manifest.json").exists():
        return None, ["manifest.json missing"]
    man = json.loads((upload / "manifest.json").read_text())
    bad = []
    for f, h in man["small"].items():
        if not (upload / f).exists():
            bad.append(f"{f} missing")
        elif md5(upload / f) != h:
            bad.append(f"{f} md5 differs")
    for p in man["parts"]:
        q = upload / p["name"]
        if not q.exists():
            bad.append(f"{p['name']} missing")
        elif q.stat().st_size != p["bytes"] or md5(q) != p["md5"]:
            bad.append(f"{p['name']} corrupt")
    return man, bad


def join(upload: Path, dest: Path, fp32: bool = True):
    man, bad = check(upload)
    if bad:
        raise SystemExit("not joined: " + "; ".join(bad))
    tmp = dest.parent / (dest.name + "_fp16")
    tmp.mkdir(parents=True, exist_ok=True)
    for f in man["small"]:
        shutil.copy(upload / f, tmp / f)
    with open(tmp / MODEL, "wb") as w:
        for p in man["parts"]:
            w.write((upload / p["name"]).read_bytes())
    if md5(tmp / MODEL) != man["model_md5"]:
        raise SystemExit("joined model md5 differs from the manifest")
    if not fp32:
        tmp.rename(dest)
        return dest
    import torch
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    model = Wav2Vec2BertForCTC.from_pretrained(tmp, dtype=torch.float32)
    model.config.dtype = "float32"
    model.save_pretrained(dest)
    Wav2Vec2BertProcessor.from_pretrained(tmp).save_pretrained(dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split"); s.add_argument("src"); s.add_argument("out"); s.add_argument("--part-mb", type=int, default=95)
    c = sub.add_parser("check"); c.add_argument("upload")
    j = sub.add_parser("join"); j.add_argument("upload"); j.add_argument("dest"); j.add_argument("--keep-fp16", action="store_true")
    a = ap.parse_args()
    if a.cmd == "split":
        m = split(Path(a.src).expanduser(), Path(a.out), a.part_mb)
        print(json.dumps({"parts": len(m["parts"]), "model_md5": m["model_md5"], "small": list(m["small"])}))
    elif a.cmd == "check":
        _, bad = check(Path(a.upload))
        print(json.dumps({"ok": not bad, "problems": bad}))
    else:
        print(json.dumps({"joined": str(join(Path(a.upload), Path(a.dest), fp32=not a.keep_fp16))}))


if __name__ == "__main__":
    main()
