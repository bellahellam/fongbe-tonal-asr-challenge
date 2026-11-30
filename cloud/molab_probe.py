import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # molab probe — Fongbe ASR

        Checks whether this machine can train the model: GPU, disk, download speed from the gated
        Hugging Face dataset, audio format, and w2v-BERT 2.0 training throughput.

        **Confidential data:** this notebook only prints counts, sizes and timings, never transcripts or audio.
        Keep it that way: molab notebooks are viewable by anyone who has the link.

        **Token:** type your Hugging Face *read* token in the password box below. It lives only in this
        session's memory: it is not saved in the notebook file or shown in any output. Never write it in code.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    token_input = mo.ui.text(kind="password", label="Hugging Face read token (memory only)", full_width=True)
    token_input
    return (token_input,)


@app.cell
def _(mo):
    import os, shutil, subprocess, sys, platform, time
    from pathlib import Path

    def _sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

    _disks = {}
    for _p in ["/", str(Path.home()), os.getcwd(), "/tmp", "/mnt", "/data", "/workspace"]:
        if os.path.exists(_p):
            _u = shutil.disk_usage(_p)
            _disks[_p] = f"{_u.free / 1e9:.0f} GB free / {_u.total / 1e9:.0f} GB"
    system = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "ram": _sh("free -g | awk '/Mem:/{print $2\" GB total, \"$7\" GB available\"}'"),
        "gpu": _sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
        "cwd": os.getcwd(),
        "HF_TOKEN set": bool(os.environ.get("HF_TOKEN")),
        "disks": _disks,
        "df": _sh("df -h 2>/dev/null | grep -vE 'tmpfs|overlay.*0 ' | head -15"),
    }
    mo.md("## 1. System\n\n```\n" + "\n".join(f"{k}: {v}" for k, v in system.items()) + "\n```")
    return Path, os, shutil, subprocess, sys, system, time


@app.cell
def _(mo):
    import torch
    _info = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        _p = torch.cuda.get_device_properties(0)
        _info.update(name=_p.name, vram_gb=round(_p.total_memory / 1e9, 1), capability=f"{_p.major}.{_p.minor}",
                     bf16=torch.cuda.is_bf16_supported())
    mo.md("## 2. PyTorch\n\n```\n" + "\n".join(f"{k}: {v}" for k, v in _info.items()) + "\n```")
    return (torch,)


@app.cell
def _(mo, time, torch):
    # dense bf16 matmul throughput (sanity check of the advertised GPU)
    if torch.cuda.is_available():
        _a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); _b = torch.randn_like(_a)
        for _ in range(3):
            _a @ _b
        torch.cuda.synchronize(); _t = time.time(); _n = 20
        for _ in range(_n):
            _a @ _b
        torch.cuda.synchronize()
        _tf = 2 * 8192 ** 3 * _n / (time.time() - _t) / 1e12
        del _a, _b; torch.cuda.empty_cache()
        _msg = f"bf16 matmul: **{_tf:.0f} TFLOPS**"
    else:
        _msg = "no CUDA GPU attached: switch the GPU on in the notebook specs (top bar) and restart"
    mo.md("## 3. GPU speed\n\n" + _msg)
    return


@app.cell
def _(Path, mo, os, subprocess, sys):
    # packages the training will need
    _need = ["transformers==5.14.1", "soundfile", "rapidfuzz==3.14.5", "huggingface_hub", "accelerate"]
    _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_need], capture_output=True, text=True)
    DATA_DIR = Path(os.environ.get("FONGBE_DATA", Path.home() / "fongbe_data"))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mo.md(f"## 4. Packages\n\npip return code: {_r.returncode}  \n{_r.stderr[-800:] if _r.returncode else ''}\n\n"
          f"Data folder: `{DATA_DIR}`")
    return (DATA_DIR,)


@app.cell
def _(DATA_DIR, mo, os, shutil, time, token_input):
    import hashlib, tarfile
    from huggingface_hub import hf_hub_download, HfApi

    REPO = "JaimeMaLangue/JML-Hackathon-fon-asr-data"
    _tok = os.environ.get("HF_TOKEN") or token_input.value.strip() or None
    mo.stop(_tok is None, mo.md("## 5. Data access\n\nEnter your Hugging Face token in the box at the top."))
    _out = []
    try:
        _files = {s.rfilename: s.size for s in HfApi().dataset_info(REPO, files_metadata=True, token=_tok).siblings}
        _tars = {k: v for k, v in _files.items() if k.endswith(".tar")}
        _out.append(f"{len(_tars)} archives, {sum(_tars.values()) / 1e9:.1f} GB in total")
        # small official files (the hub has newer score.py / test_score.py / conventions.md)
        for _f in ["SHA256SUMS", "score.py", "test_score.py", "normalize.py", "syllabify.py", "conventions.md",
                   "requirements.txt", "measure_frugality.py"]:
            hf_hub_download(REPO, _f, repo_type="dataset", local_dir=DATA_DIR, token=_tok)
        _exp = {n.lstrip("*"): h for h, n in (l.split() for l in (DATA_DIR / "SHA256SUMS").read_text().splitlines() if l.strip())}
        # smallest archive: download speed + integrity + extraction
        _arch = "audio_test_001.tar"
        _t = time.time()
        _p = hf_hub_download(REPO, _arch, repo_type="dataset", local_dir=DATA_DIR, token=_tok)
        _dt = time.time() - _t
        _size = os.path.getsize(_p)
        _h = hashlib.sha256()
        with open(_p, "rb") as _fh:
            for _blk in iter(lambda: _fh.read(1 << 20), b""):
                _h.update(_blk)
        _ok = _h.hexdigest() == _exp[_arch]
        with tarfile.open(_p) as _tar:
            _tar.extractall(DATA_DIR, filter="data")
        os.remove(_p)
        _mbps = _size / _dt / 1e6
        _out += [f"{_arch}: {_size / 1e6:.0f} MB in {_dt:.0f} s = **{_mbps:.0f} MB/s**, sha256 ok: **{_ok}**",
                 f"estimated time for all audio: **{sum(_tars.values()) / 1e6 / _mbps / 60:.0f} min**"]
        _u = shutil.disk_usage(DATA_DIR)
        _out.append(f"disk at data folder after extraction: {_u.free / 1e9:.0f} GB free "
                    f"(need ≈ 45 GB for all WAVs + ~10 GB for models/checkpoints)")
    except Exception as e:  # noqa: BLE001
        _out.append(f"**download failed:** {type(e).__name__}: {str(e)[:300]}")
        _out.append("If 401/403: accept the dataset terms on huggingface.co with your account and set HF_TOKEN.")
    mo.md("## 5. Data access\n\n" + "\n\n".join(_out))
    return (REPO,)


@app.cell
def _(DATA_DIR, REPO, mo):
    _ = REPO  # run after the download cell
    import soundfile as sf
    _wavs = sorted((DATA_DIR / "audio" / "test").glob("*.wav"))
    _stats = {"wav files": len(_wavs)}
    if _wavs:
        _infos = [sf.info(str(w)) for w in _wavs[:300]]
        _stats.update({
            "sample rates": sorted({i.samplerate for i in _infos}),
            "channels": sorted({i.channels for i in _infos}),
            "subtypes": sorted({i.subtype for i in _infos}),
            "duration of first 300 (h)": round(sum(i.duration for i in _infos) / 3600, 2),
        })
    mo.md("## 6. Audio format (counts only)\n\n```\n" + "\n".join(f"{k}: {v}" for k, v in _stats.items()) + "\n```")
    return


@app.cell
def _(mo, time, torch):
    # w2v-BERT 2.0 training-step throughput on random input (no competition data involved)
    _res = "skipped (no GPU)"
    if torch.cuda.is_available():
        from transformers import Wav2Vec2BertForCTC
        _m = Wav2Vec2BertForCTC.from_pretrained("facebook/w2v-bert-2.0", vocab_size=40, add_adapter=True,
                                                ctc_zero_infinity=True, layerdrop=0.0, mask_time_prob=0.0).cuda()
        _m.train()
        _opt = torch.optim.AdamW(_m.parameters(), lr=1e-5)
        _rows = []
        for _bs in (16, 32, 64):
            try:
                _x = torch.randn(_bs, 500, 160, device="cuda")       # 500 frames x 160 = 10 s of 16 kHz audio
                _y = torch.randint(0, 39, (_bs, 60), device="cuda")
                for _i in range(5):
                    if _i == 2:
                        torch.cuda.synchronize(); _t = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _loss = _m(input_features=_x, labels=_y).loss
                    _loss.backward(); _opt.step(); _opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                _sps = (time.time() - _t) / 3
                _hours_audio_per_h = _bs * 10 / _sps          # seconds of audio per second -> hours per hour
                _rows.append(f"batch {_bs} x 10 s: {_sps:.2f} s/step -> **{_hours_audio_per_h:.0f} h of audio per hour** "
                             f"(one pass over 350 h ≈ {350 / _hours_audio_per_h * 60:.0f} min), "
                             f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.0f} GB")
            except torch.cuda.OutOfMemoryError:
                _rows.append(f"batch {_bs}: out of memory"); break
            finally:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        del _m, _opt; torch.cuda.empty_cache()
        _res = "\n\n".join(_rows)
    mo.md("## 7. w2v-BERT 2.0 training throughput (bf16, no gradient checkpointing)\n\n" + _res)
    return


@app.cell
def _(mo, system):
    _gpu = system["gpu"] or "none"
    mo.md(f"## Summary\n\nGPU: `{_gpu}`. Sections 1–7 contain no competition data.")
    return


if __name__ == "__main__":
    app.run()
