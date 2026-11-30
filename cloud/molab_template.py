import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Fongbe tonal ASR: Phase 3 runner (molab)

        Data → fingerprint check against the local project files → audio audit → training runs → submission.
        **Confidential data:** cells only show counts, metrics and timings. Never display transcripts or audio here:
        molab notebooks are viewable by anyone with the link. Keep this tab open while a run is going
        (molab stops notebooks after 90 min idle and after 12 h).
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
    import json, os, shutil, subprocess, sys, time, hashlib, tarfile
    from pathlib import Path

    ASR_FILES = __ASR_FILES__
    HOME = Path.home()
    WORK = HOME / "work"
    DATA_DIR = HOME / "fongbe_data"
    RUNS = WORK / "runs"
    for _d in (WORK, DATA_DIR, RUNS):
        _d.mkdir(parents=True, exist_ok=True)
    for _rel, _src in ASR_FILES.items():
        (WORK / _rel).parent.mkdir(parents=True, exist_ok=True)
        (WORK / _rel).write_text(_src)
    os.environ["FONGBE_OFFICIAL"] = str(DATA_DIR)
    _pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.14.1", "soundfile",
                           "rapidfuzz==3.14.5", "accelerate", "huggingface_hub"], capture_output=True, text=True)
    _pip2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "pyctcdecode==0.5.0",
                            "pygtrie==2.6.2"], capture_output=True, text=True)
    ENV = dict(os.environ, FONGBE_OFFICIAL=str(DATA_DIR), PYTHONPATH=str(WORK), TOKENIZERS_PARALLELISM="false")
    mo.md(f"**Setup:** {len(ASR_FILES)} source files written to `{WORK}`; pip return code {_pip.returncode}"
          + (f"\n\n```\n{_pip.stderr[-600:]}\n```" if _pip.returncode else ""))
    return DATA_DIR, ENV, HOME, Path, RUNS, WORK, hashlib, json, os, shutil, subprocess, sys, tarfile, time


@app.cell
def _(DATA_DIR, ENV, WORK, hashlib, json, mo, subprocess, sys, token_input):
    from huggingface_hub import HfApi, hf_hub_download
    REPO = "JaimeMaLangue/JML-Hackathon-fon-asr-data"
    TOKEN = token_input.value.strip() or None
    mo.stop(TOKEN is None, mo.md("**Enter the Hugging Face token above to continue.**"))

    def sha256(p, chunk=1 << 22):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(chunk), b""):
                h.update(b)
        return h.hexdigest()

    SMALL = ["Train_reliable.csv", "Train_uncertain.csv", "Train_religious.csv", "Test.csv", "SampleSubmission.csv",
             "SHA256SUMS", "normalize.py", "syllabify.py", "score.py", "test_score.py", "conventions.md",
             "measure_frugality.py", "requirements.txt"]
    for _f in SMALL:
        hf_hub_download(REPO, _f, repo_type="dataset", local_dir=DATA_DIR, token=TOKEN)
    _fp = json.loads(subprocess.run([sys.executable, "-c", "import json, asr; print(json.dumps(asr.LOCAL_FINGERPRINTS))"],
                                    capture_output=True, text=True, env=ENV, cwd=WORK).stdout)
    FP_CHECK = {f: ("match" if sha256(DATA_DIR / f) == h else "DIFFERENT") for f, h in _fp.items()}
    _t = subprocess.run([sys.executable, "test_score.py"], capture_output=True, text=True, cwd=DATA_DIR)
    _tests = (_t.stdout.strip().splitlines() or ["(no output)"])[-1]
    ok_fp = all(v == "match" for v in FP_CHECK.values())
    mo.md("## 1. Fingerprints vs local project files\n\n" +
          "\n".join(f"- `{f}`: **{v}**" for f, v in FP_CHECK.items()) +
          f"\n\nHub `test_score.py`: **{_tests}**" +
          ("" if ok_fp else "\n\n**STOP: a hub file differs from the local copy. Tell Claude before training.**"))
    return REPO, TOKEN, hf_hub_download, ok_fp, sha256


@app.cell
def _(DATA_DIR, REPO, TOKEN, hf_hub_download, json, mo, ok_fp, os, sha256, shutil, tarfile, time):
    mo.stop(not ok_fp, mo.md("Download skipped: fingerprint mismatch."))
    from concurrent.futures import ThreadPoolExecutor
    _exp = {n.lstrip("*"): h for h, n in (l.split() for l in (DATA_DIR / "SHA256SUMS").read_text().splitlines() if l.strip())}
    ARCHIVES = sorted(k for k in _exp if k.endswith(".tar"))
    _man_path = DATA_DIR / "manifest.json"
    MANIFEST = json.loads(_man_path.read_text()) if _man_path.exists() else {}

    def _get(arch):
        if arch in MANIFEST:
            return arch, "cached", 0.0
        t = time.time()
        p = hf_hub_download(REPO, arch, repo_type="dataset", local_dir=DATA_DIR / "_tars", token=TOKEN)
        if sha256(p) != _exp[arch]:
            os.remove(p)
            return arch, "SHA MISMATCH", time.time() - t
        with tarfile.open(p) as tar:
            names = [m.name for m in tar.getmembers() if m.name.endswith(".wav")]
            tar.extractall(DATA_DIR, filter="data")
        os.remove(p)
        MANIFEST[arch] = [n.rsplit("/", 1)[-1][:-4] for n in names]
        return arch, "ok", time.time() - t

    _t0 = time.time()
    _res = []
    with mo.status.progress_bar(total=len(ARCHIVES), title="Downloading + extracting audio") as _bar:
        with ThreadPoolExecutor(4) as _ex:
            for _r in _ex.map(_get, ARCHIVES):
                _res.append(_r); _bar.update()
    _man_path.write_text(json.dumps(MANIFEST))
    shutil.rmtree(DATA_DIR / "_tars", ignore_errors=True)
    _n = sum(len(v) for v in MANIFEST.values())
    _u = shutil.disk_usage(DATA_DIR)
    _bad = [r for r in _res if r[1] not in ("ok", "cached")]
    AUDIO_READY = not _bad
    mo.md(f"## 2. Audio\n\n{len(ARCHIVES)} archives, {_n:,} WAV files, {(time.time() - _t0) / 60:.1f} min. "
          f"Disk free at data folder: {_u.free / 1e9:,.0f} GB.\n\n" +
          ("All archives verified (sha256) and extracted." if not _bad else f"**Problems:** {_bad}"))
    return AUDIO_READY, MANIFEST


@app.cell
def _(mo):
    audit_btn = mo.ui.run_button(label="Run audio audit (~5–10 min)")
    audit_btn
    return (audit_btn,)


@app.cell
def _(AUDIO_READY, DATA_DIR, ENV, WORK, audit_btn, json, mo, subprocess, sys):
    mo.stop(not (AUDIO_READY and audit_btn.value), mo.md("Audio audit: press the button when the audio is ready."))
    _out = WORK / "audit_audio.json"
    _p = subprocess.run([sys.executable, "-m", "asr.audit_audio", "--data-dir", str(DATA_DIR), "--out", str(_out),
                         "--workers", "18"], capture_output=True, text=True, env=ENV, cwd=WORK)
    _txt = _out.read_text() if _out.exists() else _p.stderr[-1500:]
    mo.md(f"## 3. Audio audit (aggregates only)\n\n```json\n{_txt}\n```")
    return


@app.cell
def _(DATA_DIR, MANIFEST, json):
    # Experiment presets. E00 = the starter notebook recipe (archive 000 of Train_reliable, 2,000 steps).
    _sub = DATA_DIR / "ids_reliable_000.json"
    _sub.write_text(json.dumps(MANIFEST.get("audio_train_reliable_000.tar", [])))
    PRESETS = {
        "E00_starter_repro": ["--train", "reliable_train", "--subset-ids", str(_sub), "--batch-size", "4",
                              "--grad-accum", "4", "--max-steps", "2000", "--lr", "5e-5", "--warmup", "300",
                              "--max-sec", "15", "--eval-every", "1000", "--workers", "8"],
        "E01_reliable+religious_scaled": ["--train", "reliable_train,religious_train", "--batch-seconds", "280",
                                          "--grad-accum", "1", "--max-steps", "16000", "--lr", "1e-4",
                                          "--warmup", "1000", "--schedule", "cosine", "--max-sec", "20",
                                          "--eval-every", "2000", "--workers", "16"],
    }
    return (PRESETS,)


@app.cell
def _(PRESETS, mo):
    # radio, not dropdown: native <select> popups cannot be driven reliably from automation
    preset = mo.ui.radio(options=list(PRESETS), value=list(PRESETS)[0], label="Experiment")
    launch = mo.ui.run_button(label="Launch training")
    mo.hstack([preset, launch], justify="start")
    return launch, preset


@app.cell
def _(AUDIO_READY, DATA_DIR, ENV, PRESETS, RUNS, WORK, launch, mo, preset, subprocess, sys):
    mo.stop(not (AUDIO_READY and launch.value))
    _name = preset.value
    _out = RUNS / _name
    _out.mkdir(parents=True, exist_ok=True)
    _cmd = [sys.executable, "-m", "asr.train", "--data-dir", str(DATA_DIR), "--out", str(_out), *PRESETS[_name]]
    if (_out / "last" / "trainer_state.pt").exists():
        _cmd.append("--resume")
    _log = open(_out / "stdout.log", "a")
    _proc = subprocess.Popen(_cmd, stdout=_log, stderr=subprocess.STDOUT, env=ENV, cwd=WORK)
    mo.md(f"Launched **{_name}** (pid {_proc.pid}). Follow it below.")
    return


@app.cell
def _(mo):
    refresh = mo.ui.refresh(options=["30s", "1m", "5m"], default_interval="30s", label="Auto-refresh")
    refresh
    return (refresh,)


@app.cell
def _(RUNS, json, mo, refresh, subprocess):
    refresh
    _blocks = []
    _gpu = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", shell=True,
                          capture_output=True, text=True).stdout.strip()
    for _run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        _m = _run / "metrics.jsonl"
        if not _m.exists():
            continue
        _ev = [json.loads(l) for l in _m.read_text().splitlines() if l.strip()]
        _tr = [e for e in _ev if e.get("event") == "train"]
        _evals = [e for e in _ev if e.get("event") == "eval"]
        _done = any(e.get("event") == "done" for e in _ev)
        _lines = [f"### {_run.name} {'(done)' if _done else '(running or stopped)'}"]
        if _tr:
            t = _tr[-1]
            _lines.append(f"step {t['step']} · loss {t['loss']} · lr {t['lr']:.2e} · {t['audio_h_seen']} h seen · "
                          f"{t['elapsed_min']} min · {t['audio_h_per_h']} h audio/h · GPU mem {t['gpu_mem_gb']} GB")
        for e in _evals:
            _parts = [f"step {e['step']}: select **{e['select']}**"]
            for k, v in e.items():
                if isinstance(v, dict) and "wwer" in v:
                    _parts.append(f"{k} wWER {v['wwer']} (official {v.get('official_score', 'n/a')}, "
                                  f"TER {v.get('official_TER_conditional', 'n/a')})")
            _lines.append(" · ".join(_parts))
        _tail = (_run / "stdout.log").read_text().splitlines()[-3:] if (_run / "stdout.log").exists() else []
        _errs = [l for l in _tail if "Error" in l or "Traceback" in l]
        if _errs:
            _lines.append("**Error:** " + _errs[-1][:300])
        _blocks.append("\n\n".join(_lines))
    mo.md(f"## 4. Runs\n\nGPU: {_gpu}\n\n" + ("\n\n---\n\n".join(_blocks) or "No runs yet."))
    return


@app.cell
def _(PRESETS, mo):
    sub_run = mo.ui.radio(options=list(PRESETS), value=list(PRESETS)[0], label="Run")
    sub_btn = mo.ui.run_button(label="Transcribe Test.csv with its best checkpoint")
    mo.hstack([sub_run, sub_btn], justify="start")
    return sub_btn, sub_run


@app.cell
def _(DATA_DIR, ENV, RUNS, WORK, mo, sub_btn, sub_run, subprocess, sys):
    mo.stop(not sub_btn.value)
    _r = RUNS / sub_run.value
    mo.stop(not (_r / "best").exists(), mo.md(f"No best checkpoint yet for {sub_run.value}."))
    _p = subprocess.run([sys.executable, "-m", "asr.transcribe", "--ckpt", str(_r / "best"), "--data-dir", str(DATA_DIR),
                         "--pool", "test", "--out-dir", str(_r / "submission")], capture_output=True, text=True,
                        env=ENV, cwd=WORK)
    _rep = (_r / "submission" / "report.json")
    mo.md(f"## 5. Submission ({sub_run.value})\n\n```\n{_rep.read_text() if _rep.exists() else _p.stderr[-1500:]}\n```\n\n"
          f"File: `{_r / 'submission' / 'submission.csv'}`")
    return


@app.cell
def _(mo):
    export_btn = mo.ui.run_button(label="Export selected run → file browser (/marimo/export)")
    log_btn = mo.ui.run_button(label="Show last log lines of selected run")
    mo.hstack([export_btn, log_btn], justify="start")
    return export_btn, log_btn


@app.cell
def _(RUNS, log_btn, mo, sub_run):
    mo.stop(not log_btn.value)
    _p = RUNS / sub_run.value / "stdout.log"
    _lines = _p.read_text().splitlines()[-15:] if _p.exists() else ["(no log)"]
    mo.md("```\n" + "\n".join(l[:220] for l in _lines) + "\n```")
    return


@app.cell
def _(Path, RUNS, export_btn, mo, shutil, sub_run):
    # Submission + metrics + best checkpoint in fp16 (≈1.2 GB) into the molab file browser, for download.
    mo.stop(not export_btn.value)
    from transformers import Wav2Vec2BertForCTC as _M, Wav2Vec2BertProcessor as _P
    _r = RUNS / sub_run.value
    _o = Path("/marimo/export") / sub_run.value
    _o.mkdir(parents=True, exist_ok=True)
    for _f in ["submission/submission.csv", "submission/report.json", "metrics.jsonl", "args.json", "best/eval.json"]:
        if (_r / _f).exists():
            shutil.copy(_r / _f, _o / _f.replace("/", "_"))
    if (_r / "best").exists():
        _M.from_pretrained(_r / "best").half().save_pretrained(_o / "best_fp16")
        _P.from_pretrained(_r / "best").save_pretrained(_o / "best_fp16")
    _size = sum(p.stat().st_size for p in _o.rglob("*") if p.is_file()) / 1e9
    mo.md(f"Exported **{sub_run.value}** to `{_o}` ({_size:.2f} GB): open the Files panel (left) → export → ⋮ → Download.")
    return


@app.cell
def _(HOME, mo, os, subprocess):
    _mounts = subprocess.run("mount | grep -E ' /mnt| /marimo' | awk '{print $3}'", shell=True, capture_output=True,
                             text=True).stdout.split()
    _rows = []
    for _m in _mounts + [str(HOME), os.getcwd()]:
        try:
            _t = os.path.join(_m, ".write_test"); open(_t, "w").write("x"); os.remove(_t); _w = "writable"
        except Exception as e:  # noqa: BLE001
            _w = f"read-only ({type(e).__name__})"
        _rows.append(f"- `{_m}`: {_w}")
    mo.md("## 6. Storage (where checkpoints can persist)\n\n" + "\n".join(_rows))
    return


@app.cell
def _(mo):
    mo.md("""## 7. E03 pipeline (one click, about 9 h)

    Runs in the background and survives cell re-runs, but **not** a sandbox restart: keep this tab open.
    Stages: E03a (clean data, SpecAugment, 24k steps, ~4.6 h) -> LM tuning + Test decode -> **export 1**
    (`/marimo/export/E03a_clean_specaug_24k`) -> score + re-tone uncertain data -> E03b (warm start, 12k steps, ~2.3 h)
    -> best of {E03a, E03b, ensemble} on dev -> **export 2** (`/marimo/export/E03_final`).
    Download each export as soon as it appears (Files panel -> export -> ⋮ -> Download, in Chrome or Safari).""")
    return


@app.cell
def _(mo):
    e03_btn = mo.ui.run_button(label="Launch E03 pipeline")
    e03_btn
    return (e03_btn,)


@app.cell
def _(AUDIO_READY, DATA_DIR, ENV, RUNS, WORK, e03_btn, mo, subprocess, sys):
    mo.stop(not (AUDIO_READY and e03_btn.value))
    _marker = RUNS / "pipeline.pid"
    _alive = _marker.exists() and subprocess.run(["kill", "-0", _marker.read_text().strip()]).returncode == 0
    mo.stop(_alive, mo.md(f"Pipeline already running (pid {_marker.read_text().strip() if _alive else ''})."))
    _proc = subprocess.Popen([sys.executable, "-m", "asr.pipeline", "--data-dir", str(DATA_DIR), "--runs", str(RUNS),
                              "--export", "/marimo/export"], stdout=open(RUNS / "pipeline.log", "a"),
                             stderr=subprocess.STDOUT, env=ENV, cwd=WORK, start_new_session=True)
    _marker.write_text(str(_proc.pid))
    mo.md(f"Launched the E03 pipeline (pid {_proc.pid}). Status below refreshes every 30 s.")
    return


@app.cell
def _(Path, RUNS, json, mo, refresh, subprocess, time):
    refresh
    _t = lambda p, n=6: "\n".join(l[:240] for l in p.read_text().splitlines()[-n:]) if p.exists() else "(none yet)"
    _gpu = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", shell=True,
                          capture_output=True, text=True).stdout.strip()
    _ev = [json.loads(l) for l in (RUNS / "pipeline.jsonl").read_text().splitlines()] \
        if (RUNS / "pipeline.jsonl").exists() else []
    _cur = next((e for e in reversed(_ev) if e.get("event") == "start"), None)
    _stage_logs = {"a_train": "E03a_clean_specaug_24k/stdout.log", "a_lm_tune": "E03a_clean_specaug_24k/lm/stdout.log",
                   "a_lm_test": "E03a_clean_specaug_24k/lm/stdout.log", "b_score": "E03b_prep/stdout.log",
                   "b_retone": "E03b_prep/stdout.log", "b_train": "E03b_retoned_uncertain/stdout.log"}
    _cl = RUNS / _stage_logs.get(_cur["stage"], "E03ab_lm/stdout.log") if _cur else None
    _ex = Path("/marimo/export")
    _files = sorted(f"{p.relative_to(_ex)}  {p.stat().st_size / 1e6:,.1f} MB" for p in _ex.rglob("*") if p.is_file()) \
        if _ex.exists() else []
    mo.vstack([mo.md(f"## 8. E03 status · {time.strftime('%H:%M:%S', time.gmtime())} UTC · GPU {_gpu}"),
               mo.md("**Pipeline events**"), mo.plain_text("\n".join(json.dumps(e, ensure_ascii=False)[:240] for e in _ev[-12:]) or "(not started)"),
               mo.md(f"**Current stage log** ({_cur['stage'] if _cur else '-'})"), mo.plain_text(_t(_cl) if _cl else "-"),
               mo.md("**Ready to download (/marimo/export)**"), mo.plain_text("\n".join(_files) or "(nothing yet)")])
    return


if __name__ == "__main__":
    app.run()
