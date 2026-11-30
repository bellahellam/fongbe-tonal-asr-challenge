import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Fongbe tonal ASR: E04 runner (molab)

        Data → fingerprint check → audio → upload the E03c checkpoint → E04 pipeline (reports/E04_PLAN.md).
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
    mo.md("""## 3. Upload the E03c checkpoint

    On the Mac: `python -m asr.ckpt_tools split ~/Downloads checkpoints/E03c_upload` (already done), then upload
    **every file** of `checkpoints/E03c_upload` below: `manifest.json`, the four `.json` files and the 13
    `model.safetensors.part*` files. Several rounds are fine: each upload is saved to disk, and the check below lists
    what is still missing. Files dropped into the upload folder through the Files panel count too.""")
    return


@app.cell
def _(mo):
    ckpt_files = mo.ui.file(label="Drop checkpoint files here", multiple=True, kind="area", max_size=200_000_000)
    ckpt_files
    return (ckpt_files,)


@app.cell
def _(ENV, HOME, WORK, ckpt_files, json, mo, subprocess, sys):
    UPLOAD = HOME / "upload_E03c"
    UPLOAD.mkdir(parents=True, exist_ok=True)
    for _f in ckpt_files.value:
        (UPLOAD / _f.name).write_bytes(_f.contents)
    _c = subprocess.run([sys.executable, "-m", "asr.ckpt_tools", "check", str(UPLOAD)], capture_output=True, text=True,
                        env=ENV, cwd=WORK)
    try:
        CKPT_CHECK = json.loads(_c.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        CKPT_CHECK = {"ok": False, "problems": [_c.stderr[-300:]]}
    _n = len(list(UPLOAD.iterdir()))
    mo.md(f"**Upload folder** `{UPLOAD}`: {_n} files. " + ("**All parts present, md5 OK.**" if CKPT_CHECK["ok"] else
          "Still needed: " + ", ".join(CKPT_CHECK["problems"][:20])))
    return CKPT_CHECK, UPLOAD


@app.cell
def _(mo, time):
    _boot = time.time() - float(open("/proc/uptime").read().split()[0])
    end_in = mo.ui.text(value=time.strftime("%Y-%m-%d %H:%M", time.gmtime(_boot + 12 * 3600)),
                        label="Sandbox end (UTC, sandbox start + 12 h)")
    e04_btn = mo.ui.run_button(label="Launch E04 pipeline")
    mo.vstack([mo.md("""## 4. E04 pipeline (about 9–11 h, one click)

    Join + verify E03c → error report → re-tone with E03c → **E04a** (noisy 5k → clean 4k) → **E04b** (clean 4k with
    speed perturbation) → spare-time stage → **E04_final** (+ dev data, checked on the holdouts). Each system that
    beats the best dev score is exported to `/marimo/export/<name>` at once: download it right away (Files panel →
    export → ⋮ → Download, in Chrome or Safari). Stages that cannot finish before the sandbox end are skipped."""),
               mo.hstack([end_in, e04_btn], justify="start")])
    return e04_btn, end_in


@app.cell
def _(AUDIO_READY, CKPT_CHECK, DATA_DIR, ENV, RUNS, UPLOAD, WORK, e04_btn, end_in, mo, subprocess, sys):
    mo.stop(not e04_btn.value)
    mo.stop(not AUDIO_READY, mo.md("Audio not ready yet."))
    mo.stop(not (CKPT_CHECK["ok"] or (RUNS / "E03c" / "best" / "model.safetensors").exists()),
            mo.md("Checkpoint upload incomplete (see section 3)."))
    _marker = RUNS / "pipeline_e04.pid"
    _alive = _marker.exists() and subprocess.run(["kill", "-0", _marker.read_text().strip()]).returncode == 0
    mo.stop(_alive, mo.md(f"E04 pipeline already running (pid {_marker.read_text().strip() if _alive else ''})."))
    _proc = subprocess.Popen([sys.executable, "-m", "asr.pipeline_e04", "--data-dir", str(DATA_DIR), "--runs", str(RUNS),
                              "--export", "/marimo/export", "--upload", str(UPLOAD), "--end", end_in.value],
                             stdout=open(RUNS / "pipeline_e04.log", "a"), stderr=subprocess.STDOUT, env=ENV, cwd=WORK,
                             start_new_session=True)
    _marker.write_text(str(_proc.pid))
    mo.md(f"Launched the E04 pipeline (pid {_proc.pid}). Status below refreshes every 30 s.")
    return


@app.cell
def _(mo):
    refresh = mo.ui.refresh(options=["30s", "1m", "5m"], default_interval="30s", label="Auto-refresh")
    refresh
    return (refresh,)


@app.cell
def _(Path, RUNS, WORK, json, mo, refresh, subprocess, time):
    refresh
    import textwrap as _tw
    _wrap = lambda s: "\n".join(_tw.wrap(s, 150, subsequent_indent="    ")) or s  # noqa: E731
    _gpu = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", shell=True,
                          capture_output=True, text=True).stdout.strip()
    _pj = RUNS / "pipeline.jsonl"
    _ev = [json.loads(l) for l in _pj.read_text().splitlines() if l.strip()] if _pj.exists() else []
    _show = [e for e in _ev if e.get("event") not in ("start",)][-14:]
    _cur = next((e for e in reversed(_ev) if e.get("event") == "start"), None)
    _logs = sorted(RUNS.rglob("stdout.log"), key=lambda p: p.stat().st_mtime)
    _cl = _logs[-1] if _logs else None
    _runs = []
    for _m in sorted(RUNS.glob("E04*/metrics.jsonl")):
        _e = [json.loads(l) for l in _m.read_text().splitlines() if l.strip()]
        _tr = [x for x in _e if x.get("event") == "train"]
        _line = f"{_m.parent.name}: " + (f"step {_tr[-1]['step']} loss {_tr[-1]['loss']} lr {_tr[-1]['lr']:.1e} "
                                          f"{_tr[-1]['audio_h_per_h']} h/h" if _tr else "starting")
        for _x in (x for x in _e if x.get("event") == "eval"):
            _sets = {k: v["wwer"] for k, v in _x.items() if isinstance(v, dict) and "wwer" in v}
            _line += f" | eval {_x['step']}: select {_x['select']} " + " ".join(f"{k} {v}" for k, v in _sets.items())
        _runs.append(_wrap(_line))
    _rep = RUNS / "E04_report" / "stdout.log"
    _fr = WORK / "frugal" / "stdout.log"
    _ex = Path("/marimo/export")
    _files = sorted(f"{p.relative_to(_ex)}  {p.stat().st_size / 1e6:,.1f} MB" for p in _ex.rglob("*")
                    if p.is_file() and "best_fp16" not in p.parts[-2:-1]) if _ex.exists() else []
    _dirs = sorted(p.name for p in _ex.iterdir() if p.is_dir()) if _ex.exists() else []
    _tail = lambda p, n=6: "\n".join(_wrap(l) for l in p.read_text().splitlines()[-n:]) if p and p.exists() else "-"  # noqa: E731
    mo.vstack([mo.md(f"## 5. E04 status · {time.strftime('%H:%M:%S', time.gmtime())} UTC · GPU {_gpu} · "
                     f"stage {_cur['stage'] if _cur else '-'}"),
               mo.md("**Pipeline events**"),
               mo.plain_text("\n".join(_wrap(json.dumps(e, ensure_ascii=False)) for e in _show) or "(not started)"),
               mo.md("**E04 runs**"), mo.plain_text("\n".join(_runs) or "-"),
               mo.md(f"**Latest log** ({_cl.relative_to(RUNS) if _cl else '-'})"), mo.plain_text(_tail(_cl)),
               mo.md("**E03c error report** (aggregates)"), mo.plain_text(_tail(_rep, 20)),
               mo.md("**Frugality probe**"), mo.plain_text(_tail(_fr, 8)),
               mo.md(f"**Ready to download (/marimo/export):** {', '.join(_dirs) or 'nothing yet'}"),
               mo.plain_text("\n".join(_files[-30:]) or "-")])
    return


@app.cell
def _(mo):
    frug_btn = mo.ui.run_button(label="Frugality probe: int8 + LM on 300 general_dev utterances, one CPU core (~30 min)")
    frug_btn
    return (frug_btn,)


@app.cell
def _(DATA_DIR, ENV, RUNS, WORK, frug_btn, json, mo, shutil, subprocess, sys):
    mo.stop(not frug_btn.value)
    _dirs = {"E04a": "E04a_clean", "E04b": "E04b_clean_sp", "E04s1": "E04s1_clean_sp", "E04s2": "E04s2_clean"}
    _src, _ab = RUNS / "E03c" / "best", {"alpha": 0.4, "beta": 0.5}
    _pj = RUNS / "pipeline.jsonl"
    for _e in ([json.loads(l) for l in _pj.read_text().splitlines() if l.strip()] if _pj.exists() else []):
        if _e.get("event") == "candidate" and _e.get("beats") and _e["stage"] in _dirs:
            _src, _ab = RUNS / _dirs[_e["stage"]] / "best", {"alpha": _e["alpha"], "beta": _e["beta"]}
    _fr = WORK / "frugal"
    _fr.mkdir(exist_ok=True)
    shutil.copy(RUNS / "E03c" / "lm" / "lm_reliable_train+religious_train_o4.pkl", _fr / "lm.pkl")
    _py = sys.executable
    _script = f"""set -e
cd {WORK}
{_py} -c "from asr.data import load_pool; d=load_pool('{DATA_DIR}','general_dev').head(300); d[['id','audio_path','transcription']].to_csv('{_fr}/dev300.csv', index=False)"
{_py} -m asr.infer_cpu quantize --src {_src} --out {_fr}/model_int8
{_py} {DATA_DIR}/measure_frugality.py --weights {_fr}/model_int8 --weights {_fr}/lm.pkl \\
  --command "{_py} -m asr.infer_cpu run --model {_fr}/model_int8 --lm {_fr}/lm.pkl --alpha {_ab['alpha']} --beta {_ab['beta']} --beam 32 --csv {{csv}} --root {{root}} --output {{output}}" \\
  --csv {_fr}/dev300.csv --root {DATA_DIR} --report {_fr}/report.json
"""
    (_fr / "run.sh").write_text(_script)
    _p = subprocess.Popen(["bash", str(_fr / "run.sh")], stdout=open(_fr / "stdout.log", "w"), stderr=subprocess.STDOUT,
                          env=ENV, cwd=WORK, start_new_session=True)
    mo.md(f"Frugality probe started (pid {_p.pid}) on `{_src.parent.name}`; results appear in the status cell.")
    return


if __name__ == "__main__":
    app.run()
