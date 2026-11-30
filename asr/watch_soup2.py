"""Run the round-2 soups once E04_final training has released the GPU, then push every new export to the HF repo.

The trainer uses ~90 of 96 GB while E04_final trains, so soup inference waits for its `end`/`failed` event.
New export folders (round-2 soups and the pipeline's own E04_final, if it is exported meanwhile) are uploaded to
the private repo with the write token passed in HF_TOKEN, so nothing depends on browser downloads.

    HF_TOKEN=... python -m asr.watch_soup2 DATA RUNS [/marimo/export] [best_select]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = "bellah-ellam/fongbe-e03c-ckpt"
PUSH = ["best_fp16/*", "chosen.json", "report.json", "submission.csv"]


def final_ended(pj: Path) -> bool:
    for line in pj.read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == "e04_done" or (r.get("stage") == "final_train" and r.get("event") in ("end", "failed")):
            return True
    return False


def push(exp: Path, names, token):
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    for n in names:
        api.upload_folder(repo_id=REPO, folder_path=str(exp / n), path_in_repo=n, repo_type="model",
                          allow_patterns=PUSH)
        print(json.dumps({"event": "pushed", "export": n, "time": time.strftime("%H:%M:%S", time.gmtime())}), flush=True)


def main(data: str, runs: str, exp: str = "/marimo/export", best: str = "0.08098"):
    runs_p, exp_p = Path(runs), Path(exp)
    while not final_ended(runs_p / "pipeline.jsonl"):
        time.sleep(60)
    before = {p.name for p in exp_p.iterdir()}
    subprocess.run([sys.executable, "-m", "asr.soup", data, runs, exp, best])
    token = os.environ.get("HF_TOKEN")
    if not token:
        return
    push(exp_p, sorted({p.name for p in exp_p.iterdir()} - before), token)
    # the pipeline may export E04_final after the soups finish: wait for e04_done, then push what is new
    seen = {p.name for p in exp_p.iterdir()}
    while not any(json.loads(l).get("event") == "e04_done" for l in (runs_p / "pipeline.jsonl").read_text().splitlines()):
        time.sleep(60)
    push(exp_p, sorted({p.name for p in exp_p.iterdir()} - seen), token)


if __name__ == "__main__":
    main(*sys.argv[1:])
