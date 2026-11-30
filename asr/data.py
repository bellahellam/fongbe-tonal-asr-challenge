"""Competition CSVs -> training / validation splits.

Validation design (see reports/PHASE1_2_AUDIT.md):
- general_dev / general_holdout: the 14 `recommended_validation` voices, split 10 / 4 by a fixed seed (unseen voices).
- religious_dev = 2 Samuel (2SA), religious_holdout = 1 Kings (1KI): whole books, like the test.
- *_holdout sets are never used for model selection; they are only read for final confirmation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import asr  # noqa: F401
from normalize import tonal_target

RELIGIOUS_DEV_BOOKS = {"2SA"}
RELIGIOUS_HOLDOUT_BOOKS = {"1KI"}
N_GENERAL_HOLDOUT_SPEAKERS = 4
SPLIT_SEED = 2026
MAX_RELIGIOUS_SECONDS = 30.0      # drops the single 104 s religious outlier


def _read(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / name, keep_default_na=False)


def general_val_speakers(rel: pd.DataFrame):
    spk = sorted(rel.loc[rel.recommended_validation == 1, "speaker_id"].unique())
    rng = np.random.default_rng(SPLIT_SEED)
    hold = set(rng.choice(spk, N_GENERAL_HOLDOUT_SPEAKERS, replace=False).tolist())
    return [s for s in spk if s not in hold], sorted(hold)


def load_pool(data_dir: Path, name: str) -> pd.DataFrame:
    """name: reliable_train | general_dev | general_holdout | religious_train | religious_dev | religious_holdout |
    uncertain_p1 | uncertain_p2 | uncertain_p3 | test"""
    data_dir = Path(data_dir)
    if name == "test":
        df = _read(data_dir, "Test.csv")
        df["transcription"] = ""
        df["domain"] = "unknown"
    elif name.startswith(("reliable", "general")):
        df = _read(data_dir, "Train_reliable.csv")
        dev, hold = general_val_speakers(df)
        df = {"reliable_train": df[df.recommended_validation == 0],
              "general_dev": df[df.speaker_id.isin(dev)],
              "general_holdout": df[df.speaker_id.isin(hold)]}[name]
        df = df.assign(domain="general")
    elif name.startswith("religious"):
        df = _read(data_dir, "Train_religious.csv")
        held = RELIGIOUS_DEV_BOOKS | RELIGIOUS_HOLDOUT_BOOKS
        df = {"religious_train": df[~df.book.isin(held)],
              "religious_dev": df[df.book.isin(RELIGIOUS_DEV_BOOKS)],
              "religious_holdout": df[df.book.isin(RELIGIOUS_HOLDOUT_BOOKS)],
              "religious_all": df}[name]
        df = df[df.duration <= MAX_RELIGIOUS_SECONDS].assign(domain="religious")
    elif name.startswith("uncertain_"):
        df = _read(data_dir, "Train_uncertain.csv")
        df = df[df.protocol == name.split("_", 1)[1]].assign(domain="general")
    else:
        raise ValueError(name)
    df = df.copy()
    df["pool"] = name
    df["wav"] = df.audio_path.map(lambda p: str(data_dir / p))
    df["target"] = df.transcription.map(tonal_target).str.strip()
    return df.reset_index(drop=True)


def load_pools(data_dir, names, subset_ids_file=None, max_seconds=None, require_audio=True):
    df = pd.concat([load_pool(data_dir, n) for n in names], ignore_index=True)
    if subset_ids_file:
        ids = set(json.loads(Path(subset_ids_file).read_text()))
        df = df[df.id.isin(ids)]
    if "duration" in df and max_seconds:
        df = df[df.duration <= max_seconds]
    if require_audio:
        df = df[df.wav.map(lambda p: Path(p).exists())]
    return df.reset_index(drop=True)
