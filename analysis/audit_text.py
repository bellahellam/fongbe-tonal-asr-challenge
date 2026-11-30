"""Phase 2 text/metadata audit of the competition CSVs. Read-only on the original data.

    python analysis/audit_text.py            -> reports/audit/*.json, *.png, printed summary
"""
from __future__ import annotations

import collections
import json
import sys
import unicodedata as ud
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from normalize import TONES, strip_tones, tonal_target  # noqa: E402
from score import syllables  # noqa: E402

OUT = ROOT / "reports" / "audit"
OUT.mkdir(parents=True, exist_ok=True)
TONE_NAME = {"́": "high", "̀": "low", "̌": "rising", "̂": "falling", "̄": "mid"}


def load():
    rel = pd.read_csv(ROOT / "Train_reliable.csv", keep_default_na=False)
    unc = pd.read_csv(ROOT / "Train_uncertain.csv", keep_default_na=False)
    bib = pd.read_csv(ROOT / "Train_religious.csv", keep_default_na=False)
    test = pd.read_csv(ROOT / "Test.csv", keep_default_na=False)
    sub = pd.read_csv(ROOT / "SampleSubmission-2.csv", keep_default_na=False)
    rel["set"] = np.where(rel.recommended_validation == 1, "reliable_val", "reliable_train")
    unc["set"] = "uncertain_" + unc.protocol
    bib["set"] = "religious"
    return rel, unc, bib, test, sub


def text_stats(df):
    tt = df.transcription.map(tonal_target)
    syl = tt.map(syllables)
    n_syl = syl.map(len)
    marks = collections.Counter(); vowel_syl = 0; marked_syl = 0
    for s in syl:
        for b, t in s:
            if any(c in "aeiouɛɔ" for c in b):
                vowel_syl += 1
                if t:
                    marked_syl += 1
            for c in t:
                marks[TONE_NAME[c]] += 1
    words = [w for t in tt for w in t.split()]
    raw_chars = collections.Counter(c for t in df.transcription for c in ud.normalize("NFD", t))
    return {
        "utterances": len(df), "hours": round(df.duration.sum() / 3600, 2), "speakers": df.speaker_id.nunique(),
        "dur_mean": round(df.duration.mean(), 2), "dur_p50": round(df.duration.median(), 2),
        "dur_p99": round(df.duration.quantile(0.99), 2), "dur_max": round(df.duration.max(), 2),
        "dur_min": round(df.duration.min(), 2), "share_gt_15s": round((df.duration > 15).mean(), 4),
        "share_gt_20s": round((df.duration > 20).mean(), 4),
        "empty_targets": int((tt == "").sum()),
        "syl_per_utt_mean": round(n_syl.mean(), 2), "syl_per_sec": round(n_syl.sum() / df.duration.sum(), 2),
        "words": len(words), "word_types": len(set(words)),
        "share_vowel_syllables_tone_marked": round(marked_syl / max(1, vowel_syl), 4),
        "tone_marks": dict(marks),
        "utt_with_digits": int(df.transcription.str.contains(r"\d").sum()),
        "utt_with_newline": int(df.transcription.str.contains("\n").sum()),
        "utt_with_quotes": int(df.transcription.str.contains('"').sum()),
        "rare_chars": {c: n for c, n in raw_chars.items() if n < 50 and not c.isspace()},
    }, tt, syl, n_syl


def main():
    rel, unc, bib, test, sub = load()
    alld = pd.concat([rel, unc, bib], ignore_index=True)
    report = {}

    # ---- basic integrity
    report["integrity"] = {
        "test_rows": len(test), "sample_rows": len(sub), "sample_ids_equal_test": sub.ID.tolist() == test.id.tolist(),
        "dup_ids_all": int(alld.id.duplicated().sum()), "dup_paths_all": int(alld.audio_path.duplicated().sum()),
        "null_transcriptions": int((alld.transcription.str.strip() == "").sum()),
        "speaker_overlap_rel_unc": sorted(set(rel.speaker_id) & set(unc.speaker_id))[:20],
        "speaker_overlap_rel_bib": sorted(set(rel.speaker_id) & set(bib.speaker_id)),
        "val_speakers_in_train_reliable": sorted(set(rel[rel.recommended_validation == 1].speaker_id)
                                                 & set(rel[rel.recommended_validation == 0].speaker_id)),
        "val_speakers_in_uncertain": sorted(set(rel[rel.recommended_validation == 1].speaker_id) & set(unc.speaker_id)),
    }

    # ---- per-set statistics
    groups = {k: g for k, g in alld.groupby("set")}
    per = {}; tts = {}; syls = {}
    for k, g in groups.items():
        s, tt, syl, n_syl = text_stats(g)
        per[k] = s; tts[k] = tt; syls[k] = syl
        alld.loc[g.index, "n_syl"] = n_syl
        alld.loc[g.index, "target"] = tt
    report["per_set"] = per

    # ---- speakers
    spk = alld.groupby(["set", "speaker_id"]).duration.agg(["count", "sum"])
    report["speakers"] = {k: {"n": int(len(v)), "min_min": round(v["sum"].min() / 60, 1),
                              "median_min": round(v["sum"].median() / 60, 1), "max_min": round(v["sum"].max() / 60, 1),
                              "top5_share": round(v["sum"].nlargest(5).sum() / v["sum"].sum(), 3)}
                          for k, v in spk.groupby(level=0)}

    # ---- religious books/chapters
    report["religious_books"] = bib.groupby("book").duration.sum().div(60).round(1).sort_values(ascending=False).to_dict()
    report["religious_test_books_in_train"] = sorted(set(bib.book) & {"2CH", "PRO", "ZEP", "HAG", "2KI", "1CH"})
    report["religious_chapter_title_rows"] = int(bib.transcription.str.match(r"^\s*\S+\s+\d+\s*$").sum())

    # ---- duplicate / overlapping transcriptions (prompt reuse => content leakage risk)
    key = alld.target.str.strip()
    dup = alld[key != ""].groupby(key[key != ""]).agg(n=("id", "size"), sets=("set", lambda x: sorted(set(x))),
                                                       spk=("speaker_id", "nunique"))
    multi = dup[dup.n > 1]
    report["duplicate_texts"] = {
        "distinct_texts_repeated": int(len(multi)), "utterances_in_repeated_texts": int(multi.n.sum()),
        "max_repeats": int(multi.n.max()) if len(multi) else 0,
        "shared_between_val_and_train": int(sum(("reliable_val" in s) and len(s) > 1 for s in multi.sets)),
        "top": [(t[:80], int(r.n), r.sets) for t, r in multi.sort_values("n", ascending=False).head(10).iterrows()],
    }
    # same text across reliable and uncertain: lets us compare tones on identical sentences
    tl = strip_tones
    rel_map = {}
    for t in alld[alld.set.str.startswith("reliable")].target:
        rel_map.setdefault(tl(t), set()).add(t)
    same_seg = alld[alld.set.str.startswith("uncertain")].target.map(lambda t: tl(t) in rel_map)
    report["uncertain_texts_also_in_reliable_segmental"] = {
        p: int(same_seg[alld.loc[same_seg.index, "set"] == p].sum()) for p in ["uncertain_p1", "uncertain_p2", "uncertain_p3"]}

    # tone agreement on those overlaps: syllable tone mismatch rate uncertain vs reliable
    from score import measure
    pairs = collections.defaultdict(list)
    for i in same_seg[same_seg].index:
        t = alld.at[i, "target"]
        ref = sorted(rel_map[tl(t)])[0]
        pairs[alld.at[i, "set"]].append((ref, t))
    report["uncertain_vs_reliable_same_sentence"] = {
        k: {"n": len(v), **{m: round(x, 4) for m, x in measure(v).items() if m in ("TSER", "TER_conditional")}}
        for k, v in pairs.items()}

    # ---- vocabulary coverage of validation by train sets
    def vocab(sets):
        return collections.Counter(w for k in sets for t in tts[k] for w in t.split())
    v_val = vocab(["reliable_val"])
    cov = {}
    for name, sets in {"reliable_train": ["reliable_train"],
                       "reliable_train+uncertain": ["reliable_train", "uncertain_p1", "uncertain_p2", "uncertain_p3"],
                       "all_train": ["reliable_train", "uncertain_p1", "uncertain_p2", "uncertain_p3", "religious"]}.items():
        v = vocab(sets)
        tok = sum(v_val.values())
        cov[name] = {"val_token_OOV_rate": round(sum(n for w, n in v_val.items() if w not in v) / tok, 4),
                     "val_type_OOV_rate": round(sum(1 for w in v_val if w not in v) / len(v_val), 4),
                     "train_types": len(v)}
        # syllable-level OOV (what matters for the metric)
        sv = set(b + t for k in sets for s in syls[k] for b, t in s)
        vs = [b + t for s in syls["reliable_val"] for b, t in s]
        cov[name]["val_syllable_OOV_rate"] = round(sum(x not in sv for x in vs) / len(vs), 5)
    report["vocab_coverage_on_reliable_val"] = cov

    # ---- tone-distribution differences (marks per vowel syllable) by set
    report["tone_distribution"] = {k: {t: round(n / sum(v["tone_marks"].values()), 4) for t, n in v["tone_marks"].items()}
                                   for k, v in per.items()}

    # ---- symbol inventory of tonal_target space (CTC vocab)
    inv = collections.Counter(c for t in alld.target for c in t)
    report["ctc_symbol_inventory"] = {("SPACE" if c == " " else c): n for c, n in inv.most_common()}

    (OUT / "text_audit.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    alld[["id", "set", "speaker_id", "duration", "n_syl"]].to_csv(OUT / "utterance_index.csv", index=False)

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["reliable_train", "reliable_val", "uncertain_p1", "uncertain_p2", "uncertain_p3", "religious"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for k in order:
        g = alld[alld.set == k]
        ax[0].hist(g.duration.clip(upper=30), bins=60, histtype="step", density=True, label=k, lw=1.4)
        ax[1].hist((g.n_syl / g.duration).clip(upper=10), bins=60, histtype="step", density=True, label=k, lw=1.4)
    ax[0].set_title("Duration (s, clipped at 30)"); ax[1].set_title("Speaking rate (syllables / s)")
    ax[0].legend(fontsize=8)
    tones = ["high", "low", "rising", "falling", "mid"]
    bottom = np.zeros(len(order))
    for t in tones:
        vals = np.array([report["tone_distribution"][k].get(t, 0) for k in order])
        ax[2].bar(order, vals, bottom=bottom, label=t); bottom += vals
    ax[2].set_title("Tone-mark distribution"); ax[2].legend(fontsize=8); ax[2].tick_params(axis="x", rotation=35)
    for a in ax[:2]:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "distributions.png", dpi=110)

    fig, ax = plt.subplots(figsize=(10, 4))
    for k in order[:-1]:
        v = np.sort(spk.loc[k]["sum"].values / 60)[::-1]
        ax.plot(np.arange(1, len(v) + 1), v, label=f"{k} ({len(v)} spk)")
    ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xlabel("speaker rank"); ax.set_ylabel("minutes")
    ax.set_title("Minutes per speaker"); ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "speakers.png", dpi=110)

    print(json.dumps({k: report[k] for k in report if k not in ("ctc_symbol_inventory",)}, indent=1,
                     ensure_ascii=False, default=str)[:12000])


if __name__ == "__main__":
    main()
