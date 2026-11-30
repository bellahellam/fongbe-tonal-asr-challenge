# Phase 1–2 report: competition intelligence and codebase/data audit

Observed 2026-11-28 (leaderboard at 17:18 UTC). Everything below comes from the live Zindi pages, the Hugging Face
dataset listing, the local files, and `analysis/audit_text.py`. Nothing here is estimated unless it says so.

## 1. What winning means

| Item | Verified value |
|---|---|
| Timeline | opened 20 Nov 2026 · **closes 13 Dec 2026** (15 days left) · private reveal 14 Dec |
| Ranking metric | syllable-level weighted WER: `Σ √n_i · WER_i / Σ √n_i`, with `WER_i = E_i / n_i` on `syllabify()` output, **not capped** (insertions can push it above 1) |
| Current #1 public | **0.06236** (Brainiac, 17 submissions) |
| #2 / #3 / #10 | 0.06457 / 0.06727 / 0.07050 |
| Field | 235 ranked; 9 below 0.07; 44 below 0.08; 131 below 0.10; 207 beat the starter (0.218) |
| Starter baseline | 0.218 public / 0.213 private (w2v-BERT 2.0, 18 h, 2,000 steps) |
| Submissions | 5/day, 100 total; choose 2 for the private leaderboard |
| Public/private | the page says ~30 % / 70 % in one place and ~20 % / 80 % in another; voices and Bible books differ between the two sides |

**Target: < 0.0624 public, and robust on private.** The top 10 sit within 0.008 of each other, so the gap between ranks is
roughly a 10 % relative error reduction. Top scores are ~3.5× better than the starter, so the starter recipe is far from competitive.

Full snapshot: `reports/leaderboard_2026-11-28.md`.

## 2. Hard constraints (only for prize eligibility, not for ranking)

| Constraint | Limit | Implication |
|---|---|---|
| Weights on disk (encoder + LM + everything) | ≤ 1,000 MB | w2v-BERT 600 M fp32 ≈ 2.4 GB ✗; int8 ≈ 0.6 GB ✓ |
| Real-time factor | ≤ 1 on **one CPU thread**, model loading included, whole test | 600 M conformer on one thread is borderline and must be measured; 300 M or distilled models are safer |
| Peak RAM | ≤ 2 GB | fp32 600 M does not fit once activations are counted; int8 is required |
| Environment | offline, no GPU, x86-64 Linux | the Mac M3 cannot reproduce the official measurement (no `/proc`, no `unshare`, ARM). Final check needs a Linux x86 box or container |
| Pretrained models | openly available, **licence allowing commercial use**, declared, counted in size | w2v-BERT 2.0 (MIT) ✓, XLS-R (Apache-2.0) ✓, Whisper (MIT) ✓. **MMS checkpoints are CC-BY-NC → not allowed** |
| Data | only the provided data; only the Bible text in `Train_religious.csv`; no manual annotation | automatic filtering/weighting of uncertain data and pseudo-labelling are allowed; the LM must be trained on provided transcripts only |
| Code review | top 10 must deliver code, weights, Docker or script, licences and the **isolated encoder** within 48 h | reproducibility and seeds matter |

## 3. Codebase audit

The repo has only the official competition files plus a README; there is no training code yet.

| File | Status | Findings |
|---|---|---|
| `syllabify.py` | self-test OK | Mandatory for submission. NFD → lower case → look-alike fixes → drop punctuation/digits → syllables + tone digits |
| `normalize.py` | self-test OK | `tonal_target()` is the right CTC target space (NFD; tones as separate combining symbols) |
| `score.py` | **outdated** | Local copy computes corpus TSER (`errors / syllables`, capped at 1) and a 0.7/0.3 composite. That is **not** the leaderboard metric. The hub version (7,834 B vs 6,250 B locally) computes the √n-weighted metric |
| `test_score.py` | 12/12 locally | The hub README now expects **14/14**, so the local tests are also outdated |
| `conventions.md` | outdated | hub 4,809 B vs 4,297 B locally |
| `measure_frugality.py` | same size as hub | Linux only (needs `/proc`, `sched_setaffinity`, `unshare`) |
| `starter_notebook.ipynb` | read | w2v-BERT 2.0 + CTC on NFD chars (35 symbols) + adapter, greedy decoding, lr 5e-5, eff. batch 16, 2,000 steps, ≤15 s, reliable archive 000 only (~18 h), no augmentation, no LM, dynamic int8 for CPU |
| `README.md` | locally modified (uncommitted) | The hub README now says the data licence is CC-BY-SA-4.0, but the Zindi rules still say confidential. **Follow the stricter Zindi rule:** no redistribution, and delete the data at the end |

Environment: Apple M3, 8 cores, 16 GB RAM, **no CUDA GPU**, **37 GB free disk**, Python 3.13, torch 2.6 (MPS), transformers 5.0
(the starter pins 5.14.1). I installed `rapidfuzz 3.14.5` and `soundfile`.

## 4. Data audit (text and metadata; audio not yet available locally)

| Set | Utts | Hours | Speakers | Median dur | Syl/s | Tone-marked vowel syllables |
|---|---|---|---|---|---|---|
| reliable train | 47,927 | 100.8 | 598 | 7.0 s | 3.35 | 47 % |
| reliable val (`recommended_validation=1`) | 2,396 | 5.25 | 14 | 7.0 s | 3.43 | 46 % |
| uncertain p1 | 34,468 | 106.4 | 66 | 10.4 s | 2.83 | 44 % |
| uncertain p2 | 33,193 | 85.8 | 42 | 8.9 s | 2.95 | 48 % |
| uncertain p3 | 1,764 | 5.6 | 1 | 10.6 s | 2.74 | 40 % |
| religious | 16,275 | 39.9 | 1 | 8.7 s | 2.66 | 48 % |
| test | 9,407 | ~21.8 | 60 general + Bible reader | – | – | – |

Figures: `reports/audit/distributions.png`, `reports/audit/speakers.png`. Raw numbers: `reports/audit/text_audit.json`.

### Integrity
- IDs and paths are unique across all sets, with no empty transcriptions. `SampleSubmission` IDs exactly match `Test.csv` in the same order.
- **No speaker leakage:** validation voices are absent from reliable-train and uncertain. No speaker IDs are shared between sets.
- Religious train books are GEN, EXO, LEV, NUM, DEU, JOS, JDG, 2SA, 1KI. Test books are 1CH, 2CH, 2KI, PRO, ZEP, HAG, and none of them appear in training, as the organisers state.
- The maximum utterance length is 21 s for reliable, 46–56 s for uncertain, and 104 s for religious (one outlier, probably a bad segment). Only 0.08 % of reliable utterances exceed 15 s, but 12 % of p1 and 11 % of p3 do.

### Actionable findings
1. **The metric is per-utterance-normalised, not corpus TSER.** Every utterance contributes `√n·WER_i`, so hallucinated insertions on a short clip cost a lot, and the metric has no cap. Local validation must use this exact formula. I will implement it from the README definition and cross-check it against the updated hub `score.py` once we have access.
2. **Two orthographic conventions.** Religious text uses `d` where JML uses `ɖ` more often: d/(d+ɖ) is 0.32 vs 0.19–0.27 elsewhere. In 22 % of religious tokens, the tonal form differs from the reliable-majority form for the same toneless word (reliable-val's own rate is 15.6 %). The religious test is the same reader with presumably the same Bible orthography. **Domain-aware output (domain token/conditioning or domain-specific LM) is a concrete hypothesis**, and the reader is trivially identifiable from audio.
3. **Uncertain data has spelling noise as well as tone noise.** Only 92–94 % of uncertain tokens appear in the reliable vocabulary (99.3 % for val), and 25 % differ in tonal form from the reliable majority (vs 15.6 % baseline). p1 contains picture-description prompts repeated up to 20× with divergent spellings. The three protocols have similar statistics, so p1 is not obviously worse than p2. Model-based filtering will decide that.
4. **p1 and p3 have a hard spike at ~10 s** (see the duration histogram), consistent with a fixed recording window. It could mean speech truncated against a full transcript, which would be damaging for CTC. This needs checking on the audio (alignment/CTC-loss outliers).
5. **Vocabulary coverage is high:** val syllable OOV is 0.03 % with reliable-train alone, and val word-token OOV is 0.7 %. A word or syllable n-gram LM on training text is low-risk. Adding uncertain text lowers word OOV from 0.74 % to 0.54 %.
6. **Tones:** high 79 %, rising 19 %, low 2 %, falling/mid ≈ 0. About 53 % of vowel syllables are unmarked. Each tone mark is one NFD combining symbol, so tone errors are CTC symbol errors. A tone-specific head or loss weighting is testable.
7. **Religious specifics:** 46 chapter-title rows ("Axɔ́sú 1"), 418 rows with digits, and 783 with section headings joined by newlines. Digits are deleted by the scorer, so spoken numbers have no reference tokens. The model must learn to stay silent on them, and the LM should be trained in the same space. Speaking rate is a slow 2.66 syl/s.
8. **Validation design:** the 14 recommended voices (5.25 h) form the general validation set. For religious, hold out 2SA + 1KI (narrative history like the test's 1–2 Kings/Chronicles, ~7 h) rather than random rows.
9. **Duplicates:** 948 texts repeat (2,430 utterances), mostly picture prompts in p1 and short religious titles. Only 5 repeated texts are shared between val and train, so content leakage is negligible.

### Not yet done (blocked)
Audio integrity, sample-rate checks, SNR or loudness per protocol, acoustic duplicates, and the truncation check all need the audio.
The audio is **42.4 GB of tar archives** in a gated HF repo (`JaimeMaLangue/JML-Hackathon-fon-asr-data`, auto-approved gate),
and anonymous access is refused (401).

## 5. Feasibility verdict and recommended plan

- **This Mac cannot train a competitive model.** There is no CUDA GPU, and fine-tuning a 600 M model on MPS over 300+ h would take weeks. The 37 GB of free disk is also smaller than the ~42 GB of WAVs. It is fine for analysis, CPU inference and frugality tests, but the RTF check must be done on x86.
- Training needs a CUDA GPU with ≥ 24 GB (A100/L4/A10/4090 ideal; a Kaggle T4/P100 at 30 h/week is workable but slow) and ~100 GB of disk.
- **Model direction** (to be validated, not assumed): w2v-BERT 2.0 CTC fine-tuned on all data with domain conditioning, int8 for CPU. Alternative frugal candidates are XLS-R 300 M, or a distilled/pruned w2v-BERT, if the RTF on one x86 thread fails. Add a KenLM n-gram on provided transcripts with pyctcdecode beam search, with separate weights for the religious domain.
- **First experiments, in order of expected gain:** (1) full reliable + religious, longer training; (2) + uncertain with CTC-loss/confidence filtering; (3) LM shallow fusion; (4) domain conditioning; (5) int8 + RTF measurement on x86.
