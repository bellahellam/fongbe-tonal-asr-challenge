# Experiment log

## Leaderboard tracking

| Date (UTC) | #1 public | Our best public | Difference | Our rank | Model version |
|---|---|---|---|---|---|
| 2026-11-28 17:18 | 0.06236 (Brainiac) | – (no submission) | – | – | – |
| 2026-11-28 22:20 | 0.06236 (Brainiac) | **0.10078** | +0.03842 (+62 %) | 134 | E01 `best` (step 16k), greedy CTC |
| 2026-11-29 12:30 | 0.06236 (Brainiac) | **0.08769** | +0.02533 (+41 %) | 102 | E03a `best` (step 20k) + word 4-gram LM (α 0.3, β 0.5, beam 32) |
| 2026-11-29 15:35 | 0.06236 (Brainiac) | **0.08422** | +0.02186 (+35 %) | – | E03c (E03a → E03b noisy re-toned → clean 4k) + LM (α 0.4, β 0.5, beam 32) |
| 2026-11-30 ≈ 11:45 | 0.06236 (Brainiac) | **0.08096** | +0.01860 (+30 %) | 61 | E04abc_soup: weight average of E04a + E04b + E03c + LM (α 0.4, β 1.0, beam 32) |
| 2026-11-30 ≈ 14:30 | 0.06236 (Brainiac) | **0.08030** | +0.01794 (+29 %) | 59 | E04abcs_soup: weight average of E04a + E04b + E03c + E04s1 + LM (α 0.4, β 1.0, beam 32) |
| 2026-11-30 ≈ 17:20 | 0.06236 (Brainiac) | **0.07965** | +0.01729 (+28 %) | 56 | E04x7_soup: weight average of 7 (E04a, E04b, E03c, E04s1, E04m1-3) + LM (α 0.4, β 1.0, beam 32) |
| 2026-11-30 ≈ 18:35 | 0.06236 (Brainiac) | 0.07965 (unchanged) | +0.01729 | 56 | E04x7sp_soup scored 0.08020: worse despite better dev (selection bias) |

## Validation protocol (fixed 2026-11-28, `asr/data.py`)

| Split | Content | Use |
|---|---|---|
| general_dev | 10 of the 14 `recommended_validation` voices | model selection |
| general_holdout | the other 4 voices (seed 2026) | final confirmation only |
| religious_dev | book 2SA (whole book) | model selection |
| religious_holdout | book 1KI (whole book) | final confirmation only |

- Metric: √n-weighted syllable WER (`asr/metrics.py`), cross-checked against the hub `score.py` on every eval.
- Selection score: 0.68 × general_dev + 0.32 × religious_dev (the test's 6,382 / 3,025 utterance split).
- Code: `asr/` (train, transcribe, audit). molab notebook built by `cloud/build_molab.py`.

## Experiments

| ID | Date | Model | Data | Preprocessing | Training | Validation (general / religious) | Efficiency | Findings |
|---|---|---|---|---|---|---|---|---|
| E00 | 2026-11-28 | w2v-BERT 2.0 + CTC (NFD chars, 47 symbols), adapter, 606 M params | reliable archive 000 only (starter subset), ≤ 15 s | starter recipe: `tonal_target`, no augmentation | bs 4 × accum 4, AdamW 5e-5, linear warmup 300 → 2,000 steps, bf16 (starter: fp16) | step 1000: 0.2411 / 0.2451; **step 2000: 0.1964 / 0.2221** (select 0.2046); cond. TER 0.071 / 0.097 | RTX PRO 6000: 18.7 min train, 212 h audio/h, 24.9 GB | Reproduces the starter (~0.206 on val voices). Our wWER equals the hub `score.py` to 5 decimals. Test submission written (9,407 rows, checks pass), not uploaded |
| E01 | 2026-11-28 | same | reliable_train + religious_train (all books but 2SA/1KI), ≤ 20 s | same | dynamic batches ≤ 280 s, AdamW 1e-4, cosine, warmup 1,000, 16,000 steps | select by step: 2k 0.1604 · 4k 0.1408 · 6k 0.1248 · 8k 0.1176 · 10k 0.1087 · 12k 0.1029 · 14k 0.0988 · **16k 0.0978** (general_dev **0.12688** / religious_dev **0.03594**; cond. TER 0.0446 / 0.0197). Best = last step | RTX PRO 6000: 183.2 min, 1,190 h of audio seen (≈ 3.4 epochs), 390 h audio/h, 68 GB | Selection score −52 % vs E00 (general −35 %, religious −84 %). Still improving at the last eval with LR already at 0, so the schedule is the limit, not the data: a longer run or more data should still pay. General speech is now ~3.5× the religious error and drives the score. Test submission written from `best` (9,407 rows, 0 empty, all format checks pass). **Public LB 0.10078 (rank 134)** vs local select 0.0978: local validation is optimistic by only 0.003 (3 %), so it is a reliable proxy. Exported to `/marimo/export/E01_reliable+religious_scaled` (submission, metrics, args, fp16 checkpoint): 1.21 GB, which is **over the 1,000 MB frugality cap**, so int8 or a smaller encoder is needed before prize eligibility |

## Phase notes

### 2026-11-28 — Phase 1–2 (audit)
- Official self-tests: `syllabify.py` OK, `normalize.py` OK, `test_score.py` 12/12 (the local copy is outdated; the hub expects 14/14).
- The leaderboard metric is √n-weighted per-utterance syllable WER, uncapped. The local `score.py` computes corpus TSER instead.
- Report: `reports/PHASE1_2_AUDIT.md`. Blocked on audio access (gated HF repo, 42.4 GB) and GPU compute.

### 2026-11-28 — Compute probe on molab (`cloud/molab_probe.py`)
- Machine: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), 20 CPUs, 160 GB RAM, gVisor sandbox, Python 3.13.11.
- bf16 dense matmul: 405 TFLOPS.
- HF access works (22 archives, 42.4 GB). `audio_test_001.tar` (368 MB) downloaded in ~1 s (288 MB/s), sha256 OK. Estimated time to download all audio: ~2–3 min plus extraction.
- w2v-BERT 2.0 training step (bf16, no gradient checkpointing, random 10 s inputs): batch 16 → 0.39 s/step (406 h of audio per hour, 37 GB VRAM); batch 32 → 0.73 s/step (440 h of audio per hour, 65 GB VRAM); batch 64 → out of memory. **One pass over 350 h ≈ 50 min of pure compute.**
- Disk numbers are not meaningful under gVisor (`/` reports 8 EB). Real capacity is unverified; `/mnt/molab` is the persistent mount.
- Bug fixed locally: the audio-format cell ran before the download (no dependency), so it showed 0 WAVs.

### 2026-11-28 — Phase 3 data on molab (`cloud/molab_phase3.py`)
- Hub CSVs, SampleSubmission, `normalize.py` and `syllabify.py` are **byte-identical** to the local project files (sha256). Hub `test_score.py`: 14/14.
- Audio: 22 archives, all sha256 OK, **145,430 WAVs** (exactly the CSV row count). Download + extract: 5.5 min.
- Audio audit (`asr/audit_audio.py`, aggregates only):
  - Every file is readable, 16 kHz, mono, PCM_16. **0** CSV/WAV duration mismatches > 0.1 s. Test = 21.75 h.
  - **The ~10 s spike in p1/p3 is NOT truncation.** p1 spike (10,841 clips): trailing silence median 2.4 s, only 2.0 % end in speech (vs 6.4 % for the other p1 clips). p3: 2.0 s, 2.9 %. They are fixed-length recordings padded with silence. Hypothesis from Phase 2 rejected.
  - **Religious clips are cut tight:** trailing silence median 0.12 s, 22.5 % end at speech level (vs ~5 % elsewhere). Studio quality (SNR median 84.9 dB vs 60–75 dB elsewhere).
  - Median SNR: reliable 60.9, p1 65.7, p2 67.4, p3 68.7, test 75.1 dB. Clipping is negligible (6 reliable utterances > 0.1 % clipped).
  - Near-silent clips (speech < 10 % of frames): p1 12, p2 9, p3 1, reliable 0. Candidates for filtering.
  - Exact duplicate audio: 413 files in 184 groups, **all within one set. No train/test or train/val audio overlap.**
- No persistent mount was found: only `/home/marimo` and `/marimo` are writable. Checkpoint persistence across sessions is still unsolved.

### 2026-11-28 — E01 on the public leaderboard; E02 plan
- Public 0.10078 vs local select 0.09778. The local protocol tracks the leaderboard within 3 %, so experiments can be chosen locally without spending submissions.
- Gap to #1 (0.06236): −38 % relative needed. On test-share weights that means general ≈ 0.08 if religious reaches ≈ 0.025.
- Unused levers in E01: no SpecAugment (`--mask-time-prob` 0), none of the 198 h of uncertain data, greedy decoding (no LM), and LR still decaying to 0 while the score was improving.
- LM: kenlm does not build on Python 3.13 (locally), so `asr/lm.py` implements interpolated Kneser-Ney in pure Python and plugs into pyctcdecode (installed `--no-deps`, because its numpy<2 pin would downgrade torch's numpy). Dev perplexity with 4-grams: general 43.8 / religious 137 (reliable + Bible text), or 47.8 / 160 with uncertain text added (noisier spellings). Built in seconds, < 1 GB RAM.
- E02 = warm start from E01 best + uncertain clips whose label E01 agrees with (syllable WER ≤ 0.4, `asr/score_pool.py`) + SpecAugment 0.05, lr 5e-5 cosine, 14k steps.
- **Decode bug found and fixed (`asr/train.py:transcribe`)**: greedy decoding ran over the padded frames of each batch, so short clips could get junk symbols at the end. Decoding only each clip's valid frames (as `asr/lm_decode.py` does) scores E01 at **general_dev 0.12041 / religious_dev 0.03162 (select 0.0920)** instead of 0.12688 / 0.03594 (0.0978): −6 % for free. The E01 public score (0.10078) came from the buggy decoder. The fix was patched into the molab session before E02 training starts; `asr/score_pool.py` filtering of uncertain data was already running with the old decoder (slightly pessimistic WERs, applied uniformly).
- **LM decoding on E01 (dev sets, beam 32, word 4-gram KN on reliable_train + religious_train text):**

  | alpha | beta | general_dev | religious_dev | select |
  |---|---|---|---|---|
  | greedy (trimmed) | – | 0.12041 | 0.03162 | 0.09200 |
  | 0.3 | 0 | 0.10951 | 0.03075 | 0.08431 |
  | **0.3** | **1** | **0.10948** | **0.03076** | **0.08429** |
  | 0.3 | 2 | 0.10987 | 0.03085 | 0.08458 |
  | 0.5 | 0 / 1 / 2 | – / 0.10937 / 0.10923 | – / 0.03114 / 0.03136 | 0.08497 / 0.08434 / 0.08431 |
  | 0.8 | 0 / 1 / 2 | 0.11461 / 0.11299 / 0.11242 | 0.03204 / 0.032 / 0.03209 | 0.08819 / 0.08707 / 0.08671 |

  The LM gives −9 % on general and −3 % on religious (select −8.4 % vs trimmed greedy, −14 % vs what was submitted). The surface is flat for alpha 0.3–0.5 when beta grows with alpha. Next: lower alpha (0.15–0.25), beam 64, and the LM variant with uncertain text (decoding when this was written).
- Rules re-read 2026-11-28: nothing forbids or allows pseudo-labelling the test audio explicitly; Zindi may disqualify practices that "compromise the inherent value" of the solution. Not used.
- `asr/lm_decode.py` now takes several checkpoints (`--ckpt a,b`) and averages their frame probabilities (same vocabulary and frame rate), for an E01 + E02 ensemble.
- **LM text variant:** adding uncertain transcripts to the LM text hurts (best select 0.08583 vs 0.08429 with reliable + Bible text only). The noisier spellings and tones in uncertain labels pull the decoder off the reference conventions. Keep the LM on reliable_train + religious_train.
- **Uncertain-data filter (E01 greedy vs label, old untrimmed decoder):**

  | pool | utts / h | syllable WER q25 / q50 / q75 / q90 | WER without tones, median | kept (WER ≤ 0.4) |
  |---|---|---|---|---|
  | p1 | 34,468 / 106.4 | 0.176 / 0.265 / 0.385 / 0.556 | 0.129 | 26,836 / 84.3 h |
  | p2 | 33,193 / 85.8 | 0.160 / 0.233 / 0.333 / 0.450 | 0.100 | 28,601 / 74.2 h |
  | p3 | 1,764 / 5.6 | 0.200 / 0.297 / 0.413 / 0.532 | 0.125 | 1,295 / 4.1 h |

  Disagreement is mostly tonal: the median WER halves when tones are ignored. That matches the "uncertain tone annotation" description. Risk for E02: noisy tone labels may hurt tone accuracy, so watch the conditional TER at each eval.
- **E02 started 23:03 UTC:** 117,692 utts / 291.7 h (reliable 47,926, Bible 13,754, p1 26,224, p2 28,513, p3 1,275 after the ≤ 20 s cap). 391 h audio/h, 77 GB. ETA ≈ 01:50 UTC.
- **E02 step 2000 (trimmed decoder):** general_dev 0.15408 (cond. TER 0.0581, segmental SER without tones 0.1057) / religious_dev 0.04558 (TER 0.0238), select 0.11936. That is **worse than its E01 starting point** (0.12041 / 0.03162 with the same decoder). Expected partly from the warm restart (LR back to 5e-5 peak, SpecAugment newly on). Raised tone errors could also come from the noisy uncertain tone labels. Decision point at steps 4000–6000: if E02 is not below E01 by then, stop it and switch to (a) E01 continued on clean data + SpecAugment, or (b) uncertain data with tones re-labelled from E01 where the untoned words agree.

### 2026-11-29 — molab sandbox lost; E03 rebuild
- **05:56 UTC: the molab sandbox had been recycled** (uptime 1 min, empty `/home/marimo`, no `/marimo/export`). Lost: data, E01 and E02 checkpoints, logprob caches, LM files, the E02 results after step 2000 and the LM grid-2 results. Nothing but the E01 submission CSV had been downloaded. **E02 has no final result; its outcome is unknown.** Lesson: nothing on molab outlives the sandbox (the "persistent" `/mnt/molab` holds only molab's own files). Every checkpoint must be downloaded to the Mac as soon as it exists, and the notebook tab must stay connected.
- Rebuild = `asr/pipeline.py`, one background process launched from notebook section 7, which skips stages whose outputs exist and exports a downloadable package after each milestone:
  1. **E03a**: base w2v-BERT 2.0, reliable + religious train, E01 recipe + SpecAugment 0.05, **24k steps** (E01 was still improving at 16k).
  2. LM grid (α 0.2/0.3/0.4 × β 0.5/1/2, beam 32, 4-gram on reliable + Bible text) on dev, then Test decode with the best → **export 1**.
  3. Score the uncertain pools with E03a (keep WER ≤ 0.4) and **re-tone** their labels from E03a (`asr/relabel_tones.py`).
  4. **E03b**: warm start from E03a, clean + kept uncertain with re-toned labels, 12k steps, lr 5e-5.
  5. Best of {E03a, E03b, E03a+E03b ensemble} by dev select with LM → Test → **export 2** (`E03_final`).
- Likely cause of the loss: the notebook's own note, "molab stops notebooks after 90 min idle and after 12 h". The overnight run had no browser connected.
- **E03 pipeline launched ~06:43 UTC 2026-11-29** in the new sandbox (started 05:55, so the 12 h limit is ≈ 17:55). The new code was loaded from the uploaded `molab_phase3.py` into the old notebook by a launch cell (11 files, `--label-override` present). E03a step 100 at 06:44: loss 2.72, GPU 100 %, 65.6 GB. Expected: E03a done ≈ 11:20, export 1 ≈ 11:50, E03_final ≈ 15:00 UTC.
- **E03a check, 08:15 UTC (step 8300, train loss ≈ 0.19, GPU 100 %, 68 GB, ≈ 90 steps/min):** dev select **4k 0.14444 · 8k 0.12943** (trimmed decoder). E01 at the same steps scored 0.1408 / 0.1176, and that was with the old untrimmed decoder, which was about 6 % pessimistic. So E03a is **behind E01 at equal steps**. That is expected at this point: on the 24k cosine schedule the LR at 8k is still ≈ 0.79 of peak (E01's 16k schedule was ≈ 0.55 at 8k), and SpecAugment slows early fitting. The real comparison is the end of the run against E01's 0.0920 (trimmed). Watch point: if the 16k eval is not clearly below E01's 16k (0.0978 untrimmed ≈ 0.092 trimmed), the extra steps and SpecAugment are not paying off. On pace, E03a should finish ≈ 11:10–11:20 UTC.
- **E03a check, 09:07 UTC (step 12,950, loss ≈ 0.13, ≈ 89 steps/min, finish ≈ 11:10 UTC):** dev select **12k 0.11286**. E01 at 12k was 0.1029 (untrimmed decoder). Compared at equal steps, E03a is still behind. Compared at equal learning rate (E03a 12k ≈ 0.53 of peak, E01 8k ≈ 0.55), E03a is ahead: 0.1129 vs 0.1176. If E03a gains as much as E01 did from that point down to LR 0 (−17 %), it ends near **0.094**, about E01's trimmed 0.0920. That would be a small or no gain from the extra steps and SpecAugment, so the LM, the re-toned uncertain data (E03b) and the ensemble have to carry the improvement. The browser pane had closed between checks (status last drawn at 08:58). The kernel and training were unaffected; the tab was reopened at 09:06.
- **E03a 16k eval (09:41 UTC): dev select 0.10354** (trimmed decoder), now `best`. LR factor ≈ 0.27 of peak. E01 at a similar LR (≈ 11k) was ≈ 0.106 untrimmed, ≈ 0.100 trimmed, so E03a is **not ahead of E01 at matched LR**. E01 gained a further 8 % from there to LR 0. The same gain puts E03a's final near **0.095**, slightly worse than E01's 0.0920 (trimmed). Working conclusion: on clean data, SpecAugment 0.05 + 24k cosine gives no gain over E01. The run continues, since the pipeline needs E03a for the re-toning stage either way, and the final 20k/24k evals settle it.
- **E03a 20k eval (10:25 UTC): dev select 0.0982** (new `best`; train loss ≈ 0.08, LR ≈ 7 % of peak). E01 at a similar LR (14k) was 0.0988 untrimmed, ≈ 0.093 trimmed, and its final was 0.0920 trimmed. So E03a stays ≈ 5 % behind E01 at matched LR, and its 24k final should land ≈ 0.095. This confirms that SpecAugment 0.05 + 24k steps does not beat E01's recipe on clean data. E03a still feeds the LM and re-toning stages. (The status line is wider than the cell, so reading evals needs a horizontal scroll in the output.)
- **E03a finished (11:08 UTC, 265 min, 1,785 h audio seen ≈ 13 epochs).** Final 24k eval 0.09826. `best` = **20k, select 0.09820**, so the last 4k steps at near-zero LR added nothing.
- **E03a + LM (a_lm, 11:09–11:15 UTC):** grid alpha {0.2, 0.3, 0.4} × beta {0.5, 1, 2}, beam 32, word 4-gram KN on reliable + religious train text. Best **alpha 0.3, beta 0.5: general_dev 0.11075 / religious_dev 0.03146, select 0.08538** (greedy 0.0982 → −13 %). E01 + LM was select 0.0843 (general 0.1095 / religious 0.0308), so E03a + LM is ≈ 1 % worse than E01 + LM: same level. Test decoded with the chosen setting and **exported to `/marimo/export/E03a_clean_specaug_24k`** (submission.csv, report.json, test_plain.csv, fp16 `best`, metrics, lm_results, chosen.json). Expected public ≈ 0.085–0.088 (local tracked public within 3 % for E01).
- b_prep started 11:15 UTC: scoring the uncertain pools with E03a (`asr.score_pool`, thr 0.4).
- **b_prep done.** Scoring the uncertain pools with E03a (`b_score`, 29.6 min, trimmed greedy). Kept at syllable WER ≤ 0.4:

  | pool | kept utts / h | median WER (E03a vs label) |
  |---|---|---|
  | p1 | 26,728 / 84.0 h | 0.267 |
  | p2 | 28,5xx / 74.0 h | 0.238 |
  | p3 | 1,305 / 4.2 h | 0.297 |

  So E03a agrees with the labels about as much as E01 did (0.265 / 0.233 / 0.297). `ids_keep` = 118,234 utterances.
- **Re-toning (`b_retone`, 6 s):** 69,425 uncertain utterances, 1,504,252 words. **181,781 words re-toned (12.1 %)**: p1 93,775, p2 81,781, p3 6,225. Only words whose untoned form matches E03a's output were changed.
- **E03b started ≈ 11:45 UTC** (warm start from E03a `best`, clean + kept uncertain with re-toned labels, lr 5e-5, 12k steps, eval every 2k). Step 1,350 at 12:00 (loss 0.23, ≈ 88 steps/min, 77 GB), so the ETA is ≈ 13:58 UTC, then b_lm. A second status cell on molab now shows the E03b prep summary and evals.
- **E03b 2k eval (≈ 12:08 UTC): general_dev 0.15586 / religious_dev 0.04452, select 0.12023.** That is far worse than its E03a start (0.0982), and the same as E02 at 2k (0.11936, un-re-toned labels). So re-toning did not prevent the early drop. Train loss on the mix is 0.23, against 0.07 for E03a on clean data at the end. Causes, still to separate: the warm restart at peak LR 5e-5, noisy uncertain labels (12 % of words re-toned, but spelling and word differences remain), or a domain shift in the uncertain audio. Watch 4k/6k. If E03b is not back near E03a by 6k–8k, uncertain data in this form hurts, and the b_lm stage will pick E03a (or the ensemble) anyway.
- **E03a + LM on the public LB (submitted ≈ 12:30 UTC): 0.08769, rank 102** (was 0.10078). Local select 0.08538, so public/local = 1.027: local validation tracks public within 3 % again (E01: 1.030). Gap to #1 (0.06236): 0.0253 (+41 %). #2 lokpatchu 0.06457.
- **E03b 4k eval (≈ 12:30 UTC): general_dev 0.14354 / religious_dev 0.04178, select 0.11098.** Recovering (0.120 → 0.111), still behind E03a (0.0982).
- **E03c queued (12:37 UTC, `asr/pipeline_c.py`, pid 39908 on molab):** a noisy-then-clean curriculum, so the model's last updates come from clean labels. It waits for `pipeline_done`, then:
  1. Fine-tunes E03b `best` on reliable + religious only: 4k steps, lr 3e-5 cosine, warmup 300, SpecAugment 0.05, eval every 1k.
  2. LM-tunes C, A+C and A+B+C on dev (same 3×3 grid), and compares them with the pipeline's a / b / a+b scores.
  3. Decodes Test and exports `/marimo/export/E03c_final` only if a new candidate has the lowest dev select. Otherwise it logs `no_gain`.

  The logic was tested locally with mocked training and decoding (gain and no-gain cases). The file reached molab compressed and base64-encoded in a notebook cell; md5 verified. ETA: pipeline done ≈ 14:30, then c_train ≈ 50 min and LM/test ≈ 20 min, so E03c ≈ 15:40 UTC (sandbox end ≈ 17:55).
- **E03b 6k eval (≈ 12:55 UTC): general_dev 0.13863 / religious_dev 0.03996, select 0.10705.** Trend 0.120 → 0.111 → 0.107. It is improving as the LR falls (≈ 0.55 of 5e-5 at 6k) but still 9 % behind E03a (0.0982), and general_dev (0.139) is the gap. Ends 12k ≈ 13:58 UTC.
- **E03b 8k eval (≈ 13:18 UTC): general_dev 0.13227 / religious_dev 0.03815, select 0.10215.** Still 4 % behind E03a's 0.0982, with general_dev the gap (0.132). Step 8,550 at 13:26 (loss 0.17). On E03a's curve it could finish near or slightly below E03a.
- **E03b 10k eval (≈ 13:40 UTC): general_dev 0.13090 / religious_dev 0.03748, select 0.10101.** Gains are flattening (0.1022 → 0.1010) with LR at 4 % of peak, so the 12k final should land ≈ 0.100, about 2 % worse than E03a (0.0982). Conclusion: the uncertain pools, even filtered (WER ≤ 0.4) and re-toned, do not help this model when used as a continuation. The b_lm stage will show whether A+B as an ensemble helps despite this, and E03c (clean fine-tune of B) whether the noisy stage helps as pre-training.
- **E03b finished (12k at ≈ 14:05 UTC, 140 min).** 12k eval: general_dev 0.13043 / religious_dev 0.03695, **select 0.10052** (new `best`, used by b_lm). Greedy, it ends 2.4 % behind E03a (0.0982).
- **b_lm, LM-tuned candidates on dev (same 3×3 grid, beam 32), 14:06–14:10 UTC:**

  | candidate | alpha / beta | general_dev | religious_dev | select |
  |---|---|---|---|---|
  | a (E03a) | 0.3 / 0.5 | 0.11075 | 0.03146 | 0.08538 |
  | **b (E03b)** | 0.4 / 1.0 | **0.11033** | 0.03185 | **0.08522** |
  | a+b (frame-averaged probs) | – / 1.0 | 0.12092 | 0.05491 | 0.0998 |

  - **b wins by 0.00016**: a tie within noise. With the LM, E03b's greedy deficit (0.1010 vs 0.0982) disappears, and it is marginally better on general_dev.
  - **The a+b frame ensemble is much worse than either member**, especially religious (+75 %). Both models share vocab and frame rate, so the likely cause is CTC spike misalignment: after 12k steps on different data the two models emit their non-blank spikes on different frames. Averaging then dilutes each spike against the other model's blank, giving deletions. Frame-level probability averaging is therefore not a usable ensemble for these models. Hypothesis-level combination (ROVER) or N-best rescoring would be needed instead.
- **E03_final exported 14:13:36 UTC** (`/marimo/export/E03_final`, chosen = b, 1.21 GB: E03b fp16 `best` + LM submission). `pipeline_done` 14:13:36.
- **E03c started 14:13 UTC** (`c_train`: E03b `best` → clean-only, 4k steps, lr 3e-5). Its a+c and a+b+c candidates will likely suffer the same ensemble problem; c alone is the real test.
- **E03c evals (greedy, trimmed):** 1k general_dev 0.13256 / religious_dev 0.04204, select 0.10359. **2k general_dev ≈ 0.1276 / religious_dev 0.03669, select 0.09852.** That is already below E03b's best (0.10052) and level with E03a (0.0982), with half the cosine schedule still to go (LR 9.4e-6 at step 2.6k, 14:46 UTC). The clean fine-tune is recovering what the noisy stage lost. Ends 4k ≈ 15:03, then LM tuning of c, a+c, a+b+c and the export decision ≈ 15:15–15:20 UTC.
- **E03c finished (c_train 50.4 min, 4k at 15:02 UTC, train loss 0.068).** Evals: 3k general_dev 0.1271 / religious_dev 0.0347, select 0.09753. **4k general_dev 0.12609 / religious_dev 0.03484, select 0.09689: best greedy model so far** (E03a 0.0982, E03b 0.1005, −1.3 % vs E03a). So noisy-then-clean works: the uncertain-data stage plus a short clean fine-tune beats clean-only training. c_lm_tune_c done 15:06 (2.0 min), a+c tuning running.
- **c_lm candidates (15:09 UTC, LM 4-gram, beam 32, 3×3 grid):**

  | candidate | alpha / beta | general_dev | religious_dev | select |
  |---|---|---|---|---|
  | a | 0.3 / 0.5 | 0.11075 | 0.03146 | 0.08538 |
  | b | 0.4 / 1.0 | 0.11033 | 0.03185 | 0.08522 |
  | a+b | 0.2 / 1.0 | 0.12092 | 0.05491 | 0.0998 |
  | **c (E03c)** | **0.4 / 0.5** | **0.10865** | **0.02953** | **0.08333** |
  | a+c | 0.2 / 1.0 | 0.12261 | 0.08206 | 0.10963 |
  | a+b+c | 0.2 / 1.0 | ≈ 0.126 | – | 0.11192 |

  - **c wins: select 0.08333, −2.4 % vs E03a + LM (0.08538, public 0.08769).** At the same public/local ratio (≈ 1.027), expect public ≈ 0.0856.
  - Frame-averaged ensembles are consistently harmful, worst on religious_dev (×2.6 for a+c) and always pushing the LM weight to the lowest alpha. The vocab is shared (`--init-from` copies `vocab.json`), so this is not an index mismatch. The likely cause is CTC spike timing differing between separately trained models, so averaged frames end up blank-dominated (deletions). This is not verified (e.g. by counting deletions in the a+c predictions). Do not use frame-level averaging. Use hypothesis-level combination if ensembling is wanted.
- c_lm_test started 15:09 (Test with E03c, alpha 0.4, beta 0.5). Export to `/marimo/export/E03c_final` expected ≈ 15:14 UTC.
- **E03c_final exported 15:12:36 UTC** (`/marimo/export/E03c_final`, 1.2 GB: E03c fp16 `best`, submission.csv, test_plain.csv, report.json, chosen.json, metrics, args, lm_results). report.json: 9,407 utterances, **checks all passed, 0 empty targets**. The submission is syllabified with tone digits (e.g. `vi3 lɛ1 …`). chosen = c, alpha 0.4, beta 0.5, beam 32, dev select 0.08333. Main pipeline and E03c queue both finished. The GPU is idle until the sandbox ends (≈ 17:55 UTC).
- **LM grid 2 for E03c (started ≈ 15:16 UTC, pid 36196, log `RUNS/c_lm2.log`):** the chosen alpha 0.4 was the top of the 0.2–0.4 grid (as for E03b), so the optimum may be higher. Grid: alpha {0.4, 0.5, 0.6, 0.8} × beta {0, 0.5, 1, 1.5}, beam 64, cached E03c dev logprobs. If a setting beats 0.08333 on dev, Test will be re-decoded with it as a second package.
- **E03c + LM on the public LB: 0.08422** (was 0.08769, −4.0 %). Local select 0.08333, public/local = 1.011 (E03a: 1.027, E01: 1.030). Public improved more than dev (−2.4 %), consistent with the curriculum generalising to unseen speakers. Gap to #1: +35 %. Zindi asks for 2 final submissions: recommended E03c (best dev and public) + E03a (different model; second best).
- **LM grid 2 for E03c (done by 15:21 UTC, 16 settings, beam 64):** best beam 64, alpha 0.4, beta 0.5, select **0.08328** (general 0.10858 / religious 0.02952) vs 0.08333 at beam 32. alpha 0.5: 0.08336–0.08342. alpha 0.4 is the true optimum, and beam 64 changes nothing (−0.06 %). No new package: E03c_final (beam 32) stays the submission.
- **Session state, 15:22 UTC:** all planned stages are done. Exports on molab: E03a_clean_specaug_24k, E03_final (E03b), E03c_final (best). The sandbox ends ≈ 17:55 UTC.
- **E03d launched 15:25 UTC** (`asr/pipeline_d.py`, pid 39630, md5 verified; user approved using the remaining sandbox time). A second noisy-then-clean cycle from E03c:
  1. **d1**: E03c `best` → clean + kept uncertain with the E03b re-toned labels (no re-scoring, no time), 3.5k steps, lr 3e-5, warmup 300, one eval at the end.
  2. **d2**: d1 → clean only, 3k steps, lr 3e-5, eval every 1k.
  3. LM-tune d2 alone (alpha {0.3, 0.4, 0.5} × beta {0.5, 1}, beam 32). Ensembles were dropped because frame averaging hurts.
  4. Export `/marimo/export/E03d_final` only if d beats E03c's best LM decode (0.08328); otherwise log `no_gain`.

  Logic tested locally with mocks (gain, no-gain, rerun guard). ETA: d1 ≈ 16:10, d2 ≈ 16:55, LM + test + export ≈ 17:05 UTC. The user must download by ≈ 17:50 (sandbox end ≈ 17:55).
- **E03d d1 (noisy stage) done 16:06 UTC (40.7 min).** Eval 3.5k: general_dev 0.12795 / religious_dev 0.0348, **select 0.09814**. Right after its noisy stage it is far better than E03b was (0.1005) and only 1.3 % behind E03c (0.0969). Starting the noisy stage from a stronger model costs much less.
- **E03d d2 (clean stage) started 16:06.** 1k eval: general_dev 0.13098, select 0.10244. This is the same dip at peak LR as E03c's 1k (0.10359). Step 1,550 at 16:25 (loss 0.079, ≈ 84 steps/min). ETA: 3k ≈ 16:45, LM + test + export decision ≈ 16:52 UTC.
- **E03d d2 done 16:43 UTC (37.3 min).** Evals: 2k select 0.09905 (religious 0.03736). **3k general_dev 0.12754 / religious_dev 0.03651, select 0.09841** (best). That is worse than E03c (0.09689, −1.6 %). The second cycle did not help: d1 lost little, but the clean stage did not recover to E03c's level. Religious is worse (0.0365 vs 0.0348), general slightly worse (0.1275 vs 0.1261). Likely causes: the re-toned labels came from E03a (weaker than C), so the second noisy stage re-imposes E03a-level tones, and/or the shorter clean stage (3k vs 4k). d_lm_tune started 16:43.
- **E03d LM (d_lm, 16:45 UTC): d = alpha 0.4, beta 1.0, general_dev 0.10957 / religious_dev 0.03134, select ≈ 0.0845** vs c 0.08328 (beam 64). **`no_gain`: nothing exported, E03c stays the best system** (public 0.08422).

### E03 session summary (2026-11-29)

| system | recipe | dev select (LM) | public |
|---|---|---|---|
| E01 | clean, 16k, greedy (buggy decoder) | 0.0978 (greedy) | 0.10078 |
| E03a | clean + SpecAugment, 24k | 0.08538 | 0.08769 |
| E03b | E03a → clean + uncertain (filtered, re-toned), 12k | 0.08522 | – |
| **E03c** | **E03b → clean, 4k** | **0.08328** | **0.08422** |
| E03d | E03c → noisy 3.5k → clean 3k | ≈ 0.0845 | – |

Lessons for E04:
1. **Noisy-then-clean helps once** (E03c −2.4 % dev, −4.0 % public vs E03a). A second cycle with the same E03a-derived re-toned labels does not. If repeated, re-score and re-tone the uncertain pools with the current best model first.
2. **Frame-averaged CTC ensembles hurt badly** (religious ×1.7–2.6). Do not use. Use hypothesis-level combination (ROVER) if ensembling.
3. **The LM is tuned at alpha 0.4.** Beam 64 adds nothing.
4. **The general (unseen-speaker) part is the gap**: general_dev 0.109 vs religious 0.030. The next levers aim at speaker robustness: speed perturbation, more speaker variety, and the dev voices in the final training.
5. **Local validation is reliable**: public/local = 1.01–1.03 over three submissions.
6. **Session hygiene**: the molab page stops redrawing when the Claude window is covered. Keep it visible. Download every export immediately.

### 2026-11-30 — E04 planned
- Plan: `reports/E04_PLAN.md`. Start from E03c (fp16 checkpoint downloaded to the Mac 2026-11-29; to be confirmed on dev at the session start, expected greedy select 0.0969).
- Order:
  1. E03c error report.
  2. Re-score and re-tone the uncertain pools with E03c.
  3. **E04a**: noisy 5k → clean 4k.
  4. **E04b**: the same clean stage with speed perturbation 0.9/1.0/1.1.
  5. **E04-final**: the winning clean stage with general_dev + religious_dev added, confirmed on the holdouts.
  6. Spare time: speed perturbation on the noisy stage (B1) or a third re-tone cycle (B2).
  7. int8 frugality probe.
- Export rule: dev select beats the current best by ≥ 0.0005.
- Data facts used: reliable_train has 598 speakers (100.8 h); general_dev has 10 voices (3.7 h); general_holdout has 4 (1.5 h). Speaker count alone is not the gap, so the error report decides between noise augmentation and more re-toning.
- **E04 code written and tested locally (2026-11-30).** See the code table in `reports/E04_PLAN.md`.
  - Speed perturbation in `asr/train.py`; fp32 loading everywhere.
  - Checkpoint transport `asr/ckpt_tools.py`: the E03c candidate split into 13 × 95 MB parts in `checkpoints/E03c_upload`, model md5 8912cfca19a07ff63277e607980e24a9.
  - `asr/error_report.py`, `asr/pipeline_e04.py` (5 mock scenarios pass), `asr/infer_cpu.py`, and the notebook `cloud/molab_e04.py`.
  - First frugality numbers (Mac, qnnpack): the int8 model is 875 MB, leaving ≤ 125 MB for the LM, and peak memory is 2.85 GB, over the 2 GB cap. Prize eligibility needs either lower load-time memory (e.g. loading the int8 weights without a full fp32 copy) or a smaller model. It does not affect the leaderboard.

### 2026-11-30 — E04 session (molab notebook `fongbe-E04`, nb_dma2N2MpwWk7bbcG4QQdSS)

**Sandbox.**
- Started ≈ 06:39 UTC; ends ≈ 18:39 UTC.
- The machine has 20 CPUs and 167 GB RAM, despite molab's "4 CPU, 32 GiB" label.
- Data: fingerprints match, `test_score.py` 14/14, 145,430 WAVs in 5.7 min.

**Checkpoint transport.**
- The notebook drop zone (`mo.ui.file`) never delivered the 95 MB parts to the kernel; only manifest.json arrived.
- molab's Files panel lost most files in multi-file uploads.
- Two accidental whole-folder uploads put copies of the project files, including the competition CSVs, into `/marimo` and `/marimo/__marimo__`, the folders molab keeps with the notebook. All 28 copies were deleted within minutes. The originals on the Mac were untouched.
- What worked: a private HF repo `bellah-ellam/fongbe-e03c-ckpt` holding the 18 part files (model weights only, no competition data). Uploaded from the Mac in 7.7 min, downloaded on molab in ≈ 2 s; md5 all OK.
- Lesson: move checkpoints through the private HF repo, never through the notebook upload widgets.
- `asr/ckpt_tools.py split` now honours `--part-mb`; it was silently ignored before.

**Pipeline.** `asr.pipeline_e04` launched 07:59 UTC (pid 11390, `--end "2026-11-30 18:39"`). c_join took 0.3 min.

**c_verify (1.4 min).**
- Nearest reference E03c, ok.
- Dev select with LM (α 0.4, β 0.5) is **0.08364** vs 0.08333 in E03. The +0.0003 is the fp16 round trip of the downloaded weights.
- All E04 candidates are compared against 0.08364.

**E03c error report on general_dev with LM** (`E04_report/error_report.json`):
- wWER 0.10904; **without tones 0.0731**. Tone-only substitutions are 31 % of errors.
- Error mix: tone-only subs 0.307, segmental subs 0.306, deletions 0.227, insertions 0.16.
- By duration: 3–6 s 0.1015, 6–10 s 0.1050, 10–15 s 0.1209. Long clips are slightly worse.
- **Two of the 10 dev voices make up 54 % of the general errors:**
  - voice 1: wWER 0.195, 341 utts, 33 % of errors, only 19 % of them tone-only (mostly segmental);
  - voice 2: wWER 0.128, 206 utts, 21 % of errors, 36 % tone-only.
  - The other 8 voices range 0.041–0.104.

**religious_dev:** wWER 0.02966, without tones 0.01143. Tone-only substitutions are 60 % of errors.

**Reading.**
- The general gap is concentrated in a few hard voices, and the errors there are mostly segmental (acoustic), not tonal. That supports acoustic robustness (speed perturbation; noise augmentation next) over more tone relabelling for general speech.
- Religious errors are mostly tones. Re-toning helps there.
- **prep done at 08:31 UTC.** Scoring took 29.5 min and re-toning 0.1 min.
  - Uncertain clips kept by E03c at WER ≤ 0.4:

    | Pool | Kept by E03c (utts / h) | Kept by E03a (utts / h) |
    |---|---|---|
    | p1 | 27,455 / 86.0 h | 26,728 / 84.0 h |
    | p2 | 29,002 / 75.2 h | ≈ 28.5k / 74.0 h |
    | p3 | 1,345 / 4.3 h | 1,305 / 4.2 h |

  - ids_total is 119,483, up from 118,234 (+1,249 utterances, +3.3 h). The stronger model agrees with more labels.
- **E04a-noisy started at 08:31:55 UTC.** It continues from E03c on clean data plus the kept uncertain clips with E03c tones: 5k steps, lr 3e-5.
  - At step 250 (08:35): loss 0.171, 330 h of audio per hour and rising, 75 GB GPU memory.
  - Expected to end ≈ 09:32 UTC.
- **E04a-noisy done at 09:29 UTC** (57.4 min, 402 h of audio per hour).
  - Eval at 5k (greedy): general_dev 0.12942 / religious_dev 0.03483, **select 0.09915**.
  - For comparison, E03d's noisy stage (from E03c with E03a tones, 3.5k steps) scored 0.09814 (0.12795 / 0.0348).
  - So the E03c tones did not make the noisy stage itself better: religious is the same and general is 1 % worse after 1.5k more noisy steps. The clean stage decides.
- **E04a-clean started at 09:29 UTC**, from E04a-noisy best on clean data only: 61,680 utts / 133.7 h, 4k steps, eval every 1k. Expected end ≈ 10:25 UTC, then LM tuning and the export decision.
- **E04a-clean evals (greedy):**

  | step | general_dev | religious_dev | select | E03c at same step | E03d-clean at same step |
  |---|---|---|---|---|---|
  | 1k | 0.13434 | 0.04028 | 0.10424 | 0.10359 | 0.10244 |
  | 2k | 0.12858 | 0.03811 | 0.09963 | 0.09852 | 0.09905 |

  E04a trails both earlier clean stages at equal steps, mainly on religious_dev (0.0381 vs 0.0367 for E03c at 2k). On this track it should end ≈ 0.098, behind E03c's 0.0969. So the second noisy-then-clean cycle does not pay even with E03c tones. Unless 3k/4k surprise, E04a will not be exported. E04b (speed perturbation in the clean stage, from the same noisy checkpoint) comes next.
- **E04a-clean 3k:** general_dev 0.12733 / religious_dev 0.03513, select **0.09783**. For comparison, E03c at 3k scored 0.09753 and E03d-clean at 3k scored 0.09841. E04a has caught up to within 0.3 % of E03c at equal steps, with religious now ahead (0.0351 vs 0.0347). The 4k eval and the LM decide the export (threshold: select with LM < 0.08314).
- **E04a-clean 4k (done 10:18 UTC, 49.9 min):** general_dev 0.12609 / religious_dev 0.03523, select **0.09701** greedy (E03c 0.09689).
- **E04a with LM (a_lm, 1.8 min):** best α 0.4, β 1.0. general_dev 0.10829 / religious_dev 0.03035, **select 0.08335**.
  - E03c on the same pipeline scores 0.08364. That is −0.00029 (−0.35 %), under the 0.0005 export threshold, so it is **not exported** (`beats: false`).
  - General is slightly better (0.1083 vs 0.1090) and religious slightly worse (0.0304 vs 0.0297): a tie within noise.
  - Conclusion: a second noisy-then-clean cycle with E03c tones matches E03c but does not beat it. Better tones fixed E03d's loss (E03d 0.0845) but added no gain.
- **E04b started 10:20:45 UTC:** the clean stage with speed perturbation 0.9/1.0/1.1, from E04a-noisy best. At step 350 (10:25): loss 0.09, 351 h of audio per hour (counted at original speed). Expected end ≈ 11:15 UTC.
- **E04b 1k (speed perturbation):** general_dev 0.13205 / religious_dev 0.0399, select **0.10256**.
  - E04a-clean, from the same start without perturbation, scored 0.10424 at 1k (0.13434 / 0.04028).
  - That is −1.6 % at equal steps, with general −1.7 %: an early sign that speed perturbation helps unseen voices.
  - Throughput is about 355 h of audio per hour, vs ≈ 370 without perturbation.
- **E04b 2k:** general_dev 0.12611 / religious_dev 0.03748, select **0.09775**.
  - E04a-clean at 2k scored 0.09963, so E04b is −1.9 %. E03c at 2k scored 0.09852.
  - General is already at E03c's final greedy level (0.1261), with 2k steps to go. Expected end ≈ 11:15 UTC.
- **E04b done at 11:11 UTC** (50.4 min).
  - Greedy evals: 3k 0.09722; **4k general_dev 0.12597 / religious_dev 0.03588, select 0.09714**. E04a-clean at 4k scored 0.09701.
  - **With LM (b_lm):** α 0.4, β 1.0, general_dev 0.10832 / religious_dev 0.0306, **select 0.08345**. Not exported.
  - Speed perturbation led at 1k–3k (−1.6 to −1.9 %), but the lead was gone by the end of the cosine schedule. Within one 4k clean stage it gives no final gain.
- **Spare stage (pipeline rule):** E04s1 = speed perturbation in both stages, starting from E03c. Noisy stage started 11:13 UTC.
- **Added out of plan at ≈ 11:40 UTC: model soup** (`asr/soup.py`, md5 f93fbee3…, pid 16420), running beside the pipeline.
  - E04a-clean and E04b-clean-sp share the parent E04a-noisy, so uniform weight averaging stays in one basin. It is one model, so it avoids the CTC spike-misalignment problem that broke frame ensembles.
  - Candidates: E04ab_soup (a + b) and E04abc_soup (a + b + E03c). Dev logprobs are computed in 150 s batches to stay within the GPU memory the trainer leaves free. LM grid α 0.3/0.4/0.5 × β 0.5/1.
  - Export only if select < 0.08314 (E03c 0.08364 − 0.0005).
  - Checked locally: averaging two copies of E03c reproduces E03c exactly.
- **Model soup results (dev, LM 4-gram, beam 32):**

  | candidate | members | α / β | general_dev | religious_dev | select |
  |---|---|---|---|---|---|
  | E03c (reference) | – | 0.4 / 0.5 | 0.10904 | 0.02966 | 0.08364 |
  | E04a | – | 0.4 / 1.0 | 0.10829 | 0.03035 | 0.08335 |
  | E04b | – | 0.4 / 1.0 | 0.10832 | 0.0306 | 0.08345 |
  | E04ab_soup | E04a + E04b | 0.5 / 1.0 | 0.10651 | 0.02854 | 0.08156 |
  | **E04abc_soup** | **E04a + E04b + E03c** | **0.4 / 1.0** | **0.10586** | **0.02811** | **0.08098** |

  - **E04abc_soup is −3.2 % vs E03c**, and better on both general (−2.9 %) and religious (−5.2 %): the first real gain of the session.
  - Weight averaging works where frame averaging failed, because the members share one fine-tuning lineage.
  - Soup made and dev logprobs computed in 1.9 min; LM tuning 1.1 min.
  - **Exported to `/marimo/export/E04abc_soup`** at ≈ 11:27 UTC: submission.csv, test_plain.csv, report.json, chosen.json, fp16 weights.
  - Expected public at the usual ratio of 1.01–1.03: ≈ 0.082–0.083 (best so far 0.08422).
- At 11:36 UTC the pipeline is on E04s1-noisy (speed perturbation in both stages), step 1,650, 323 h of audio per hour.
- **E04abc_soup on the public LB: 0.080959, rank 61** (was 0.08422, −3.9 %).
  - Local select 0.08098, so public/local = 1.000: dev tracks public almost exactly.
  - Top 3 now: Brainiac 0.06236, AminKaka 0.06275, lokpatchu 0.06419. The gap to #1 is 0.0186 (+30 %).
  - Zindi final pair recommended: E04abc_soup + E03c (sUfrpHuq, 0.08422).
- 11:56 UTC: E04s1-noisy at step 3,500 of 5,000 (loss 0.176, 362 h of audio per hour). The soup test decode took 0.6 min. The E04abc_soup weights are not yet on the Mac (only its submission.csv was downloaded).
- **E04abc_soup weights saved to the private HF repo** `bellah-ellam/fongbe-e03c-ckpt/E04abc_soup/` (best_fp16 + chosen.json + report.json), pushed from molab in 7 s (commit c1ee97f).
  - The molab data token is read-only (403 on the first try), so a second memory-only password box for a write token was added at the bottom of the notebook.
  - From now on, checkpoints move between sessions through this repo; no browser downloads needed.
- **E04s1-noisy done at 12:14 UTC.** It started from E03c, with speed perturbation, on clean + uncertain clips with E03c tones, 5k steps.
  - Greedy: general_dev 0.12678 / religious_dev 0.03523, **select 0.09748**.
  - E04a-noisy, the same stage without perturbation, scored 0.09915, so speed perturbation makes the noisy stage −1.7 %. It ends at almost E03c's level (0.0969) before any clean stage.
  - E04s1-clean (speed perturbation, 4k) started 12:14:50 UTC; expected end ≈ 13:07, then LM and the round-2 soups.
- **LM variant test started ≈ 12:25 UTC** (pid 36887; earlier times in this log between 11:40 and 12:45 were estimated from the wrong clock and are ≈ 20 min late). `asr/lm_decode.py` now takes `--lm-label-override` / `--lm-subset-ids` (md5 57c4229b…, also installed on molab; the existing call paths are unchanged).
  - Setup: E04abc_soup dev logprobs (cached), with the LM text = reliable_train + religious_train + the **kept** uncertain clips (WER ≤ 0.4 vs E03c) with **E03c-re-toned** labels. Tag `…_rt_o4`; grid α 0.3/0.4/0.5 × β 0.5/1.
  - Baseline is the soup with the train-only LM: 0.08098.
  - In E01, adding raw uncertain text hurt (0.0858 vs 0.0843). This tests whether filtering plus re-toning turns that into a gain.
- **LM variant result (E04abc_soup logprobs, 4-gram, beam 32):** the LM text adds the kept uncertain clips with E03c tones (`_rt`). Dev perplexity: general 45.8 / religious 155.8; the train-only LM had 43.8 / 137 on E01.

  | α / β | general_dev | religious_dev | select |
  |---|---|---|---|
  | train-only LM, 0.4 / 1.0 (exported) | 0.10586 | 0.02811 | **0.08098** |
  | _rt 0.3 / 0.5 | 0.10642 | 0.0277 | 0.08123 |
  | _rt 0.3 / 1.0 | 0.10672 | 0.02752 | 0.08138 |
  | _rt 0.4 / 0.5 | 0.10617 | 0.02751 | 0.08100 |
  | _rt 0.4 / 1.0 | 0.10644 | 0.02746 | 0.08117 |
  | _rt 0.5 / 0.5 | 0.10615 | 0.02751 | 0.08099 |
  | _rt 0.5 / 1.0 | 0.10623 | 0.02751 | 0.08104 |

  - **Tie overall (0.08099 vs 0.08098).** Religious is −2 % (0.0275 vs 0.0281) but general +0.3 %. Re-toning removes the harm raw uncertain text did in E01, but adds no net gain. Not exported.
  - Lead for E05: **domain-specific LMs.** Use a Bible-heavy LM for religious utterances and reliable (+ re-toned uncertain) text for general ones, with the domain detected automatically from audio or the first-pass output: religious clips are one studio speaker with a distinct vocabulary. The religious LM is where text helps.
- 12:41 UTC (correct clock): E04s1-clean evals 1k 0.10016 (0.12873 / 0.03943), 2k ≈ 0.0983 (general 0.12603). It tracks E04b (1k 0.10256, 2k 0.09775) and beats E04a. Ends ≈ 13:08 UTC.
- 12:55 UTC: E04s1-clean at step 3,300; 3k eval select ≈ 0.0973. Ends ≈ 13:08, then s_lm and the pipeline's final stage. Round-2 soups (E04abs, E04abcs) will be launched beside it once E04s1-clean `best` exists.
- **E04s1-clean done 13:05 UTC (50.5 min).** Greedy 4k: general_dev 0.12486 / religious_dev 0.03542, **select ≈ 0.0962**, the best single-model greedy score so far (E03c 0.09689, E04a 0.09701, E04b 0.09714).
  - With LM (s_lm): α 0.3, β 1.0, select **0.08263** (general ≈ 0.1072 / religious ≈ 0.0304). The pipeline exported `/marimo/export/E04s1` because it beats E03c (its reference), but it is worse than E04abc_soup (0.08098), so it is not submitted.
  - **Speed perturbation on both stages is the best single-model recipe of E04.** Its LM gain over greedy is smaller than for the soup.
- **E04_final started ≈ 13:13 UTC.** Recipe = E04s1 (the dev-best E04 single model): E04s1-noisy best → clean + general_dev + religious_dev, with speed perturbation, 4k steps, eval on the holdouts only. At 13:36: step 2,350, 402 h of audio per hour, GPU 90.6 of 96 GB in use.
- **Round-2 soups deferred because of GPU memory.** `asr/watch_soup2.py` (md5 2d9f4382…; pid in RUNS/watch.started) waits for the end of final_train, then runs `asr.soup` with best 0.08098 (E04abs_soup, E04abcs_soup). It pushes every new export folder (best_fp16, chosen.json, report.json, submission.csv) to the private HF repo with the in-memory write token, and once more after e04_done (catches E04_final).
- **E04_final training done 13:55:41 UTC (45.3 min).** Eval at 4k on the **holdouts** (never trained on, greedy): general_holdout 0.15454 / religious_holdout 0.04174, select 0.11844.
  - The holdout voices are much harder than the dev voices (dev general ≈ 0.125 greedy). The holdout comparison with LM against the twin (E04s1) and E03c follows in the pipeline (hold_c / hold_twin / hold_final).
  - The watcher now starts the round-2 soups as the GPU frees up.
- **Round-2 soups (watcher, 13:57–14:07 UTC; dev, 4-gram LM, beam 32; target < 0.08048):**

  | soup | members | α / β | general_dev | religious_dev | select |
  |---|---|---|---|---|---|
  | E04abc_soup (round 1, submitted) | a + b + E03c | 0.4 / 1.0 | 0.10586 | 0.02811 | 0.08098 |
  | E04abs_soup | a + b + s1 | – / 1.0 | 0.10531 | 0.02779 | 0.0805 (misses the target by 0.00002) |
  | **E04abcs_soup** | **a + b + E03c + s1** | **0.4 / 1.0** | **0.10476** | **0.02768** | **0.08009** |

  - **E04abcs_soup exported** (14:07) and pushed to HF by the watcher. It is −1.1 % vs the round-1 soup and −4.2 % vs E03c on dev.
  - More members keep helping, and the speed-perturbation member adds the most.
- **E04_final holdout check (4-gram LM, α/β from the twin; holdout select):**

  | system | LM text | general_holdout | religious_holdout | select |
  |---|---|---|---|---|
  | E03c | train | 0.13775 | 0.04249 | 0.10727 |
  | E03c | train + dev | 0.13764 | 0.03994 | 0.10638 |
  | E04s1 (twin) | train | 0.13809 | 0.04415 | 0.10803 |
  | E04s1 (twin) | train + dev | 0.13886 | 0.042 | 0.10786 |
  | E04_final | train | 0.13939 | 0.03626 | 0.10639 |
  | **E04_final** | **train + dev** | 0.13977 | **0.0347** | **0.10615** |

  - Rule passed (0.10615 ≤ min(twin 0.10803, E03c 0.10727)), so **E04_final was exported** and pushed to HF.
  - Read with care:
    - **The holdout does not confirm E04s1 > E03c.** The twin is worse than E03c on the holdout (0.1080 vs 0.1073), while dev said 0.0826 vs 0.0836. So single-model gains of ≈ 1 % on dev are within dev/holdout noise.
    - E04_final's whole holdout gain is religious: training on the book 2SA plus the dev text in the LM gives −13 % on 1KI. General holdout is 1.5 % worse than E03c.
    - Against E03c with the same dev-text LM (0.10638), E04_final is a tie.
  - The holdout rule should compare like with like (the same LM text) in future versions.
- **e04_done at 14:05:59 UTC.** Both new submissions, with report.json "checks all passed, 0 empty", were downloaded from the private HF repo to `submissions/E04abcs_soup/` and `submissions/E04_final/` (gitignored *.csv).
- **E04abcs_soup on the public LB: 0.080300, rank 59** (was 0.08096). Local select 0.08009, so public/local = 1.003. 5 submissions used.
- **E04x launched ≈ 14:35 UTC** (`asr/pipeline_e04x.py`, md5 e840e29f…, pid 22579; mock-tested locally): three more soup members in the remaining sandbox time.
  - Members:
    - E04m1 = E04s1-noisy → clean 4k, speed perturbation, seed 11
    - E04m2 = E04a-noisy → clean 4k, speed perturbation, seed 12
    - E04m3 = E04s1-noisy → clean 4k, speed perturbation, SpecAugment 0.1, seed 13
  - After each member, the soup of everything so far is LM-tuned on dev. It is exported and pushed to HF whenever it beats the best by ≥ 0.0005 (starting best 0.08009).
  - After all three: a variant without E04a (the only member without speed perturbation).
  - A member is skipped if it cannot finish 20 min before 18:39 UTC.
- **E04m1 done 15:20 UTC (45.6 min).**
  - **E04x5_soup** (5 members: abcs + m1): α 0.3, β 1.0, general_dev 0.10469 / religious_dev 0.02725, **select 0.07991**.
  - That is −0.00018 vs E04abcs_soup (0.08009), under the 0.0005 export margin: not exported. Gains are flattening at 5 members (round 1→2: −0.0009; 4→5: −0.0002).
  - E04m2 started 15:22, ends ≈ 16:08 UTC.
- **E04m2 done ≈ 16:08 UTC (45.4 min).**
  - **E04x6_soup** (abcs + m1 + m2): α 0.4, β 0.5, general_dev 0.10483 / religious_dev 0.02702, **select 0.07993**. Not exported (beats: false).
  - **Soups have plateaued at ≈ 0.0799** (4 members 0.08009 → 5: 0.07991 → 6: 0.07993). Same-lineage members add little beyond 4–5.
  - E04m3 (SpecAugment 0.1) started ≈ 16:10, ends ≈ 16:56; then E04x7_soup and the no-E04a variant ≈ 17:05 UTC.
- 16:17–16:56 UTC: the molab page lost its websocket (status frozen at 16:17). A reload at ≈ 16:56 reconnected to the existing session; the background processes were unaffected.
- **E04m3 (SpecAugment 0.1) done ≈ 16:55 UTC (45.4 min).**
  - **E04x7_soup** (all 7: E04a, E04b, E03c, E04s1, E04m1, E04m2, E04m3): general_dev 0.10405 / religious_dev 0.02705, **select 0.07941**.
  - That is −0.00068 vs E04abcs_soup (0.08009), beyond the 0.0005 margin, so it is being exported, test-decoded and pushed to HF.
  - The stronger-SpecAugment member broke the 5–6 member plateau (0.0799). Member diversity matters more than member count.
- **E04x7_soup exported and pushed to HF by 17:03 UTC.** α 0.4, β 1.0, select 0.07941. report.json: 9,407 rows, checks all passed, 0 empty. Downloaded to `submissions/E04x7_soup/`. Next: the no-E04a variant (E04x6sp_soup).
- **E04x6sp_soup** (the 6 speed-perturbed members, i.e. all but E04a): general_dev 0.10459 / religious_dev 0.02707, select 0.07978. Worse than the 7-member soup.
- **e04x_done at 17:01 UTC: best = E04x7_soup, dev 0.07941.**
- **E04x round 2 launched ≈ 17:19 UTC** (pipeline_e04x.py md5 a223f1a4…, pid 22187; best 0.07941).
  - Adds **E04m4** = E04s1-noisy → clean 4k, speed perturbation, **SpecAugment 0.15**, seed 14. The SpecAugment-0.1 member was the one that broke the plateau.
  - Then the soups E04x8_soup and E04x7sp_soup (without E04a).
  - Timing: NEED 52 / TAIL 12 min, so it should finish ≈ 18:15 UTC, before the 18:39 sandbox end.
- **E04x7_soup on the public LB: 0.079648, rank 56** (was 0.08030). Local select 0.07941, so public/local = 1.003. 6 submissions used (3 today).
- **E04m4 (SpecAugment 0.15) done ≈ 18:02 UTC (45.4 min).** Greedy dev select **0.09535**, the best single model of the project (E04s1 0.0962, E03c 0.0969). More SpecAugment helps a single model too.
  - **E04x8_soup** (all 8): general_dev 0.10397 / religious_dev 0.02667, select 0.07923.
  - **E04x7sp_soup** (the 7 speed-perturbed members: E04b, E03c, E04s1, E04m1-4): general_dev 0.10374 / religious_dev 0.0267, **select 0.07909**.
  - Both are below the 0.0005 margin vs 0.07941, so neither was exported automatically. e04x_done 18:07 UTC.
  - **E04x7sp_soup was exported manually at ≈ 18:20 UTC**, because every member checkpoint is lost when the sandbox ends at 18:39. Its weights are the best starting point for E05. It is an optional submission, expected public ≈ 0.0793.
- molab websocket dropped twice more (≈ 17:30 and ≈ 18:10). Reloads reconnected to the same session each time.
- **E04x7sp_soup exported and pushed at ≈ 18:27 UTC** via a subprocess (the kernel's `import asr` resolved elsewhere).
  - Settings: α 0.3, β 0.5, dev select 0.07909.
  - HF holds best_fp16 + chosen + report + submission; report checks all passed.
  - Local copy: `submissions/E04x7sp_soup/submission.csv`.

### E04 session summary (2026-11-30)

| system | recipe | dev select (LM) | public |
|---|---|---|---|
| E03c (start) | E03b → clean 4k | 0.08364 (fp16 copy) | 0.08422 |
| E04a | E03c → noisy (E03c tones) 5k → clean 4k | 0.08335 | – |
| E04b | E04a-noisy → clean 4k, speed perturbation | 0.08345 | – |
| E04s1 | E03c → noisy 5k → clean 4k, speed perturbation on both | 0.08263 | – |
| E04m4 | E04s1-noisy → clean 4k, speed perturbation, SpecAugment 0.15 | (greedy 0.09535, best single) | – |
| E04abc_soup | a + b + c | 0.08098 | 0.08096 |
| E04abcs_soup | a + b + c + s1 | 0.08009 | 0.08030 |
| **E04x7_soup** | a + b + c + s1 + m1 + m2 + m3 | **0.07941** | **0.07965 (rank 56)** |
| E04x7sp_soup | b + c + s1 + m1-m4 (all speed-perturbed) | 0.07909 | not submitted |
| E04_final | s1 recipe + dev data | holdout 0.10615 (≈ E03c with dev LM) | not submitted |

Lessons for E05:
1. **Weight soups of one lineage are the main lever** (−5 % public in one day). They stop gaining with near-duplicate members; **diverse members** (speed perturbation, stronger SpecAugment, different noisy start) break the plateau.
2. **SpecAugment 0.1–0.15 + speed perturbation make the best single models.** Train future members with more augmentation, possibly noise.
3. A second noisy cycle and LM text from re-toned uncertain clips each gave ties. Next LM idea: domain-specific LMs, with religious utterances decoded with a Bible LM.
4. **Holdout vs dev:** single-model gains of ~1 % on dev were not confirmed on the holdout. Only soup-level gains (≥ 3 %) are trustworthy, and public confirmed every soup within 0.3 %.
5. **Infrastructure:**
   - Checkpoints go via the private HF repo (`bellah-ellam/fongbe-e03c-ckpt`); every exported soup is there.
   - molab's page loses its websocket often. Background processes survive, and a reload reconnects.
   - Pipelines should push results to HF themselves.
   - Member checkpoints die with the sandbox. For E05, push members too if they are to be re-souped later.
- **E04x7sp_soup on the public LB: 0.080198** (dev 0.07909): **worse than E04x7_soup (0.07965)** although dev said 0.0003 better.
  - Public/local = 1.014 here vs 1.000–1.003 for the three earlier soups.
  - Reading:
    1. Dev differences of ~0.0003 are noise; the 0.0005 export margin was right, and the manual override was not.
    2. **Selection bias:** E04x7sp was the best of ~8 soups × 6 LM settings scored on the same dev set, so its dev score is optimistic. Picking the dev-minimum among many candidates overfits dev.
    3. Dropping E04a (the only member without speed perturbation) reduced diversity. Public suggests that hurt, consistent with the "diversity breaks the plateau" lesson.
  - **E04x7_soup stays the best system** (public 0.07965). 7 submissions used (4 today).

### 2026-11-30 — E05 planned
- Plan: `reports/E05_PLAN.md`. A two-stage selection protocol (dev to tune, holdouts to confirm, few fixed candidates, no member pruning) comes first, because of the E04x7sp dev/public reversal. Levers: domain-specific LMs (CPU gate first), then diverse members from E04x7_soup with every member pushed to HF.
