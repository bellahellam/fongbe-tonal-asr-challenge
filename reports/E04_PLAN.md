# E04 plan: one molab session (written 2026-11-30)

## Starting point

- **Best system:** E03c + word 4-gram LM.
  - Dev select **0.08328**: general_dev 0.1086, religious_dev 0.0295.
  - Public **0.08422**.
- **Leader:** 0.06236. Closing that gap needs −26 %, which one session will not do. E04 aims for a solid −3 to −6 % and tests which levers are worth scaling in the sessions left before 2026-12-13.
- **The gap is general speech, not religious.** General test utterances carry 68 % of the weight, and general_dev errors are 3.7× religious.
- **Speaker count is not the problem by itself.**
  - reliable_train already has 598 speakers (100.8 h).
  - The uncertain pools add 66 (p1) and 42 (p2) speakers.
  - general_dev has 10 voices (3.7 h); general_holdout has 4 (1.5 h).
  - So we need to find out *what* the unseen-speaker errors are (step 0b) before betting the whole session on one cure.
- **Checkpoint:** a fp16 checkpoint (`model.safetensors`, 1.21 GB, 37-symbol head, plus config, vocab and processor files) was downloaded to `~/Downloads` on 2026-11-29 at 18:51–18:55 local time. It should be E03c, but E03a and E03b had the same layout, so step 0a confirms it on dev before anything builds on it.

## Session timeline

The session is about 12 h, from T0 = launch. Every stage after setup runs in one background process, `asr/pipeline_e04.py`, which:
- resumes after a restart;
- skips any stage whose outputs already exist;
- exports a downloadable package after each milestone.

| T0 + | Stage | GPU time | What it answers |
|---|---|---|---|
| 0:00 | **0 Setup.** Upload the notebook; download and verify the audio (≈ 6 min); upload the checkpoint in md5-checked 100 MB parts and reassemble | – | – |
| 0:30 | **0a Verify.** Greedy dev eval of the uploaded checkpoint. Expected E03c: general 0.1261 / religious 0.0348, select 0.0969. Otherwise stop and ask | 5 min | Is this really E03c? |
| 0:35 | **0b Error report** on E03c dev predictions (CPU, see below) | – | What kind of errors make up the general gap? |
| 0:35 | **1 Re-score and re-tone** the uncertain pools with E03c (`score_pool` thr 0.4, `relabel_tones`) | 30 min | More and better-toned noisy data than the E03a labels gave |
| 1:10 | **E04a-noisy:** E03c → clean + kept uncertain with E03c tones; 5k steps, lr 3e-5, warmup 300, one eval | 60 min | – |
| 2:10 | **E04a-clean:** → clean only, 4k steps, lr 3e-5, eval every 1k. Then LM tune, Test decode, **export if dev beats E03c** | 60 min | Do better labels make a second cycle pay? (E03d with E03a labels: 0.0845, no gain) |
| 3:10 | **E04b:** E04a-noisy best → clean 4k **with speed perturbation** (0.9 / 1.0 / 1.1). LM, Test, **export if it is the best so far** | 60 min | Does speed perturbation help unseen voices? Same starting point as E04a-clean, so the only difference is speed perturbation |
| 4:10 | **E04-final:** the winning clean stage again, with **general_dev + religious_dev added** to training; same steps, take the last step. Holdouts stay out | 60 min | Adds 10 unseen voices (3.7 h) and the book 2SA (3.3 h) |
| 5:10 | **Holdout check:** E04-final vs its dev-free twin on general_holdout and religious_holdout. LM text adds the dev transcripts; α and β stay as tuned on dev. **Export if the holdout is not worse** | 15 min | Did adding dev help on voices neither model has seen? |
| 5:25 | **Spare (about 5 h): option B1 or B2,** chosen by the pipeline's results (rules below) | ≤ 2.5 h | – |
| ~8:00 | **Frugality probe:** int8 dynamic quantisation of the best model. Measure size, dev WER change and RTF on one CPU core with `measure_frugality.py` (`--limit 300`) | CPU | Prize eligibility (≤ 1,000 MB, RTF ≤ 1, ≤ 2 GB RAM) |
| ≤ 11:30 | Last download. The sandbox ends at 12:00 and its deletion removes the competition data | – | – |

Throughput assumption, from E03: about 85 steps/min at 280 s batches, so 4k steps ≈ 50 min, plus evals. LM tuning takes about 3 min and a Test decode about 5 min.

### Decision rules (written into the pipeline)

- **Comparison metric.** The dev select score with the LM (0.68·general + 0.32·religious). Holdouts are read only in the E04-final check.
- **Export threshold.** Export only when a candidate beats the current best by at least 0.0005 on dev select. That is about 0.6 % and roughly the noise seen between near-ties (b vs a in E03 differed by 0.00016).
- **Spare time:**
  - **B1, if E04b (speed perturbation) won:** E04a-noisy best → noisy 5k with speed perturbation → clean 4k with speed perturbation, then repeat the E04-final step for it.
  - **B2, if E04a won and E04b did not:** a third cycle, re-scored and re-toned with E04a-clean. This tests whether the gain grows with label quality.
  - **If neither beat E03c:** run B1 anyway. Speed perturbation on the noisy stage is the larger-data version of the same test.
- **Final model.** E04-final is used only if its holdout score is no worse than its dev-free twin. Otherwise submit the twin.

### Submissions

- Submit only exports that beat the previous best on dev by at least 0.0005. Expected public ≈ dev select × 1.01–1.03.
- Zindi's final two selections: the best dev system and the best *different-recipe* system (today: E03c and E03a).

## Step 0b: error report on E03c (new script `asr/error_report.py`, CPU)

Run on the step 0a dev predictions. It writes `error_report.json` and prints a short table:
- Per-speaker √n-weighted WER on general_dev: the spread, and whether 1–2 voices dominate.
- Error type: tone-only (the word is right without tones) vs segmental; substitutions, deletions, insertions.
- WER by utterance length and by SNR band (the audio audit's estimator).
- The most frequent confusions, by word and by syllable.

**How the report steers the spare time:**
- Errors concentrated in low-SNR voices → add noise augmentation to B1.
- Mostly tone errors → push the re-toning line (B2).
- Mostly deletions on long clips → look at the 20 s cap or segmentation.

## Code (written and tested locally 2026-11-30)

| File | What it does | Local test |
|---|---|---|
| `asr/train.py` | `--speed-perturb 0.9,1.0,1.1`: Kaldi-style resampling per utterance and epoch; batches use the perturbed length. Weights always load in fp32. Refuses to start if an eval set is also a training pool | Lengths exact (10 s → 11.11 / 10 / 9.09 s), 1.5 ms per 10 s clip, features and batching checked |
| `asr/ckpt_tools.py` | `split` / `check` / `join` the checkpoint in 95 MB md5-checked parts; `join` rebuilds an fp32 model | `~/Downloads` model → `checkpoints/E03c_upload` (13 parts + 4 json + manifest, model md5 8912cfca…) → joined as fp32 (798 tensors) in 19 s |
| `asr/error_report.py` | Step 0b: error types (tone-only vs segmental substitutions, deletions, insertions), WER without tones, per voice, per duration band; confusions only in the JSON | On synthetic dev predictions its wWER equals `asr.metrics` exactly |
| `asr/pipeline_e04.py` | All stages and decision rules above; `--end` skips stages that cannot finish; resumable | 5 mock scenarios (gain, no gain, wrong checkpoint, short time, rerun = no new work) |
| `asr/lm_decode.py` | Holdout select score. `asr/pipeline.best_decode` ignores holdout decodes | Via the mocks |
| `asr/infer_cpu.py` | int8 dynamic quantisation + single-thread CPU decode for `measure_frugality.py` | On the Mac (qnnpack): **int8 model 875 MB**, 3 clips decode; **peak RSS 2.85 GB**, over the 2 GB cap. To measure on molab (x86, fbgemm) |
| `cloud/molab_e04_template.py` → `cloud/molab_e04.py` | E04 notebook: data, checkpoint upload (drop zone + md5 check), launch with the sandbox end time, status (events, runs, latest log, error report, frugality, exports), frugality probe button | `marimo check` passes (one style warning) |

Session steps for the user:
1. Upload `cloud/molab_e04.py` to molab.
2. Enter the HF token.
3. Drop the 18 files of `checkpoints/E03c_upload` into section 3.
4. Press **Launch E04 pipeline**.

## Rules kept

- Official `normalize.py` and `syllabify.py`.
- Only w2v-BERT 2.0 (MIT) and the competition data.
- No test audio in training; no pseudo-labels on the test set.
- No manual annotation: re-toning and filtering are automatic.
- Holdouts are used for confirmation only.
- Every eval, decision and export goes into EXPERIMENT_LOG.md.

## Risks

- **Upload size and time for 1.2 GB.** Fallbacks are listed in step 6 of the code list.
- **Speed perturbation can slow data loading.** Resampling runs on the 16 workers; check `audio_h_per_h` at step 100 and lower to 2 factors if the throughput drop is over 10 %.
- **A second noisy cycle may still not pay, even with E03c labels.** That is a useful result too: noisy-then-clean then stays a one-off, and later sessions go to augmentation and more steps instead.
- **The sandbox may stop if the notebook tab is idle or covered.** Keep the Mac awake and the Claude window in front. Download each export as soon as it appears.
