# E05 plan: one molab session (written 2026-11-30, after E04)

## Starting point

- **Best system:** E04x7_soup, a weight average of 7 fine-tunes of the E03c lineage, with the word 4-gram LM at α 0.4, β 1.0.
  - Dev select 0.07941, public **0.07965** (rank 56). The leader is at 0.06236; the gap is 28 %.
  - Its weights are in the private HF repo `bellah-ellam/fongbe-e03c-ckpt`, so the session starts in minutes.
  - The other weights in that repo: E03c, E04abc_soup, E04abcs_soup, E04x7sp_soup and E04_final.
- **The warning sign that shapes this plan:** E04x7sp_soup was 0.0003 *better* than E04x7_soup on dev but 0.0006 *worse* on public (0.08020).
  - It won on dev only after ~8 soups × 6 LM settings had all been scored on the same dev set. Its dev score was the luckiest of many, not a real gain.
  - It also dropped the one non-speed-perturbed member, so it was less diverse.
- **Earlier signal of the same problem:** E04s1 looked 1 % better than E03c on dev but was not better on the holdout voices.

## 1. Selection protocol (fixes the overfitting before adding anything)

1. **Two-stage validation.**
   - Dev (general_dev + religious_dev) is used for tuning and for choosing between variants.
   - The holdouts (general_holdout: 4 voices; religious_holdout: book 1KI) are used **only** to confirm a final candidate against the current best, with the same LM text and the same α/β search.
   - A candidate is exported only if it is ≥ 0.0005 better on dev **and** not worse on the holdouts.
2. **Fewer comparisons on dev.**
   - LM grid fixed to α {0.3, 0.4, 0.5} × β {0.5, 1.0}.
   - At most 3 soup candidates per round, fixed in advance (all members / all + new / new only), never "best of many".
3. **No member pruning on dev.** Soups keep every member unless a member is clearly broken (greedy dev > 0.105). Removing members to chase dev is what failed.
4. **Calibration first.** At the start of the session, compute holdout scores for E04abc_soup, E04abcs_soup, E04x7_soup and E04x7sp_soup (all on HF; public known for all four).
   - If the holdout ranks them like public does (x7 < x7sp), the holdout is trusted as the tie-breaker.
   - Cost ≈ 15 min of GPU.
5. **Submissions:** only systems that pass rule 1. Final Zindi picks: the best by the two-stage rule, plus E04x7_soup as the safe second.

## 2. Levers, in order

| # | Lever | Why | Cost | Kill rule |
|---|---|---|---|---|
| A | **Domain-specific LMs.** Religious utterances get a Bible-heavy LM; general ones a reliable-text LM. | Religious errors are 60 % tone substitutions, and the re-toned LM already moved religious −2 %. The religious LM should fit the Bible register much better (dev perplexity 137 with the mixed LM). | CPU only, on cached E04x7_soup logprobs: oracle test ≈ 15 min | Drop if the oracle-domain gain on dev select is < 1.5 % |
| A2 | **Domain detector** for test utterances, only if A passes. | Religious clips are one studio speaker, SNR ≈ 85 dB vs 60–75 dB, trimmed tight. A tiny classifier on SNR / trailing-silence / duration, or on the first-pass LM scores, should be near-perfect. | CPU, minutes | Must reach ≥ 99 % on dev + holdout domains |
| B | **Diverse new members from E04x7_soup**, which becomes the parent. 5 clean fine-tunes of 4k steps (≈ 46 min each), each with a different augmentation: SpecAugment 0.15 + speed perturbation (×2 seeds), SpecAugment 0.2, speed perturbation + **noise** (silence segments from training audio, SNR 10–30 dB), and time-mask + feature-mask. | Diversity, not count, broke the plateau in E04. E04m4 (SpecAugment 0.15) is the best single model so far (greedy 0.0954). | ≈ 4 h GPU | – |
| B2 | **Soups of B**, fixed in advance: (i) E04x7_soup + all new members; (ii) new members only. **Every member is pushed to HF** so later sessions can re-soup. | – | ≈ 5 min per soup | Rule 1 |
| C | **Noise augmentation code** in asr/train.py: mix in random non-speech segments cut from the training audio itself (no external data). | Targets the 2 hard dev voices behind 54 % of general errors, which are mostly segmental. | Code only | – |

Deferred: a long run from scratch, a second noisy cycle (tied twice), uncertain text in the LM (tied), and the frugality probe (prizes only; prize eligibility needs int8 + < 2 GB RAM work).

## 3. Session timeline (≈ 11 h)

| T0 + | Step |
|---|---|
| 0:00 | Notebook import, GPU, data download (6 min), `snapshot_download` of E04x7_soup + calibration soups (1 min) |
| 0:15 | Calibration holdout decodes (GPU, 15 min). In parallel on CPU: lever A oracle test on E04x7_soup dev logprobs |
| 0:35 | If A passes: A2 detector, then E04x7_soup decoded with domain LMs → candidate check under rule 1, then export + submit |
| 0:45 | Lever B members 1–5 in sequence (≈ 4 h). After each: push the member to HF; after members 3 and 5: the B2 soups + rule-1 check |
| ≈ 5:30 | Remaining time: more B members, using whichever augmentation was strongest |
| ≤ 11:30 | Last pushes. Nothing depends on browser downloads; every result is pushed by the pipeline |

## 4. Infrastructure carried over from E04

- Checkpoints go through the private HF repo only. molab download and push take seconds.
- The pipeline pushes every export **and every member** itself (write token in a memory-only password cell).
- One status cell plus a compact event printer. The molab websocket drops often: reload reconnects, and background processes survive.
- `--end` time guard on every stage. All exports also land in `submissions/` on the Mac via `hf_hub_download`.

## 5. Code to write before the session

1. `asr/train.py`: `--noise-mix` (silence-segment noise from training audio, random SNR) and `--mask-feature-prob` passthrough (exists).
2. `asr/lm_decode.py`: `--domain-lm` mode. Decode each utterance with the LM of its domain (from a domain CSV), report dev select, and write the test submission with domains from the detector.
3. `asr/domain_detect.py`: features (SNR, trailing silence, duration, speaking rate) and a logistic regression trained on train pools, checked on dev + holdouts.
4. `asr/pipeline_e05.py`: calibration, lever A gate, members B with push-per-member, B2 soups, rule-1 holdout check, export + push. Mock-tested like E04.
