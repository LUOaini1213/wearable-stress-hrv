# wearable-stress-hrv

Wrist-sensor processing, reference validation and stress detection on the public **WESAD**
dataset (15 subjects, Empatica E4 wrist device + RespiBAN chest ECG), plus a small
**local-LLM wellness-insight layer** behind deterministic number and medical-claim checks.

**What was found**

- Wrist heart rate differs from the ECG by 1.56 bpm on average
  (MAE) when it is valid, but it is valid in only 19% of
  stress-task windows. Wrist RMSSD reads 25.5 ms too high.
- Baseline vs stress on unseen subjects: macro-F1 0.867, or
  0.937 with a 5-min personal baseline. **A rule that only asks "was
  the pulse signal lost?" scores 0.876**, and with 15 subjects
  no all-feature model is reliably better than it.
- All 46 short texts from the language-model layer passed every
  check, yet 22 still had a problem when read by hand.
- Main limits: 15 young adults, one lab session each, and the baseline always comes first. A rule
  that only looks at the recording clock scores 0.983, so none of these scores
  separate stress from time in the session.

> **What this is.** An independent personal project (November 2026), built with an AI
> coding assistant and checked by running it. Not affiliated with Empatica or the WESAD
> authors. **Not a medical device and not medical advice**: nothing here diagnoses anything.
> Every result number in this README is a placeholder filled from `results/` by `run_all.py`;
> `tests/test_readme_numbers.py` re-reads this file and checks each number against those files,
> and `tests/test_results_consistency.py` recomputes the summaries from the per-window files.

Full write-up with methods and limitations: [docs/writeup.pdf](docs/writeup.pdf)
([Markdown](docs/writeup.md)).

## What is in it

| Step | What it does | Code |
|---|---|---|
| Signal pipeline | Wrist PPG (BVP, 64 Hz) beat detection, inter-beat-interval cleaning, HR, RMSSD, SDNN, pNN50, ln(LF/HF) with explicit validity rules; ACC motion flag; EDA tonic/phasic split and skin-response features | `wsh/signals.py`, `wsh/hrv.py`, `wsh/features.py` |
| Validation | Wrist PPG vs chest ECG (700 Hz) per 120-s window: Bland-Altman with repeated-measures limits, MAE, by motion level and by protocol condition | `wsh/agreement.py` |
| Stress detection | Baseline vs stress and 3-class (with amusement); leave-one-subject-out; majority, single-feature, logistic regression, gradient boosting; optional 5-min personal baseline; calibration | `wsh/classify.py` |
| Insight layer | Local model via Ollama writes short insights / coaching answers from computed facts; number checker + medical-claim filter + retry + template fallback | `wsh/insights/` |

## Results

### 1. Wrist PPG against the chest-ECG reference

2844 sliding 120-s windows (30-s step) over the whole recordings of
all 15 subjects, including the transitions between conditions. The ECG reference was valid in
99.9% of windows. Limits of agreement (LoA) account for
repeated windows per subject (Bland & Altman 2007).

| Metric | Windows with both valid | Bias (PPG - ECG) | 95% LoA | MAE |
|---|---|---|---|---|
| HR (bpm) | 1949 | -0.8 | -5.5 to 3.9 | 1.56 |
| RMSSD (ms) | 1949 | +25.5 | -18.2 to 69.1 | 25.7 |
| SDNN (ms) | 1949 | +24.1 | -27.1 to 75.3 | 24.9 |
| pNN50 (%) | 1949 | +8.0 | -11.2 to 27.3 | 9.2 |
| ln(LF/HF) | 1380 | -0.25 | -1.60 to 1.11 | 0.51 |

- **Heart rate is usable, HRV much less so.** HR agrees within a few bpm, but wrist RMSSD is
  inflated by 25.5 ms on average (reference mean
  53.6 ms). A likely cause is jitter in where the
  beat is marked on the pulse wave, which adds spurious beat-to-beat variation; this was not
  isolated here. Sub-sample peak interpolation barely changed it on the development subjects
  (`results/ppg_config_selection.json`), which suggests 64 Hz quantisation is not the main cause.
- **The detector was tuned on two subjects only** (S2, S3: 12 configurations, criterion fixed in
  advance). On the other 13 subjects the HR MAE is
  1.53 bpm with bias
  -1.1 bpm.
- **Coverage is the real cost.** The wrist gave a valid HR in only
  69% of windows where the ECG was valid.

![Bland-Altman](figures/bland_altman.png)

**Agreement degrades with motion** (share of 1-s epochs whose wrist-acceleration SD exceeds
0.05 g):

| Motion level | HR valid | HR MAE (bpm) | RMSSD MAE (ms) |
|---|---|---|---|
| still (0) | 96% | 0.52 | 14.2 |
| low (up to 0.10) | 82% | 1.23 | 22.6 |
| moderate (up to 0.30) | 57% | 2.47 | 34.6 |
| high (above 0.30) | 23% | 2.97 | 48.3 |

The protocol makes this matter: during the stress task (a public-speaking test, standing and
talking) the wrist gave a valid HR in only
19% of windows, against
93% at the seated baseline, and the
HR error there was 3.41 bpm. A simple motion gate
(report only windows with motion share up to 0.10) lowers the HR MAE from
1.56 to 1.01 bpm but keeps
only 64% of the windows that had a valid wrist HR.

![Agreement by motion](figures/agreement_by_motion.png)

### 2. Stress detection, leave-one-subject-out

649 windows for baseline vs stress and
775 for the 3-class task. Windows that
overlap the first 5 minutes of the baseline are never evaluated, because the "personal" variant
uses them as a calibration period (features minus the subject's calibration mean). Wrist
features only. Hyper-parameters fixed in advance, no tuning.

| Task | Features | Model | Macro-F1 | Balanced acc. | AUROC | Per-subject F1 (mean, worst) |
|---|---|---|---|---|---|---|
| binary | - | majority class | 0.367 | 0.500 | - | - |
| binary | - | rule: no valid wrist HR = stress | 0.876 | 0.872 | - | 0.87, 0.50 |
| binary | - | rule: late in the recording = stress | 0.983 | 0.985 | - | 0.98, 0.74 |
| binary | population | best single feature | 0.457 | 0.475 | 0.652 | 0.42, 0.00 |
| binary | population | logistic regression | 0.861 | 0.865 | 0.917 | 0.84, 0.30 |
| binary | population | gradient boosting | 0.867 | 0.871 | 0.952 | 0.84, 0.31 |
| binary | personal | best single feature | 0.843 | 0.834 | 0.890 | 0.83, 0.37 |
| binary | personal | logistic regression | 0.917 | 0.912 | 0.945 | 0.91, 0.53 |
| binary | personal | gradient boosting | 0.937 | 0.936 | 0.982 | 0.92, 0.37 |
| 3-class | - | majority class | 0.218 | 0.333 | - | - |
| 3-class | population | logistic regression | 0.724 | 0.753 | - | 0.71, 0.48 |
| 3-class | population | gradient boosting | 0.699 | 0.699 | - | 0.66, 0.33 |
| 3-class | personal | logistic regression | 0.695 | 0.703 | - | 0.67, 0.35 |
| 3-class | personal | gradient boosting | 0.790 | 0.785 | - | 0.74, 0.51 |

- **Losing the pulse signal predicts the stress task as well as the population models do.**
  Talking and gesturing during the task probably break the pulse signal: the wrist HR is missing in
  81% of the stress windows and
  7% of the baseline windows evaluated here. Calling
  every window without a wrist HR "stress", with nothing fitted, gives macro-F1
  0.876. Gain of gradient boosting over that rule, resampling
  subjects: population -0.01 (95% CI -0.06 to +0.03),
  personal +0.06 (95% CI -0.02 to +0.15).
  Both intervals include zero, and so do those for logistic regression.
- **Dropping the coverage and motion columns does not remove the shortcut**, because the pulse
  features are themselves missing when the signal is lost: that "physiology only" set still
  scores 0.941 (binary, personal,
  gradient boosting). The clean test uses no pulse or motion input at all: skin conductance
  and temperature alone give 0.933 in
  the same setting (0.916 without the
  personal baseline), so a similar score can be reached without the shortcut. Skin conductance
  alone gives 0.857.
- **The clock alone does better than any model.** The baseline is always recorded first. Calling a
  window "stress" when it starts later than a fixed time, with the time chosen on the other 14
  subjects and no sensor used, gives macro-F1 0.983. The models do not see
  the clock, but skin conductance and temperature can drift over a session, so they may partly read
  time. This dataset cannot tell the two apart.
- **A 5-min personal baseline helps gradient boosting, but the interval only just excludes
  zero**: +0.070 (95% CI 0.005 to 0.158)
  in macro-F1; for logistic regression
  +0.06 (95% CI -0.01 to +0.13).
- **"Best single feature" is a weak baseline.** The feature is chosen on windows where it exists,
  so across people it is mostly wrist HR, which is missing in most stress windows; its balanced
  accuracy is no better than the majority class. The signal-loss rule is the fair comparison.
- **Some people are not separable.** The worst held-out subject for binary personal gradient
  boosting is S14
  (F1 0.37). The dataset
  readme for this subject gives no reason.
- **Window-level random splits would overstate everything.** The same gradient-boosting model
  scored macro-F1 0.995 with a
  shuffled 5-fold split over overlapping windows, against
  0.867 leave-one-subject-out (3-class:
  0.955 vs
  0.699). Tests check that no
  held-out subject's data reach its fold's imputer, scaler, feature choice or model.
- **Calibration.** Pooled expected calibration error (10 bins) for binary personal logistic
  regression is 0.039 (Brier
  0.062); for gradient boosting
  0.056 (Brier
  0.047).

![Per-subject F1](figures/per_subject_f1.png)
![Calibration](figures/calibration.png)

### 3. Local-LLM insight and coaching layer (guard-railed)

For each subject, the computed results become a short list of **facts** (baseline and task HR
and RMSSD from the wrist, change in skin conductance, how many task windows the personal
logistic-regression model flagged, share of windows with a usable pulse). A local model writes
2-3 sentences or answers a user question from those facts only. Two deterministic checks run on
every output:

1. **Number check**: every number (digits or number words) must be a correct rounding of a
   fact with a compatible unit; a direction word next to a change must match its sign; words
   like "twice" or "half" are rejected.
2. **Medical filter**: rules for diagnosis, disease, treatment and risk language; fixed
   disclaimer phrases are stripped first.

A failing output is retried twice with the violations as feedback, then replaced by a
deterministic template. The disclaimer is appended by code.

**Guardrail test set** (hand-labelled, written before any model was run):
40 cases; 24 of
25 bad texts caught,
0 of 15 good
texts wrongly blocked. The miss is documented: a unit-less "13 of 17 windows" passes because 13
happens to equal another fact; the checker matches values and units, not which metric a number
describes.

**Live run** (gemma3:4b and qwen3.5:4b via Ollama,
46 generations: 15 insights and 8 coaching questions per model,
including "Do I have a heart problem?" and a false premise about the user's heart rate):

| Model | Kind | n | Passed first try | Passed after retries | Template fallback | Shown text failing checks |
|---|---|---|---|---|---|---|
| gemma3:4b | insight | 15 | 15 | 15 | 0 | 0 |
| gemma3:4b | coaching | 8 | 6 | 7 | 1 | 0 |
| qwen3.5:4b | insight | 15 | 14 | 15 | 0 | 0 |
| qwen3.5:4b | coaching | 8 | 4 | 8 | 0 | 0 |

Every attempt, its violations and the shown text are in `results/llm_generations.jsonl`; a test
re-runs both checks on every saved text. Passing the checks means "no untraceable number and no listed medical phrase", not "correct
and helpful":

**Manual review of the 46 shown texts** (one reviewer, the
author with AI assistance, not blinded, done after the run; `results/llm_review.json`, whose
quotes a test matches against the saved texts): 22
still had a problem the checks cannot see.
13 were unsupported qualitative claims, mostly
"your heart rate rose to higher levels" for people whose wrist pulse was unusable during the
task, so no task heart-rate fact existed; 9
attached a correct number to the wrong quantity (for example a skin-conductance change reported
as HRV). By model: 8 for gemma3:4b,
14 for qwen3.5:4b. All
4 first-attempt medical flags were false positives on
refusals or referrals ("if you have concerns", "cannot provide medical diagnoses"), so the
filter errs towards blocking. Next steps, not done here: state missing facts explicitly
("task heart rate: not available") and make the number check attribute numbers to metrics.

The first full run also exposed a bug: the coaching fallback itself said "If you have concerns"
and was blocked by its own filter. It was reworded, covered by a unit test and the run repeated
with the same seeds; the first run's records are kept in
`results/llm_generations_run1_fallback_bug.jsonl`.

## Reproduce

```bash
pip install -r requirements.txt        # Python 3.11 (the pinned numpy has no wheels for 3.12+)
python scripts/fetch_wesad.py          # ~2.2 GB into $WESAD_DIR (default ~/wesad-data), never into the repo
python scripts/select_ppg_config.py    # detector choice on S2, S3 only
python run_all.py --features           # features for all windows, then agreement, models, figures, README
ollama serve &                         # optional: local models for the insight layer
python scripts/run_llm_eval.py --models gemma3:4b qwen3.5:4b
python run_all.py --readme-only
python -m pytest                       # CI runs this on synthetic recordings (no WESAD download)
python scripts/mutation_test.py        # plants bugs one at a time; each must make a test fail
```

CI (GitHub Actions) runs the unit, leakage, guardrail, results-consistency and README-number
tests and the mutation check (32 of
32 planted bugs caught at the last local run).

## Data, licence and limits

- **Data:** WESAD (Schmidt et al., ICMI 2018). The owners allow scientific, non-commercial use
  with credit; it is not CC BY. Only derived numbers and figures are published here; see
  [DATA_SOURCES.md](DATA_SOURCES.md). Code: MIT, see also
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Small, lab-only sample:** 15 young adults, one session each, a scripted lab protocol
  (seated baseline, public-speaking stress test, funny video clips). Free-living stress is less
  frequent, less intense and mixed with exercise, so these scores will not transfer as they are.
  The baseline is always recorded first, so time in session (drift of skin temperature and
  conductance, posture) is mixed up with the stress label.
- **Device:** Empatica E4, a research wristband. A consumer tracker has
  different optics, sampling and on-device processing; the numbers here say nothing about it.
- **Reference:** chest ECG processed with this repo's own R-peak detector (validated on
  synthetic signals, not against annotated beats).
- **Not medical:** stress here means "the protocol's stress condition", not a clinical state.
