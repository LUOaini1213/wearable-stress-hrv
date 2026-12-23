---
title: "Wrist PPG, EDA and stress on WESAD: validation against chest ECG, leave-one-subject-out stress detection and a guard-railed local-LLM insight layer"
author: "Wenjie Luo (independent personal project)"
date: "November 2026"
---

*Not medical advice and not a medical device. Not affiliated with Empatica or the WESAD
authors. Every result number in this write-up is filled from the repository's `results/` files
and checked by `tests/test_readme_numbers.py`.*

## Summary

Using the public WESAD dataset (15 subjects), this project (i) extracts heart rate, heart-rate
variability (HRV), motion and electrodermal features from the Empatica E4 wristband, (ii)
measures how well wrist-PPG heart rate and HRV agree with the chest-ECG reference and how that
agreement degrades with motion, (iii) detects the protocol's stress condition with
leave-one-subject-out cross-validation, and (iv) turns model outputs into short wellness texts
with a small local language model whose outputs are checked by deterministic rules.

Main findings: wrist HR agrees with ECG with a mean absolute error of
1.56 bpm where both are valid, but wrist RMSSD is inflated by
25.5 ms on average; usable wrist pulse data drop from
93% of windows at the seated
baseline to 19% during the speaking
stress task. Baseline-vs-stress detection reaches a macro-F1 of
0.867 on unseen subjects and
0.937 with a 5-minute personal
baseline, but a rule that calls every window without a valid wrist heart rate "stress" reaches
0.876, and with 15 subjects no all-feature model is reliably better
than that rule; because the baseline always comes first, a rule that sees only the recording clock
reaches 0.983, so the scores do not separate stress from time in the session. In the language-model layer, 0 of
46 texts shown to the user failed a check;
1 model outputs were replaced by a template after failing
the checks and their retries.

## 1. Data

WESAD (Schmidt et al., ICMI 2018) contains 15 healthy young adults in a lab protocol: seated
baseline (about 20 min), a Trier-Social-Stress-Test style task (public speaking and mental
arithmetic, about 10 min), amusement (funny video clips, about 6.5 min) and guided meditation,
with transitions in between. Signals: chest RespiBAN ECG at 700 Hz (the reference) and wrist
Empatica E4 BVP (PPG) at 64 Hz, three-axis acceleration at 32 Hz, EDA and skin temperature at
4 Hz, synchronised by the dataset owners, with protocol labels at 700 Hz. Two of the 17
recruited subjects (S1, S12) were discarded by the owners for sensor malfunction. The owners
permit scientific, non-commercial use with credit; only derived numbers are published here.

## 2. Methods

**Windows.** 120-s windows with a 30-s step over each whole recording
(2844 windows). A window gets a protocol label only if every label
sample inside it agrees; otherwise it is used for the agreement analysis only. The 120-s length
follows the usual minimum for low-frequency HRV power (Task Force 1996).

**Wrist PPG beats.** Elgendi et al. (2013) two-moving-average detector (band-pass, squared
positive part, 111 ms and 667 ms averages, one beat per block of interest). The band
(0.5-8, 0.5-3 or 0.7-3.5 Hz), the fiducial point (systolic peak or pulse foot) and sub-sample
parabolic refinement were chosen on the two development subjects only, by a criterion fixed
before running it: the share of ECG-valid windows where the PPG gives both HR within 5 bpm and
RMSSD within 20 ms. The selected setting (pulse foot, 0.5-8 Hz, no refinement) scored
0.330 on 103
development windows; systolic-peak variants scored far lower, plausibly because the E4 pulse's
dicrotic shoulder splits the systolic block.

**Chest ECG beats.** Pan-Tompkins-style detector: 5-15 Hz band-pass, polarity correction,
derivative, squaring, 150 ms integration, adaptive threshold from 2-s block maxima, 250 ms
refractory period, refinement to the R-wave extremum within 75 ms.

**IBI cleaning and validity.** Intervals outside 0.3-2.0 s or deviating more than 20% from the
median of their 5-beat neighbourhood are rejected. Time-domain HRV requires accepted intervals to
cover at least 70% of the window; successive differences are taken only between two accepted,
adjacent intervals. ln(LF/HF) (cubic-spline resampling at 4 Hz, Welch PSD with 64-s Hann
segments; LF 0.04-0.15 Hz, HF 0.15-0.4 Hz) requires 80% coverage.

**Motion and EDA.** Acceleration magnitude in g, SD per 1-s epoch; an epoch is "moving" above
0.05 g (fixed a priori) and the window's motion level is its share of moving epochs. EDA is
low-passed at 1 Hz; the tonic level is a further 0.05 Hz low-pass and phasic is the remainder;
skin-conductance responses are phasic peaks with prominence of at least 0.01 microsiemens.

**Agreement statistics.** For each metric, bias and 95% limits of agreement (Bland and Altman).
Because each subject contributes many windows, the limits use the repeated-measures variance
(between- plus within-subject components, Bland and Altman 2007). Mean absolute error (MAE) and
the share of reference-valid windows where the wrist output is valid are reported overall, for
the 13 subjects not used in detector selection, per motion level and per protocol condition.

**Stress detection.** Windows labelled baseline and stress (binary), plus amusement (3-class).
Leave-one-subject-out: each subject is predicted by models trained only on the other 14.
Models: majority class (class prior), best single feature (chosen on the training subjects by
class separation, then a logistic regression on it), L2 logistic regression (median imputation,
standardisation, balanced class weights) and histogram gradient boosting (200 iterations, depth
3, learning rate 0.05, balanced class weights). No hyper-parameter tuning. "Personal" features
subtract the subject's mean over calibration windows lying entirely within the first 5 minutes
of the seated baseline; every window that overlaps that period is excluded from evaluation in
all settings, so all settings are scored on the same windows. Metrics: macro-F1, balanced
accuracy, AUROC (binary), per-subject macro-F1, expected calibration error (10 equal-width bins)
and Brier score on pooled out-of-fold probabilities.

**Leakage controls.** Unit tests check that folds are subject-disjoint; that scrambling the
held-out subject's features and labels leaves the fold's fitted model unchanged (single-feature
choice, logistic regression, gradient boosting); that personalisation uses only calibration
windows; that calibration windows are never evaluated; and that labelled windows never straddle
two conditions. As a contrast, the same model is also scored with a shuffled window-level
5-fold split.

**Insight layer.** Per subject, facts are computed from the window table and the out-of-fold
predictions of the personal logistic regression (chosen in advance for its simplicity): wrist
HR and RMSSD at baseline and during the task and their changes, change in tonic skin
conductance, the number of task and calm windows and how many were flagged (probability at
least 0.5), and the share of windows with a usable pulse. Facts with no valid wrist value are
left out. Prompts ask a local model (Ollama, temperature 0.3, fixed seeds) for 2-3 sentences or
a short answer to a user question. Outputs pass a number check (each number must be a correct
rounding of a fact with a compatible unit; direction words must match the sign of a change;
words such as "twice" are rejected) and a medical-claim filter (diagnosis, disease, treatment,
risk). Failing outputs are retried twice with the violations as feedback, then replaced by a
deterministic template; a disclaimer is appended by code.

## 3. Results

### 3.1 Agreement with the ECG reference

| Metric | n | Bias | 95% LoA (repeated measures) | SD within / between subjects | MAE | Wrist valid |
|---|---|---|---|---|---|---|
| HR (bpm) | 1949 | -0.8 | -5.5 to 3.9 | 2.08 / 1.22 | 1.56 | 69% |
| RMSSD (ms) | 1949 | +25.5 | -18.2 to 69.1 | 19.5 / 10.7 | 25.7 | 69% |
| SDNN (ms) | 1949 | +24.1 | -27.1 to 75.3 | 23.8 / 10.8 | 24.9 | 69% |
| pNN50 (%) | 1949 | +8.0 | -11.2 to 27.3 | 8.1 / 5.6 | 9.2 | 69% |
| ln(LF/HF) | 1380 | -0.25 | -1.60 to 1.11 | 0.60 / 0.35 | 0.51 | 49% |

On the 13 held-out subjects: HR bias -1.1 bpm, MAE
1.53 bpm; RMSSD bias
+25.9 ms. Within-subject variation dominates the
disagreement for every metric. Per-subject HR MAE ranged from
0.66 bpm (S4) to
2.77 bpm (S10).

![Bland-Altman plots (dashed lines: repeated-measures 95% limits).](../figures/bland_altman.png)

| Protocol condition | Reference-valid windows | Wrist HR valid | HR MAE (bpm) | Mean motion share |
|---|---|---|---|---|
| baseline (seated) | 527 | 93% | 1.14 | 0.09 |
| stress task | 272 | 19% | 3.41 | 0.21 |
| amusement | 126 | 89% | 1.13 | 0.02 |
| meditation | 274 | 99% | 0.43 | 0.01 |
| transitions | 852 | 62% | 1.87 | 0.15 |

| Motion level | Windows (reference valid) | Wrist HR valid | HR MAE (bpm) | RMSSD MAE (ms) |
|---|---|---|---|---|
| still | 398 | 96% | 0.52 | 14.2 |
| low | 1048 | 82% | 1.23 | 22.6 |
| moderate | 1129 | 57% | 2.47 | 34.6 |
| high | 267 | 23% | 2.97 | 48.3 |

Motion gates trade error for coverage: reporting only still windows gives an HR MAE of
0.52 bpm on 20% of
the windows where wrist and ECG are both valid; a 0.10 gate gives 1.01 bpm on
64%; a 0.30 gate gives
1.51 bpm on 97%.

![Agreement and validity by motion level.](../figures/agreement_by_motion.png)

### 3.2 Stress detection

Binary task: 649 windows
(377 baseline,
272 stress). 3-class:
775 windows (adding
126 amusement).

Macro-F1 by feature set (logistic regression / gradient boosting):

| Task | Setting | PPG only | EDA only | EDA and temperature | All wrist | No coverage or motion columns |
|---|---|---|---|---|---|---|
| binary | population | 0.903 / 0.882 | 0.838 / 0.846 | 0.833 / 0.916 | 0.861 / 0.867 | 0.849 / 0.865 |
| binary | personal | 0.884 / 0.897 | 0.884 / 0.857 | 0.905 / 0.933 | 0.917 / 0.937 | 0.925 / 0.941 |
| 3-class | population | 0.579 / 0.609 | 0.555 / 0.540 | 0.644 / 0.671 | 0.724 / 0.699 | 0.646 / 0.648 |
| 3-class | personal | 0.559 / 0.638 | 0.612 / 0.614 | 0.660 / 0.760 | 0.695 / 0.790 | 0.680 / 0.792 |

Baselines (all wrist features): majority class
0.367 (binary) and
0.218 (3-class); best
single feature 0.457
(population) and 0.843
(personal) for binary. In the population 3-class setting, PPG coverage was the single best
feature in every fold. The single-feature choice scores each feature only on windows where it
exists, which favours wrist HR although it is missing in most stress windows.

**Signal-loss shortcut.** In the evaluated binary windows the wrist HR is missing in
81% of stress and
7% of baseline windows. The rule "no valid wrist HR
= stress" needs no fitting and scores macro-F1 0.876 (balanced
accuracy 0.872). It was added after
seeing the validity rates per condition, as a check on the models and not as a proposed detector.
Difference in pooled macro-F1, model minus rule, with a 95% bootstrap interval over subjects:

| Setting | Logistic regression | Gradient boosting |
|---|---|---|
| population | -0.02 (95% CI -0.09 to +0.06) | -0.01 (95% CI -0.06 to +0.03) |
| personal | +0.04 (95% CI -0.03 to +0.12) | +0.06 (95% CI -0.02 to +0.15) |

All four intervals include zero. Removing the coverage and motion columns does not remove this
shortcut, because the pulse features are missing exactly when the coverage rule fails; only the
EDA and EDA-and-temperature columns are free of it. The EDA-and-temperature column shows that a
similar personal score can be reached without the shortcut.

**Clock rule.** The baseline is always recorded first. A rule that calls a window stress when it
starts later than a fixed time into the recording, with the time chosen on the other 14 subjects and
no sensor used, scores macro-F1 0.983 (balanced accuracy
0.985), higher than any model. The models are not given the clock, but skin
conductance and temperature can drift over a session, so they may partly read time. WESAD cannot tell
the two apart. This rule was also added after the models were run.

Per held-out subject, binary, all wrist features, macro-F1:

| Subject | Population GB | Personal GB | Personal LR |
|---|---|---|---|
| S2 | 0.92 | 1.00 | 0.98 |
| S3 | 0.83 | 0.93 | 0.75 |
| S4 | 1.00 | 1.00 | 1.00 |
| S5 | 0.90 | 1.00 | 1.00 |
| S6 | 0.98 | 1.00 | 1.00 |
| S7 | 1.00 | 1.00 | 1.00 |
| S8 | 1.00 | 0.91 | 0.84 |
| S9 | 0.84 | 1.00 | 0.92 |
| S10 | 0.31 | 1.00 | 0.93 |
| S11 | 1.00 | 1.00 | 0.96 |
| S13 | 0.91 | 1.00 | 1.00 |
| S14 | 0.37 | 0.37 | 0.53 |
| S15 | 0.62 | 0.77 | 0.77 |
| S16 | 1.00 | 1.00 | 0.95 |
| S17 | 0.98 | 0.89 | 0.98 |

The dataset readmes note that S6 found the study relaxing after a stressful week and was used to
interviews, and that S15 did not believe the stress test's cover story. The models still
separated S6's windows well, so self-report and physiology need not agree.

Calibration of pooled out-of-fold probabilities (binary, all wrist features):

| Setting | Model | ECE | Brier | AUROC |
|---|---|---|---|---|
| population | logistic regression | 0.092 | 0.108 | 0.917 |
| population | gradient boosting | 0.107 | 0.108 | 0.952 |
| personal | logistic regression | 0.039 | 0.062 | 0.945 |
| personal | gradient boosting | 0.056 | 0.047 | 0.982 |

A shuffled window-level 5-fold split gives macro-F1
0.995 (binary) and
0.955 (3-class) for the
same population gradient-boosting model, against
0.867 and
0.699 leave-one-subject-out:
overlapping windows from the same person on both sides of the split inflate the score.

![Per-subject macro-F1, binary task.](../figures/per_subject_f1.png)

![Reliability diagrams.](../figures/calibration.png)

### 3.3 Insight layer

Guardrail test set: 24 of
25 bad texts caught,
0 of 15 good
texts blocked. Live run with gemma3:4b and qwen3.5:4b:
46 generations; 39 passed on the
first attempt, 45 after at most two retries,
1 were replaced by the template, and
0 shown texts failed a check. First-attempt failures,
gemma3:4b: number problems in
0 insights and
1 coaching answers,
medical language in 0 and
1;
qwen3.5:4b: number problems in
1 and
1, medical language in
0 and
3. Median time per
insight attempt: 15.8 s and
20.9 s on a shared consumer PC.

A single, unblinded review of all 46 shown texts (by the
author with AI assistance) found 22 with a problem the
rules cannot detect: 13 unsupported
qualitative claims, typically an invented heart-rate rise when the wrist gave no valid task
heart rate, and 9 correct numbers attached
to the wrong quantity. All 4 first-attempt medical flags
were false positives on refusals or referrals. Missing facts should therefore be stated
explicitly to the model, and the number check should attribute numbers to metrics. The first run
also showed that the coaching fallback text tripped the "you have" rule; it was reworded, tested
and the run repeated with the same seeds.

## 4. Limitations

- **Sample and protocol.** 15 young, healthy lab participants, one session each, a scripted
  protocol. "Stress" is the protocol's condition label, not a measured or clinical state, and
  each condition is one contiguous block, so a model may also learn time-in-session and posture
  cues. Free-living stress is rarer, weaker and confounded with exercise, heat, caffeine and
  talking; these scores are best read as an upper bound for that setting.
- **Device.** The Empatica E4 is a research wristband; consumer trackers
  differ in optics, sampling, firmware filtering and fit. Nothing here measures them.
- **Reference.** ECG beats come from this repository's own detector, verified on synthetic ECG
  and by plausibility, not against cardiologist-annotated beats. The PPG configuration was
  chosen on two subjects that remain in the overall numbers; held-out-only numbers are given.
- **HRV windows.** 120-s windows meet the usual minimum for LF power but are short; wrist RMSSD
  is biased upward and should not be shown to users without correction and validation.
- **Statistics.** 15 folds give wide uncertainty; per-subject F1 rests on a few dozen windows
  each, and intervals are reported only for the differences from the signal-loss rule.
- **Language model.** The checks only guarantee that numbers trace back to computed facts and
  that listed medical phrasings are absent. They do not attribute a number to the right metric
  (one known miss in the test set, 9 cases in the live review), cannot catch unsupported
  qualitative claims or paraphrases outside the rule list, and over-block refusals. The review was
  done by one unblinded reviewer.

## 5. Reproducibility

Code, synthetic test data, CI configuration and every result file are in the repository (MIT
licence for the code). The data are fetched by `scripts/fetch_wesad.py`; the pipeline is
`run_all.py`. CI runs all tests on synthetic recordings plus a mutation check in which
32 of 32 deliberately planted
bugs each made at least one test fail.

## References

- Bland JM, Altman DG (2007). Agreement between methods of measurement with multiple
  observations per individual. *J Biopharm Stat* 17(4):571-582.
- Elgendi M, Norton I, Brearley M, Abbott D, Schuurmans D (2013). Systolic peak detection in
  acceleration photoplethysmograms measured from emergency responders in tropical conditions.
  *PLoS ONE* 8(10):e76585.
- Pan J, Tompkins WJ (1985). A real-time QRS detection algorithm. *IEEE Trans Biomed Eng*
  32(3):230-236.
- Schmidt P, Reiss A, Duerichen R, Marberger C, Van Laerhoven K (2018). Introducing WESAD, a
  multimodal dataset for wearable stress and affect detection. *Proc. ICMI 2018*, 400-408.
- Task Force of the European Society of Cardiology and the North American Society of Pacing and
  Electrophysiology (1996). Heart rate variability: standards of measurement, physiological
  interpretation and clinical use. *Circulation* 93(5):1043-1065.
