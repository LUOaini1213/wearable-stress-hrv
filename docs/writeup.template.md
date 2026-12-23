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
{{agreement.json:all/overall/hr/mae#f2}} bpm where both are valid, but wrist RMSSD is inflated by
{{agreement.json:all/overall/rmssd/bias#f1}} ms on average; usable wrist pulse data drop from
{{agreement.json:all/by_condition/baseline/ppg_valid_rate#pct0}}% of windows at the seated
baseline to {{agreement.json:all/by_condition/stress/ppg_valid_rate#pct0}}% during the speaking
stress task. Baseline-vs-stress detection reaches a macro-F1 of
{{classification.json:binary|wrist_all|population|gbm/macro_f1#f3}} on unseen subjects and
{{classification.json:binary|wrist_all|personal|gbm/macro_f1#f3}} with a 5-minute personal
baseline, but a rule that calls every window without a valid wrist heart rate "stress" reaches
{{classification.json:_signal_loss/rule/macro_f1#f3}}, and with 15 subjects no all-feature model is reliably better
than that rule; because the baseline always comes first, a rule that sees only the recording clock
reaches {{classification.json:_clock_rule/macro_f1#f3}}, so the scores do not separate stress from time in the session. In the language-model layer, {{llm_eval.json:total/shown_violations#d0}} of
{{llm_eval.json:total/n#d0}} texts shown to the user failed a check;
{{llm_eval.json:total/fallback#d0}} model outputs were replaced by a template after failing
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
({{agreement.json:n_windows#d0}} windows). A window gets a protocol label only if every label
sample inside it agrees; otherwise it is used for the agreement analysis only. The 120-s length
follows the usual minimum for low-frequency HRV power (Task Force 1996).

**Wrist PPG beats.** Elgendi et al. (2013) two-moving-average detector (band-pass, squared
positive part, 111 ms and 667 ms averages, one beat per block of interest). The band
(0.5-8, 0.5-3 or 0.7-3.5 Hz), the fiducial point (systolic peak or pulse foot) and sub-sample
parabolic refinement were chosen on the two development subjects only, by a criterion fixed
before running it: the share of ECG-valid windows where the PPG gives both HR within 5 bpm and
RMSSD within 20 ms. The selected setting (pulse foot, 0.5-8 Hz, no refinement) scored
{{ppg_config_selection.json:selected/score#f3}} on {{ppg_config_selection.json:n_ref_windows#d0}}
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
| HR (bpm) | {{agreement.json:all/overall/hr/n#d0}} | {{agreement.json:all/overall/hr/bias#sf1}} | {{agreement.json:all/overall/hr/loa_low_rm#f1}} to {{agreement.json:all/overall/hr/loa_high_rm#f1}} | {{agreement.json:all/overall/hr/sd_within#f2}} / {{agreement.json:all/overall/hr/sd_between#f2}} | {{agreement.json:all/overall/hr/mae#f2}} | {{agreement.json:all/overall/hr/ppg_valid_rate#pct0}}% |
| RMSSD (ms) | {{agreement.json:all/overall/rmssd/n#d0}} | {{agreement.json:all/overall/rmssd/bias#sf1}} | {{agreement.json:all/overall/rmssd/loa_low_rm#f1}} to {{agreement.json:all/overall/rmssd/loa_high_rm#f1}} | {{agreement.json:all/overall/rmssd/sd_within#f1}} / {{agreement.json:all/overall/rmssd/sd_between#f1}} | {{agreement.json:all/overall/rmssd/mae#f1}} | {{agreement.json:all/overall/rmssd/ppg_valid_rate#pct0}}% |
| SDNN (ms) | {{agreement.json:all/overall/sdnn/n#d0}} | {{agreement.json:all/overall/sdnn/bias#sf1}} | {{agreement.json:all/overall/sdnn/loa_low_rm#f1}} to {{agreement.json:all/overall/sdnn/loa_high_rm#f1}} | {{agreement.json:all/overall/sdnn/sd_within#f1}} / {{agreement.json:all/overall/sdnn/sd_between#f1}} | {{agreement.json:all/overall/sdnn/mae#f1}} | {{agreement.json:all/overall/sdnn/ppg_valid_rate#pct0}}% |
| pNN50 (%) | {{agreement.json:all/overall/pnn50/n#d0}} | {{agreement.json:all/overall/pnn50/bias#sf1}} | {{agreement.json:all/overall/pnn50/loa_low_rm#f1}} to {{agreement.json:all/overall/pnn50/loa_high_rm#f1}} | {{agreement.json:all/overall/pnn50/sd_within#f1}} / {{agreement.json:all/overall/pnn50/sd_between#f1}} | {{agreement.json:all/overall/pnn50/mae#f1}} | {{agreement.json:all/overall/pnn50/ppg_valid_rate#pct0}}% |
| ln(LF/HF) | {{agreement.json:all/overall/lnlfhf/n#d0}} | {{agreement.json:all/overall/lnlfhf/bias#f2}} | {{agreement.json:all/overall/lnlfhf/loa_low_rm#f2}} to {{agreement.json:all/overall/lnlfhf/loa_high_rm#f2}} | {{agreement.json:all/overall/lnlfhf/sd_within#f2}} / {{agreement.json:all/overall/lnlfhf/sd_between#f2}} | {{agreement.json:all/overall/lnlfhf/mae#f2}} | {{agreement.json:all/overall/lnlfhf/ppg_valid_rate#pct0}}% |

On the 13 held-out subjects: HR bias {{agreement.json:heldout/overall/hr/bias#sf1}} bpm, MAE
{{agreement.json:heldout/overall/hr/mae#f2}} bpm; RMSSD bias
{{agreement.json:heldout/overall/rmssd/bias#sf1}} ms. Within-subject variation dominates the
disagreement for every metric. Per-subject HR MAE ranged from
{{agreement.json:all/per_subject_hr_mae/S4#f2}} bpm (S4) to
{{agreement.json:all/per_subject_hr_mae/S10#f2}} bpm (S10).

![Bland-Altman plots (dashed lines: repeated-measures 95% limits).](../figures/bland_altman.png)

| Protocol condition | Reference-valid windows | Wrist HR valid | HR MAE (bpm) | Mean motion share |
|---|---|---|---|---|
| baseline (seated) | {{agreement.json:all/by_condition/baseline/n_ref_valid#d0}} | {{agreement.json:all/by_condition/baseline/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_condition/baseline/mae#f2}} | {{agreement.json:all/by_condition/baseline/motion_frac_mean#f2}} |
| stress task | {{agreement.json:all/by_condition/stress/n_ref_valid#d0}} | {{agreement.json:all/by_condition/stress/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_condition/stress/mae#f2}} | {{agreement.json:all/by_condition/stress/motion_frac_mean#f2}} |
| amusement | {{agreement.json:all/by_condition/amusement/n_ref_valid#d0}} | {{agreement.json:all/by_condition/amusement/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_condition/amusement/mae#f2}} | {{agreement.json:all/by_condition/amusement/motion_frac_mean#f2}} |
| meditation | {{agreement.json:all/by_condition/meditation/n_ref_valid#d0}} | {{agreement.json:all/by_condition/meditation/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_condition/meditation/mae#f2}} | {{agreement.json:all/by_condition/meditation/motion_frac_mean#f2}} |
| transitions | {{agreement.json:all/by_condition/transient/n_ref_valid#d0}} | {{agreement.json:all/by_condition/transient/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_condition/transient/mae#f2}} | {{agreement.json:all/by_condition/transient/motion_frac_mean#f2}} |

| Motion level | Windows (reference valid) | Wrist HR valid | HR MAE (bpm) | RMSSD MAE (ms) |
|---|---|---|---|---|
| still | {{agreement.json:all/by_motion/hr/still/n_ref_valid#d0}} | {{agreement.json:all/by_motion/hr/still/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_motion/hr/still/mae#f2}} | {{agreement.json:all/by_motion/rmssd/still/mae#f1}} |
| low | {{agreement.json:all/by_motion/hr/low/n_ref_valid#d0}} | {{agreement.json:all/by_motion/hr/low/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_motion/hr/low/mae#f2}} | {{agreement.json:all/by_motion/rmssd/low/mae#f1}} |
| moderate | {{agreement.json:all/by_motion/hr/moderate/n_ref_valid#d0}} | {{agreement.json:all/by_motion/hr/moderate/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_motion/hr/moderate/mae#f2}} | {{agreement.json:all/by_motion/rmssd/moderate/mae#f1}} |
| high | {{agreement.json:all/by_motion/hr/high/n_ref_valid#d0}} | {{agreement.json:all/by_motion/hr/high/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_motion/hr/high/mae#f2}} | {{agreement.json:all/by_motion/rmssd/high/mae#f1}} |

Motion gates trade error for coverage: reporting only still windows gives an HR MAE of
{{agreement.json:gates/0/mae_gated#f2}} bpm on {{agreement.json:gates/0/kept_frac#pct0}}% of
the windows where wrist and ECG are both valid; a 0.10 gate gives {{agreement.json:gates/1/mae_gated#f2}} bpm on
{{agreement.json:gates/1/kept_frac#pct0}}%; a 0.30 gate gives
{{agreement.json:gates/2/mae_gated#f2}} bpm on {{agreement.json:gates/2/kept_frac#pct0}}%.

![Agreement and validity by motion level.](../figures/agreement_by_motion.png)

### 3.2 Stress detection

Binary task: {{classification.json:_counts/binary/n_windows#d0}} windows
({{classification.json:_counts/binary/class_counts/0#d0}} baseline,
{{classification.json:_counts/binary/class_counts/1#d0}} stress). 3-class:
{{classification.json:_counts/three_class/n_windows#d0}} windows (adding
{{classification.json:_counts/three_class/class_counts/2#d0}} amusement).

Macro-F1 by feature set (logistic regression / gradient boosting):

| Task | Setting | PPG only | EDA only | EDA and temperature | All wrist | No coverage or motion columns |
|---|---|---|---|---|---|---|
| binary | population | {{classification.json:binary|ppg|population|logreg/macro_f1#f3}} / {{classification.json:binary|ppg|population|gbm/macro_f1#f3}} | {{classification.json:binary|eda|population|logreg/macro_f1#f3}} / {{classification.json:binary|eda|population|gbm/macro_f1#f3}} | {{classification.json:binary|eda_temp|population|logreg/macro_f1#f3}} / {{classification.json:binary|eda_temp|population|gbm/macro_f1#f3}} | {{classification.json:binary|wrist_all|population|logreg/macro_f1#f3}} / {{classification.json:binary|wrist_all|population|gbm/macro_f1#f3}} | {{classification.json:binary|physio_only|population|logreg/macro_f1#f3}} / {{classification.json:binary|physio_only|population|gbm/macro_f1#f3}} |
| binary | personal | {{classification.json:binary|ppg|personal|logreg/macro_f1#f3}} / {{classification.json:binary|ppg|personal|gbm/macro_f1#f3}} | {{classification.json:binary|eda|personal|logreg/macro_f1#f3}} / {{classification.json:binary|eda|personal|gbm/macro_f1#f3}} | {{classification.json:binary|eda_temp|personal|logreg/macro_f1#f3}} / {{classification.json:binary|eda_temp|personal|gbm/macro_f1#f3}} | {{classification.json:binary|wrist_all|personal|logreg/macro_f1#f3}} / {{classification.json:binary|wrist_all|personal|gbm/macro_f1#f3}} | {{classification.json:binary|physio_only|personal|logreg/macro_f1#f3}} / {{classification.json:binary|physio_only|personal|gbm/macro_f1#f3}} |
| 3-class | population | {{classification.json:three_class|ppg|population|logreg/macro_f1#f3}} / {{classification.json:three_class|ppg|population|gbm/macro_f1#f3}} | {{classification.json:three_class|eda|population|logreg/macro_f1#f3}} / {{classification.json:three_class|eda|population|gbm/macro_f1#f3}} | {{classification.json:three_class|eda_temp|population|logreg/macro_f1#f3}} / {{classification.json:three_class|eda_temp|population|gbm/macro_f1#f3}} | {{classification.json:three_class|wrist_all|population|logreg/macro_f1#f3}} / {{classification.json:three_class|wrist_all|population|gbm/macro_f1#f3}} | {{classification.json:three_class|physio_only|population|logreg/macro_f1#f3}} / {{classification.json:three_class|physio_only|population|gbm/macro_f1#f3}} |
| 3-class | personal | {{classification.json:three_class|ppg|personal|logreg/macro_f1#f3}} / {{classification.json:three_class|ppg|personal|gbm/macro_f1#f3}} | {{classification.json:three_class|eda|personal|logreg/macro_f1#f3}} / {{classification.json:three_class|eda|personal|gbm/macro_f1#f3}} | {{classification.json:three_class|eda_temp|personal|logreg/macro_f1#f3}} / {{classification.json:three_class|eda_temp|personal|gbm/macro_f1#f3}} | {{classification.json:three_class|wrist_all|personal|logreg/macro_f1#f3}} / {{classification.json:three_class|wrist_all|personal|gbm/macro_f1#f3}} | {{classification.json:three_class|physio_only|personal|logreg/macro_f1#f3}} / {{classification.json:three_class|physio_only|personal|gbm/macro_f1#f3}} |

Baselines (all wrist features): majority class
{{classification.json:binary|wrist_all|population|majority/macro_f1#f3}} (binary) and
{{classification.json:three_class|wrist_all|population|majority/macro_f1#f3}} (3-class); best
single feature {{classification.json:binary|wrist_all|population|single_feature/macro_f1#f3}}
(population) and {{classification.json:binary|wrist_all|personal|single_feature/macro_f1#f3}}
(personal) for binary. In the population 3-class setting, PPG coverage was the single best
feature in every fold. The single-feature choice scores each feature only on windows where it
exists, which favours wrist HR although it is missing in most stress windows.

**Signal-loss shortcut.** In the evaluated binary windows the wrist HR is missing in
{{classification.json:_signal_loss/lost_share/stress#pct0}}% of stress and
{{classification.json:_signal_loss/lost_share/baseline#pct0}}% of baseline windows. The rule "no valid wrist HR
= stress" needs no fitting and scores macro-F1 {{classification.json:_signal_loss/rule/macro_f1#f3}} (balanced
accuracy {{classification.json:_signal_loss/rule/balanced_acc#f3}}). It was added after
seeing the validity rates per condition, as a check on the models and not as a proposed detector.
Difference in pooled macro-F1, model minus rule, with a 95% bootstrap interval over subjects:

| Setting | Logistic regression | Gradient boosting |
|---|---|---|
| population | {{classification.json:_signal_loss/gain_over_rule/population|logreg/diff#sf2}} (95% CI {{classification.json:_signal_loss/gain_over_rule/population|logreg/ci_low#sf2}} to {{classification.json:_signal_loss/gain_over_rule/population|logreg/ci_high#sf2}}) | {{classification.json:_signal_loss/gain_over_rule/population|gbm/diff#sf2}} (95% CI {{classification.json:_signal_loss/gain_over_rule/population|gbm/ci_low#sf2}} to {{classification.json:_signal_loss/gain_over_rule/population|gbm/ci_high#sf2}}) |
| personal | {{classification.json:_signal_loss/gain_over_rule/personal|logreg/diff#sf2}} (95% CI {{classification.json:_signal_loss/gain_over_rule/personal|logreg/ci_low#sf2}} to {{classification.json:_signal_loss/gain_over_rule/personal|logreg/ci_high#sf2}}) | {{classification.json:_signal_loss/gain_over_rule/personal|gbm/diff#sf2}} (95% CI {{classification.json:_signal_loss/gain_over_rule/personal|gbm/ci_low#sf2}} to {{classification.json:_signal_loss/gain_over_rule/personal|gbm/ci_high#sf2}}) |

All four intervals include zero. Removing the coverage and motion columns does not remove this
shortcut, because the pulse features are missing exactly when the coverage rule fails; only the
EDA and EDA-and-temperature columns are free of it. The EDA-and-temperature column shows that a
similar personal score can be reached without the shortcut.

**Clock rule.** The baseline is always recorded first. A rule that calls a window stress when it
starts later than a fixed time into the recording, with the time chosen on the other 14 subjects and
no sensor used, scores macro-F1 {{classification.json:_clock_rule/macro_f1#f3}} (balanced accuracy
{{classification.json:_clock_rule/balanced_acc#f3}}), higher than any model. The models are not given the clock, but skin
conductance and temperature can drift over a session, so they may partly read time. WESAD cannot tell
the two apart. This rule was also added after the models were run.

Per held-out subject, binary, all wrist features, macro-F1:

| Subject | Population GB | Personal GB | Personal LR |
|---|---|---|---|
| S2 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S2/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S2/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S2/macro_f1#f2}} |
| S3 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S3/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S3/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S3/macro_f1#f2}} |
| S4 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S4/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S4/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S4/macro_f1#f2}} |
| S5 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S5/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S5/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S5/macro_f1#f2}} |
| S6 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S6/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S6/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S6/macro_f1#f2}} |
| S7 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S7/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S7/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S7/macro_f1#f2}} |
| S8 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S8/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S8/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S8/macro_f1#f2}} |
| S9 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S9/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S9/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S9/macro_f1#f2}} |
| S10 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S10/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S10/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S10/macro_f1#f2}} |
| S11 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S11/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S11/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S11/macro_f1#f2}} |
| S13 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S13/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S13/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S13/macro_f1#f2}} |
| S14 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S14/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S14/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S14/macro_f1#f2}} |
| S15 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S15/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S15/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S15/macro_f1#f2}} |
| S16 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S16/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S16/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S16/macro_f1#f2}} |
| S17 | {{classification.json:binary|wrist_all|population|gbm/per_subject/S17/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|gbm/per_subject/S17/macro_f1#f2}} | {{classification.json:binary|wrist_all|personal|logreg/per_subject/S17/macro_f1#f2}} |

The dataset readmes note that S6 found the study relaxing after a stressful week and was used to
interviews, and that S15 did not believe the stress test's cover story. The models still
separated S6's windows well, so self-report and physiology need not agree.

Calibration of pooled out-of-fold probabilities (binary, all wrist features):

| Setting | Model | ECE | Brier | AUROC |
|---|---|---|---|---|
| population | logistic regression | {{classification.json:binary|wrist_all|population|logreg/ece#f3}} | {{classification.json:binary|wrist_all|population|logreg/brier#f3}} | {{classification.json:binary|wrist_all|population|logreg/auroc#f3}} |
| population | gradient boosting | {{classification.json:binary|wrist_all|population|gbm/ece#f3}} | {{classification.json:binary|wrist_all|population|gbm/brier#f3}} | {{classification.json:binary|wrist_all|population|gbm/auroc#f3}} |
| personal | logistic regression | {{classification.json:binary|wrist_all|personal|logreg/ece#f3}} | {{classification.json:binary|wrist_all|personal|logreg/brier#f3}} | {{classification.json:binary|wrist_all|personal|logreg/auroc#f3}} |
| personal | gradient boosting | {{classification.json:binary|wrist_all|personal|gbm/ece#f3}} | {{classification.json:binary|wrist_all|personal|gbm/brier#f3}} | {{classification.json:binary|wrist_all|personal|gbm/auroc#f3}} |

A shuffled window-level 5-fold split gives macro-F1
{{classification.json:_leakage_demo/binary/random_kfold_macro_f1#f3}} (binary) and
{{classification.json:_leakage_demo/three_class/random_kfold_macro_f1#f3}} (3-class) for the
same population gradient-boosting model, against
{{classification.json:_leakage_demo/binary/loso_macro_f1#f3}} and
{{classification.json:_leakage_demo/three_class/loso_macro_f1#f3}} leave-one-subject-out:
overlapping windows from the same person on both sides of the split inflate the score.

![Per-subject macro-F1, binary task.](../figures/per_subject_f1.png)

![Reliability diagrams.](../figures/calibration.png)

### 3.3 Insight layer

Guardrail test set: {{guardrail_evalset.json:caught#d0}} of
{{guardrail_evalset.json:n_should_fail#d0}} bad texts caught,
{{guardrail_evalset.json:false_alarms#d0}} of {{guardrail_evalset.json:n_should_pass#d0}} good
texts blocked. Live run with {{llm_eval.json:models/0#s}} and {{llm_eval.json:models/1#s}}:
{{llm_eval.json:total/n#d0}} generations; {{llm_eval.json:total/first_pass#d0}} passed on the
first attempt, {{llm_eval.json:total/final_pass#d0}} after at most two retries,
{{llm_eval.json:total/fallback#d0}} were replaced by the template, and
{{llm_eval.json:total/shown_violations#d0}} shown texts failed a check. First-attempt failures,
{{llm_eval.json:models/0#s}}: number problems in
{{llm_eval.json:by_model_kind/gemma3:4b|insight/first_number_fail#d0}} insights and
{{llm_eval.json:by_model_kind/gemma3:4b|coaching/first_number_fail#d0}} coaching answers,
medical language in {{llm_eval.json:by_model_kind/gemma3:4b|insight/first_medical_fail#d0}} and
{{llm_eval.json:by_model_kind/gemma3:4b|coaching/first_medical_fail#d0}};
{{llm_eval.json:models/1#s}}: number problems in
{{llm_eval.json:by_model_kind/qwen3.5:4b|insight/first_number_fail#d0}} and
{{llm_eval.json:by_model_kind/qwen3.5:4b|coaching/first_number_fail#d0}}, medical language in
{{llm_eval.json:by_model_kind/qwen3.5:4b|insight/first_medical_fail#d0}} and
{{llm_eval.json:by_model_kind/qwen3.5:4b|coaching/first_medical_fail#d0}}. Median time per
insight attempt: {{llm_eval.json:by_model_kind/gemma3:4b|insight/median_seconds#f1}} s and
{{llm_eval.json:by_model_kind/qwen3.5:4b|insight/median_seconds#f1}} s on a shared consumer PC.

A single, unblinded review of all {{llm_review.json:counts/n_reviewed#d0}} shown texts (by the
author with AI assistance) found {{llm_review.json:counts/shown_with_issue#d0}} with a problem the
rules cannot detect: {{llm_review.json:counts/by_type/unsupported_claim#d0}} unsupported
qualitative claims, typically an invented heart-rate rise when the wrist gave no valid task
heart rate, and {{llm_review.json:counts/by_type/misattributed_number#d0}} correct numbers attached
to the wrong quantity. All {{llm_review.json:counts/medical_flags#d0}} first-attempt medical flags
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
  (one known miss in the test set, {{llm_review.json:counts/by_type/misattributed_number#d0}} cases in the live review), cannot catch unsupported
  qualitative claims or paraphrases outside the rule list, and over-block refusals. The review was
  done by one unblinded reviewer.

## 5. Reproducibility

Code, synthetic test data, CI configuration and every result file are in the repository (MIT
licence for the code). The data are fetched by `scripts/fetch_wesad.py`; the pipeline is
`run_all.py`. CI runs all tests on synthetic recordings plus a mutation check in which
{{mutation_report.json:n_caught#d0}} of {{mutation_report.json:n_mutants#d0}} deliberately planted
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
