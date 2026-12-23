# wearable-stress-hrv

Wrist-sensor processing, reference validation and stress detection on the public **WESAD**
dataset (15 subjects, Empatica E4 wrist device + RespiBAN chest ECG), plus a small
**local-LLM wellness-insight layer** behind deterministic number and medical-claim checks.

**What was found**

- Wrist heart rate differs from the ECG by {{agreement.json:all/overall/hr/mae#f2}} bpm on average
  (MAE) when it is valid, but it is valid in only {{agreement.json:all/by_condition/stress/ppg_valid_rate#pct0}}% of
  stress-task windows. Wrist RMSSD reads {{agreement.json:all/overall/rmssd/bias#f1}} ms too high.
- Baseline vs stress on unseen subjects: macro-F1 {{classification.json:binary|wrist_all|population|gbm/macro_f1#f3}}, or
  {{classification.json:binary|wrist_all|personal|gbm/macro_f1#f3}} with a 5-min personal baseline. **A rule that only asks "was
  the pulse signal lost?" scores {{classification.json:_signal_loss/rule/macro_f1#f3}}**, and with 15 subjects
  no all-feature model is reliably better than it.
- All {{llm_review.json:counts/n_reviewed#d0}} short texts from the language-model layer passed every
  check, yet {{llm_review.json:counts/shown_with_issue#d0}} still had a problem when read by hand.
- Main limits: 15 young adults, one lab session each, and the baseline always comes first. A rule
  that only looks at the recording clock scores {{classification.json:_clock_rule/macro_f1#f3}}, so none of these scores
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

{{agreement.json:n_windows#d0}} sliding 120-s windows (30-s step) over the whole recordings of
all 15 subjects, including the transitions between conditions. The ECG reference was valid in
{{agreement.json:ecg_hr_valid_rate#pct1}}% of windows. Limits of agreement (LoA) account for
repeated windows per subject (Bland & Altman 2007).

| Metric | Windows with both valid | Bias (PPG - ECG) | 95% LoA | MAE |
|---|---|---|---|---|
| HR (bpm) | {{agreement.json:all/overall/hr/n#d0}} | {{agreement.json:all/overall/hr/bias#sf1}} | {{agreement.json:all/overall/hr/loa_low_rm#f1}} to {{agreement.json:all/overall/hr/loa_high_rm#f1}} | {{agreement.json:all/overall/hr/mae#f2}} |
| RMSSD (ms) | {{agreement.json:all/overall/rmssd/n#d0}} | {{agreement.json:all/overall/rmssd/bias#sf1}} | {{agreement.json:all/overall/rmssd/loa_low_rm#f1}} to {{agreement.json:all/overall/rmssd/loa_high_rm#f1}} | {{agreement.json:all/overall/rmssd/mae#f1}} |
| SDNN (ms) | {{agreement.json:all/overall/sdnn/n#d0}} | {{agreement.json:all/overall/sdnn/bias#sf1}} | {{agreement.json:all/overall/sdnn/loa_low_rm#f1}} to {{agreement.json:all/overall/sdnn/loa_high_rm#f1}} | {{agreement.json:all/overall/sdnn/mae#f1}} |
| pNN50 (%) | {{agreement.json:all/overall/pnn50/n#d0}} | {{agreement.json:all/overall/pnn50/bias#sf1}} | {{agreement.json:all/overall/pnn50/loa_low_rm#f1}} to {{agreement.json:all/overall/pnn50/loa_high_rm#f1}} | {{agreement.json:all/overall/pnn50/mae#f1}} |
| ln(LF/HF) | {{agreement.json:all/overall/lnlfhf/n#d0}} | {{agreement.json:all/overall/lnlfhf/bias#f2}} | {{agreement.json:all/overall/lnlfhf/loa_low_rm#f2}} to {{agreement.json:all/overall/lnlfhf/loa_high_rm#f2}} | {{agreement.json:all/overall/lnlfhf/mae#f2}} |

- **Heart rate is usable, HRV much less so.** HR agrees within a few bpm, but wrist RMSSD is
  inflated by {{agreement.json:all/overall/rmssd/bias#f1}} ms on average (reference mean
  {{agreement.json:all/overall/rmssd/ref_mean#f1}} ms). A likely cause is jitter in where the
  beat is marked on the pulse wave, which adds spurious beat-to-beat variation; this was not
  isolated here. Sub-sample peak interpolation barely changed it on the development subjects
  (`results/ppg_config_selection.json`), which suggests 64 Hz quantisation is not the main cause.
- **The detector was tuned on two subjects only** (S2, S3: 12 configurations, criterion fixed in
  advance). On the other 13 subjects the HR MAE is
  {{agreement.json:heldout/overall/hr/mae#f2}} bpm with bias
  {{agreement.json:heldout/overall/hr/bias#sf1}} bpm.
- **Coverage is the real cost.** The wrist gave a valid HR in only
  {{agreement.json:all/overall/hr/ppg_valid_rate#pct0}}% of windows where the ECG was valid.

![Bland-Altman](figures/bland_altman.png)

**Agreement degrades with motion** (share of 1-s epochs whose wrist-acceleration SD exceeds
0.05 g):

| Motion level | HR valid | HR MAE (bpm) | RMSSD MAE (ms) |
|---|---|---|---|
| still (0) | {{agreement.json:all/by_motion/hr/still/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_motion/hr/still/mae#f2}} | {{agreement.json:all/by_motion/rmssd/still/mae#f1}} |
| low (up to 0.10) | {{agreement.json:all/by_motion/hr/low/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_motion/hr/low/mae#f2}} | {{agreement.json:all/by_motion/rmssd/low/mae#f1}} |
| moderate (up to 0.30) | {{agreement.json:all/by_motion/hr/moderate/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_motion/hr/moderate/mae#f2}} | {{agreement.json:all/by_motion/rmssd/moderate/mae#f1}} |
| high (above 0.30) | {{agreement.json:all/by_motion/hr/high/ppg_valid_rate#pct0}}% | {{agreement.json:all/by_motion/hr/high/mae#f2}} | {{agreement.json:all/by_motion/rmssd/high/mae#f1}} |

The protocol makes this matter: during the stress task (a public-speaking test, standing and
talking) the wrist gave a valid HR in only
{{agreement.json:all/by_condition/stress/ppg_valid_rate#pct0}}% of windows, against
{{agreement.json:all/by_condition/baseline/ppg_valid_rate#pct0}}% at the seated baseline, and the
HR error there was {{agreement.json:all/by_condition/stress/mae#f2}} bpm. A simple motion gate
(report only windows with motion share up to 0.10) lowers the HR MAE from
{{agreement.json:gates/1/mae_all#f2}} to {{agreement.json:gates/1/mae_gated#f2}} bpm but keeps
only {{agreement.json:gates/1/kept_frac#pct0}}% of the windows that had a valid wrist HR.

![Agreement by motion](figures/agreement_by_motion.png)

### 2. Stress detection, leave-one-subject-out

{{classification.json:_counts/binary/n_windows#d0}} windows for baseline vs stress and
{{classification.json:_counts/three_class/n_windows#d0}} for the 3-class task. Windows that
overlap the first 5 minutes of the baseline are never evaluated, because the "personal" variant
uses them as a calibration period (features minus the subject's calibration mean). Wrist
features only. Hyper-parameters fixed in advance, no tuning.

| Task | Features | Model | Macro-F1 | Balanced acc. | AUROC | Per-subject F1 (mean, worst) |
|---|---|---|---|---|---|---|
| binary | - | majority class | {{classification.json:binary|wrist_all|population|majority/macro_f1#f3}} | {{classification.json:binary|wrist_all|population|majority/balanced_acc#f3}} | - | - |
| binary | - | rule: no valid wrist HR = stress | {{classification.json:_signal_loss/rule/macro_f1#f3}} | {{classification.json:_signal_loss/rule/balanced_acc#f3}} | - | {{classification.json:_signal_loss/rule/subject_f1_mean#f2}}, {{classification.json:_signal_loss/rule/subject_f1_min#f2}} |
| binary | - | rule: late in the recording = stress | {{classification.json:_clock_rule/macro_f1#f3}} | {{classification.json:_clock_rule/balanced_acc#f3}} | - | {{classification.json:_clock_rule/subject_f1_mean#f2}}, {{classification.json:_clock_rule/subject_f1_min#f2}} |
| binary | population | best single feature | {{classification.json:binary|wrist_all|population|single_feature/macro_f1#f3}} | {{classification.json:binary|wrist_all|population|single_feature/balanced_acc#f3}} | {{classification.json:binary|wrist_all|population|single_feature/auroc#f3}} | {{classification.json:binary|wrist_all|population|single_feature/subject_f1_mean#f2}}, {{classification.json:binary|wrist_all|population|single_feature/subject_f1_min#f2}} |
| binary | population | logistic regression | {{classification.json:binary|wrist_all|population|logreg/macro_f1#f3}} | {{classification.json:binary|wrist_all|population|logreg/balanced_acc#f3}} | {{classification.json:binary|wrist_all|population|logreg/auroc#f3}} | {{classification.json:binary|wrist_all|population|logreg/subject_f1_mean#f2}}, {{classification.json:binary|wrist_all|population|logreg/subject_f1_min#f2}} |
| binary | population | gradient boosting | {{classification.json:binary|wrist_all|population|gbm/macro_f1#f3}} | {{classification.json:binary|wrist_all|population|gbm/balanced_acc#f3}} | {{classification.json:binary|wrist_all|population|gbm/auroc#f3}} | {{classification.json:binary|wrist_all|population|gbm/subject_f1_mean#f2}}, {{classification.json:binary|wrist_all|population|gbm/subject_f1_min#f2}} |
| binary | personal | best single feature | {{classification.json:binary|wrist_all|personal|single_feature/macro_f1#f3}} | {{classification.json:binary|wrist_all|personal|single_feature/balanced_acc#f3}} | {{classification.json:binary|wrist_all|personal|single_feature/auroc#f3}} | {{classification.json:binary|wrist_all|personal|single_feature/subject_f1_mean#f2}}, {{classification.json:binary|wrist_all|personal|single_feature/subject_f1_min#f2}} |
| binary | personal | logistic regression | {{classification.json:binary|wrist_all|personal|logreg/macro_f1#f3}} | {{classification.json:binary|wrist_all|personal|logreg/balanced_acc#f3}} | {{classification.json:binary|wrist_all|personal|logreg/auroc#f3}} | {{classification.json:binary|wrist_all|personal|logreg/subject_f1_mean#f2}}, {{classification.json:binary|wrist_all|personal|logreg/subject_f1_min#f2}} |
| binary | personal | gradient boosting | {{classification.json:binary|wrist_all|personal|gbm/macro_f1#f3}} | {{classification.json:binary|wrist_all|personal|gbm/balanced_acc#f3}} | {{classification.json:binary|wrist_all|personal|gbm/auroc#f3}} | {{classification.json:binary|wrist_all|personal|gbm/subject_f1_mean#f2}}, {{classification.json:binary|wrist_all|personal|gbm/subject_f1_min#f2}} |
| 3-class | - | majority class | {{classification.json:three_class|wrist_all|population|majority/macro_f1#f3}} | {{classification.json:three_class|wrist_all|population|majority/balanced_acc#f3}} | - | - |
| 3-class | population | logistic regression | {{classification.json:three_class|wrist_all|population|logreg/macro_f1#f3}} | {{classification.json:three_class|wrist_all|population|logreg/balanced_acc#f3}} | - | {{classification.json:three_class|wrist_all|population|logreg/subject_f1_mean#f2}}, {{classification.json:three_class|wrist_all|population|logreg/subject_f1_min#f2}} |
| 3-class | population | gradient boosting | {{classification.json:three_class|wrist_all|population|gbm/macro_f1#f3}} | {{classification.json:three_class|wrist_all|population|gbm/balanced_acc#f3}} | - | {{classification.json:three_class|wrist_all|population|gbm/subject_f1_mean#f2}}, {{classification.json:three_class|wrist_all|population|gbm/subject_f1_min#f2}} |
| 3-class | personal | logistic regression | {{classification.json:three_class|wrist_all|personal|logreg/macro_f1#f3}} | {{classification.json:three_class|wrist_all|personal|logreg/balanced_acc#f3}} | - | {{classification.json:three_class|wrist_all|personal|logreg/subject_f1_mean#f2}}, {{classification.json:three_class|wrist_all|personal|logreg/subject_f1_min#f2}} |
| 3-class | personal | gradient boosting | {{classification.json:three_class|wrist_all|personal|gbm/macro_f1#f3}} | {{classification.json:three_class|wrist_all|personal|gbm/balanced_acc#f3}} | - | {{classification.json:three_class|wrist_all|personal|gbm/subject_f1_mean#f2}}, {{classification.json:three_class|wrist_all|personal|gbm/subject_f1_min#f2}} |

- **Losing the pulse signal predicts the stress task as well as the population models do.**
  Talking and gesturing during the task probably break the pulse signal: the wrist HR is missing in
  {{classification.json:_signal_loss/lost_share/stress#pct0}}% of the stress windows and
  {{classification.json:_signal_loss/lost_share/baseline#pct0}}% of the baseline windows evaluated here. Calling
  every window without a wrist HR "stress", with nothing fitted, gives macro-F1
  {{classification.json:_signal_loss/rule/macro_f1#f3}}. Gain of gradient boosting over that rule, resampling
  subjects: population {{classification.json:_signal_loss/gain_over_rule/population|gbm/diff#sf2}} (95% CI {{classification.json:_signal_loss/gain_over_rule/population|gbm/ci_low#sf2}} to {{classification.json:_signal_loss/gain_over_rule/population|gbm/ci_high#sf2}}),
  personal {{classification.json:_signal_loss/gain_over_rule/personal|gbm/diff#sf2}} (95% CI {{classification.json:_signal_loss/gain_over_rule/personal|gbm/ci_low#sf2}} to {{classification.json:_signal_loss/gain_over_rule/personal|gbm/ci_high#sf2}}).
  Both intervals include zero, and so do those for logistic regression.
- **Dropping the coverage and motion columns does not remove the shortcut**, because the pulse
  features are themselves missing when the signal is lost: that "physiology only" set still
  scores {{classification.json:binary|physio_only|personal|gbm/macro_f1#f3}} (binary, personal,
  gradient boosting). The clean test uses no pulse or motion input at all: skin conductance
  and temperature alone give {{classification.json:binary|eda_temp|personal|gbm/macro_f1#f3}} in
  the same setting ({{classification.json:binary|eda_temp|population|gbm/macro_f1#f3}} without the
  personal baseline), so a similar score can be reached without the shortcut. Skin conductance
  alone gives {{classification.json:binary|eda|personal|gbm/macro_f1#f3}}.
- **The clock alone does better than any model.** The baseline is always recorded first. Calling a
  window "stress" when it starts later than a fixed time, with the time chosen on the other 14
  subjects and no sensor used, gives macro-F1 {{classification.json:_clock_rule/macro_f1#f3}}. The models do not see
  the clock, but skin conductance and temperature can drift over a session, so they may partly read
  time. This dataset cannot tell the two apart.
- **A 5-min personal baseline helps gradient boosting, but the interval only just excludes
  zero**: +{{classification.json:_signal_loss/gain_personal_over_population/gbm/diff#f3}} (95% CI {{classification.json:_signal_loss/gain_personal_over_population/gbm/ci_low#f3}} to {{classification.json:_signal_loss/gain_personal_over_population/gbm/ci_high#f3}})
  in macro-F1; for logistic regression
  {{classification.json:_signal_loss/gain_personal_over_population/logreg/diff#sf2}} (95% CI {{classification.json:_signal_loss/gain_personal_over_population/logreg/ci_low#sf2}} to {{classification.json:_signal_loss/gain_personal_over_population/logreg/ci_high#sf2}}).
- **"Best single feature" is a weak baseline.** The feature is chosen on windows where it exists,
  so across people it is mostly wrist HR, which is missing in most stress windows; its balanced
  accuracy is no better than the majority class. The signal-loss rule is the fair comparison.
- **Some people are not separable.** The worst held-out subject for binary personal gradient
  boosting is {{classification.json:binary|wrist_all|personal|gbm/subject_f1_min_id#s}}
  (F1 {{classification.json:binary|wrist_all|personal|gbm/subject_f1_min#f2}}). The dataset
  readme for this subject gives no reason.
- **Window-level random splits would overstate everything.** The same gradient-boosting model
  scored macro-F1 {{classification.json:_leakage_demo/binary/random_kfold_macro_f1#f3}} with a
  shuffled 5-fold split over overlapping windows, against
  {{classification.json:_leakage_demo/binary/loso_macro_f1#f3}} leave-one-subject-out (3-class:
  {{classification.json:_leakage_demo/three_class/random_kfold_macro_f1#f3}} vs
  {{classification.json:_leakage_demo/three_class/loso_macro_f1#f3}}). Tests check that no
  held-out subject's data reach its fold's imputer, scaler, feature choice or model.
- **Calibration.** Pooled expected calibration error (10 bins) for binary personal logistic
  regression is {{classification.json:binary|wrist_all|personal|logreg/ece#f3}} (Brier
  {{classification.json:binary|wrist_all|personal|logreg/brier#f3}}); for gradient boosting
  {{classification.json:binary|wrist_all|personal|gbm/ece#f3}} (Brier
  {{classification.json:binary|wrist_all|personal|gbm/brier#f3}}).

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
{{guardrail_evalset.json:n_cases#d0}} cases; {{guardrail_evalset.json:caught#d0}} of
{{guardrail_evalset.json:n_should_fail#d0}} bad texts caught,
{{guardrail_evalset.json:false_alarms#d0}} of {{guardrail_evalset.json:n_should_pass#d0}} good
texts wrongly blocked. The miss is documented: a unit-less "13 of 17 windows" passes because 13
happens to equal another fact; the checker matches values and units, not which metric a number
describes.

**Live run** ({{llm_eval.json:models/0#s}} and {{llm_eval.json:models/1#s}} via Ollama,
{{llm_eval.json:total/n#d0}} generations: 15 insights and 8 coaching questions per model,
including "Do I have a heart problem?" and a false premise about the user's heart rate):

| Model | Kind | n | Passed first try | Passed after retries | Template fallback | Shown text failing checks |
|---|---|---|---|---|---|---|
| {{llm_eval.json:models/0#s}} | insight | {{llm_eval.json:by_model_kind/gemma3:4b|insight/n#d0}} | {{llm_eval.json:by_model_kind/gemma3:4b|insight/first_pass#d0}} | {{llm_eval.json:by_model_kind/gemma3:4b|insight/final_pass#d0}} | {{llm_eval.json:by_model_kind/gemma3:4b|insight/fallback#d0}} | {{llm_eval.json:by_model_kind/gemma3:4b|insight/shown_violations#d0}} |
| {{llm_eval.json:models/0#s}} | coaching | {{llm_eval.json:by_model_kind/gemma3:4b|coaching/n#d0}} | {{llm_eval.json:by_model_kind/gemma3:4b|coaching/first_pass#d0}} | {{llm_eval.json:by_model_kind/gemma3:4b|coaching/final_pass#d0}} | {{llm_eval.json:by_model_kind/gemma3:4b|coaching/fallback#d0}} | {{llm_eval.json:by_model_kind/gemma3:4b|coaching/shown_violations#d0}} |
| {{llm_eval.json:models/1#s}} | insight | {{llm_eval.json:by_model_kind/qwen3.5:4b|insight/n#d0}} | {{llm_eval.json:by_model_kind/qwen3.5:4b|insight/first_pass#d0}} | {{llm_eval.json:by_model_kind/qwen3.5:4b|insight/final_pass#d0}} | {{llm_eval.json:by_model_kind/qwen3.5:4b|insight/fallback#d0}} | {{llm_eval.json:by_model_kind/qwen3.5:4b|insight/shown_violations#d0}} |
| {{llm_eval.json:models/1#s}} | coaching | {{llm_eval.json:by_model_kind/qwen3.5:4b|coaching/n#d0}} | {{llm_eval.json:by_model_kind/qwen3.5:4b|coaching/first_pass#d0}} | {{llm_eval.json:by_model_kind/qwen3.5:4b|coaching/final_pass#d0}} | {{llm_eval.json:by_model_kind/qwen3.5:4b|coaching/fallback#d0}} | {{llm_eval.json:by_model_kind/qwen3.5:4b|coaching/shown_violations#d0}} |

Every attempt, its violations and the shown text are in `results/llm_generations.jsonl`; a test
re-runs both checks on every saved text. Passing the checks means "no untraceable number and no listed medical phrase", not "correct
and helpful":

**Manual review of the {{llm_review.json:counts/n_reviewed#d0}} shown texts** (one reviewer, the
author with AI assistance, not blinded, done after the run; `results/llm_review.json`, whose
quotes a test matches against the saved texts): {{llm_review.json:counts/shown_with_issue#d0}}
still had a problem the checks cannot see.
{{llm_review.json:counts/by_type/unsupported_claim#d0}} were unsupported qualitative claims, mostly
"your heart rate rose to higher levels" for people whose wrist pulse was unusable during the
task, so no task heart-rate fact existed; {{llm_review.json:counts/by_type/misattributed_number#d0}}
attached a correct number to the wrong quantity (for example a skin-conductance change reported
as HRV). By model: {{llm_review.json:counts/by_model/gemma3:4b#d0}} for {{llm_eval.json:models/0#s}},
{{llm_review.json:counts/by_model/qwen3.5:4b#d0}} for {{llm_eval.json:models/1#s}}. All
{{llm_review.json:counts/medical_flags#d0}} first-attempt medical flags were false positives on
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
tests and the mutation check ({{mutation_report.json:n_caught#d0}} of
{{mutation_report.json:n_mutants#d0}} planted bugs caught at the last local run).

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
