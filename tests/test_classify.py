import numpy as np
import pandas as pd
import pytest

from wsh.classify import (clock_rule, ece, f1_gain_ci, reliability, run_loso, signal_loss_rule, summarize,
                          task_frame)
from wsh.features import FEATURE_GROUPS


def test_ece_perfectly_calibrated_is_zero():
    p = np.r_[np.full(100, 0.25), np.full(100, 0.75)]
    y = np.r_[np.r_[np.ones(25), np.zeros(75)], np.r_[np.ones(75), np.zeros(25)]]
    assert ece(p, y) == pytest.approx(0.0, abs=1e-12)


def test_ece_overconfident():
    p = np.full(100, 0.95)
    y = np.r_[np.ones(60), np.zeros(40)]
    assert ece(p, y) == pytest.approx(0.35)
    # errors in opposite directions in two bins must not cancel
    p2 = np.r_[np.full(50, 0.15), np.full(50, 0.85)]
    y2 = np.r_[np.r_[np.ones(25), np.zeros(25)], np.r_[np.ones(25), np.zeros(25)]]
    assert ece(p2, y2) == pytest.approx(0.35)


def test_reliability_bins():
    r = reliability(np.array([0.05, 0.06, 0.95]), np.array([0, 1, 1]))
    assert [b["n"] for b in r] == [2, 1]
    assert r[0]["frac"] == 0.5


def test_task_frame_labels():
    df = pd.DataFrame({"label": [0, 1, 2, 3, 4, -1, 1], "overlaps_calib": [False] * 6 + [True],
                       "calib": [False] * 7})
    b = task_frame(df, "binary")
    t = task_frame(df, "three_class")
    assert list(b["y"]) == [0, 1]
    assert list(t["y"]) == [0, 1, 2]


def test_synthetic_stress_is_detectable_loso(synth_windows):
    df = task_frame(synth_windows, "binary")
    p = run_loso(df, FEATURE_GROUPS["wrist_all"], "logreg", "binary")
    s = summarize(p, "binary")
    assert s["n_subjects"] == 4
    assert s["macro_f1"] > 0.85
    assert s["auroc"] > 0.9


def test_majority_baseline_predicts_prior(synth_windows):
    df = task_frame(synth_windows, "three_class")
    p = run_loso(df, FEATURE_GROUPS["wrist_all"], "majority", "three_class")
    assert p["pred"].nunique() == 1
    np.testing.assert_allclose(p[["p0", "p1", "p2"]].sum(axis=1), 1.0)


def test_signal_loss_rule_and_gain_interval():
    d = pd.DataFrame({"subject": np.repeat(["A", "B", "C"], 4), "t_start": np.tile(range(4), 3),
                      "y": [0, 0, 1, 1] * 3, "ppg_hr": [70, 71, np.nan, np.nan] * 3})
    r = signal_loss_rule(d)
    assert summarize(r, "binary")["macro_f1"] == 1.0
    assert f1_gain_ci(r, r, 50) == {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    worse = r.copy()
    worse.loc[worse["subject"] == "A", "pred"] = 0         # only one subject differs
    g = f1_gain_ci(r, worse, 500)
    assert g["diff"] == pytest.approx(1 - (6 / 7 + 4 / 5) / 2)
    assert g["ci_low"] == 0.0 and g["ci_high"] > g["diff"]


def test_clock_rule_takes_its_threshold_from_the_other_subjects():
    d = pd.DataFrame({"subject": np.repeat(["A", "B", "C"], 4),
                      "t_start": [0, 1, 2, 3, 0, 1, 2, 3, 10, 11, 12, 13],
                      "y": [0, 0, 1, 1] * 3})
    p = clock_rule(d)
    # C starts late: a threshold learned on A and B calls all of C stress
    assert p.loc[p["subject"] == "C", "pred"].tolist() == [1, 1, 1, 1]
    assert p.loc[p["subject"] == "A", "pred"].tolist() == [0, 0, 1, 1]


def test_summarize_per_subject_metrics():
    pred = pd.DataFrame({"subject": ["A"] * 4 + ["B"] * 4, "y": [0, 0, 1, 1] * 2,
                         "pred": [0, 0, 1, 1, 0, 1, 1, 1],
                         "p0": [.9, .8, .2, .1, .6, .4, .3, .2]})
    pred["p1"] = 1 - pred["p0"]
    s = summarize(pred, "binary")
    assert s["per_subject"]["A"]["macro_f1"] == 1.0
    assert s["per_subject"]["B"]["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert s["subject_f1_min_id"] == "B"
