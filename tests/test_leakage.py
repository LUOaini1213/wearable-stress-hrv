"""No information from the held-out subject may reach the model fitted for its fold."""
import numpy as np
import pandas as pd
import pytest

from wsh import config as C
from wsh.classify import (fit_fold, loso_splits, personalize, pick_single_feature, run_loso,
                          task_frame)
from wsh.features import FEATURE_GROUPS

FEATS = FEATURE_GROUPS["wrist_all"]


def test_loso_folds_are_disjoint_and_complete(synth_windows):
    df = task_frame(synth_windows, "three_class")
    groups = df["subject"].to_numpy()
    seen = []
    for s, tr, te in loso_splits(groups):
        assert set(groups[te]) == {s}
        assert s not in set(groups[tr])
        assert len(np.intersect1d(tr, te)) == 0
        assert len(tr) + len(te) == len(df)
        seen.extend(te)
    assert sorted(seen) == list(range(len(df)))


@pytest.mark.parametrize("model", ["single_feature", "logreg", "gbm"])
def test_fold_model_ignores_held_out_subject(synth_windows, model):
    """Scrambling the held-out subject's features and labels must not change the fold's model."""
    df = task_frame(synth_windows, "binary")
    held = df["subject"].unique()[0]
    clf_a, cols_a = fit_fold(df, FEATS, model, "binary", held)
    df2 = df.copy()
    m = df2["subject"] == held
    rng = np.random.default_rng(0)
    df2.loc[m, FEATS] = rng.normal(1e3, 1e3, size=(m.sum(), len(FEATS)))
    df2.loc[m, "y"] = 1 - df2.loc[m, "y"]
    clf_b, cols_b = fit_fold(df2, FEATS, model, "binary", held)
    assert cols_a == cols_b
    probe = df.loc[~m, cols_a].head(40)
    np.testing.assert_allclose(clf_a.predict_proba(probe), clf_b.predict_proba(probe))


def test_single_feature_choice_uses_training_rows_only():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    X = pd.DataFrame({"good": y + rng.normal(0, 0.1, 100), "noise": rng.normal(0, 1, 100)})
    assert pick_single_feature(X, y) == "good"
    X2 = pd.DataFrame({"weak": y + rng.normal(0, 2.0, 100), "neg": -y + rng.normal(0, 0.1, 100)})
    assert pick_single_feature(X2, y) == "neg"     # direction must not matter
    perm = rng.permutation(100)                     # labels in no particular order
    good = (y + rng.normal(0, 0.1, 100))[perm]
    X3 = pd.DataFrame({"good": good, "shuffled": good[::-1]})   # same values, rows misaligned
    assert pick_single_feature(X3, y[perm]) == "good"


def test_personalisation_uses_only_calibration_windows(synth_windows):
    df = synth_windows.copy()
    s = df["subject"].iloc[0]
    p1 = personalize(df, FEATS)
    df2 = df.copy()
    mask = (df2["subject"] == s) & ~df2["calib"]
    df2.loc[mask, "ppg_hr"] += 50.0           # change every non-calibration window
    p2 = personalize(df2, FEATS)
    cal = df[(df["subject"] == s) & df["calib"]]["ppg_hr"].mean()
    # offsets unchanged -> personalised values move exactly by the injected +50
    np.testing.assert_allclose(p2.loc[mask, "ppg_hr"] - p1.loc[mask, "ppg_hr"], 50.0)
    np.testing.assert_allclose(p1.loc[mask, "ppg_hr"], df.loc[mask, "ppg_hr"] - cal)


def test_evaluation_excludes_calibration_overlap(synth_windows):
    for task in ("binary", "three_class"):
        df = task_frame(synth_windows, task)
        assert not df["overlaps_calib"].any()
        assert not df["calib"].any()


def test_calibration_windows_are_inside_first_minutes_of_baseline(synth_windows):
    for s, g in synth_windows.groupby("subject"):
        base_start = g[g["label"] == 1]["t_start"].min()
        cal = g[g["calib"]]
        assert len(cal) > 0
        assert (cal["label"] == 1).all()
        assert (cal["t_start"] + C.WIN_S <= base_start + C.CALIB_S + 1e-9).all()


def test_windows_never_straddle_conditions(synth_windows):
    # synthetic protocol: conditions start at 60, 600, 960, ... ; a labelled window must lie
    # entirely inside one condition
    edges = np.cumsum([0, 60, 480, 60, 360, 60, 240, 60])
    lab = synth_windows[synth_windows["label"] >= 0]
    for t0 in lab["t_start"]:
        k = np.searchsorted(edges, t0, side="right") - 1
        assert t0 + C.WIN_S <= edges[k + 1] + 1e-9


def test_loso_scores_below_leaky_random_kfold_on_subject_fingerprint():
    """Each subject has a constant label and a fingerprint feature; ordered by fingerprint the
    labels alternate. Window-level k-fold memorises the fingerprint (near-perfect), LOSO cannot:
    a held-out fingerprint falls between two neighbours of the opposite label."""
    from sklearn.metrics import f1_score
    from wsh.classify import random_kfold
    rng = np.random.default_rng(0)
    rows = []
    for i in range(10):
        y = i % 2
        for _ in range(30):
            rows.append({"subject": f"S{i}", "y": y, "label": 1 + y, "overlaps_calib": False,
                         "calib": False, "t_start": 0.0, "f_id": i + rng.normal(0, 0.05)})
    df = pd.DataFrame(rows)
    kf = random_kfold(df, ["f_id"], "gbm", "binary")
    lo = run_loso(df, ["f_id"], "gbm", "binary")
    assert f1_score(kf["y"], kf["pred"], average="macro") > 0.95
    assert f1_score(lo["y"], lo["pred"], average="macro") < 0.3


def test_personalised_task_frame_pipeline(synth_windows):
    """Personalise on the full table, then drop calibration windows (the run_all order)."""
    d = task_frame(personalize(synth_windows, FEATS), "binary")
    assert len(d) == len(task_frame(synth_windows, "binary"))
    base = d[d["y"] == 0]["ppg_hr"].mean()
    assert abs(base) < 5.0          # baseline HR expressed relative to the personal baseline
