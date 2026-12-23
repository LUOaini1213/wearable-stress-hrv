"""Stress detection with leave-one-subject-out (LOSO) cross-validation.

Hyper-parameters are fixed a priori (no tuning), so there is no inner loop to leak through.
Every fitted object (imputer, scaler, single-feature choice, model) sees training subjects only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

TASKS = {"binary": {1: 0, 2: 1}, "three_class": {1: 0, 2: 1, 3: 2}}
MODELS = ["majority", "single_feature", "logreg", "gbm"]


def task_frame(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Labelled windows of the task, minus any window that overlaps the calibration period."""
    m = TASKS[task]
    out = df[df["label"].isin(m.keys()) & ~df["overlaps_calib"]].copy()
    out["y"] = out["label"].map(m).astype(int)
    return out.reset_index(drop=True)


def personalize(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Subtract each subject's mean over his/her own calibration windows (first 5 min of the
    baseline sitting period). Uses no label from the evaluated windows."""
    out = df.copy()
    for s, g in df.groupby("subject"):
        cal = g[g["calib"]]
        if len(cal) == 0:
            raise ValueError(f"subject {s} has no calibration windows")
        out.loc[g.index, feats] = g[feats] - cal[feats].mean()
    return out


def loso_splits(groups: np.ndarray):
    for s in np.unique(groups):
        te = groups == s
        yield s, np.where(~te)[0], np.where(te)[0]


def _pipe(clf):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)


def pick_single_feature(X: pd.DataFrame, y: np.ndarray) -> str:
    """Feature with the highest training-set class separation (binary: |AUC-0.5|; multiclass:
    mean one-vs-rest |AUC-0.5|). Training data only."""
    best, best_score = None, -1.0
    for c in X.columns:
        x = X[c].to_numpy()
        ok = np.isfinite(x)
        if ok.sum() < 10:
            continue
        scores = []
        for k in np.unique(y):
            yk = (y[ok] == k).astype(int)
            if 0 < yk.sum() < len(yk):
                scores.append(abs(roc_auc_score(yk, x[ok]) - 0.5))
            if len(np.unique(y)) == 2:
                break
        s = float(np.mean(scores)) if scores else -1.0
        if s > best_score:
            best, best_score = c, s
    return best


def make_model(name: str, n_classes: int):
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name in ("logreg", "single_feature"):
        return _pipe(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    if name == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                              class_weight="balanced", random_state=C.SEED)
    raise ValueError(name)


def fit_fold(df: pd.DataFrame, feats: list[str], model: str, task: str, test_subject: str):
    """Fit on every subject except `test_subject`. Returns (fitted model, feature columns)."""
    tr = df["subject"].to_numpy() != test_subject
    Xtr, ytr = df.loc[tr, feats], df.loc[tr, "y"].to_numpy()
    cols = [pick_single_feature(Xtr, ytr)] if model == "single_feature" else list(feats)
    clf = make_model(model, len(TASKS[task]))
    clf.fit(Xtr[cols], ytr)
    return clf, cols


def run_loso(df: pd.DataFrame, feats: list[str], model: str, task: str) -> pd.DataFrame:
    """Return one row per test window with the predicted class probabilities."""
    y = df["y"].to_numpy()
    groups = df["subject"].to_numpy()
    n_classes = len(TASKS[task])
    rows = []
    for s, tr, te in loso_splits(groups):
        assert s not in set(groups[tr])
        clf, cols = fit_fold(df, feats, model, task, s)
        p = np.zeros((len(te), n_classes))
        p[:, clf.classes_] = clf.predict_proba(df.iloc[te][cols])
        for i, idx in enumerate(te):
            r = {"subject": s, "t_start": df.at[idx, "t_start"], "y": int(y[idx]),
                 "feature": cols[0] if model == "single_feature" else "",
                 "pred": int(np.argmax(p[i]))}
            for k in range(n_classes):
                r[f"p{k}"] = float(p[i, k])
            rows.append(r)
    return pd.DataFrame(rows)


def random_kfold(df: pd.DataFrame, feats: list[str], model: str, task: str, k: int = 5) -> pd.DataFrame:
    """Window-level shuffled k-fold, the leaky protocol (same subject, overlapping windows on
    both sides). Only used to show how much it inflates scores."""
    y = df["y"].to_numpy()
    n_classes = len(TASKS[task])
    pred = np.zeros(len(df), int)
    for tr, te in KFold(k, shuffle=True, random_state=C.SEED).split(df):
        clf = make_model(model, n_classes)
        clf.fit(df.iloc[tr][feats], y[tr])
        pred[te] = clf.predict(df.iloc[te][feats])
    return pd.DataFrame({"subject": df["subject"], "y": y, "pred": pred})


def signal_loss_rule(d: pd.DataFrame) -> pd.DataFrame:
    """Trivial binary baseline with nothing fitted and no physiology: call a window stress when
    the wrist gave no valid heart rate."""
    lost = d["ppg_hr"].isna().to_numpy().astype(int)
    return pd.DataFrame({"subject": d["subject"], "t_start": d["t_start"], "y": d["y"],
                         "pred": lost, "p0": 1.0 - lost, "p1": lost.astype(float)})


def clock_rule(d: pd.DataFrame) -> pd.DataFrame:
    """Trivial binary baseline that sees no sensor: call a window stress when it starts later
    than a fixed time into the recording. The threshold comes from the other subjects (LOSO).
    The baseline is always recorded first, so this shows how far time alone separates the labels."""
    t, y, g = (d[c].to_numpy() for c in ("t_start", "y", "subject"))
    pred = np.zeros(len(d), int)
    for _, tr, te in loso_splits(g):
        cand = np.unique(t[tr])
        acc = [balanced_accuracy_score(y[tr], (t[tr] > c).astype(int)) for c in cand]
        pred[te] = t[te] > cand[int(np.argmax(acc))]
    return pd.DataFrame({"subject": d["subject"], "t_start": d["t_start"], "y": d["y"],
                         "pred": pred, "p0": 1.0 - pred, "p1": pred.astype(float)})


def f1_gain_ci(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 5000) -> dict:
    """Pooled binary macro-F1 of `a` minus `b` with a 95 % percentile bootstrap interval that
    resamples subjects (windows of one subject are not independent)."""
    subs = sorted(a["subject"].unique())

    def counts(p):  # per subject: tp, fp, fn, tn
        y, h, s = p["y"].to_numpy(), p["pred"].to_numpy(), p["subject"].to_numpy()
        return np.array([[np.sum((s == u) & (y == i) & (h == j))
                          for i, j in ((1, 1), (0, 1), (1, 0), (0, 0))] for u in subs], float)

    def macro(c):
        tp, fp, fn, tn = np.moveaxis(c, -1, 0)
        return tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)

    ca, cb = counts(a), counts(b)
    idx = np.random.default_rng(C.SEED).integers(0, len(subs), (n_boot, len(subs)))
    lo, hi = np.percentile(macro(ca[idx].sum(axis=1)) - macro(cb[idx].sum(axis=1)), [2.5, 97.5])
    return {"diff": float(macro(ca.sum(axis=0)) - macro(cb.sum(axis=0))),
            "ci_low": float(lo), "ci_high": float(hi)}


# ----------------------------------------------------------------------------------- metrics
def ece(prob_pos_or_top: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    p = np.asarray(prob_pos_or_top, float)
    c = np.asarray(correct, float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(c[m].mean() - p[m].mean())
    return float(e)


def reliability(p: np.ndarray, outcome: np.ndarray, n_bins: int = 10) -> list[dict]:
    bins = np.clip((np.asarray(p) * n_bins).astype(int), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out.append({"bin": b, "n": int(m.sum()), "mean_p": float(np.mean(p[m])),
                        "frac": float(np.mean(outcome[m]))})
    return out


def summarize(pred: pd.DataFrame, task: str) -> dict:
    n_classes = len(TASKS[task])
    P = pred[[f"p{k}" for k in range(n_classes)]].to_numpy()
    y = pred["y"].to_numpy()
    yhat = pred["pred"].to_numpy()
    res = {"n_windows": int(len(pred)), "n_subjects": int(pred["subject"].nunique()),
           "macro_f1": float(f1_score(y, yhat, average="macro")),
           "balanced_acc": float(balanced_accuracy_score(y, yhat))}
    per = {}
    for s, g in pred.groupby("subject"):
        gy, gp = g["y"].to_numpy(), g["pred"].to_numpy()
        e = {"n": int(len(g)),
             "macro_f1": float(f1_score(gy, gp, average="macro", labels=list(range(n_classes)),
                                        zero_division=0)),
             "balanced_acc": float(balanced_accuracy_score(gy, gp))}
        if task == "binary" and len(np.unique(gy)) == 2:
            e["auroc"] = float(roc_auc_score(gy, g["p1"]))
        per[s] = e
    res["per_subject"] = per
    f1s = np.array([v["macro_f1"] for v in per.values()])
    res["subject_f1_mean"] = float(f1s.mean())
    res["subject_f1_sd"] = float(f1s.std(ddof=1))
    res["subject_f1_min"] = float(f1s.min())
    res["subject_f1_min_id"] = min(per, key=lambda s: per[s]["macro_f1"])
    if task == "binary":
        res["auroc"] = float(roc_auc_score(y, P[:, 1]))
        res["brier"] = float(np.mean((P[:, 1] - y) ** 2))
        res["ece"] = ece(P[:, 1], y)
        res["reliability"] = reliability(P[:, 1], y)
    else:
        top = P.max(axis=1)
        res["ece"] = ece(top, (yhat == y).astype(float))
        onehot = np.eye(n_classes)[y]
        res["brier"] = float(np.mean(((P - onehot) ** 2).sum(axis=1)))
    return res
