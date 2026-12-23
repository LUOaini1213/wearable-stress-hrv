"""Committed result summaries must be reproducible from the committed per-window files, using
computations written independently of the wsh package where practical."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from wsh import config as C
from wsh.insights.guardrails import Fact, check_all

R = C.RESULTS
WIN = pd.read_csv(R / "windows.csv")
AGR = json.loads((R / "agreement.json").read_text())
CLS = json.loads((R / "classification.json").read_text())


def _bins(frac):
    return np.select([frac <= 0.0, frac <= 0.10, frac <= 0.30, frac <= 1.0],
                     ["still", "low", "moderate", "high"], "na")


def test_window_table_shape():
    assert WIN["subject"].nunique() == 15
    assert set(WIN["subject"]) == set(C.SUBJECTS)
    assert AGR["n_windows"] == len(WIN)


@pytest.mark.parametrize("metric", ["hr", "rmssd", "sdnn", "pnn50", "lnlfhf"])
def test_agreement_overall_recomputed(metric):
    d = (WIN[f"ppg_{metric}"] - WIN[f"ecg_{metric}"]).dropna().to_numpy()
    a = AGR["all"]["overall"][metric]
    assert a["n"] == len(d)
    assert a["bias"] == pytest.approx(d.mean(), abs=1e-9)
    assert a["mae"] == pytest.approx(np.abs(d).mean(), abs=1e-9)
    assert a["loa_high"] == pytest.approx(d.mean() + 1.96 * d.std(ddof=1), abs=1e-9)


def test_heldout_excludes_dev_subjects():
    w = WIN[~WIN["subject"].isin(["S2", "S3"])]
    d = (w["ppg_hr"] - w["ecg_hr"]).dropna()
    assert AGR["heldout"]["overall"]["hr"]["mae"] == pytest.approx(d.abs().mean(), abs=1e-9)
    assert AGR["heldout"]["overall"]["hr"]["n_subjects"] == 13


@pytest.mark.parametrize("metric", ["hr", "rmssd"])
def test_agreement_by_motion_recomputed(metric):
    b = _bins(WIN["motion_frac"].to_numpy())
    for name in ("still", "low", "moderate", "high"):
        w = WIN[b == name]
        ref = w[f"ecg_{metric}"].notna()
        both = ref & w[f"ppg_{metric}"].notna()
        e = AGR["all"]["by_motion"][metric][name]
        assert e["ppg_valid_rate"] == pytest.approx(both.sum() / ref.sum(), abs=1e-12)
        err = (w.loc[both, f"ppg_{metric}"] - w.loc[both, f"ecg_{metric}"]).abs().mean()
        assert e["mae"] == pytest.approx(err, abs=1e-9)


def test_quality_gates_recomputed():
    both = WIN["ppg_hr"].notna() & WIN["ecg_hr"].notna()
    err = (WIN["ppg_hr"] - WIN["ecg_hr"]).abs()
    for g in AGR["gates"]:
        keep = both & (WIN["motion_frac"] <= g["max_motion_frac"])
        assert g["n_gated"] == keep.sum()
        assert g["mae_gated"] == pytest.approx(err[keep].mean(), abs=1e-9)


PRED = pd.read_csv(R / "predictions.csv")
KEYS = [k for k in CLS if not k.startswith("_")]


def test_all_settings_present():
    assert len(KEYS) == 2 * 5 * 2 * 4
    assert set(PRED["key"]) == set(KEYS)


@pytest.mark.parametrize("key", KEYS)
def test_classification_metrics_recomputed(key):
    p = PRED[PRED["key"] == key]
    s = CLS[key]
    assert s["n_subjects"] == p["subject"].nunique() == 15
    assert s["macro_f1"] == pytest.approx(f1_score(p["y"], p["pred"], average="macro"), abs=1e-9)
    assert s["balanced_acc"] == pytest.approx(balanced_accuracy_score(p["y"], p["pred"]), abs=1e-9)
    ncls = 2 if key.startswith("binary") else 3
    labels = list(range(ncls))
    per = {g: f1_score(d["y"], d["pred"], average="macro", labels=labels, zero_division=0)
           for g, d in p.groupby("subject")}
    assert s["subject_f1_mean"] == pytest.approx(np.mean(list(per.values())), abs=1e-9)
    assert s["subject_f1_min"] == pytest.approx(min(per.values()), abs=1e-9)
    if ncls == 2:
        assert s["auroc"] == pytest.approx(roc_auc_score(p["y"], p["p1"]), abs=1e-4)
        assert s["brier"] == pytest.approx(np.mean((p["p1"] - p["y"]) ** 2), abs=1e-4)
    # each subject appears only in its own test fold, once per window
    assert not p.duplicated(["subject", "t_start"]).any()


def test_signal_loss_rule_recomputed():
    w = WIN[WIN["label"].isin([1, 2]) & ~WIN["overlaps_calib"]]
    y, lost = (w["label"] == 2).astype(int), w["ppg_hr"].isna().astype(int)
    s = CLS["_signal_loss"]
    assert s["rule"]["macro_f1"] == pytest.approx(f1_score(y, lost, average="macro"), abs=1e-9)
    assert s["rule"]["balanced_acc"] == pytest.approx(balanced_accuracy_score(y, lost), abs=1e-9)
    assert s["lost_share"]["stress"] == pytest.approx(lost[y == 1].mean(), abs=1e-12)
    assert s["lost_share"]["baseline"] == pytest.approx(lost[y == 0].mean(), abs=1e-12)
    # the README says that every interval of model minus rule includes zero
    for k, g in s["gain_over_rule"].items():
        assert g["diff"] == pytest.approx(
            CLS[f"binary|wrist_all|{k}"]["macro_f1"] - s["rule"]["macro_f1"], abs=1e-9)
        assert g["ci_low"] < 0 < g["ci_high"], k
    m = s["gain_personal_over_population"]
    assert m["gbm"]["ci_low"] > 0
    assert m["logreg"]["ci_low"] < 0


def test_clock_rule_recomputed():
    w = WIN[WIN["label"].isin([1, 2]) & ~WIN["overlaps_calib"]]
    y, pred = (w["label"] == 2).astype(int), pd.Series(0, index=w.index)
    for s in w["subject"].unique():
        tr = w["subject"] != s
        cand = sorted(w.loc[tr, "t_start"].unique())
        score = [(w.loc[tr & (y == 1), "t_start"] > c).mean()
                 + (w.loc[tr & (y == 0), "t_start"] <= c).mean() for c in cand]
        pred[~tr] = (w.loc[~tr, "t_start"] > cand[int(np.argmax(np.round(score, 9)))]).astype(int)
    f1 = f1_score(y, pred, average="macro")
    assert CLS["_clock_rule"]["macro_f1"] == pytest.approx(f1, abs=1e-9)
    # the README says that the clock scores higher than every sensor model
    assert f1 > max(CLS[k]["macro_f1"] for k in KEYS if k.startswith("binary"))


def test_class_counts():
    for task, labs in (("binary", [1, 2]), ("three_class", [1, 2, 3])):
        n = WIN[WIN["label"].isin(labs) & ~WIN["overlaps_calib"]].shape[0]
        assert CLS["_counts"][task]["n_windows"] == n


def test_ppg_config_matches_selection():
    sel = json.loads((R / "ppg_config_selection.json").read_text())["selected"]
    assert tuple(sel["band"]) == tuple(C.PPG_BAND)
    assert sel["fiducial"] == C.PPG_FIDUCIAL
    assert sel["refine"] == C.PPG_REFINE


LLM = R / "llm_generations.jsonl"


@pytest.mark.skipif(not LLM.exists(), reason="LLM evaluation not run")
def test_llm_summary_recomputed_and_guardrails_deterministic():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rle", C.REPO / "scripts" / "run_llm_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    recs = [json.loads(line) for line in LLM.read_text(encoding="utf-8").splitlines()]
    saved = json.loads((R / "llm_eval.json").read_text())
    again = mod.summarise(recs)
    assert again["total"] == saved["total"]
    assert again["by_model_kind"] == saved["by_model_kind"]
    for r in recs:
        facts = [Fact(**f) for f in r["facts"]]
        for a in r["attempts"]:
            assert check_all(a["text"], facts) == a["violations"]
        shown = r["shown"].replace(mod.generate_checked.__globals__["DISCLAIMER"], "").strip()
        assert check_all(shown, facts) == []
