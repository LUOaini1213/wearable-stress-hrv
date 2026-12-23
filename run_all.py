"""End-to-end pipeline. Stages:

    python run_all.py --features    # raw WESAD -> results/windows.csv (needs the data, ~15 min)
    python run_all.py               # windows.csv -> agreement, classification, figures, README
    python scripts/run_llm_eval.py  # needs a local Ollama server; writes results/llm_*.json
    python run_all.py --readme-only # re-render README.md from results/
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small data; avoids thread oversubscription

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from wsh import config as C
from wsh.agreement import agreement_tables, motion_bin, quality_gate
from wsh.classify import (MODELS, TASKS, clock_rule, f1_gain_ci, personalize, random_kfold,
                          run_loso, signal_loss_rule, summarize, task_frame)
from wsh.features import FEATURE_GROUPS, window_table
from wsh.insights.evalset import run_evalset
from wsh.insights.guardrails import check_all

WINDOWS = C.RESULTS / "windows.csv"
PRED = C.RESULTS / "predictions.csv"


def dump(name: str, obj) -> None:
    (C.RESULTS / name).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def _one_subject(s: str):
    from wsh.loader import load_subject
    t = time.time()
    rec = load_subject(s)
    df = window_table(rec)
    meta = {f"{C.LABELS[k]}_s": float(np.sum(rec.label == k) / C.FS_CHEST) for k in (1, 2, 3)}
    meta["duration_s"] = rec.duration_s
    print(f"{s}: {len(df)} windows in {time.time() - t:.0f}s", flush=True)
    return s, df, meta


def stage_features(subjects: list[str], workers: int = 4) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_one_subject, subjects))
    frames = [df for _, df, _ in out]
    meta = {s: m for s, _, m in out}
    df = pd.concat(frames, ignore_index=True)
    df.round(5).to_csv(WINDOWS, index=False)
    dump("subjects.json", meta)
    return pd.read_csv(WINDOWS)


def stage_agreement(df: pd.DataFrame) -> dict:
    res = {"all": agreement_tables(df),
           "heldout": agreement_tables(df[~df["subject"].isin(C.DEV_SUBJECTS)]),
           "labelled_only": agreement_tables(df[df["label"].isin(C.STUDY_LABELS)]),
           "gates": [quality_gate(df, g) for g in (0.0, 0.10, 0.30)],
           "n_windows": int(len(df)), "n_subjects": int(df["subject"].nunique()),
           "ecg_hr_valid_rate": float(df["ecg_hr"].notna().mean()),
           "motion_bin_counts": motion_bin(df["motion_frac"]).value_counts().to_dict()}
    dump("agreement.json", res)
    return res


def stage_classification(df: pd.DataFrame) -> dict:
    preds, summ = [], {}
    for task in TASKS:
        for fs_name, feats in FEATURE_GROUPS.items():
            for pers in (False, True):
                # offsets come from the calibration windows of the full table; calibration
                # windows themselves are then dropped from evaluation by task_frame
                d = task_frame(personalize(df, feats) if pers else df, task)
                for model in MODELS:
                    key = f"{task}|{fs_name}|{'personal' if pers else 'population'}|{model}"
                    p = run_loso(d, feats, model, task)
                    summ[key] = summarize(p, task)
                    if model == "single_feature":
                        summ[key]["features_chosen"] = p.groupby("subject")["feature"].first().value_counts().to_dict()
                    p.insert(0, "key", key)
                    preds.append(p)
                    print(key, round(summ[key]["macro_f1"], 3), flush=True)
    allp = pd.concat(preds, ignore_index=True)
    allp.to_csv(PRED, index=False, float_format="%.10g")
    # is a model better than "pulse lost -> stress"?
    d = task_frame(df, "binary")
    rule = signal_loss_rule(d)
    by_key = dict(tuple(allp.groupby("key")))
    summ["_signal_loss"] = {
        "rule": summarize(rule, "binary"),
        "lost_share": {n: float(rule.loc[rule["y"] == k, "pred"].mean())
                       for n, k in (("baseline", 0), ("stress", 1))},
        "gain_over_rule": {f"{p}|{m}": f1_gain_ci(by_key[f"binary|wrist_all|{p}|{m}"], rule)
                           for p in ("population", "personal") for m in ("logreg", "gbm")},
        "gain_personal_over_population": {
            m: f1_gain_ci(by_key[f"binary|wrist_all|personal|{m}"],
                          by_key[f"binary|wrist_all|population|{m}"]) for m in ("logreg", "gbm")}}
    # the baseline always comes first: how far does the clock alone get?
    summ["_clock_rule"] = summarize(clock_rule(d), "binary")
    # leakage demonstration: window-level shuffled 5-fold vs LOSO, same model and features
    leak = {}
    for task in TASKS:
        base = task_frame(df, task)
        r = random_kfold(base, FEATURE_GROUPS["wrist_all"], "gbm", task)
        leak[task] = {"random_kfold_macro_f1": float(f1_score(r["y"], r["pred"], average="macro")),
                      "loso_macro_f1": summ[f"{task}|wrist_all|population|gbm"]["macro_f1"]}
    summ["_leakage_demo"] = leak
    summ["_counts"] = {task: {"n_windows": int(len(task_frame(df, task))),
                              "class_counts": task_frame(df, task)["y"].value_counts().sort_index().to_dict()}
                       for task in TASKS}
    dump("classification.json", summ)
    return summ


def stage_guardrails() -> dict:
    r = run_evalset(check_all)
    dump("guardrail_evalset.json", r)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--readme-only", action="store_true")
    ap.add_argument("--subjects", nargs="*", default=None)
    a = ap.parse_args()
    if not a.readme_only:
        if a.features or not WINDOWS.exists():
            df = stage_features(a.subjects or C.SUBJECTS)
        else:
            df = pd.read_csv(WINDOWS)
        stage_agreement(df)
        stage_classification(df)
        stage_guardrails()
        from wsh import figures
        figures.make_all(df)
    from wsh import report
    report.write_readme()


if __name__ == "__main__":
    main()
