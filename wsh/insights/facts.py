"""Turn per-window measurements and model outputs into a small list of verified facts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C
from .guardrails import Fact

DESCRIPTIONS = {
    "baseline_hr": "average heart rate while sitting calmly (baseline)",
    "task_hr": "average heart rate during the stress task",
    "hr_change": "change in average heart rate from baseline to the task",
    "baseline_rmssd": "heart-rate variability (RMSSD) at baseline",
    "task_rmssd": "heart-rate variability (RMSSD) during the task",
    "rmssd_change": "change in RMSSD from baseline to the task",
    "eda_change": "change in skin conductance level (microsiemens) from baseline to the task",
    "task_minutes": "length of the stress task",
    "window_minutes": "length of one analysis window",
    "task_windows": "number of analysis windows during the task",
    "task_flagged": "task windows the model flagged as high stress",
    "calm_windows": "number of analysis windows during calm baseline",
    "calm_flagged": "calm windows the model flagged as high stress",
    "pulse_quality_pct": "share of windows with a usable wrist pulse signal",
}


def subject_facts(win: pd.DataFrame, pred: pd.DataFrame, threshold: float = 0.5) -> list[Fact]:
    """`win`: the subject's window table; `pred`: LOSO binary predictions for the subject
    (columns t_start, y, p1). Baseline = evaluation windows of the baseline condition."""
    w = win[~win["overlaps_calib"]]
    base, task = w[w["label"] == 1], w[w["label"] == 2]
    bh, th = base["ppg_hr"].mean(), task["ppg_hr"].mean()
    br, tr = base["ppg_rmssd"].mean(), task["ppg_rmssd"].mean()
    be, te = base["eda_tonic_mean"].mean(), task["eda_tonic_mean"].mean()
    p_task = pred[pred["y"] == 1]["p1"].to_numpy()
    p_calm = pred[pred["y"] == 0]["p1"].to_numpy()
    def r(x):
        return float(round(x)) if np.isfinite(x) else np.nan

    facts = [
        Fact("baseline_hr", r(bh), "bpm"),
        Fact("task_hr", r(th), "bpm"),
        Fact("hr_change", r(th) - r(bh), "bpm", signed=True),
        Fact("baseline_rmssd", r(br), "ms"),
        Fact("task_rmssd", r(tr), "ms"),
        Fact("rmssd_change", r(tr) - r(br), "ms", signed=True),
        Fact("eda_change", round(te - be, 2) if np.isfinite(te - be) else np.nan, "uS",
             decimals=2, signed=True),
        Fact("window_minutes", C.WIN_S / 60, "min"),
        Fact("task_windows", int(len(p_task)), "count"),
        Fact("task_flagged", int(np.sum(p_task >= threshold)), "count"),
        Fact("calm_windows", int(len(p_calm)), "count"),
        Fact("calm_flagged", int(np.sum(p_calm >= threshold)), "count"),
        Fact("pulse_quality_pct", r(100 * win["ppg_hr"].notna().mean()), "%"),
    ]
    return [f for f in facts if np.isfinite(f.value)]


def task_minutes(label_700hz_count_stress: int) -> Fact:
    return Fact("task_minutes", round(label_700hz_count_stress / C.FS_CHEST / 60), "min")


def facts_block(facts: list[Fact]) -> str:
    lines = []
    for f in facts:
        unit = "" if f.unit in ("count", "ratio") else f" {f.unit}"
        val = f"{f.value:+.{f.decimals}f}" if f.signed else f.text
        lines.append(f"- {f.key}: {val}{unit}  ({DESCRIPTIONS.get(f.key, f.key)})")
    return "\n".join(lines)
