"""Sliding-window feature table: wrist-device features plus the chest-ECG reference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .hrv import hrv_metrics
from .loader import Recording
from .signals import (detect_ecg_peaks, detect_ppg_peaks, eda_features, motion_features,
                      temp_features)

WRIST_FEATURES = [
    "ppg_hr", "ppg_rmssd", "ppg_sdnn", "ppg_pnn50", "ppg_lnlfhf", "ppg_coverage",
    "acc_sd_mean", "motion_frac",
    "eda_tonic_mean", "eda_tonic_slope", "eda_scr_rate", "eda_scr_amp", "eda_phasic_auc",
    "temp_mean", "temp_slope",
]
FEATURE_GROUPS = {
    "ppg": [f for f in WRIST_FEATURES if f.startswith("ppg_")],
    "eda": [f for f in WRIST_FEATURES if f.startswith("eda_")],
    "wrist_all": WRIST_FEATURES,
    # ablation: drop signal-quality / motion features, which can separate the protocol
    # conditions through posture and talking rather than physiology
    "physio_only": [f for f in WRIST_FEATURES if f not in ("ppg_coverage", "acc_sd_mean",
                                                            "motion_frac")],
    # no pulse or motion input at all: the "physio_only" pulse features are NaN whenever the
    # coverage rule fails, so they still tell a model that the pulse signal was lost
    "eda_temp": [f for f in WRIST_FEATURES if f.startswith(("eda_", "temp_"))],
}
REF_KEYS = ["ecg_hr", "ecg_rmssd", "ecg_sdnn", "ecg_pnn50", "ecg_lnlfhf", "ecg_coverage"]


def _segment_starts(label: np.ndarray) -> np.ndarray:
    """For each sample, index of the first sample of its contiguous same-label run."""
    change = np.r_[True, label[1:] != label[:-1]]
    idx = np.where(change, np.arange(len(label)), 0)
    return np.maximum.accumulate(idx)


def window_table(rec: Recording, win_s: float = C.WIN_S, step_s: float = C.STEP_S) -> pd.DataFrame:
    dur = min(len(rec.label) / C.FS_CHEST, len(rec.bvp) / C.FS_BVP, len(rec.acc) / C.FS_ACC,
              len(rec.eda) / C.FS_EDA)
    seg0 = _segment_starts(rec.label)
    first_base = np.where(rec.label == 1)[0]
    base_start = first_base[0] / C.FS_CHEST if len(first_base) else np.nan
    rows = []
    t0 = 0.0
    while t0 + win_s <= dur + 1e-9:
        t1 = t0 + win_s
        a, b = int(round(t0 * C.FS_CHEST)), int(round(t1 * C.FS_CHEST))
        lab = rec.label[a:b]
        pure = np.all(lab == lab[0])
        label = int(lab[0]) if pure else -1
        row = {"subject": rec.subject, "t_start": t0, "label": label,
               "seg_start": seg0[a] / C.FS_CHEST if pure else np.nan}
        # wrist PPG
        bvp = rec.bvp[int(round(t0 * C.FS_BVP)):int(round(t1 * C.FS_BVP))]
        pk = detect_ppg_peaks(bvp, C.FS_BVP)
        m = hrv_metrics(pk / C.FS_BVP, win_s)
        for k in ["hr", "rmssd", "sdnn", "pnn50", "lnlfhf", "coverage"]:
            row[f"ppg_{k}"] = m[k]
        # chest ECG reference
        ecg = rec.ecg[a:b]
        rk = detect_ecg_peaks(ecg, C.FS_CHEST)
        r = hrv_metrics(rk / C.FS_CHEST, win_s)
        for k in ["hr", "rmssd", "sdnn", "pnn50", "lnlfhf", "coverage"]:
            row[f"ecg_{k}"] = r[k]
        row.update(motion_features(rec.acc[int(round(t0 * C.FS_ACC)):int(round(t1 * C.FS_ACC))]))
        row.update(eda_features(rec.eda[int(round(t0 * C.FS_EDA)):int(round(t1 * C.FS_EDA))]))
        row.update(temp_features(rec.temp[int(round(t0 * C.FS_TEMP)):int(round(t1 * C.FS_TEMP))]))
        rows.append(row)
        t0 += step_s
    df = pd.DataFrame(rows)
    # personal calibration windows: fully inside the first CALIB_S of the baseline condition
    df["calib"] = (df["label"] == 1) & (df["t_start"] + win_s <= base_start + C.CALIB_S + 1e-9)
    # evaluation windows must not overlap the calibration period at all
    df["overlaps_calib"] = (df["label"] == 1) & (df["t_start"] < base_start + C.CALIB_S)
    return df
