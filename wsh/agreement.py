"""Agreement of wrist-PPG metrics with the chest-ECG reference (Bland-Altman, MAE)."""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = {  # name -> (ppg column, ecg column, unit)
    "hr": ("ppg_hr", "ecg_hr", "bpm"),
    "rmssd": ("ppg_rmssd", "ecg_rmssd", "ms"),
    "sdnn": ("ppg_sdnn", "ecg_sdnn", "ms"),
    "pnn50": ("ppg_pnn50", "ecg_pnn50", "%"),
    "lnlfhf": ("ppg_lnlfhf", "ecg_lnlfhf", "ln ratio"),
}
# Motion bins on the fraction of 1-s epochs flagged as moving (fixed before looking at results)
MOTION_BINS = [(-0.001, 0.0, "still"), (0.0, 0.10, "low"), (0.10, 0.30, "moderate"),
               (0.30, 1.0, "high")]


def motion_bin(frac: pd.Series) -> pd.Series:
    out = pd.Series("na", index=frac.index, dtype=object)
    for lo, hi, name in MOTION_BINS:
        out[(frac > lo) & (frac <= hi)] = name
    return out


def bland_altman(test: np.ndarray, ref: np.ndarray, groups: np.ndarray | None = None) -> dict:
    """Bias and 95 % limits of agreement. If `groups` is given, the SD of the differences is
    also computed for repeated measurements per subject (Bland & Altman 2007, J Biopharm Stat
    17:571-582, 'true value varies' case): var = s_between^2 + s_within^2 from a one-way ANOVA."""
    test, ref = np.asarray(test, float), np.asarray(ref, float)
    ok = np.isfinite(test) & np.isfinite(ref)
    d = test[ok] - ref[ok]
    n = len(d)
    if n < 3:
        return {"n": int(n)}
    bias = float(d.mean())
    sd = float(d.std(ddof=1))
    out = {"n": int(n), "bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd,
           "loa_high": bias + 1.96 * sd, "mae": float(np.abs(d).mean()),
           "ref_mean": float(ref[ok].mean())}
    if groups is not None:
        g = np.asarray(groups)[ok]
        labs = np.unique(g)
        k = len(labs)
        if k >= 2:
            m = np.array([np.sum(g == u) for u in labs], float)
            means = np.array([d[g == u].mean() for u in labs])
            ss_w = sum(((d[g == u] - mu) ** 2).sum() for u, mu in zip(labs, means))
            ss_b = float((m * (means - bias) ** 2).sum())
            ms_w = ss_w / (n - k)
            ms_b = ss_b / (k - 1)
            divisor = (n ** 2 - (m ** 2).sum()) / ((k - 1) * n)
            s2_b = max((ms_b - ms_w) / divisor, 0.0)
            sd_rm = float(np.sqrt(s2_b + ms_w))
            out.update({"n_subjects": int(k), "sd_within": float(np.sqrt(ms_w)),
                        "sd_between": float(np.sqrt(s2_b)), "sd_rm": sd_rm,
                        "loa_low_rm": bias - 1.96 * sd_rm, "loa_high_rm": bias + 1.96 * sd_rm})
    return out


def agreement_tables(df: pd.DataFrame) -> dict:
    """Per-metric agreement over all windows with a valid reference, overall and by motion bin."""
    df = df.copy()
    df["motion_bin"] = motion_bin(df["motion_frac"])
    res = {"overall": {}, "by_motion": {}, "per_subject_hr_mae": {}}
    for name, (pc, ec, unit) in METRICS.items():
        ref_ok = df[ec].notna()
        both = ref_ok & df[pc].notna()
        ba = bland_altman(df.loc[both, pc], df.loc[both, ec], df.loc[both, "subject"])
        ba["unit"] = unit
        ba["n_ref_valid"] = int(ref_ok.sum())
        ba["ppg_valid_rate"] = float(both.sum() / max(ref_ok.sum(), 1))
        res["overall"][name] = ba
        res["by_motion"][name] = {}
        for _, _, b in MOTION_BINS:
            sub = df[df["motion_bin"] == b]
            r_ok = sub[ec].notna()
            bb = r_ok & sub[pc].notna()
            entry = bland_altman(sub.loc[bb, pc], sub.loc[bb, ec])
            entry["n_ref_valid"] = int(r_ok.sum())
            entry["ppg_valid_rate"] = float(bb.sum() / r_ok.sum()) if r_ok.sum() else float("nan")
            res["by_motion"][name][b] = entry
    res["by_condition"] = {}
    for lab, name in ((0, "transient"), (1, "baseline"), (2, "stress"), (3, "amusement"),
                      (4, "meditation")):
        sub = df[df["label"] == lab]
        r_ok = sub["ecg_hr"].notna()
        bb = r_ok & sub["ppg_hr"].notna()
        e = bland_altman(sub.loc[bb, "ppg_hr"], sub.loc[bb, "ecg_hr"])
        e.update({"n_ref_valid": int(r_ok.sum()),
                  "ppg_valid_rate": float(bb.sum() / r_ok.sum()) if r_ok.sum() else float("nan"),
                  "motion_frac_mean": float(sub["motion_frac"].mean())})
        res["by_condition"][name] = e
    hr_ok = df["ppg_hr"].notna() & df["ecg_hr"].notna()
    for s, g in df[hr_ok].groupby("subject"):
        res["per_subject_hr_mae"][s] = float((g["ppg_hr"] - g["ecg_hr"]).abs().mean())
    return res


def quality_gate(df: pd.DataFrame, max_motion_frac: float) -> dict:
    """Effect of a simple motion gate on HR error and on how many windows are reported."""
    both = df["ppg_hr"].notna() & df["ecg_hr"].notna()
    keep = both & (df["motion_frac"] <= max_motion_frac)
    err = (df["ppg_hr"] - df["ecg_hr"]).abs()
    return {"max_motion_frac": max_motion_frac,
            "mae_all": float(err[both].mean()), "n_all": int(both.sum()),
            "mae_gated": float(err[keep].mean()), "n_gated": int(keep.sum()),
            "kept_frac": float(keep.sum() / both.sum())}
