"""Static figures for the README and report (matplotlib, PNG)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from .agreement import MOTION_BINS, motion_bin  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = ["#b7d3f2", "#7aaee6", "#2a78d6", "#174f94"]   # one hue, light -> dark (motion level)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "figure.dpi": 110, "savefig.bbox": "tight"})


def _ba_panel(ax, df, pc, ec, unit, title, res):
    d = df[df[pc].notna() & df[ec].notna()]
    mean = (d[pc] + d[ec]) / 2
    diff = d[pc] - d[ec]
    bins = motion_bin(d["motion_frac"])
    for (_, _, b), col in zip(MOTION_BINS, SEQ):
        m = bins == b
        ax.scatter(mean[m], diff[m], s=8, color=col, alpha=0.75, linewidths=0,
                   label=f"motion: {b} (n={int(m.sum())})")
    ax.axhline(res["bias"], color=INK, lw=1.2)
    for k, ls in (("loa_low_rm", "--"), ("loa_high_rm", "--")):
        ax.axhline(res[k], color=ORANGE, lw=1.2, ls=ls)
    ax.text(1.0, res["bias"], f" bias {res['bias']:+.1f}", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", color=INK, fontsize=8)
    ax.text(1.0, res["loa_high_rm"], f" +LoA {res['loa_high_rm']:.1f}",
            transform=ax.get_yaxis_transform(), va="bottom", ha="left", color=MUTED, fontsize=8)
    ax.text(1.0, res["loa_low_rm"], f" -LoA {res['loa_low_rm']:.1f}",
            transform=ax.get_yaxis_transform(), va="top", ha="left", color=MUTED, fontsize=8)
    ax.set_xlabel(f"mean of wrist PPG and chest ECG ({unit})")
    ax.set_ylabel(f"PPG - ECG ({unit})")
    ax.set_title(title, loc="left", fontsize=10, color=INK)


def bland_altman_fig(df: pd.DataFrame, agr: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    _ba_panel(axes[0], df, "ppg_hr", "ecg_hr", "bpm", "Heart rate", agr["all"]["overall"]["hr"])
    _ba_panel(axes[1], df, "ppg_rmssd", "ecg_rmssd", "ms", "RMSSD", agr["all"]["overall"]["rmssd"])
    axes[0].legend(loc="lower left", fontsize=7, frameon=False)
    fig.subplots_adjust(wspace=0.38)
    fig.suptitle("Bland-Altman: wrist PPG vs chest ECG, 120-s windows, all 15 subjects "
                 "(dashed: repeated-measures 95% limits)", x=0.01, ha="left", fontsize=10)
    fig.savefig(C.FIGURES / "bland_altman.png")
    plt.close(fig)


def motion_fig(agr: dict) -> None:
    names = [b for _, _, b in MOTION_BINS]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (metric, unit) in zip(axes[:2], (("hr", "bpm"), ("rmssd", "ms"))):
        vals = [agr["all"]["by_motion"][metric][b].get("mae", np.nan) for b in names]
        ax.bar(names, vals, color=SEQ, width=0.6)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_title(f"{metric.upper()} mean absolute error ({unit})", loc="left", fontsize=10)
    vr = [100 * agr["all"]["by_motion"]["hr"][b]["ppg_valid_rate"] for b in names]
    axes[2].bar(names, vr, color=SEQ, width=0.6)
    for i, v in enumerate(vr):
        axes[2].text(i, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
    axes[2].set_title("Windows with a valid PPG heart rate (%)", loc="left", fontsize=10)
    axes[2].set_ylim(0, 105)
    for ax in axes:
        ax.set_xlabel("wrist motion level")
    fig.suptitle("Motion level = share of 1-s epochs with wrist-acceleration SD above 0.05 g "
                 "(still 0, low up to 0.10, moderate up to 0.30, high above)", x=0.01, ha="left",
                 fontsize=9, color=MUTED, y=1.02)
    fig.subplots_adjust(wspace=0.3)
    fig.savefig(C.FIGURES / "agreement_by_motion.png")
    plt.close(fig)


def per_subject_fig(cls: dict) -> None:
    keys = [("binary|wrist_all|population|gbm", "population model", BLUE),
            ("binary|wrist_all|personal|gbm", "with 5-min personal baseline", ORANGE)]
    subs = sorted(cls[keys[0][0]]["per_subject"], key=lambda s: int(s[1:]))
    x = np.arange(len(subs))
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for i, (k, lab, col) in enumerate(keys):
        v = [cls[k]["per_subject"][s]["macro_f1"] for s in subs]
        ax.bar(x + (i - 0.5) * 0.38, v, width=0.36, color=col, label=lab)
    ax.set_xticks(x, subs)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro-F1 (held-out subject)")
    ax.set_title("Baseline vs stress, gradient boosting on wrist features, leave-one-subject-out",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(C.FIGURES / "per_subject_f1.png")
    plt.close(fig)


def reliability_fig(cls: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, pers in zip(axes, ("population", "personal")):
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
        for model, col, lab in (("logreg", BLUE, "logistic regression"),
                                ("gbm", ORANGE, "gradient boosting")):
            r = cls[f"binary|wrist_all|{pers}|{model}"]
            rel = r["reliability"]
            ax.plot([b["mean_p"] for b in rel], [b["frac"] for b in rel], "-o", color=col, lw=2,
                    ms=4, label=f"{lab} (ECE {r['ece']:.2f})")
        ax.set_title(f"{pers} features", loc="left", fontsize=10)
        ax.set_xlabel("predicted P(stress)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("observed share of stress windows")
    fig.suptitle("Calibration of pooled LOSO predictions (10 equal-width bins; middle bins hold "
                 "few windows)", x=0.01,
                 ha="left", fontsize=10)
    fig.savefig(C.FIGURES / "calibration.png")
    plt.close(fig)


def make_all(df: pd.DataFrame) -> None:
    C.FIGURES.mkdir(exist_ok=True)
    agr = json.loads((C.RESULTS / "agreement.json").read_text())
    cls = json.loads((C.RESULTS / "classification.json").read_text())
    bland_altman_fig(df, agr)
    motion_fig(agr)
    per_subject_fig(cls)
    reliability_fig(cls)
