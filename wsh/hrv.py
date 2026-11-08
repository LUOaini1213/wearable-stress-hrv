"""Inter-beat-interval cleaning and HR / HRV metrics with explicit validity rules."""
from __future__ import annotations

import numpy as np
from scipy import interpolate, signal

from . import config as C

HRV_KEYS = ["hr", "rmssd", "sdnn", "pnn50", "lnlfhf", "coverage", "n_beats"]


def clean_ibi(peak_times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (ibi_s, ibi_end_time_s, accepted_mask).

    An IBI is rejected if it is outside [IBI_MIN_S, IBI_MAX_S] or deviates more than
    IBI_LOCAL_DEV from the median of the plausible IBIs in its 5-beat neighbourhood."""
    t = np.asarray(peak_times_s, dtype=float)
    if len(t) < 2:
        return np.array([]), np.array([]), np.array([], dtype=bool)
    ibi = np.diff(t)
    tend = t[1:]
    ok = (ibi >= C.IBI_MIN_S) & (ibi <= C.IBI_MAX_S)
    acc = ok.copy()
    for i in range(len(ibi)):
        if not ok[i]:
            continue
        lo, hi = max(i - 2, 0), min(i + 3, len(ibi))
        nb = ibi[lo:hi][ok[lo:hi]]
        med = np.median(nb)
        if abs(ibi[i] - med) > C.IBI_LOCAL_DEV * med:
            acc[i] = False
    return ibi, tend, acc


def hrv_metrics(peak_times_s: np.ndarray, window_s: float) -> dict:
    """HR and HRV for one window. Returns NaN for any metric whose validity rule fails."""
    out = {k: np.nan for k in HRV_KEYS}
    ibi, tend, acc = clean_ibi(peak_times_s)
    out["n_beats"] = int(len(peak_times_s))
    if len(ibi) == 0:
        out["coverage"] = 0.0
        return out
    good = ibi[acc]
    coverage = float(good.sum() / window_s)
    out["coverage"] = coverage
    if coverage < C.HRV_MIN_COVERAGE or len(good) < 10:
        return out
    out["hr"] = float(60.0 / good.mean())
    out["sdnn"] = float(np.std(good, ddof=1) * 1000.0)
    # successive differences only between two accepted, adjacent IBIs
    pair = acc[1:] & acc[:-1]
    sd = np.diff(ibi)[pair]
    if len(sd) >= 5:
        out["rmssd"] = float(np.sqrt(np.mean(sd ** 2)) * 1000.0)
        out["pnn50"] = float(np.mean(np.abs(sd) > 0.050) * 100.0)
    if window_s >= C.FREQ_MIN_WIN_S and coverage >= C.FREQ_MIN_COVERAGE:
        out["lnlfhf"] = lf_hf_log(ibi[acc], tend[acc])
    return out


def lf_hf_log(ibi_s: np.ndarray, t_s: np.ndarray) -> float:
    """ln(LF/HF) from the accepted IBI series: cubic-spline resampling at 4 Hz, linear detrend,
    Welch PSD (64 s Hann segments, 50 % overlap)."""
    if len(ibi_s) < 20:
        return np.nan
    fs = C.RESAMPLE_HZ
    tt = np.arange(t_s[0], t_s[-1], 1.0 / fs)
    if len(tt) < 64 * fs * 0.5:
        return np.nan
    x = interpolate.CubicSpline(t_s, ibi_s)(tt)
    x = signal.detrend(x)
    nper = min(int(64 * fs), len(x))
    f, p = signal.welch(x, fs=fs, nperseg=nper, noverlap=nper // 2, window="hann")
    lf = _band_power(f, p, *C.LF_BAND)
    hf = _band_power(f, p, *C.HF_BAND)
    if lf <= 0 or hf <= 0:
        return np.nan
    return float(np.log(lf / hf))


def _band_power(f, p, lo, hi) -> float:
    m = (f >= lo) & (f < hi)
    if m.sum() < 2:
        return 0.0
    return float(np.trapz(p[m], f[m]))
