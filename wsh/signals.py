"""Beat detection (wrist PPG, chest ECG), motion and EDA decomposition.

All functions are offline (zero-phase filters) and operate on one analysis window at a time, so no
information crosses window boundaries.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import config as C


def _bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int) -> np.ndarray:
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _lowpass(x: np.ndarray, fs: float, hi: float, order: int = 2) -> np.ndarray:
    sos = signal.butter(order, hi, btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _moving_average(x: np.ndarray, n: int) -> np.ndarray:
    n = max(int(n), 1)
    return np.convolve(x, np.ones(n) / n, mode="same")


# ----------------------------------------------------------------------------------------- PPG
def detect_ppg_peaks(bvp: np.ndarray, fs: float = C.FS_BVP, band=C.PPG_BAND,
                     fiducial: str = C.PPG_FIDUCIAL, refine: bool = C.PPG_REFINE) -> np.ndarray:
    """Beat detector after Elgendi et al. (2013, PLoS ONE 8:e76585): band-pass, squared positive
    part, two moving averages (111 ms peak / 667 ms beat), blocks of interest wider than the
    peak window, one extremum per block.

    fiducial="foot" runs the detector on the inverted signal, i.e. it marks the pulse minimum
    that precedes the systolic upstroke; "peak" marks the systolic maximum. With refine=True the
    extremum is located to sub-sample precision by parabolic interpolation (64 Hz quantises
    beat times to 15.6 ms otherwise). Returns (fractional) sample positions."""
    x = np.asarray(bvp, dtype=float)
    if len(x) < int(2 * fs):
        return np.array([], dtype=float)
    if fiducial == "foot":
        x = -x
    elif fiducial != "peak":
        raise ValueError(fiducial)
    f = _bandpass(x, fs, band[0], band[1], 2)
    y = np.clip(f, 0, None) ** 2
    w1 = int(round(0.111 * fs))
    w2 = int(round(0.667 * fs))
    ma_peak = _moving_average(y, w1)
    ma_beat = _moving_average(y, w2)
    thr = ma_beat + 0.02 * np.mean(y)
    boi = ma_peak > thr
    edges = np.diff(boi.astype(int))
    starts = np.where(edges == 1)[0] + 1
    ends = np.where(edges == -1)[0] + 1
    if boi[0]:
        starts = np.r_[0, starts]
    if boi[-1]:
        ends = np.r_[ends, len(boi)]
    peaks = []
    for s, e in zip(starts, ends):
        if e - s >= w1:
            peaks.append(s + int(np.argmax(f[s:e])))
    pk = _enforce_refractory(np.asarray(peaks, dtype=int), f, int(round(C.IBI_MIN_S * fs)))
    return parabolic_refine(f, pk) if refine else pk.astype(float)


def parabolic_refine(f: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Vertex of the parabola through (i-1, i, i+1); offset clipped to +-0.5 sample."""
    idx = np.asarray(idx, dtype=int)
    out = idx.astype(float)
    m = (idx > 0) & (idx < len(f) - 1)
    i = idx[m]
    y0, y1, y2 = f[i - 1], f[i], f[i + 1]
    den = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den != 0, 0.5 * (y0 - y2) / den, 0.0)
    out[m] = i + np.clip(off, -0.5, 0.5)
    return out


def _enforce_refractory(peaks: np.ndarray, amp: np.ndarray, min_dist: int) -> np.ndarray:
    """Keep the larger of two peaks closer than `min_dist` samples."""
    if len(peaks) < 2:
        return peaks
    keep = [peaks[0]]
    for p in peaks[1:]:
        if p - keep[-1] < min_dist:
            if amp[p] > amp[keep[-1]]:
                keep[-1] = p
        else:
            keep.append(p)
    return np.asarray(keep, dtype=int)


# ----------------------------------------------------------------------------------------- ECG
def detect_ecg_peaks(ecg: np.ndarray, fs: float = C.FS_CHEST) -> np.ndarray:
    """R-peak detector in the Pan-Tompkins family: 5-15 Hz band-pass, polarity fix, derivative,
    squaring, 150 ms integration, threshold = 0.3 x median of 2-s block maxima, refractory
    period 250 ms, then refinement to the extremum of the band-passed ECG within +-75 ms."""
    x = np.asarray(ecg, dtype=float)
    if len(x) < int(3 * fs):
        return np.array([], dtype=int)
    f = _bandpass(x, fs, 5.0, 15.0, 3)
    if abs(np.percentile(f, 0.5)) > abs(np.percentile(f, 99.5)):
        f = -f
    d = np.gradient(f)
    integ = _moving_average(d * d, int(0.150 * fs))
    blk = int(2 * fs)
    nblk = len(integ) // blk
    if nblk == 0:
        return np.array([], dtype=int)
    block_max = integ[: nblk * blk].reshape(nblk, blk).max(axis=1)
    thr = 0.3 * np.median(block_max)
    cand, _ = signal.find_peaks(integ, height=thr, distance=int(0.25 * fs))
    half = int(0.075 * fs)
    out = []
    for c in cand:
        lo, hi = max(c - half, 0), min(c + half + 1, len(f))
        out.append(lo + int(np.argmax(f[lo:hi])))
    out = np.unique(np.asarray(out, dtype=int))
    return _enforce_refractory(out, f, int(0.25 * fs))


# -------------------------------------------------------------------------------------- motion
def motion_epochs(acc: np.ndarray, fs: float = C.FS_ACC) -> np.ndarray:
    """SD of the acceleration magnitude (in g) in consecutive 1-s epochs."""
    a = np.asarray(acc, dtype=float).reshape(-1, 3) / C.E4_ACC_PER_G
    mag = np.sqrt((a ** 2).sum(axis=1))
    n = int(C.MOTION_EPOCH_S * fs)
    k = len(mag) // n
    if k == 0:
        return np.array([])
    return mag[: k * n].reshape(k, n).std(axis=1)


def motion_features(acc: np.ndarray, fs: float = C.FS_ACC) -> dict:
    sd = motion_epochs(acc, fs)
    if len(sd) == 0:
        return {"acc_sd_mean": np.nan, "motion_frac": np.nan}
    return {"acc_sd_mean": float(sd.mean()), "motion_frac": float(np.mean(sd > C.MOTION_SD_G))}


# ----------------------------------------------------------------------------------------- EDA
def eda_decompose(eda: np.ndarray, fs: float = C.FS_EDA) -> tuple[np.ndarray, np.ndarray]:
    """Tonic = 0.05 Hz low-pass of the 1 Hz low-passed EDA; phasic = remainder."""
    x = _lowpass(np.asarray(eda, dtype=float), fs, C.EDA_LOWPASS_HZ)
    tonic = _lowpass(x, fs, C.EDA_TONIC_HZ)
    return tonic, x - tonic


def eda_features(eda: np.ndarray, fs: float = C.FS_EDA) -> dict:
    keys = ["eda_tonic_mean", "eda_tonic_slope", "eda_scr_rate", "eda_scr_amp", "eda_phasic_auc"]
    x = np.asarray(eda, dtype=float)
    if len(x) < int(30 * fs) or not np.all(np.isfinite(x)):
        return {k: np.nan for k in keys}
    tonic, phasic = eda_decompose(x, fs)
    t_min = np.arange(len(x)) / fs / 60.0
    slope = np.polyfit(t_min, tonic, 1)[0]
    pk, props = signal.find_peaks(phasic, prominence=C.SCR_MIN_AMP_US, distance=int(1 * fs))
    dur_min = len(x) / fs / 60.0
    return {
        "eda_tonic_mean": float(tonic.mean()),
        "eda_tonic_slope": float(slope),
        "eda_scr_rate": float(len(pk) / dur_min),
        "eda_scr_amp": float(props["prominences"].mean()) if len(pk) else 0.0,
        "eda_phasic_auc": float(np.clip(phasic, 0, None).mean()),
    }


def temp_features(temp: np.ndarray, fs: float = C.FS_TEMP) -> dict:
    x = np.asarray(temp, dtype=float)
    if len(x) < 2:
        return {"temp_mean": np.nan, "temp_slope": np.nan}
    t_min = np.arange(len(x)) / fs / 60.0
    return {"temp_mean": float(x.mean()), "temp_slope": float(np.polyfit(t_min, x, 1)[0])}
