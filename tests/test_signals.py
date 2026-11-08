import numpy as np
import pytest

from tests.synth import make_recording
from wsh import config as C
from wsh.hrv import clean_ibi, hrv_metrics, lf_hf_log
from wsh.signals import (detect_ecg_peaks, detect_ppg_peaks, eda_features, motion_features,
                         parabolic_refine)


@pytest.fixture(scope="module")
def rec_beats():
    return make_recording(seed=3)


def test_ecg_detector_recovers_beats(rec_beats):
    rec, beats = rec_beats
    r = detect_ecg_peaks(rec.ecg[: 300 * C.FS_CHEST]) / C.FS_CHEST
    truth = beats[(beats > 0.2) & (beats < 299.8)]
    d = np.abs(r[:, None] - truth[None, :]).min(axis=1)
    assert abs(len(r) - len(truth)) <= 1
    assert np.mean(d < 0.010) > 0.99


def test_ecg_detector_handles_inverted_polarity(rec_beats):
    rec, beats = rec_beats
    r = detect_ecg_peaks(-rec.ecg[: 120 * C.FS_CHEST]) / C.FS_CHEST
    truth = beats[(beats > 0.2) & (beats < 119.8)]
    d = np.abs(r[:, None] - truth[None, :]).min(axis=1)
    assert np.mean(d < 0.015) > 0.97


def test_ppg_hr_matches_truth_in_still_segment(rec_beats):
    rec, beats = rec_beats
    a, b = 100, 220                         # inside the still baseline condition
    pk = detect_ppg_peaks(rec.bvp[a * C.FS_BVP:b * C.FS_BVP]) / C.FS_BVP
    m = hrv_metrics(pk, b - a)
    tb = beats[(beats >= a) & (beats < b)]
    true_hr = 60.0 / np.diff(tb).mean()
    assert abs(m["hr"] - true_hr) < 1.0
    assert m["coverage"] > 0.9


def test_ppg_foot_vs_peak_differ_by_pulse_upstroke(rec_beats):
    rec, _ = rec_beats
    seg = rec.bvp[100 * C.FS_BVP:160 * C.FS_BVP]
    foot = detect_ppg_peaks(seg, fiducial="foot")
    peak = detect_ppg_peaks(seg, fiducial="peak")
    lag = np.median([peak[peak > f].min() - f for f in foot[:-2]]) / C.FS_BVP
    assert 0.03 < lag < 0.3


def test_ppg_rejects_unknown_fiducial(rec_beats):
    with pytest.raises(ValueError):
        detect_ppg_peaks(rec_beats[0].bvp[:640], fiducial="middle")


def test_parabolic_refine_finds_true_vertex():
    x = np.arange(20, dtype=float)
    f = -(x - 7.3) ** 2
    assert abs(parabolic_refine(f, np.array([7]))[0] - 7.3) < 1e-9


def test_clean_ibi_rejects_ectopic_and_implausible():
    t = np.cumsum([0.8] * 10 + [0.4, 1.2] + [0.8] * 10 + [2.5] + [0.8] * 5)
    ibi, _, acc = clean_ibi(t)
    assert not acc[ibi > 2.0].any()
    assert not acc[np.isclose(ibi, 0.4)].any() and not acc[np.isclose(ibi, 1.2)].any()
    assert acc[np.isclose(ibi, 0.8)].mean() > 0.95


def test_time_domain_hrv_exact_values():
    ibi = np.tile([0.80, 0.85], 80)          # alternating: |diff| = 50 ms everywhere
    t = np.cumsum(np.r_[0.0, ibi])
    m = hrv_metrics(t, float(ibi.sum()))
    assert m["rmssd"] == pytest.approx(50.0, abs=1e-6)
    assert hrv_metrics(np.cumsum(np.r_[0.0, np.tile([0.80, 0.86], 80)]), 132.0)["pnn50"] == 100.0
    assert hrv_metrics(np.cumsum(np.r_[0.0, np.tile([0.80, 0.84], 80)]), 131.2)["pnn50"] == 0.0
    assert m["sdnn"] == pytest.approx(np.std(ibi, ddof=1) * 1000, rel=1e-9)
    assert m["hr"] == pytest.approx(60 / 0.825, rel=1e-9)


def test_rmssd_skips_pairs_across_rejected_beat():
    ibi = np.r_[[0.8] * 30, 1.9, [0.8] * 30]  # 1.9 s rejected by the local rule
    t = np.cumsum(np.r_[0.0, ibi])
    m = hrv_metrics(t, float(ibi.sum()))
    assert m["rmssd"] == pytest.approx(0.0, abs=1e-9)


def test_low_coverage_gives_nan():
    t = np.cumsum(np.r_[0.0, [0.8] * 40])   # 32 s of beats in a 120 s window
    m = hrv_metrics(t, 120.0)
    assert np.isnan(m["hr"]) and np.isnan(m["rmssd"])
    assert m["coverage"] == pytest.approx(32 / 120, rel=1e-6)


def test_lf_hf_sign_follows_modulation_frequency():
    def series(f_mod):
        t, out = 0.0, []
        while t < 150:
            ibi = 0.8 + 0.05 * np.sin(2 * np.pi * f_mod * t)
            t += ibi
            out.append((ibi, t))
        a = np.array(out)
        return a[:, 0], a[:, 1]
    assert lf_hf_log(*series(0.08)) > 1.0
    assert lf_hf_log(*series(0.25)) < -1.0


def test_lf_hf_requires_long_window():
    t = np.cumsum(np.r_[0.0, [0.8] * 75])   # 60 s
    assert np.isnan(hrv_metrics(t, 60.0)["lnlfhf"])


def test_motion_flag(rec_beats):
    rec, _ = rec_beats
    still = motion_features(rec.acc[100 * C.FS_ACC:220 * C.FS_ACC])
    moving = motion_features(rec.acc[0:60 * C.FS_ACC])
    assert still["motion_frac"] == 0.0
    assert moving["motion_frac"] > 0.9


def test_eda_features_track_level_and_scrs(rec_beats):
    rec, _ = rec_beats
    base = eda_features(rec.eda[200 * C.FS_EDA:320 * C.FS_EDA])
    stress = eda_features(rec.eda[700 * C.FS_EDA:820 * C.FS_EDA])
    assert stress["eda_tonic_mean"] > base["eda_tonic_mean"] + 1.0
    assert stress["eda_scr_rate"] > base["eda_scr_rate"]
