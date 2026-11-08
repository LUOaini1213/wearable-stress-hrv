import numpy as np
import pandas as pd
import pytest

from wsh.agreement import agreement_tables, bland_altman, motion_bin, quality_gate


def test_bland_altman_basic():
    ref = np.array([60, 70, 80, 90, 100], float)
    test = ref + np.array([1, 2, 3, 4, 5], float)
    r = bland_altman(test, ref)
    assert r["bias"] == pytest.approx(3.0)
    sd = np.std([1, 2, 3, 4, 5], ddof=1)
    assert r["loa_high"] == pytest.approx(3 + 1.96 * sd)
    assert r["loa_low"] == pytest.approx(3 - 1.96 * sd)
    assert r["mae"] == pytest.approx(3.0)


def test_bland_altman_ignores_nan_pairs():
    r = bland_altman([1, np.nan, 3, 4], [1, 2, np.nan, 3])
    assert r["n"] == 2


def test_repeated_measures_sd_balanced_design_matches_anova():
    rng = np.random.default_rng(0)
    k, m = 10, 30
    subj_bias = rng.normal(0, 3, k)
    d = np.concatenate([b + rng.normal(0, 1, m) for b in subj_bias])
    g = np.repeat(np.arange(k), m)
    r = bland_altman(d, np.zeros_like(d), g)
    means = d.reshape(k, m).mean(axis=1)
    ms_w = ((d.reshape(k, m) - means[:, None]) ** 2).sum() / (k * m - k)
    ms_b = m * ((means - d.mean()) ** 2).sum() / (k - 1)
    expected = np.sqrt((ms_b - ms_w) / m + ms_w)   # balanced design: divisor = m
    assert r["sd_rm"] == pytest.approx(expected, rel=1e-9)
    assert r["sd_between"] > 2 * r["sd_within"]


def test_repeated_measures_sd_not_smaller_than_within():
    rng = np.random.default_rng(1)
    d = rng.normal(0, 1, 200)
    g = rng.integers(0, 8, 200)
    r = bland_altman(d, np.zeros(200), g)
    assert r["sd_rm"] >= r["sd_within"] - 1e-12


def test_motion_bins_partition():
    s = pd.Series([0.0, 0.05, 0.1, 0.2, 0.3, 0.9, 1.0])
    assert list(motion_bin(s)) == ["still", "low", "low", "moderate", "moderate", "high", "high"]


def test_agreement_tables_on_synthetic(synth_windows):
    r = agreement_tables(synth_windows)
    hr = r["overall"]["hr"]
    assert hr["n"] > 50
    assert hr["mae"] < 2.0
    # synthetic motion is a 1.3 Hz arm swing that also corrupts the BVP: error must grow
    assert r["by_motion"]["hr"]["high"]["mae"] > 3 * r["by_motion"]["hr"]["still"]["mae"]


def test_quality_gate_counts():
    df = pd.DataFrame({"ppg_hr": [60, 70, 80, np.nan], "ecg_hr": [61, 72, 90, 70],
                       "motion_frac": [0.0, 0.05, 0.5, 0.0]})
    g = quality_gate(df, 0.10)
    assert g["n_all"] == 3 and g["n_gated"] == 2
    assert g["mae_all"] == pytest.approx((1 + 2 + 10) / 3)
    assert g["mae_gated"] == pytest.approx(1.5)
