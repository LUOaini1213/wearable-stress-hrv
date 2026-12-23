"""Mutation check of the test suite: plant one deliberate bug at a time in a temporary COPY of
the repository and confirm that pytest fails. The working tree is never modified.

    python scripts/mutation_test.py           # writes results/mutation_report.json
    python scripts/mutation_test.py --check   # CI: exit 1 if any mutant survives
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# (file, original snippet, mutated snippet, what the bug means)
MUTATIONS = [
    ("wsh/hrv.py", "if abs(ibi[i] - med) > C.IBI_LOCAL_DEV * med:",
     "if abs(ibi[i] - med) > 10 * C.IBI_LOCAL_DEV * med:", "ectopic-beat rule disabled"),
    ("wsh/hrv.py", "pair = acc[1:] & acc[:-1]", "pair = acc[1:] | acc[:-1]",
     "RMSSD uses differences across a rejected beat"),
    ("wsh/hrv.py", "np.mean(np.abs(sd) > 0.050)", "np.mean(np.abs(sd) > 0.005)",
     "pNN50 threshold in wrong units"),
    ("wsh/hrv.py", "np.std(good, ddof=1)", "np.std(good)", "SDNN with population SD"),
    ("wsh/hrv.py", "if coverage < C.HRV_MIN_COVERAGE or len(good) < 10:",
     "if len(good) < 10:", "coverage rule removed (HRV from fragments)"),
    ("wsh/hrv.py", "lf = _band_power(f, p, *C.LF_BAND)", "lf = _band_power(f, p, *C.HF_BAND)",
     "LF power integrated over the HF band"),
    ("wsh/hrv.py", "if window_s >= C.FREQ_MIN_WIN_S and", "if window_s >= 0 and",
     "LF/HF reported for windows shorter than 2 min"),
    ("wsh/signals.py", "if abs(np.percentile(f, 0.5)) > abs(np.percentile(f, 99.5)):",
     "if False:", "ECG polarity correction removed"),
    ("wsh/signals.py", '    if fiducial == "foot":\n        x = -x',
     '    if fiducial == "peak":\n        x = -x', "PPG foot and peak swapped"),
    ("wsh/signals.py", "/ C.E4_ACC_PER_G", "/ 1.0", "ACC left in raw 1/64 g units"),
    ("wsh/features.py", "pure = np.all(lab == lab[0])", "pure = True",
     "windows straddling two conditions get a label"),
    ("wsh/features.py", 'df["calib"] = (df["label"] == 1) & (df["t_start"] + win_s <= base_start + C.CALIB_S + 1e-9)',
     'df["calib"] = (df["label"] == 1) & (df["t_start"] <= base_start + C.CALIB_S + 1e-9)',
     "calibration windows extend past the first 5 min"),
    ("wsh/features.py", '(df["t_start"] < base_start + C.CALIB_S)', '(df["t_start"] < base_start)',
     "calibration windows also used for evaluation"),
    ("wsh/classify.py", 'tr = df["subject"].to_numpy() != test_subject',
     'tr = np.ones(len(df), dtype=bool)', "held-out subject included in training"),
    ("wsh/classify.py", 'cal = g[g["calib"]]', "cal = g",
     "personal baseline computed from all of the subject's windows"),
    ("wsh/classify.py", 'out = df[df["label"].isin(m.keys()) & ~df["overlaps_calib"]].copy()',
     'out = df[df["label"].isin(m.keys())].copy()', "calibration windows evaluated"),
    ("wsh/classify.py", "e += m.mean() * abs(c[m].mean() - p[m].mean())",
     "e += m.mean() * (c[m].mean() - p[m].mean())", "ECE errors cancel across bins"),
    ("wsh/classify.py", "scores.append(abs(roc_auc_score(yk, x[ok]) - 0.5))",
     "scores.append(roc_auc_score(yk, x[ok]) - 0.5)",
     "single-feature choice ignores negatively associated features"),
    ("wsh/classify.py", "x = X[c].to_numpy()\n", "x = X[c].to_numpy()[::-1]\n",
     "single-feature choice scores a feature misaligned with the labels"),
    ("wsh/classify.py", 'lost = d["ppg_hr"].isna()', 'lost = d["ppg_hr"].notna()',
     "signal-loss rule inverted"),
    ("wsh/classify.py", "cand = np.unique(t[tr])", "cand = np.unique(t[te])",
     "clock rule takes its thresholds from the held-out subject"),
    ("wsh/classify.py", "C.SEED).integers(0, len(subs), (n_boot, len(subs)))",
     "C.SEED).integers(0, 1, (n_boot, len(subs)))", "bootstrap draws one subject only"),
    ("wsh/agreement.py", "divisor = (n ** 2 - (m ** 2).sum()) / ((k - 1) * n)",
     "divisor = (n ** 2 - (m ** 2).sum()) / (k * n)", "wrong repeated-measures divisor"),
    ("wsh/agreement.py", '"loa_low": bias - 1.96 * sd', '"loa_low": bias - 1.645 * sd',
     "90 % instead of 95 % limits"),
    ("wsh/insights/guardrails.py", "return abs(value - target) <= 0.5 * 10 ** (-dec) + 1e-9",
     "return abs(value - target) <= 1.0 * 10 ** (-dec) + 1e-9", "number check accepts wrong rounding"),
    ("wsh/insights/guardrails.py", "ok = any((f.value > 0) == up for f in signed)", "ok = True",
     "direction check disabled"),
    ("wsh/insights/guardrails.py", "cands = [f for f in facts if (not unit or f.unit == unit) and _matches(value, dec, f)]",
     "cands = [f for f in facts if _matches(value, dec, f)]", "units ignored by number check"),
    ("wsh/insights/guardrails.py", '(doctor|gp|healthcare\\s+professional|clinician)",',
     '(doctor|gp|healthcare\\s+professional|clinician)[^.]*",', "disclaimer stripping swallows claims"),
    ("wsh/insights/guardrails.py", '    "treatment": r"', '    "treatment_off": r"x^',
     "treatment claims no longer filtered"),
    ("wsh/insights/llm.py", 'shown = attempts[-1]["text"] if final_ok else (fallback or template_insight(facts))',
     'shown = attempts[-1]["text"]', "failing text shown to the user"),
    ("wsh/report.py", 'return f"{100 * v:.{int(kind[3])}f}"', 'return f"{v:.{int(kind[3])}f}"',
     "README percentages not scaled"),
    ("wsh/report.py", 'return f"{v:.{int(kind[1])}f}"', 'return f"{int(v)}"',
     "README numbers truncated"),
]


def run_one(i: int, mut, baseline: bool = False) -> dict:
    f, old, new, why = mut
    tmp = Path(tempfile.mkdtemp(prefix=f"mut{i}_"))
    try:
        dst = tmp / "repo"
        shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(".git", "__pycache__",
                                                                  ".pytest_cache", "figures"))
        if not baseline:
            p = dst / f
            src = p.read_text(encoding="utf-8")
            if src.count(old) != 1:
                return {"file": f, "why": why, "status": "snippet-not-unique",
                        "count": src.count(old)}
            p.write_text(src.replace(old, new), encoding="utf-8")
        env = dict(os.environ, WESAD_DIR=str(tmp / "no-data"), PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
                           cwd=dst, env=env, capture_output=True, text=True, timeout=900)
        caught = r.returncode != 0
        if baseline:
            return {"status": "dirty" if caught else "clean", "stdout": r.stdout[-2000:]}
        tail = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")][:2]
        return {"file": f, "why": why, "status": "caught" if caught else "SURVIVED",
                "first_failures": tail}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    base = run_one(-1, ("README.md", "", "", "unmutated baseline"), baseline=True)
    if base["status"] != "clean":
        print("unmutated test suite does not pass - fix it before mutation testing:", base)
        sys.exit(2)
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda im: run_one(*im), enumerate(MUTATIONS)))
    for r in res:
        print(f"{r['status']:>9}  {r['file']}: {r['why']}")
    n_caught = sum(r["status"] == "caught" for r in res)
    rep = {"n_mutants": len(res), "n_caught": n_caught, "mutants": res}
    if not a.check:
        (REPO / "results" / "mutation_report.json").write_text(json.dumps(rep, indent=2),
                                                                encoding="utf-8")
    print(f"{n_caught}/{len(res)} mutants caught")
    if n_caught != len(res):
        sys.exit(1)


if __name__ == "__main__":
    main()
