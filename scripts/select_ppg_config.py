"""Choose the PPG beat-detector configuration on the development subjects only (S2, S3).

Criterion (declared before running): the fraction of ECG-valid 120-s windows in which the PPG
gives a valid HR within +-5 bpm of ECG AND a valid RMSSD within +-20 ms of ECG. This penalises
both wrong and missing outputs, so a configuration cannot win by rejecting hard windows.
Writes results/ppg_config_selection.json.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsh import config as C  # noqa: E402
from wsh.hrv import hrv_metrics  # noqa: E402
from wsh.loader import load_subject  # noqa: E402
from wsh.signals import detect_ecg_peaks, detect_ppg_peaks  # noqa: E402

BANDS = [(0.5, 8.0), (0.5, 3.0), (0.7, 3.5)]
FIDUCIALS = ["peak", "foot"]
REFINE = [False, True]


def main() -> None:
    configs = list(itertools.product(BANDS, FIDUCIALS, REFINE))
    hits = np.zeros(len(configs))
    n_ref = 0
    detail = {i: {"hr_err": [], "rmssd_err": [], "valid": 0} for i in range(len(configs))}
    for s in C.DEV_SUBJECTS:
        r = load_subject(s)
        for t0 in range(0, int(r.duration_s) - C.WIN_S, C.WIN_S):
            a = t0 * C.FS_CHEST
            e = hrv_metrics(detect_ecg_peaks(r.ecg[a:a + C.WIN_S * C.FS_CHEST]) / C.FS_CHEST, C.WIN_S)
            if not np.isfinite(e["hr"]) or not np.isfinite(e["rmssd"]):
                continue
            n_ref += 1
            bv = r.bvp[t0 * C.FS_BVP:(t0 + C.WIN_S) * C.FS_BVP]
            for i, (band, fid, ref) in enumerate(configs):
                m = hrv_metrics(detect_ppg_peaks(bv, band=band, fiducial=fid, refine=ref) / C.FS_BVP,
                                C.WIN_S)
                if np.isfinite(m["hr"]) and np.isfinite(m["rmssd"]):
                    detail[i]["valid"] += 1
                    dh, dr = m["hr"] - e["hr"], m["rmssd"] - e["rmssd"]
                    detail[i]["hr_err"].append(abs(dh))
                    detail[i]["rmssd_err"].append(abs(dr))
                    hits[i] += (abs(dh) <= 5) and (abs(dr) <= 20)
    rows = []
    for i, (band, fid, ref) in enumerate(configs):
        d = detail[i]
        rows.append({"band": list(band), "fiducial": fid, "refine": ref,
                     "score": float(hits[i] / n_ref), "valid_rate": d["valid"] / n_ref,
                     "hr_mae": float(np.mean(d["hr_err"])) if d["hr_err"] else None,
                     "rmssd_mae": float(np.mean(d["rmssd_err"])) if d["rmssd_err"] else None})
    best = max(rows, key=lambda r: r["score"])
    out = {"dev_subjects": list(C.DEV_SUBJECTS), "n_ref_windows": n_ref,
           "criterion": "share of ECG-valid windows with |dHR|<=5 bpm and |dRMSSD|<=20 ms",
           "configs": rows, "selected": best}
    (C.RESULTS / "ppg_config_selection.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in sorted(rows, key=lambda r: -r["score"]):
        print(r)
    print("selected:", best)


if __name__ == "__main__":
    main()
