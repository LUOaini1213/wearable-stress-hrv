"""Synthetic WESAD-like recordings with known ground truth (beat times, conditions, motion).
Used by CI instead of the real dataset."""
from __future__ import annotations

import numpy as np

from wsh import config as C
from wsh.loader import Recording

# (label, seconds, mean HR, RR sd in s, EDA level uS, moving?)
PROTOCOL = [
    (0, 60, 70, 0.03, 2.0, True),
    (1, 480, 66, 0.045, 2.0, False),
    (0, 60, 75, 0.03, 2.5, True),
    (2, 360, 88, 0.015, 4.0, False),
    (0, 60, 80, 0.03, 3.5, True),
    (3, 240, 72, 0.035, 2.6, False),
    (0, 60, 70, 0.03, 2.4, True),
]


def beat_times(rng, protocol=PROTOCOL, hr_offset=0.0):
    t, beats = 0.0, []
    edges = np.cumsum([0] + [p[1] for p in protocol])
    total = edges[-1]
    while t < total:
        k = int(np.searchsorted(edges, t, side="right") - 1)
        _, _, hr, sd, _, _ = protocol[k]
        rr = 60.0 / (hr + hr_offset) + rng.normal(0, sd)
        t += float(np.clip(rr, 0.35, 1.8))
        beats.append(t)
    return np.array(beats[:-1]), total, edges


def make_recording(subject: str = "S90", seed: int = 0, protocol=PROTOCOL, hr_offset: float = 0.0,
                   ptt: float = 0.25) -> tuple[Recording, np.ndarray]:
    rng = np.random.default_rng(seed)
    beats, total, edges = beat_times(rng, protocol, hr_offset)
    n700 = int(total * C.FS_CHEST)
    label = np.zeros(n700, dtype=int)
    for k, p in enumerate(protocol):
        label[int(edges[k] * C.FS_CHEST):int(edges[k + 1] * C.FS_CHEST)] = p[0]

    # ECG: narrow QRS spike + broad T wave at each beat, plus noise and baseline wander
    t700 = np.arange(n700) / C.FS_CHEST
    ecg = 0.05 * np.sin(2 * np.pi * 0.3 * t700) + rng.normal(0, 0.01, n700)
    qrs = np.exp(-0.5 * (np.arange(-20, 21) / 5.0) ** 2)
    tw = 0.25 * np.exp(-0.5 * (np.arange(-120, 121) / 40.0) ** 2)
    for b in beats:
        i = int(round(b * C.FS_CHEST))
        if 20 <= i < n700 - 21:
            ecg[i - 20:i + 21] += qrs
        j = i + int(0.25 * C.FS_CHEST)
        if 120 <= j < n700 - 121:
            ecg[j - 120:j + 121] += tw

    # BVP: each pulse starts at beat + PTT (the foot), fast rise, slow decay
    n64 = int(total * C.FS_BVP)
    t64 = np.arange(n64) / C.FS_BVP
    bvp = np.zeros(n64)
    shape_t = np.arange(0, 0.9, 1 / C.FS_BVP)
    pulse = (shape_t / 0.12) * np.exp(1 - shape_t / 0.12) * 100.0
    pulse = pulse - pulse.mean()
    for b in beats:
        i = int(round((b + ptt) * C.FS_BVP))
        seg = pulse[: max(0, min(len(pulse), n64 - i))]
        bvp[i:i + len(seg)] += seg
    bvp += rng.normal(0, 2.0, n64)

    # ACC (1/64 g): gravity on z; moving segments add a 2 Hz swing and corrupt the BVP
    n32 = int(total * C.FS_ACC)
    t32 = np.arange(n32) / C.FS_ACC
    acc = np.column_stack([rng.normal(0, 0.3, n32), rng.normal(0, 0.3, n32),
                           64 + rng.normal(0, 0.3, n32)])
    for k, p in enumerate(protocol):
        if p[5]:
            m32 = (t32 >= edges[k]) & (t32 < edges[k + 1])
            acc[m32, 0] += 40 * np.sin(2 * np.pi * 2.0 * t32[m32])
            m64 = (t64 >= edges[k]) & (t64 < edges[k + 1])
            bvp[m64] += 300 * np.sin(2 * np.pi * 1.3 * t64[m64]) + rng.normal(0, 80, m64.sum())

    # EDA (4 Hz): level per condition + phasic responses (more under stress)
    n4 = int(total * C.FS_EDA)
    t4 = np.arange(n4) / C.FS_EDA
    eda = np.zeros(n4)
    for k, p in enumerate(protocol):
        m = (t4 >= edges[k]) & (t4 < edges[k + 1])
        eda[m] = p[4]
        n_scr = int((p[1] / 60) * (6 if p[0] == 2 else 1))
        for onset in rng.uniform(edges[k], edges[k + 1] - 10, n_scr):
            tt = t4 - onset
            tp = np.clip(tt, 0, None)
            eda += (tt > 0) * 0.15 * (np.exp(-tp / 4.0) - np.exp(-tp / 0.75))
    eda = np.convolve(eda, np.ones(40) / 40, mode="same") + rng.normal(0, 0.002, n4)
    temp = 33.0 + 0.001 * t4 + rng.normal(0, 0.01, n4)

    rec = Recording(subject=subject, ecg=ecg, label=label, bvp=bvp, acc=acc, eda=eda, temp=temp)
    return rec, beats


def as_wesad_dict(rec: Recording) -> dict:
    """Same nesting and shapes as the WESAD synchronised pickle."""
    return {"subject": rec.subject, "label": rec.label,
            "signal": {"chest": {"ECG": rec.ecg.reshape(-1, 1)},
                       "wrist": {"BVP": rec.bvp.reshape(-1, 1), "ACC": rec.acc,
                                 "EDA": rec.eda.reshape(-1, 1), "TEMP": rec.temp.reshape(-1, 1)}}}
