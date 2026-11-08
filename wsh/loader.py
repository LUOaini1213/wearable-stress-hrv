"""Load one WESAD subject (synchronised pickle) into flat NumPy arrays."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as C
from .safe_pickle import safe_load


@dataclass
class Recording:
    subject: str
    ecg: np.ndarray        # chest ECG, 700 Hz (mV)
    label: np.ndarray      # protocol label, 700 Hz
    bvp: np.ndarray        # wrist BVP (PPG), 64 Hz
    acc: np.ndarray        # wrist ACC, 32 Hz, (n, 3), units 1/64 g
    eda: np.ndarray        # wrist EDA, 4 Hz (microsiemens)
    temp: np.ndarray       # wrist skin temperature, 4 Hz (deg C)

    @property
    def duration_s(self) -> float:
        return len(self.label) / C.FS_CHEST


def from_dict(d: dict) -> Recording:
    sig = d["signal"]
    ch, wr = sig["chest"], sig["wrist"]

    def flat(a):
        return np.asarray(a, dtype=float).reshape(-1)

    return Recording(
        subject=str(d["subject"]),
        ecg=flat(ch["ECG"]),
        label=np.asarray(d["label"]).reshape(-1).astype(int),
        bvp=flat(wr["BVP"]),
        acc=np.asarray(wr["ACC"], dtype=float).reshape(-1, 3),
        eda=flat(wr["EDA"]),
        temp=flat(wr["TEMP"]),
    )


def pkl_path(subject: str, root: Path | None = None) -> Path:
    root = Path(root or C.DATA_ROOT)
    return root / "WESAD" / subject / f"{subject}.pkl"


def load_subject(subject: str, root: Path | None = None, cache: bool = True) -> Recording:
    """Load a subject; the parsed arrays are cached as .npz next to the raw data (outside the
    repo) because the pickles are 0.5-1 GB each."""
    root = Path(root or C.DATA_ROOT)
    cpath = root / "cache" / f"{subject}.npz"
    if cache and cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        return Recording(subject=subject, **{k: z[k] for k in
                                             ("ecg", "label", "bvp", "acc", "eda", "temp")})
    rec = from_dict(safe_load(pkl_path(subject, root)))
    if cache:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cpath, ecg=rec.ecg, label=rec.label, bvp=rec.bvp, acc=rec.acc, eda=rec.eda,
                 temp=rec.temp)
    return rec


def available_subjects(root: Path | None = None) -> list[str]:
    return [s for s in C.SUBJECTS if pkl_path(s, root).exists()]
