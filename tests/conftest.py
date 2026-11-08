import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OMP_NUM_THREADS", "2")

from tests.synth import make_recording  # noqa: E402
from wsh.features import window_table  # noqa: E402


@pytest.fixture(scope="session")
def synth_windows() -> pd.DataFrame:
    """Window tables for 4 synthetic subjects with different HR offsets."""
    frames = []
    for i, off in enumerate([0.0, 6.0, -5.0, 3.0]):
        rec, _ = make_recording(subject=f"S{90 + i}", seed=i, hr_offset=off)
        frames.append(window_table(rec))
    return pd.concat(frames, ignore_index=True)
