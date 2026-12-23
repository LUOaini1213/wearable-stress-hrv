import os
import pickle

import numpy as np
import pytest

from tests.synth import as_wesad_dict, make_recording
from wsh import config as C
from wsh.loader import from_dict, load_subject
from wsh.safe_pickle import safe_load


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_safe_pickle_blocks_code_execution():
    with pytest.raises(pickle.UnpicklingError):
        safe_load(pickle.dumps(_Evil(), protocol=2))


def test_safe_pickle_blocks_arbitrary_numpy_function():
    payload = pickle.dumps({"a": np.load}, protocol=2)
    with pytest.raises(pickle.UnpicklingError):
        safe_load(payload)


def test_roundtrip_wesad_layout(tmp_path):
    rec, _ = make_recording(protocol=[(1, 60, 70, 0.03, 2.0, False)])
    d = as_wesad_dict(rec)
    root = tmp_path
    (root / "WESAD" / "S99").mkdir(parents=True)
    with open(root / "WESAD" / "S99" / "S99.pkl", "wb") as fh:
        pickle.dump({**d, "subject": "S99"}, fh, protocol=2)
    r = load_subject("S99", root=root, cache=True)
    assert (root / "cache" / "S99.npz").exists()
    r2 = load_subject("S99", root=root, cache=True)          # from cache
    for k in ("ecg", "bvp", "eda", "temp", "label"):
        np.testing.assert_array_equal(getattr(r, k), getattr(r2, k))
    assert r.acc.shape == (len(rec.acc), 3)
    assert r.duration_s == pytest.approx(60.0)


def test_from_dict_flattens_column_vectors():
    rec, _ = make_recording(protocol=[(1, 30, 70, 0.03, 2.0, False)])
    r = from_dict(as_wesad_dict(rec))
    assert r.bvp.ndim == 1 and r.ecg.ndim == 1 and r.label.dtype.kind == "i"


def test_subject_list_matches_dataset():
    assert len(C.SUBJECTS) == 15
    assert "S1" not in C.SUBJECTS and "S12" not in C.SUBJECTS


def test_fetch_keeps_the_recorded_hash_when_the_zip_differs(tmp_path, monkeypatch):
    import json
    import zipfile

    from scripts import fetch_wesad
    (tmp_path / "raw").mkdir()
    with zipfile.ZipFile(tmp_path / "raw" / "WESAD.zip", "w") as z:
        z.writestr("WESAD/S2/S2.pkl", b"x")
    monkeypatch.setattr(C, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(C, "RESULTS", tmp_path / "results")
    fetch_wesad.main()                                     # no record yet: writes one
    record = tmp_path / "results" / "provenance.json"
    assert json.loads(record.read_text())["pickles"] == ["WESAD/S2/S2.pkl"]
    record.write_text(json.dumps({"zip_sha256": "0" * 64}))
    before = record.read_bytes()
    with pytest.raises(SystemExit) as e:
        fetch_wesad.main()
    assert e.value.code not in (0, None) and record.read_bytes() == before
