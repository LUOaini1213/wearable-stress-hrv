"""Restricted unpickler for the WESAD .pkl files.

`pickle.load` can execute arbitrary code, and the files are downloaded from the internet. This
loader only allows the handful of globals needed to rebuild NumPy arrays and plain containers;
anything else raises `pickle.UnpicklingError`.
"""
from __future__ import annotations

import io
import pickle

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("collections", "OrderedDict"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("_codecs", "encode"),
    ("codecs", "encode"),
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # noqa: D401
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_load(path_or_bytes, encoding: str = "latin1"):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return RestrictedUnpickler(io.BytesIO(path_or_bytes), encoding=encoding).load()
    with open(path_or_bytes, "rb") as fh:
        return RestrictedUnpickler(fh, encoding=encoding).load()
