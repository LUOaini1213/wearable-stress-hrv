"""Download WESAD (about 2.2 GB) and extract only the synchronised pickles and readmes.

    python scripts/fetch_wesad.py            # into $WESAD_DIR (default ~/wesad-data)

Raw data never enters the repository. The zip's SHA-256 is recorded in results/provenance.json;
a zip that does not match an existing record stops the script and leaves the record unchanged.
Licence: the dataset owners allow use "for scientific, non-commercial purposes, provided that you
give credit to the owners" (see DATA_SOURCES.md).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsh import config as C  # noqa: E402

KEEP_SUFFIXES = (".pkl", "_readme.txt", "wesad_readme.pdf", "_quest.csv")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = C.DATA_ROOT
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / "WESAD.zip"
    if not zpath.exists():
        print(f"downloading {C.WESAD_URL} -> {zpath}")
        tmp = zpath.with_suffix(".part")
        urllib.request.urlretrieve(C.WESAD_URL, tmp)
        tmp.rename(zpath)
    digest = sha256(zpath)
    record = C.RESULTS / "provenance.json"
    known = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
    if known and known["zip_sha256"] != digest:
        sys.exit(f"{zpath}: SHA-256 {digest} differs from the one in {record}; nothing extracted")
    extracted = []
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            if not name.endswith(KEEP_SUFFIXES):
                continue
            target = (root / name).resolve()
            if root.resolve() not in target.parents:  # zip-slip guard
                raise RuntimeError(f"unsafe path in archive: {name}")
            if not target.exists() or target.stat().st_size != info.file_size:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(target, "wb") as dst:
                    while chunk := src.read(1 << 22):
                        dst.write(chunk)
            extracted.append(name)
    prov = {"source": C.WESAD_URL, "zip_sha256": digest, "zip_bytes": zpath.stat().st_size,
            "n_files_extracted": len(extracted),
            "pickles": sorted(n for n in extracted if n.endswith(".pkl")),
            "fetched_utc": dt.datetime.utcnow().strftime("%Y-%m-%d")}
    if known is None:
        C.RESULTS.mkdir(exist_ok=True)
        record.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in prov.items() if k != "pickles"}, indent=2))


if __name__ == "__main__":
    main()
