"""Render README.md (and docs/report.md) from templates whose result numbers are placeholders.

Placeholder syntax: {{file.json:slash/separated/path#fmt}}, e.g.
{{agreement.json:all/overall/hr/mae#f1}} (keys may contain "|", ":" and ".").
Formats: d0 f1 f2 f3 (fixed decimals), sf1 sf2 (signed), pct0 pct1 (x100), s (string).
A missing value renders as "n/a" (and fails the README tests).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from . import config as C

PLACEHOLDER = re.compile(r"\{\{([^{}:]+?):([^{}#]+)#([a-z0-9]+)\}\}")


@lru_cache(maxsize=None)
def _load(results: str, fname: str):
    p = Path(results) / fname
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def lookup(fname: str, path: str, results: Path = C.RESULTS):
    v = _load(str(results), fname)
    for part in path.split("/"):
        if v is None:
            return None
        if isinstance(v, list):
            v = v[int(part)]
        else:
            v = v.get(part)
    return v


def fmt(v, kind: str) -> str:
    if v is None:
        return "n/a"
    if kind == "s":
        return str(v)
    v = float(v)
    if kind in ("d0", "f1", "f2", "f3"):
        return f"{v:.{int(kind[1])}f}"
    if kind in ("sf1", "sf2"):
        return f"{v:+.{int(kind[2])}f}"
    if kind == "sd0":
        return f"{v:+.0f}"
    if kind in ("pct0", "pct1"):
        return f"{100 * v:.{int(kind[3])}f}"
    raise ValueError(kind)


def render(template: str, results: Path = C.RESULTS) -> str:
    _load.cache_clear()
    return PLACEHOLDER.sub(lambda m: fmt(lookup(m.group(1), m.group(2), results), m.group(3)),
                           template)


def write_readme() -> None:
    for tpl, out in ((C.REPO / "README.template.md", C.REPO / "README.md"),
                     (C.REPO / "docs" / "writeup.template.md", C.REPO / "docs" / "writeup.md")):
        if tpl.exists():
            out.write_text(render(tpl.read_text(encoding="utf-8")), encoding="utf-8")
