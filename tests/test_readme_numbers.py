"""README.md and docs/report.md numbers are pinned to results/: parse each rendered file against
its template, recover every generated value and check it against the JSON directly (own
navigation, independent of wsh.report's formatting). Numbers typed into the template text itself
must be protocol constants from an explicit allow-list, so no result can be hand-typed."""
import json
import re

import pytest

from wsh import config as C
from wsh.report import PLACEHOLDER, render

PAIRS = [(C.REPO / "README.template.md", C.REPO / "README.md"),
         (C.REPO / "docs" / "writeup.template.md", C.REPO / "docs" / "writeup.md")]
PAIRS = [p for p in PAIRS if p[0].exists()]

# Literal numbers allowed in template text: protocol and design constants (window 120 s, step
# 30 s, sampling rates, thresholds, 15 subjects, 13 held-out, 12 detector configurations,
# 8 coaching questions, the "13 of 17" guardrail example), section numbers, years and
# bibliographic volume/page numbers. Results never appear as literals.
ALLOWED_LITERALS = {
    "0", "0.01", "0.04", "0.05", "0.10", "0.15", "0.3", "0.30", "0.4", "0.5", "0.7", "1", "2",
    "2.0", "3", "3.1", "3.2", "3.3", "3.5", "4", "5", "6.5", "8", "10", "12", "13", "14", "15",
    "17", "20", "30", "32", "64", "70", "75", "80", "93", "95", "111", "120", "150", "200",
    "230", "236", "250", "400", "408", "571", "582", "667", "700", "1043", "1065", "1985",
    "1996", "2007", "2013", "2018", "2026",
}


def _parse(template: str, rendered: str) -> list[tuple[str, str, str, str]]:
    parts = PLACEHOLDER.split(template)
    lits = parts[0::4]
    specs = [tuple(parts[i:i + 3]) for i in range(1, len(parts), 4)]
    pattern = re.escape(lits[0])
    for i, lit in enumerate(lits[1:]):
        pattern += f"(?P<p{i}>.+?)" + re.escape(lit)
    m = re.fullmatch(pattern, rendered, flags=re.S)
    assert m, "rendered file does not match its template - run `python run_all.py --readme-only`"
    return [(f, p, k, m.group(f"p{i}")) for i, (f, p, k) in enumerate(specs)]


def _raw(fname, path):
    v = json.loads((C.RESULTS / fname).read_text(encoding="utf-8"))
    for key in path.split("/"):
        v = v[int(key)] if isinstance(v, list) else v[key]
    return v


@pytest.mark.parametrize("tpl,out", PAIRS, ids=[p[1].name for p in PAIRS])
def test_rendered_from_results(tpl, out):
    assert out.read_text(encoding="utf-8") == render(tpl.read_text(encoding="utf-8"))


@pytest.mark.parametrize("tpl,out", PAIRS, ids=[p[1].name for p in PAIRS])
def test_every_generated_number_matches_results(tpl, out):
    vals = _parse(tpl.read_text(encoding="utf-8"), out.read_text(encoding="utf-8"))
    assert len(vals) > 50
    for fname, path, kind, shown in vals:
        raw = _raw(fname, path)
        assert shown != "n/a", (fname, path)
        if kind == "s":
            assert shown == str(raw)
            continue
        raw = float(raw)
        if kind.startswith("pct"):
            dec = int(kind[3])
            assert abs(float(shown) - 100 * raw) <= 0.5 * 10 ** -dec + 1e-9, (path, shown, raw)
        elif kind in ("sf1", "sd0"):
            dec = 1 if kind == "sf1" else 0
            assert shown[0] in "+-", path
            assert abs(float(shown) - raw) <= 0.5 * 10 ** -dec + 1e-9, (path, shown, raw)
        else:
            dec = int(kind[1])
            assert abs(float(shown) - raw) <= 0.5 * 10 ** -dec + 1e-9, (path, shown, raw)


@pytest.mark.parametrize("tpl,out", PAIRS, ids=[p[1].name for p in PAIRS])
def test_no_hand_typed_numbers(tpl, out):
    text = PLACEHOLDER.sub(" ", tpl.read_text(encoding="utf-8"))
    text = re.sub(r"\]\([^)]*\)", "]", text)            # link targets
    text = re.sub(r"```.*?```", " ", text, flags=re.S)   # shell snippets
    text = re.sub(r"`[^`]*`", " ", text)                 # inline code (paths, flags)
    text = re.sub(r"\bS\d+\b", " ", text)               # subject ids
    found = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?[a-z]?(?![\w])", text))
    bad = sorted(found - ALLOWED_LITERALS)
    assert not bad, f"literal numbers not in the allow-list: {bad}"


def test_no_unrendered_placeholders():
    for _, out in PAIRS:
        assert "{{" not in out.read_text(encoding="utf-8")
