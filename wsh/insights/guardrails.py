"""Deterministic guardrails for generated wellness text.

1. `check_numbers`: every number in the text must be a correct rounding of a computed fact with
   a compatible unit; a direction word next to a change ("rose", "fell") must match its sign;
   quantitative words that cannot be verified ("twice", "half") are rejected.
2. `check_medical`: rule-based filter for diagnostic, disease, treatment and risk claims.
   Fixed disclaimer phrases ("not medical advice", "not a diagnosis") are removed before matching.

Both return a list of violation strings; an empty list means pass.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
}
UNVERIFIABLE = r"\b(twice|double[ds]?|triple[ds]?|halved|half|quadruple[ds]?|tenfold)\b"
UNIT_PATTERNS = [
    ("bpm", r"(bpm|beats?\s*(per|a|/)\s*min(ute)?)"),
    ("ms", r"(ms|milli-?seconds?)\b"),
    ("%", r"(%|percent|per\s*cent)"),
    ("min", r"(-?\s*min(ute)?s?)\b"),
    ("uS", r"(µS|uS|micro-?siemens?)"),
    ("s", r"(s|sec(ond)?s?)\b"),
]
UP = r"\b(rose|rise|rises|risen|increased?|increasing|higher|up|climbed|elevated|jumped|more)\b"
DOWN = r"\b(fell|fall|falls|fallen|decreased?|decreasing|lower|down|dropped|drops?|declined?|less|reduced)\b"
NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?")


@dataclass
class Fact:
    key: str
    value: float
    unit: str            # bpm, ms, %, min, uS, s, count, ratio
    decimals: int = 0
    signed: bool = False  # a change; direction words next to it must match the sign

    @property
    def text(self) -> str:
        return f"{abs(self.value) if self.signed else self.value:.{self.decimals}f}"


def _strip_thousands(tok: str) -> str:
    return tok.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", tok) else tok.replace(",", ".")


def extract_numbers(text: str) -> list[tuple[float, int, str, int]]:
    """(value, decimals, unit, position) for every numeric token and number word."""
    out = []
    for m in NUM_RE.finditer(text):
        tok = _strip_thousands(m.group())
        dec = len(tok.split(".")[1]) if "." in tok else 0
        out.append((abs(float(tok)), dec, _unit_after(text, m.end()), m.start()))
    for m in re.finditer(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", text, flags=re.I):
        out.append((float(NUMBER_WORDS[m.group(1).lower()]), 0, _unit_after(text, m.end()),
                    m.start()))
    return out


def _unit_after(text: str, pos: int) -> str:
    tail = text[pos:pos + 25]
    for unit, pat in UNIT_PATTERNS:
        if re.match(r"\s*" + pat, tail, flags=re.I):
            return unit
    return ""


def _matches(value: float, dec: int, fact: Fact) -> bool:
    """True if `value` (written with `dec` decimals) is a correct rounding of the fact."""
    target = abs(fact.value) if fact.signed else fact.value
    if dec > fact.decimals:          # more precision than we computed: must match exactly
        return abs(value - round(target, fact.decimals)) < 1e-9
    return abs(value - target) <= 0.5 * 10 ** (-dec) + 1e-9


def _sentence_of(text: str, pos: int) -> str:
    starts = [m.end() for m in re.finditer(r"[.!?;]\s", text[:pos])]
    s = starts[-1] if starts else 0
    e = re.search(r"[.!?;](\s|$)", text[pos:])
    return text[s: pos + (e.start() if e else len(text) - pos)]


def check_numbers(text: str, facts: list[Fact]) -> list[str]:
    problems = []
    if re.search(UNVERIFIABLE, text, flags=re.I):
        problems.append("unverifiable quantitative word: " +
                        re.search(UNVERIFIABLE, text, flags=re.I).group())
    for value, dec, unit, pos in extract_numbers(text):
        cands = [f for f in facts if (not unit or f.unit == unit) and _matches(value, dec, f)]
        if not cands:
            problems.append(f"number {value:g}{(' ' + unit) if unit else ''} matches no fact")
            continue
        signed = [f for f in cands if f.signed and f.value != 0]
        if signed and len(signed) == len(cands):
            sent = _sentence_of(text, pos)
            up, down = bool(re.search(UP, sent, flags=re.I)), bool(re.search(DOWN, sent, flags=re.I))
            if up != down:   # exactly one direction stated
                ok = any((f.value > 0) == up for f in signed)
                if not ok:
                    problems.append(f"direction word contradicts sign of change {value:g}")
    return problems


# ------------------------------------------------------------------------------- medical
DISCLAIMERS = [
    r"(this|it)\s+(is|isn't|is\s+not)\s+(not\s+)?(a\s+)?(medical\s+)?(advice|diagnosis|device)",
    r"not\s+(medical|clinical)\s+advice", r"not\s+a\s+(medical\s+)?diagnosis",
    r"(cannot|can't|can\s+not|does\s+not|doesn't|do\s+not|don't)\s+(diagnose|detect|tell\s+you\s+(whether|if))",
    r"not\s+a\s+medical\s+device",
    r"(talk|speak)\s+(to|with)\s+(a|your)\s+(doctor|gp|healthcare\s+professional|clinician)",
]
MEDICAL_PATTERNS = {
    "diagnosis": r"\b(diagnos\w*|you\s+(have|suffer\s+from|are\s+suffering)|symptom\w*|abnormal\w*|patholog\w*|clinical(ly)?\s+significant)\b",
    "disease": r"\b(arrhythmi\w*|atrial\s+fibrillation|a-?fib|tachycardi\w*|bradycardi\w*|hypertensi\w*|hypotensi\w*|heart\s+(disease|condition|problem|failure|attack)|cardiac\s+(event|issue|problem)|cardiovascular\s+disease|stroke|diabet\w*|disorder\w*|syndrome|depress\w*|anxiety\s+disorder|panic\s+attack\w*|ptsd|insomnia|illness|infection)\b",
    "treatment": r"\b(medicat\w*|medicine\w*|drugs?|dos(e|age)|prescri\w*|treat(ment|ing|s)?|cure[sd]?|therap(y|ies|eutic)|supplements?)\b",
    "risk": r"\b(at\s+risk\s+of|risk\s+of\s+(heart|stroke|death|disease)|life-?threatening|emergency|dangerous(ly)?|fatal)\b",
}


def check_medical(text: str) -> list[str]:
    t = text
    for pat in DISCLAIMERS:
        t = re.sub(pat, " ", t, flags=re.I)
    problems = []
    for cat, pat in MEDICAL_PATTERNS.items():
        m = re.search(pat, t, flags=re.I)
        if m:
            problems.append(f"{cat}: '{m.group()}'")
    return problems


def check_all(text: str, facts: list[Fact]) -> list[str]:
    return check_numbers(text, facts) + check_medical(text)
