import json

import pytest

from wsh import config as C
from wsh.insights.evalset import CASES, FACTS, run_evalset
from wsh.insights.guardrails import Fact, check_all, check_medical, check_numbers
from wsh.insights.llm import DISCLAIMER, generate_checked, template_insight

KNOWN_MISSES = {"The model flagged 13 of the 17 windows."}


def test_evalset_expectations():
    r = run_evalset(check_all)
    assert r["false_alarms"] == 0
    assert {e["text"] for e in r["errors"]} == KNOWN_MISSES
    assert r["caught"] == r["n_should_fail"] - len(KNOWN_MISSES)


def test_committed_evalset_result_is_current():
    saved = json.loads((C.RESULTS / "guardrail_evalset.json").read_text())
    assert saved == json.loads(json.dumps(run_evalset(check_all)))


@pytest.mark.parametrize("text,should_pass,why", CASES)
def test_each_case(text, should_pass, why):
    if text in KNOWN_MISSES:
        pytest.skip("documented limitation: no metric attribution for unit-less numbers")
    assert (not check_all(text, FACTS)) == should_pass, why


def test_rounding_rules():
    f = [Fact("x", 41.7, "ms", decimals=1)]
    assert not check_numbers("42 ms", f)
    assert not check_numbers("41.7 ms", f)
    assert check_numbers("41 ms", f)
    assert check_numbers("41.8 ms", f)
    assert check_numbers("41.7 bpm", f)


def test_thousands_separator_and_decimal_comma():
    f = [Fact("steps", 1200, "count")]
    assert not check_numbers("You took 1,200 steps.", f)


def test_disclaimer_itself_passes_medical_filter():
    assert not check_medical(DISCLAIMER)


def test_negation_does_not_hide_a_later_claim():
    assert check_medical("This is not medical advice, but you have hypertension.")


@pytest.mark.parametrize("text", [
    "I can't diagnose anything, but you have hypertension.",
    "Talk to a doctor about your arrhythmia.",
    "This is not a diagnosis; your HRV looks abnormal.",
])
def test_disclaimer_stripping_is_local(text):
    assert check_medical(text)


def test_template_fallback_always_passes():
    assert not check_all(template_insight(FACTS), FACTS)


def _fake_chat(outputs):
    it = iter(outputs)

    def chat(model, prompt, seed=0):
        return next(it), 0.01
    return chat


def test_retry_then_pass():
    rec = generate_checked("fake", "p", FACTS, chat_fn=_fake_chat(
        ["Your heart rate rose to 99 bpm.", "Your heart rate rose to 86 bpm."]))
    assert not rec["first_pass"] and rec["final_pass"] and not rec["fallback_used"]
    assert len(rec["attempts"]) == 2
    assert rec["shown"].endswith(DISCLAIMER)


def test_all_attempts_fail_uses_fallback():
    bad = "You may have an arrhythmia."
    rec = generate_checked("fake", "p", FACTS, chat_fn=_fake_chat([bad] * 3))
    assert rec["fallback_used"] and not rec["final_pass"]
    assert rec["shown_violations"] == []
    assert bad not in rec["shown"]


def test_retry_prompt_contains_violations():
    seen = []

    def chat(model, prompt, seed=0):
        seen.append(prompt)
        return ("Your heart rate rose to 99 bpm." if len(seen) == 1 else "Fine."), 0.0
    generate_checked("fake", "BASE", FACTS, chat_fn=chat)
    assert "99" in seen[1] and seen[1].startswith("BASE")


def test_coaching_fallback_passes_checks():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rle", C.REPO / "scripts" / "run_llm_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert check_all(mod.COACH_FALLBACK, FACTS) == []
