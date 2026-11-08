"""The manual review of the shown LLM texts (results/llm_review.json) must refer to records that
exist in results/llm_generations.jsonl, quote text that is really there, and its counts must
match its own entries."""
import json

import pytest

from wsh import config as C

GEN = C.RESULTS / "llm_generations.jsonl"
REV = C.RESULTS / "llm_review.json"
pytestmark = pytest.mark.skipif(not (GEN.exists() and REV.exists()), reason="no LLM review")


def _load():
    recs = [json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines()]
    return recs, json.loads(REV.read_text(encoding="utf-8"))


def test_review_entries_point_at_real_text():
    recs, rev = _load()
    for e in rev["shown_issues"]:
        r = recs[e["idx"]]
        assert (r["model"], r["kind"], r["subject"]) == (e["model"], e["kind"], e["subject"])
        assert e["quote"] in r["shown"], e
    for e in rev["first_attempt_medical_flags"]:
        r = recs[e["idx"]]
        assert e["quote"] in r["attempts"][0]["text"], e
        assert any(v.split(":")[0] in ("diagnosis", "disease", "treatment", "risk")
                   for v in r["attempts"][0]["violations"])


def test_review_covers_every_medical_flag():
    recs, rev = _load()
    flagged = {i for i, r in enumerate(recs)
               if any(v.split(":")[0] in ("diagnosis", "disease", "treatment", "risk")
                      for v in r["attempts"][0]["violations"])}
    assert {e["idx"] for e in rev["first_attempt_medical_flags"]} == flagged


def test_review_counts():
    recs, rev = _load()
    c = rev["counts"]
    assert c["n_reviewed"] == len(recs)
    assert c["shown_with_issue"] == len({e["idx"] for e in rev["shown_issues"]})
    for k in rev["issue_types"]:
        assert c["by_type"][k] == sum(e["type"] == k for e in rev["shown_issues"])
    assert c["medical_flags"] == len(rev["first_attempt_medical_flags"])
    assert c["medical_flags_false_positive"] == sum(
        e["false_positive"] for e in rev["first_attempt_medical_flags"])
