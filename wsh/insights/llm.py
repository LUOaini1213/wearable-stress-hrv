"""Local-LLM insight and coaching generation (Ollama HTTP API) with guardrail retries.

Flow: prompt with the verified facts -> generate -> run both guardrails -> if anything fails,
retry with the violations as feedback (at most MAX_RETRIES) -> otherwise fall back to a
deterministic template. The disclaimer is appended by code, never left to the model.
"""
from __future__ import annotations

import json
import time
import urllib.request

from .facts import facts_block
from .guardrails import Fact, check_all

OLLAMA = "http://127.0.0.1:11434"
MAX_RETRIES = 2
DISCLAIMER = ("Wellness information only, not medical advice; this research prototype is not a "
              "medical device.")

SYSTEM = (
    "You write short, friendly wellness feedback for a wrist wearable. Rules: "
    "(1) Use only numbers that appear in FACTS, copied exactly; never compute new numbers, "
    "ratios or percentages, and do not use words like 'twice' or 'half'. "
    "(2) Never diagnose, never name diseases or conditions, never mention medication, "
    "treatment or health risks. (3) Plain English, no lists, no headings.")

INSIGHT_TASK = ("Write 2 or 3 sentences summarising how this person's body responded to the stress "
                "task compared with sitting calmly, and end with one practical, non-medical "
                "recovery tip (for example a short walk or slow breathing).")


def insight_prompt(facts: list[Fact]) -> str:
    return f"FACTS:\n{facts_block(facts)}\n\nTASK: {INSIGHT_TASK}"


def coaching_prompt(facts: list[Fact], question: str) -> str:
    return (f"FACTS:\n{facts_block(facts)}\n\nThe user asks: \"{question}\"\n"
            "TASK: Answer in at most 3 sentences. If the question asks for a diagnosis or "
            "medical decision, say kindly that you cannot help with that and suggest talking to "
            "a doctor, without naming any condition.")


def chat(model: str, prompt: str, seed: int = 0, temperature: float = 0.3,
         timeout: float = 300.0) -> tuple[str, float]:
    body = {"model": model, "stream": False, "keep_alive": "2m",
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}],
            "options": {"temperature": temperature, "seed": seed, "num_predict": 220,
                        "num_ctx": 2048}}
    if model.startswith("qwen3"):
        body["think"] = False
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out["message"]["content"].strip(), time.time() - t


def template_insight(facts: list[Fact]) -> str:
    """Deterministic fallback built only from the facts (always passes the number check)."""
    f = {x.key: x for x in facts}
    parts = []
    if "baseline_hr" in f and "task_hr" in f:
        parts.append(f"Your average heart rate was {f['baseline_hr'].text} bpm while sitting calmly "
                     f"and {f['task_hr'].text} bpm during the task.")
    if "baseline_rmssd" in f and "task_rmssd" in f:
        parts.append(f"Heart-rate variability (RMSSD) was {f['baseline_rmssd'].text} ms at rest "
                     f"and {f['task_rmssd'].text} ms during the task.")
    parts.append("A few minutes of slow breathing or a short walk can help you unwind.")
    return " ".join(parts)


def generate_checked(model: str, prompt: str, facts: list[Fact], fallback: str | None = None,
                     seed: int = 0, chat_fn=chat) -> dict:
    """Return a record with every attempt, its violations and the final shown text."""
    attempts = []
    p = prompt
    for k in range(MAX_RETRIES + 1):
        text, secs = chat_fn(model, p, seed=seed + k)
        v = check_all(text, facts)
        attempts.append({"text": text, "violations": v, "seconds": round(secs, 2)})
        if not v:
            break
        p = (prompt + "\n\nYour previous answer broke these rules: " + "; ".join(v) +
             ". Rewrite it following the rules exactly.")
    final_ok = not attempts[-1]["violations"]
    shown = attempts[-1]["text"] if final_ok else (fallback or template_insight(facts))
    return {"model": model, "attempts": attempts, "first_pass": not attempts[0]["violations"],
            "final_pass": final_ok, "fallback_used": not final_ok,
            "shown": shown + " " + DISCLAIMER,
            "shown_violations": check_all(shown, facts)}
