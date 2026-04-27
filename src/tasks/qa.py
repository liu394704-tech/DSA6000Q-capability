"""QA task: builds prompts from QA items and parses model answers."""

from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass
from typing import Any


def build_context(item: dict[str, Any]) -> dict[str, Any]:
    """Return the placeholder dict for prompts.yaml::qa templates."""
    if item["type"] == "mcq":
        letters = string.ascii_uppercase
        choices_block = "\n".join(
            f"{letters[i]}) {c}" for i, c in enumerate(item["choices"])
        )
    else:
        choices_block = ""
    return {
        "question": item["question"],
        "choices_block": choices_block,
    }


_LETTER_RE = re.compile(r"\b([A-Z])\b")


def parse_answer(item: dict[str, Any], raw_text: str) -> str:
    """Extract a normalized predicted answer string from a model response.

    For multiple-choice items, returns the single uppercase letter (e.g. "B").
    For short-answer items, returns the trimmed first non-trivial line / JSON
    field. Returns "" if nothing parseable was found.
    """
    text = (raw_text or "").strip()
    if not text:
        return ""

    parsed_json: dict[str, Any] | None = None
    try:
        candidate = _extract_json_blob(text)
        if candidate:
            parsed_json = json.loads(candidate)
    except json.JSONDecodeError:
        parsed_json = None

    if parsed_json and isinstance(parsed_json, dict) and "answer" in parsed_json:
        ans = str(parsed_json["answer"]).strip()
        if item["type"] == "mcq":
            m = _LETTER_RE.search(ans.upper())
            return m.group(1) if m else ans.upper()[:1]
        return ans

    if item["type"] == "mcq":
        m = re.search(r"answer\s*[:=]\s*([A-Da-d])\b", text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
        # Strip a leading "Answer:" / "Final answer:" label if present so we
        # do not pick up the "A" in the word "Answer".
        stripped = re.sub(r"^[\s\-*]*(final\s+)?answer\s*[:=]\s*", "", text.strip(), flags=re.IGNORECASE)
        n_choices = len(item.get("choices", []))
        if n_choices:
            valid = set(string.ascii_uppercase[:n_choices])
            for ch in stripped.upper():
                if ch in valid:
                    return ch
        return ""
    else:
        # Short answer: prefer "Answer: ..." else first non-empty line.
        m = re.search(r"answer\s*[:=]\s*(.+)", text, re.IGNORECASE)
        if m:
            return m.group(1).strip().splitlines()[0].strip(" .\"'`")
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        return first_line.strip(" .\"'`")


def _extract_json_blob(text: str) -> str | None:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    m = re.search(r"\{[^{}]*\"answer\"[^{}]*\}", text, re.DOTALL)
    return m.group(0) if m else None


def normalize_short_answer(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\s\u00a0]+", " ", s)
    s = s.strip(string.punctuation + " ")
    # Strip common leading articles.
    for art in ("the ", "a ", "an "):
        if s.startswith(art):
            s = s[len(art):]
            break
    return s


def score_objective(item: dict[str, Any], pred: str) -> dict[str, Any]:
    """Compute objective metric(s) for a single QA item."""
    pred = (pred or "").strip()
    if item["type"] == "mcq":
        gold = item["answer"].strip().upper()
        pred_letter = pred.upper()[:1] if pred else ""
        correct = int(pred_letter == gold)
        return {"objective_score": float(correct), "exact_match": correct, "pred_norm": pred_letter, "gold_norm": gold}
    else:
        gold = normalize_short_answer(item["answer"])
        pred_n = normalize_short_answer(pred)
        em = int(pred_n == gold)
        # token-F1 (loose recall/precision over normalized tokens)
        gold_toks = gold.split()
        pred_toks = pred_n.split()
        if not gold_toks or not pred_toks:
            f1 = 0.0
        else:
            common: dict[str, int] = {}
            for t in pred_toks:
                if t in gold_toks:
                    common[t] = common.get(t, 0) + 1
            num_same = min(sum(common.values()), len(pred_toks), len(gold_toks))
            if num_same == 0:
                f1 = 0.0
            else:
                p = num_same / len(pred_toks)
                r = num_same / len(gold_toks)
                f1 = 2 * p * r / (p + r)
        # Composite objective: EM weighted heavier than F1.
        score = max(em, f1)
        return {
            "objective_score": float(score),
            "exact_match": em,
            "token_f1": round(f1, 4),
            "pred_norm": pred_n,
            "gold_norm": gold,
        }
