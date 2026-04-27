"""Summary task: prompt context, parsing, and ROUGE-based objective scoring."""

from __future__ import annotations

import json
import re
from typing import Any

from rouge_score import rouge_scorer

_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def build_context(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "document": item["document"],
        "target_length_words": int(item.get("target_length_words", 50)),
    }


_JSON_RE = re.compile(r"\{[^{}]*\"summary\"[^{}]*\}", re.DOTALL)


def parse_summary(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        return ""
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "summary" in obj:
                return str(obj["summary"]).strip()
        except json.JSONDecodeError:
            pass
    m = _JSON_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "summary" in obj:
                return str(obj["summary"]).strip()
        except json.JSONDecodeError:
            pass
    # Strip leading "Summary:" labels if present.
    text = re.sub(r"^\s*summary\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def _word_count(s: str) -> int:
    return len([t for t in s.split() if t])


def score_objective(item: dict[str, Any], pred_text: str) -> dict[str, Any]:
    pred = parse_summary(pred_text)
    ref = item.get("reference", "") or ""
    target = int(item.get("target_length_words", 50))

    scores = _SCORER.score(ref, pred)
    rouge1 = scores["rouge1"].fmeasure
    rouge2 = scores["rouge2"].fmeasure
    rougeL = scores["rougeL"].fmeasure

    pred_wc = _word_count(pred)
    lo, hi = 0.5 * target, 1.5 * target
    length_ok = int(pred_wc > 0 and lo <= pred_wc <= hi)

    objective = 0.5 * rougeL + 0.3 * rouge1 + 0.2 * (1.0 if length_ok else 0.0)

    return {
        "objective_score": round(float(objective), 4),
        "rouge1": round(float(rouge1), 4),
        "rouge2": round(float(rouge2), 4),
        "rougeL": round(float(rougeL), 4),
        "length_words": pred_wc,
        "target_words": target,
        "length_ok": length_ok,
        "parsed_summary": pred[:1000],
    }
