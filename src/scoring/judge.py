"""Judge model integration: blind 1-5 rubric scoring across 5 dimensions."""

from __future__ import annotations

import json
import re
from typing import Any

from src.llm.client import OpenAICompatibleClient
from src.llm.registry import ModelSpec


JUDGE_SYSTEM = (
    "You are an impartial evaluator scoring a model's response on an academic "
    "benchmark. You will not know which model produced the response or what "
    "prompting style was used. Be consistent and concise."
)


def _judge_user_template(dimension: str) -> str:
    if dimension == "qa":
        return (
            "Task type: Knowledge Question Answering.\n\n"
            "Question:\n{question}\n\n"
            "Reference answer (gold):\n{reference}\n\n"
            "Candidate response:\n<<<RESPONSE_BEGIN>>>\n{response}\n<<<RESPONSE_END>>>\n\n"
            "Score the candidate on 5 sub-dimensions, integers 1-5 inclusive:\n"
            "  - correctness: does the answer match the gold meaning?\n"
            "  - faithfulness: does it avoid fabricating facts?\n"
            "  - completeness: does it directly address the question?\n"
            "  - clarity: is it clear and well-formatted?\n"
            "  - overall: holistic quality.\n\n"
            "Return STRICT JSON only:\n"
            "{{\"correctness\": int, \"faithfulness\": int, \"completeness\": int, \"clarity\": int, \"overall\": int, \"rationale\": \"...\"}}"
        )
    if dimension == "coding":
        return (
            "Task type: Python Coding.\n\n"
            "Problem:\n{question}\n\n"
            "Reference notes (function name, signature, expected behavior):\n{reference}\n\n"
            "Candidate response (may include code or prose):\n<<<RESPONSE_BEGIN>>>\n{response}\n<<<RESPONSE_END>>>\n\n"
            "Score the candidate on 5 sub-dimensions, integers 1-5 inclusive:\n"
            "  - correctness: does the code likely satisfy the spec and edge cases?\n"
            "  - faithfulness: does it follow the required signature and constraints (e.g. stdlib only)?\n"
            "  - completeness: does it cover edge cases discussed in the prompt?\n"
            "  - clarity: readability, naming, structure.\n"
            "  - overall: holistic engineering quality.\n\n"
            "Return STRICT JSON only:\n"
            "{{\"correctness\": int, \"faithfulness\": int, \"completeness\": int, \"clarity\": int, \"overall\": int, \"rationale\": \"...\"}}"
        )
    if dimension == "summary":
        return (
            "Task type: Document Summarization.\n\n"
            "Source document:\n{question}\n\n"
            "Reference summary (one valid summary; not the only correct one):\n{reference}\n\n"
            "Candidate summary:\n<<<RESPONSE_BEGIN>>>\n{response}\n<<<RESPONSE_END>>>\n\n"
            "Score the candidate on 5 sub-dimensions, integers 1-5 inclusive:\n"
            "  - correctness: does it accurately reflect the source?\n"
            "  - faithfulness: free of hallucinated or external content?\n"
            "  - completeness: does it cover the key points?\n"
            "  - clarity: fluent, concise, coherent?\n"
            "  - overall: holistic summary quality.\n\n"
            "Return STRICT JSON only:\n"
            "{{\"correctness\": int, \"faithfulness\": int, \"completeness\": int, \"clarity\": int, \"overall\": int, \"rationale\": \"...\"}}"
        )
    raise ValueError(f"unknown dimension {dimension!r}")


def _extract_json(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    if not text:
        return None
    if text.startswith("{") and text.endswith("}"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _coerce_score(x: Any) -> int:
    try:
        v = int(round(float(x)))
    except (TypeError, ValueError):
        return 0
    return max(1, min(5, v))


async def judge_one(
    client: OpenAICompatibleClient,
    judge_spec: ModelSpec,
    *,
    dimension: str,
    question_text: str,
    reference_text: str,
    candidate_response: str,
    seed: int | None = None,
) -> dict[str, Any]:
    user = _judge_user_template(dimension).format(
        question=question_text,
        reference=reference_text,
        response=candidate_response,
    )
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]
    resp = await client.chat(
        model_id=judge_spec.model_id,
        messages=messages,
        temperature=judge_spec.temperature,
        max_tokens=judge_spec.max_tokens,
        seed=seed,
    )
    parsed = _extract_json(resp.text) or {}
    out = {
        "judge_correctness": _coerce_score(parsed.get("correctness")),
        "judge_faithfulness": _coerce_score(parsed.get("faithfulness")),
        "judge_completeness": _coerce_score(parsed.get("completeness")),
        "judge_clarity": _coerce_score(parsed.get("clarity")),
        "judge_overall": _coerce_score(parsed.get("overall")),
        "judge_rationale": str(parsed.get("rationale", ""))[:800],
        "judge_raw_text": resp.text[:2000],
        "judge_model_id": judge_spec.model_id,
        "judge_latency_s": round(resp.latency_s, 3),
        "judge_parse_ok": int(bool(parsed)),
    }
    # judge_score: average of the 5 rubric scores normalized to 0..1
    sub = [
        out["judge_correctness"],
        out["judge_faithfulness"],
        out["judge_completeness"],
        out["judge_clarity"],
        out["judge_overall"],
    ]
    out["judge_score"] = round((sum(sub) / 5.0 - 1.0) / 4.0, 4)
    return out


def question_text_for(dimension: str, item: dict[str, Any]) -> str:
    if dimension == "qa":
        if item["type"] == "mcq":
            return item["question"] + "\n" + "\n".join(
                f"{chr(ord('A') + i)}) {c}" for i, c in enumerate(item["choices"])
            )
        return item["question"]
    if dimension == "coding":
        return f"{item['problem_statement']}\n\nRequired signature: {item['signature']}"
    if dimension == "summary":
        return item["document"]
    raise ValueError(dimension)


def reference_text_for(dimension: str, item: dict[str, Any]) -> str:
    if dimension == "qa":
        if item["type"] == "mcq":
            ans_letter = item["answer"]
            idx = ord(ans_letter) - ord("A")
            choice_text = item["choices"][idx] if 0 <= idx < len(item["choices"]) else ""
            return f"{ans_letter}) {choice_text}"
        return str(item["answer"])
    if dimension == "coding":
        return (
            f"function_name={item['function_name']}; "
            f"signature={item['signature']}; "
            f"problem must satisfy hidden unit tests."
        )
    if dimension == "summary":
        return item.get("reference", "")
    raise ValueError(dimension)
