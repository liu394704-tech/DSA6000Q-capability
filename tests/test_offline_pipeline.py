"""Offline tests that don't require API access.

Run with:  python -m pytest -q   (or python tests/test_offline_pipeline.py)
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.prompts.builder import PromptBuilder
from src.tasks import coding as coding_task
from src.tasks import qa as qa_task
from src.tasks import summary as summary_task
from src.tasks.base import load_jsonl


class TestDatasets(unittest.TestCase):
    def test_qa_count(self) -> None:
        items = load_jsonl(ROOT / "data" / "qa" / "qa_items.jsonl")
        self.assertEqual(len(items), 40)
        for it in items:
            self.assertIn(it["type"], {"mcq", "short"})
            if it["type"] == "mcq":
                self.assertIn(it["answer"], "ABCDE")
                self.assertGreaterEqual(len(it["choices"]), 2)

    def test_coding_count(self) -> None:
        items = load_jsonl(ROOT / "data" / "coding" / "problems.jsonl")
        self.assertEqual(len(items), 40)
        for it in items:
            self.assertIn("function_name", it)
            self.assertIn("signature", it)
            self.assertGreaterEqual(len(it["tests"]), 2)

    def test_summary_count(self) -> None:
        items = load_jsonl(ROOT / "data" / "summary" / "docs.jsonl")
        self.assertEqual(len(items), 40)
        for it in items:
            self.assertGreater(len(it["document"].split()), 30)
            self.assertGreater(len(it["reference"].split()), 8)


class TestPrompts(unittest.TestCase):
    def setUp(self) -> None:
        self.builder = PromptBuilder.from_yaml(ROOT / "configs" / "prompts.yaml")

    def test_qa_levels_render(self) -> None:
        item = load_jsonl(ROOT / "data" / "qa" / "qa_items.jsonl")[0]
        ctx = qa_task.build_context(item)
        for level in ("L1", "L2", "L3", "L4"):
            text = self.builder.build("qa", level, ctx)
            self.assertIn(item["question"], text)
            self.assertGreater(len(text), 5)

    def test_coding_levels_render(self) -> None:
        item = load_jsonl(ROOT / "data" / "coding" / "problems.jsonl")[0]
        ctx = coding_task.build_context(item)
        for level in ("L1", "L2", "L3", "L4"):
            text = self.builder.build("coding", level, ctx)
            self.assertIn(item["function_name"], text)

    def test_summary_levels_render(self) -> None:
        item = load_jsonl(ROOT / "data" / "summary" / "docs.jsonl")[0]
        ctx = summary_task.build_context(item)
        for level in ("L1", "L2", "L3", "L4"):
            text = self.builder.build("summary", level, ctx)
            self.assertIn(item["document"][:30], text)


class TestQAScoring(unittest.TestCase):
    def test_mcq_correct(self) -> None:
        item = {
            "id": "x", "type": "mcq",
            "question": "Q?", "choices": ["a", "b", "c", "d"], "answer": "B",
        }
        parsed = qa_task.parse_answer(item, "Answer: B")
        self.assertEqual(parsed, "B")
        s = qa_task.score_objective(item, parsed)
        self.assertEqual(s["objective_score"], 1.0)

    def test_mcq_json(self) -> None:
        item = {"id": "x", "type": "mcq", "question": "Q?", "choices": ["a","b","c","d"], "answer": "B"}
        parsed = qa_task.parse_answer(item, '{"answer": "B"}')
        self.assertEqual(parsed, "B")

    def test_short_em(self) -> None:
        item = {"id": "x", "type": "short", "question": "Q?", "answer": "Au"}
        parsed = qa_task.parse_answer(item, "Au")
        s = qa_task.score_objective(item, parsed)
        self.assertEqual(s["objective_score"], 1.0)


class TestSummaryScoring(unittest.TestCase):
    def test_rouge_high_for_identical(self) -> None:
        item = {"id": "x", "document": "doc", "target_length_words": 10, "reference": "the quick brown fox jumps"}
        s = summary_task.score_objective(item, "the quick brown fox jumps")
        self.assertGreater(s["rouge1"], 0.95)
        self.assertGreater(s["rougeL"], 0.95)


class TestCodingSandbox(unittest.TestCase):
    def test_passes_correct_solution(self) -> None:
        item = load_jsonl(ROOT / "data" / "coding" / "problems.jsonl")[0]
        # code_001 = add(a, b)
        code = "def add(a, b):\n    return a + b\n"
        s = coding_task.score_objective(item, code)
        self.assertEqual(s["pass_at_1"], 1)
        self.assertEqual(s["objective_score"], 1.0)

    def test_extract_from_fenced_block(self) -> None:
        msg = "Here is my solution:\n```python\ndef add(a,b):\n    return a+b\n```\n"
        code = coding_task.extract_code(msg, "add")
        self.assertIn("def add", code)

    def test_fails_on_wrong_solution(self) -> None:
        item = load_jsonl(ROOT / "data" / "coding" / "problems.jsonl")[0]
        code = "def add(a, b):\n    return a - b\n"
        s = coding_task.score_objective(item, code)
        self.assertEqual(s["pass_at_1"], 0)
        self.assertLess(s["objective_score"], 0.6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
