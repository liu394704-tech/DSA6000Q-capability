"""Coding task: prompt context, code extraction, sandboxed test execution."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from typing import Any


def build_context(item: dict[str, Any]) -> dict[str, Any]:
    examples = item.get("examples", []) or []
    examples_block = "\n".join(
        f"  - {ex['input']} -> {ex['output']}" for ex in examples
    ) or "  (no examples provided)"
    return {
        "problem_statement": item["problem_statement"],
        "function_signature": item["signature"],
        "examples_block": examples_block,
    }


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(raw_text: str, function_name: str) -> str:
    """Return Python source code that should contain the target function.

    Strategy:
      1. If a fenced ```python block exists, use the largest one.
      2. Else if a fenced ``` block exists, use the largest one.
      3. Else use the entire text.
    """
    text = raw_text or ""
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        # Prefer one that mentions the function name.
        named = [b for b in blocks if f"def {function_name}" in b]
        chosen = max(named or blocks, key=len)
        return chosen.strip()
    return text.strip()


def run_tests(
    item: dict[str, Any],
    code: str,
    *,
    cpu_seconds: int = 5,
    wallclock_seconds: int = 8,
    memory_mb: int = 256,
) -> dict[str, Any]:
    """Run hidden unit tests against the candidate code in a subprocess sandbox.

    Returns a dict with at least: passed_count, total_count, pass_rate (0..1),
    and per-test pass/fail details. The candidate's code is run in a fresh
    Python interpreter; the test harness imports it and invokes the function.
    """
    fn_name = item["function_name"]
    tests = item.get("tests", []) or []
    if not tests:
        return {"passed_count": 0, "total_count": 0, "pass_rate": 0.0, "details": []}

    harness = _make_harness(fn_name, tests)

    with tempfile.TemporaryDirectory() as tmpdir:
        candidate_path = os.path.join(tmpdir, "candidate.py")
        harness_path = os.path.join(tmpdir, "run_tests.py")
        with open(candidate_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(harness_path, "w", encoding="utf-8") as f:
            f.write(harness)

        cmd = [sys.executable, "-I", harness_path]
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=wallclock_seconds,
                preexec_fn=_make_preexec(cpu_seconds, memory_mb) if os.name == "posix" else None,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            return {
                "passed_count": 0,
                "total_count": len(tests),
                "pass_rate": 0.0,
                "details": [{"index": i, "passed": False, "error": "wallclock_timeout"} for i in range(len(tests))],
                "timeout": True,
                "stderr": (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, (bytes, bytearray)) else (e.stderr or ""),
            }

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        # Harness prints a single JSON line on its last line.
        json_line = ""
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                json_line = line
                break
        if not json_line:
            return {
                "passed_count": 0,
                "total_count": len(tests),
                "pass_rate": 0.0,
                "details": [{"index": i, "passed": False, "error": "no_json_from_harness"} for i in range(len(tests))],
                "stdout": stdout[-2000:],
                "stderr": stderr[-2000:],
            }
        try:
            result = json.loads(json_line)
        except json.JSONDecodeError:
            return {
                "passed_count": 0,
                "total_count": len(tests),
                "pass_rate": 0.0,
                "details": [{"index": i, "passed": False, "error": "bad_json_from_harness"} for i in range(len(tests))],
                "stdout": stdout[-2000:],
                "stderr": stderr[-2000:],
            }

        details = result.get("details", [])
        passed = sum(1 for d in details if d.get("passed"))
        total = len(tests)
        return {
            "passed_count": passed,
            "total_count": total,
            "pass_rate": passed / total if total else 0.0,
            "details": details,
            "stderr": stderr[-1000:] if stderr else "",
        }


def _make_preexec(cpu_seconds: int, memory_mb: int):
    def _set_limits() -> None:  # pragma: no cover - exercised in subprocess
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            mem_bytes = memory_mb * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass
        except Exception:
            pass

    return _set_limits


def _make_harness(fn_name: str, tests: list[dict[str, Any]]) -> str:
    """Generate a small Python test harness as a string."""
    return textwrap.dedent(
        f"""
        import json, os, sys, traceback
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        sys.setrecursionlimit(10000)
        details = []
        try:
            import candidate
        except Exception as e:
            tb = traceback.format_exc()
            for i in range({len(tests)}):
                details.append({{"index": i, "passed": False, "error": "import_error", "trace": tb[-400:]}})
            print(json.dumps({{"details": details}}))
            sys.exit(0)

        fn = getattr(candidate, {fn_name!r}, None)
        if fn is None:
            for i in range({len(tests)}):
                details.append({{"index": i, "passed": False, "error": "missing_function"}})
            print(json.dumps({{"details": details}}))
            sys.exit(0)

        TESTS = {json.dumps(tests)}
        for i, t in enumerate(TESTS):
            try:
                args = eval(t["input"], {{"__builtins__": {{}}}}, {{}})
                if not isinstance(args, tuple):
                    args = (args,)
                got = fn(*args)
                ok = (got == t["expected"])
                details.append({{"index": i, "passed": bool(ok), "got": repr(got)[:200]}})
            except Exception:
                details.append({{"index": i, "passed": False, "error": "exception", "trace": traceback.format_exc()[-300:]}})
        print(json.dumps({{"details": details}}))
        """
    )


def score_objective(item: dict[str, Any], pred_text: str, *, sandbox_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = sandbox_cfg or {}
    code = extract_code(pred_text, item["function_name"])
    res = run_tests(
        item,
        code,
        cpu_seconds=int(cfg.get("cpu_seconds", 5)),
        wallclock_seconds=int(cfg.get("wallclock_seconds", 8)),
        memory_mb=int(cfg.get("memory_mb", 256)),
    )
    return {
        "objective_score": float(res["pass_rate"]),
        "passed_count": res["passed_count"],
        "total_count": res["total_count"],
        "pass_at_1": int(res["pass_rate"] >= 0.999),
        "extracted_code_len": len(code),
        "details": res["details"],
        "harness_stderr": res.get("stderr", ""),
    }
