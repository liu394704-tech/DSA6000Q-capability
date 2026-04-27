"""End-to-end smoke test for the capability-eval pipeline.

What it does (in order):
  1. Verifies that RELAY_BASE_URL / RELAY_API_KEY are set; reports JUDGE_*.
  2. Pings each target model with a 1-token "ping" message and prints PASS/FAIL.
  3. Pings the judge model.
  4. Runs a tiny generation pass: 2 items per dimension x 2 prompt levels (L1, L4)
     across all listed models -> writes results/raw/raw_smoke_*.jsonl.
  5. Scores the raw file (objective + judge) -> results/scored/scored_smoke_*.jsonl.
  6. Builds a tiny report -> results/reports/report_smoke_*.

Exit code is 0 iff every connectivity check passes AND no scoring error rate
exceeds the threshold.

Usage:
  python scripts/smoke_test.py                  # default: 2 items, levels L1+L4
  python scripts/smoke_test.py --items 1        # even faster
  python scripts/smoke_test.py --no-judge       # skip judge to isolate target models
  python scripts/smoke_test.py --models gpt-4o-mini gemini-2.5-flash
  python scripts/smoke_test.py --skip-pipeline  # connectivity-only sanity check
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMRequestError, build_judge_client, build_relay_client  # noqa: E402
from src.llm.registry import load_models_config  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smoke-test the eval pipeline")
    p.add_argument("--items", type=int, default=2, help="Items per dimension")
    p.add_argument(
        "--levels",
        nargs="+",
        default=["L1", "L4"],
        choices=["L1", "L2", "L3", "L4"],
        help="Prompt levels to use during the smoke generation",
    )
    p.add_argument(
        "--dimensions",
        nargs="+",
        default=["qa", "coding", "summary"],
        choices=["qa", "coding", "summary"],
    )
    p.add_argument(
        "--models",
        nargs="*",
        help="Subset of model aliases to include (default: all)",
    )
    p.add_argument("--no-judge", action="store_true")
    p.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Only run connectivity pings; skip the small end-to-end pass",
    )
    p.add_argument(
        "--models-config",
        default=str(ROOT / "configs" / "models.yaml"),
    )
    return p.parse_args()


async def _ping_model(client, model_id: str) -> tuple[bool, str]:
    try:
        resp = await client.chat(
            model_id=model_id,
            messages=[
                {"role": "system", "content": "Reply with exactly the single word: pong"},
                {"role": "user", "content": "ping"},
            ],
            temperature=0.0,
            max_tokens=8,
        )
        snippet = (resp.text or "").strip().splitlines()[0][:40]
        return True, snippet or "(empty response)"
    except LLMRequestError as e:
        return False, str(e)[:300]
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:300]


async def _connectivity_checks(args: argparse.Namespace) -> tuple[bool, list[str]]:
    cfg = load_models_config(args.models_config)
    targets = cfg.targets
    if args.models:
        wanted = set(args.models)
        unknown = wanted - {t.alias for t in targets}
        if unknown:
            return False, [f"unknown model aliases: {sorted(unknown)}"]
        targets = [t for t in targets if t.alias in wanted]

    log: list[str] = []
    all_ok = True

    log.append("[1/3] Environment")
    for var in ("RELAY_BASE_URL", "RELAY_API_KEY"):
        present = "set" if os.environ.get(var) else "MISSING"
        log.append(f"  {var}: {present}")
        if present == "MISSING":
            all_ok = False
    for var in ("JUDGE_BASE_URL", "JUDGE_API_KEY"):
        present = "set" if os.environ.get(var) else "fallback to RELAY_*"
        log.append(f"  {var}: {present}")

    if not all_ok:
        return False, log

    log.append("")
    log.append("[2/3] Pinging target models (relay)")
    async with build_relay_client(per_model_concurrency=2) as client:
        for spec in targets:
            ok, info = await _ping_model(client, spec.model_id)
            tag = "PASS" if ok else "FAIL"
            log.append(f"  [{tag}] {spec.alias:<22}  ({spec.model_id})  -> {info}")
            if not ok:
                all_ok = False

    log.append("")
    log.append("[3/3] Pinging judge model")
    if args.no_judge:
        log.append("  --no-judge specified, skipping")
    else:
        async with build_judge_client(per_model_concurrency=2) as judge_client:
            ok, info = await _ping_model(judge_client, cfg.judge.model_id)
            tag = "PASS" if ok else "FAIL"
            log.append(f"  [{tag}] {cfg.judge.alias:<22}  ({cfg.judge.model_id})  -> {info}")
            if not ok:
                all_ok = False

    return all_ok, log


def _run_subprocess(cmd: list[str]) -> int:
    import subprocess

    print(f"\n$ {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


async def _main() -> int:
    args = _parse_args()
    load_dotenv()

    ok, log = await _connectivity_checks(args)
    print("\n".join(log))
    if not ok:
        print("\nSMOKE TEST FAILED at connectivity stage.")
        return 1
    print("\nConnectivity OK.")

    if args.skip_pipeline:
        print("Pipeline run skipped (--skip-pipeline).")
        return 0

    run_id = f"smoke_{time.strftime('%Y%m%d_%H%M%S')}"
    raw_dir = ROOT / "results" / "raw"
    scored_dir = ROOT / "results" / "scored"
    reports_dir = ROOT / "results" / "reports"
    for d in (raw_dir, scored_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    gen_cmd = [
        sys.executable,
        "-m",
        "src.runner.run_eval",
        "--limit",
        str(args.items),
        "--levels",
        *args.levels,
        "--dimensions",
        *args.dimensions,
        "--run-id",
        run_id,
    ]
    if args.models:
        gen_cmd += ["--models", *args.models]
    rc = _run_subprocess(gen_cmd)
    if rc != 0:
        print("\nSMOKE TEST FAILED during generation step.")
        return rc
    raw_path = raw_dir / f"raw_{run_id}.jsonl"

    score_cmd = [
        sys.executable,
        "-m",
        "src.runner.score_eval",
        "--raw",
        str(raw_path),
    ]
    if args.no_judge:
        score_cmd.append("--no-judge")
    rc = _run_subprocess(score_cmd)
    if rc != 0:
        print("\nSMOKE TEST FAILED during scoring step.")
        return rc
    scored_path = scored_dir / f"scored_{run_id}.jsonl"

    report_cmd = [
        sys.executable,
        "-m",
        "src.report.make_report",
        "--scored",
        str(scored_path),
    ]
    rc = _run_subprocess(report_cmd)
    if rc != 0:
        print("\nSMOKE TEST FAILED during report step.")
        return rc

    print("\nSMOKE TEST PASSED.")
    print(f"  raw     : {raw_path}")
    print(f"  scored  : {scored_path}")
    print(f"  reports : {reports_dir}/report_{run_id}*")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
