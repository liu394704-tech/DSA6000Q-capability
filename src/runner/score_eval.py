"""Score a raw generation file: compute objective metrics and judge ratings.

Usage:
  python -m src.runner.score_eval --raw results/raw/raw_<id>.jsonl

Outputs:
  results/scored/scored_<id>.jsonl
  results/scored/scored_<id>.csv
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from tqdm.asyncio import tqdm_asyncio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.llm.client import build_judge_client  # noqa: E402
from src.llm.registry import load_models_config, load_yaml  # noqa: E402
from src.scoring.judge import judge_one, question_text_for, reference_text_for  # noqa: E402
from src.tasks import coding as coding_task  # noqa: E402
from src.tasks import qa as qa_task  # noqa: E402
from src.tasks import summary as summary_task  # noqa: E402
from src.tasks.base import load_jsonl  # noqa: E402

DIM_DATA = {
    "qa": ROOT / "data" / "qa" / "qa_items.jsonl",
    "coding": ROOT / "data" / "coding" / "problems.jsonl",
    "summary": ROOT / "data" / "summary" / "docs.jsonl",
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score raw eval generations")
    p.add_argument("--raw", required=True, help="Path to raw_*.jsonl")
    p.add_argument("--config", default=str(ROOT / "configs" / "eval.yaml"))
    p.add_argument("--models-config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument(
        "--no-judge",
        action="store_true",
        help="Compute only objective metrics (skip judge model calls)",
    )
    p.add_argument(
        "--judge-concurrency",
        type=int,
        default=8,
        help="Maximum concurrent judge requests",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Override scored output dir (default: results/scored)",
    )
    return p.parse_args()


def _load_items_index() -> dict[str, dict[str, dict[str, Any]]]:
    """Return {dimension: {item_id: item}} for fast lookup."""
    idx: dict[str, dict[str, dict[str, Any]]] = {}
    for dim, path in DIM_DATA.items():
        idx[dim] = {it["id"]: it for it in load_jsonl(path)}
    return idx


def _objective(dimension: str, item: dict[str, Any], pred_text: str, eval_cfg: dict[str, Any]) -> dict[str, Any]:
    if dimension == "qa":
        parsed = qa_task.parse_answer(item, pred_text)
        return {"prediction_parsed": parsed, **qa_task.score_objective(item, parsed)}
    if dimension == "coding":
        return coding_task.score_objective(
            item, pred_text, sandbox_cfg=eval_cfg.get("coding_sandbox", {})
        )
    if dimension == "summary":
        return summary_task.score_objective(item, pred_text)
    raise ValueError(dimension)


async def _score_async(args: argparse.Namespace) -> Path:
    load_dotenv()
    eval_cfg = load_yaml(args.config)
    models_cfg = load_models_config(args.models_config)
    items_idx = _load_items_index()

    raw_path = Path(args.raw)
    if not raw_path.exists():
        raise SystemExit(f"raw file not found: {raw_path}")
    out_dir = Path(args.out_dir or eval_cfg["paths"]["scored_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = raw_path.stem.replace("raw_", "scored_")
    scored_path = out_dir / f"{stem}.jsonl"
    csv_path = out_dir / f"{stem}.csv"

    raw_records = load_jsonl(raw_path)
    print(f"[score] loaded {len(raw_records)} raw records from {raw_path}")

    enriched: list[dict[str, Any]] = []
    for r in raw_records:
        dim = r["dimension"]
        item = items_idx[dim].get(r["item_id"])
        if item is None:
            r2 = dict(r)
            r2["objective_score"] = 0.0
            r2["scoring_error"] = f"item_id {r['item_id']} not found"
            enriched.append(r2)
            continue
        if not r.get("ok") or not r.get("response_text"):
            r2 = dict(r)
            r2["objective_score"] = 0.0
            r2["scoring_error"] = r.get("error") or "empty_response"
            enriched.append(r2)
            continue
        try:
            obj = _objective(dim, item, r["response_text"], eval_cfg)
            r2 = {**r, **obj}
        except Exception as e:  # noqa: BLE001
            r2 = dict(r)
            r2["objective_score"] = 0.0
            r2["scoring_error"] = f"objective_exception: {e}"
        enriched.append(r2)

    if args.no_judge:
        _write_outputs(enriched, scored_path, csv_path)
        print(f"[score] objective-only scoring complete -> {scored_path}")
        return scored_path

    judge_spec = models_cfg.judge
    judge_cfg = eval_cfg.get("judge", {})
    seed = eval_cfg.get("generation", {}).get("seed")
    sem = asyncio.Semaphore(args.judge_concurrency)

    async with build_judge_client(
        timeout_s=float(eval_cfg.get("generation", {}).get("request_timeout_s", 120)),
        max_retries=int(eval_cfg.get("generation", {}).get("max_retries", 4)),
        per_model_concurrency=args.judge_concurrency,
    ) as judge_client:

        async def _run_one(rec: dict[str, Any]) -> dict[str, Any]:
            if rec.get("scoring_error"):
                return rec
            dim = rec["dimension"]
            item = items_idx[dim][rec["item_id"]]
            async with sem:
                try:
                    j = await judge_one(
                        judge_client,
                        judge_spec,
                        dimension=dim,
                        question_text=question_text_for(dim, item),
                        reference_text=reference_text_for(dim, item),
                        candidate_response=rec["response_text"],
                        seed=seed,
                    )
                    return {**rec, **j}
                except Exception as e:  # noqa: BLE001
                    return {**rec, "scoring_error": f"judge_exception: {e}"}

        tasks = [_run_one(r) for r in enriched]
        results: list[dict[str, Any]] = []
        for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="judge"):
            results.append(await coro)

    _write_outputs(results, scored_path, csv_path)
    print(f"[score] complete -> {scored_path}")
    print(f"[score] csv      -> {csv_path}")
    return scored_path


def _write_outputs(records: list[dict[str, Any]], jsonl_path: Path, csv_path: Path) -> None:
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame(records)
    drop_cols = [c for c in ("prompt", "response_text", "details", "judge_raw_text") if c in df.columns]
    df_csv = df.drop(columns=drop_cols, errors="ignore")
    df_csv.to_csv(csv_path, index=False)


def main() -> None:
    args = _parse_args()
    asyncio.run(_score_async(args))


if __name__ == "__main__":
    main()
