"""Main eval runner: dispatch (model x dimension x prompt_level x item) generations.

Output: results/raw/raw_<run_id>.jsonl, one record per generation, plus an
errors.jsonl alongside it. Scoring is performed in a separate step so that the
expensive generations are checkpointed before judging.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm.asyncio import tqdm_asyncio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMRequestError, build_relay_client  # noqa: E402
from src.llm.registry import ModelSpec, ModelsConfig, load_models_config, load_yaml  # noqa: E402
from src.prompts.builder import PromptBuilder  # noqa: E402
from src.tasks import coding as coding_task  # noqa: E402
from src.tasks import qa as qa_task  # noqa: E402
from src.tasks import summary as summary_task  # noqa: E402
from src.tasks.base import load_jsonl, take  # noqa: E402

DIM_DATA = {
    "qa": ROOT / "data" / "qa" / "qa_items.jsonl",
    "coding": ROOT / "data" / "coding" / "problems.jsonl",
    "summary": ROOT / "data" / "summary" / "docs.jsonl",
}
DIM_CONTEXT = {
    "qa": qa_task.build_context,
    "coding": coding_task.build_context,
    "summary": summary_task.build_context,
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run capability eval generations")
    p.add_argument("--config", default=str(ROOT / "configs" / "eval.yaml"))
    p.add_argument("--models-config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument("--prompts-config", default=str(ROOT / "configs" / "prompts.yaml"))
    p.add_argument(
        "--dimensions",
        nargs="+",
        default=["qa", "coding", "summary"],
        choices=["qa", "coding", "summary"],
    )
    p.add_argument(
        "--levels",
        nargs="+",
        default=["L1", "L2", "L3", "L4"],
        choices=["L1", "L2", "L3", "L4"],
    )
    p.add_argument(
        "--models",
        nargs="*",
        help="Optional list of model aliases to include (default: all)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="If set, override samples_per_dim with this small N (useful for smoke tests)",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Tag used in output filenames; defaults to a timestamp",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Override raw output directory (default: results/raw)",
    )
    p.add_argument("--dry-run", action="store_true", help="Render prompts but skip API calls")
    return p.parse_args()


async def _generate_one(
    client,
    spec: ModelSpec,
    *,
    dimension: str,
    level: str,
    item: dict[str, Any],
    prompt: str,
    seed: int | None,
) -> dict[str, Any]:
    messages = [{"role": "user", "content": prompt}]
    record: dict[str, Any] = {
        "model_alias": spec.alias,
        "model_id": spec.model_id,
        "dimension": dimension,
        "prompt_level": level,
        "item_id": item["id"],
        "prompt": prompt,
    }
    try:
        resp = await client.chat(
            model_id=spec.model_id,
            messages=messages,
            temperature=spec.temperature,
            max_tokens=spec.max_tokens,
            seed=seed,
        )
        record.update(
            {
                "response_text": resp.text,
                "latency_s": round(resp.latency_s, 3),
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "ok": True,
                "error": None,
            }
        )
    except LLMRequestError as e:
        record.update(
            {
                "response_text": "",
                "latency_s": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "ok": False,
                "error": str(e)[:1500],
            }
        )
    return record


async def _run(args: argparse.Namespace) -> Path:
    load_dotenv()
    eval_cfg = load_yaml(args.config)
    models_cfg: ModelsConfig = load_models_config(args.models_config)
    builder = PromptBuilder.from_yaml(args.prompts_config)

    target_specs: list[ModelSpec] = list(models_cfg.targets)
    if args.models:
        wanted = set(args.models)
        missing = wanted - {s.alias for s in target_specs}
        if missing:
            raise SystemExit(f"unknown model aliases: {sorted(missing)}")
        target_specs = [s for s in target_specs if s.alias in wanted]

    samples_per_dim = eval_cfg["samples_per_dim"]
    if args.limit is not None:
        samples_per_dim = {d: args.limit for d in samples_per_dim}

    gen_cfg = eval_cfg.get("generation", {})
    seed = gen_cfg.get("seed")

    items_by_dim: dict[str, list[dict[str, Any]]] = {}
    for dim in args.dimensions:
        items_by_dim[dim] = take(load_jsonl(DIM_DATA[dim]), samples_per_dim[dim])

    out_dir = Path(args.out_dir or eval_cfg["paths"]["raw_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"raw_{run_id}.jsonl"
    err_path = out_dir / f"errors_{run_id}.jsonl"

    plan: list[tuple[ModelSpec, str, str, dict[str, Any], str]] = []
    for spec in target_specs:
        for dim in args.dimensions:
            for level in args.levels:
                for item in items_by_dim[dim]:
                    ctx = DIM_CONTEXT[dim](item)
                    prompt = builder.build(dim, level, ctx)
                    plan.append((spec, dim, level, item, prompt))

    total = len(plan)
    print(
        f"[runner] run_id={run_id} models={[s.alias for s in target_specs]} "
        f"dims={args.dimensions} levels={args.levels} items_per_dim="
        f"{ {d: len(v) for d, v in items_by_dim.items()} } total_calls={total}"
    )
    print(f"[runner] writing raw -> {out_path}")
    print(f"[runner] writing errors -> {err_path}")

    if args.dry_run:
        with open(out_path, "w", encoding="utf-8") as f:
            for spec, dim, level, item, prompt in plan[:5]:
                rec = {
                    "model_alias": spec.alias,
                    "model_id": spec.model_id,
                    "dimension": dim,
                    "prompt_level": level,
                    "item_id": item["id"],
                    "prompt": prompt,
                    "ok": False,
                    "error": "dry_run",
                    "response_text": "",
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[runner] dry-run: wrote {min(5, total)} sample prompt records (no API calls)")
        return out_path

    timeout = float(gen_cfg.get("request_timeout_s", 120))
    max_retries = int(gen_cfg.get("max_retries", 4))
    per_model = int(eval_cfg.get("concurrency", {}).get("per_model", 4))
    global_concurrency = int(eval_cfg.get("concurrency", {}).get("global", 16))
    global_sem = asyncio.Semaphore(global_concurrency)

    n_ok = 0
    n_err = 0
    async with build_relay_client(
        timeout_s=timeout,
        max_retries=max_retries,
        per_model_concurrency=per_model,
    ) as client:
        out_f = open(out_path, "w", encoding="utf-8")
        err_f = open(err_path, "w", encoding="utf-8")

        async def _wrapped(spec, dim, level, item, prompt):
            async with global_sem:
                return await _generate_one(
                    client, spec, dimension=dim, level=level, item=item, prompt=prompt, seed=seed
                )

        try:
            tasks = [
                _wrapped(spec, dim, level, item, prompt)
                for spec, dim, level, item, prompt in plan
            ]
            for coro in tqdm_asyncio.as_completed(tasks, total=total, desc="generations"):
                rec = await coro
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                if rec["ok"]:
                    n_ok += 1
                else:
                    n_err += 1
                    err_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    err_f.flush()
        finally:
            out_f.close()
            err_f.close()

    print(f"[runner] done. ok={n_ok} err={n_err}")
    return out_path


def main() -> None:
    args = _parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
