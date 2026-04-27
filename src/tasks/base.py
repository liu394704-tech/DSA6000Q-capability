"""Common task abstractions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass
class TaskItem:
    id: str
    dimension: str  # "qa" | "coding" | "summary"
    raw: dict[str, Any]  # the original record from data/<dim>/*.jsonl

    def prompt_context(self) -> dict[str, Any]:
        raise NotImplementedError


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln} invalid JSON: {e}") from e
    return items


def take(items: Iterable[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    items = list(items)
    return items if limit is None else items[:limit]
