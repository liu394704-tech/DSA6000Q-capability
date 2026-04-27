"""Loads model + eval configuration from YAML files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    model_id: str
    display_name: str
    provider: str  # "relay" | "judge"
    max_tokens: int
    temperature: float


@dataclass(frozen=True)
class ModelsConfig:
    targets: list[ModelSpec]
    judge: ModelSpec


def _to_spec(d: dict[str, Any]) -> ModelSpec:
    return ModelSpec(
        alias=d["alias"],
        model_id=d["model_id"],
        display_name=d.get("display_name", d["alias"]),
        provider=d.get("provider", "relay"),
        max_tokens=int(d.get("max_tokens", 1024)),
        temperature=float(d.get("temperature", 0.0)),
    )


def load_models_config(path: str | Path) -> ModelsConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    targets = [_to_spec(x) for x in data["targets"]]
    judge = _to_spec(data["judge"])
    return ModelsConfig(targets=targets, judge=judge)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
