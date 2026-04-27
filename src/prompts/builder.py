"""Render prompt templates for (dimension, level) using item-specific context."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

VALID_DIMENSIONS = ("qa", "coding", "summary")
VALID_LEVELS = ("L1", "L2", "L3", "L4")


class PromptBuilder:
    def __init__(self, templates: dict[str, dict[str, str]]) -> None:
        for dim in VALID_DIMENSIONS:
            if dim not in templates:
                raise ValueError(f"prompts.yaml missing dimension '{dim}'")
            for lv in VALID_LEVELS:
                if lv not in templates[dim]:
                    raise ValueError(f"prompts.yaml missing {dim}.{lv}")
        self._templates = templates

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PromptBuilder":
        with open(path, "r", encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    def build(self, dimension: str, level: str, context: dict[str, Any]) -> str:
        if dimension not in VALID_DIMENSIONS:
            raise ValueError(f"unknown dimension {dimension!r}")
        if level not in VALID_LEVELS:
            raise ValueError(f"unknown level {level!r}")
        tpl = self._templates[dimension][level]
        try:
            return tpl.format(**context)
        except KeyError as e:
            raise KeyError(
                f"missing placeholder {e!s} in context for {dimension}/{level}"
            ) from e
