"""Aggregate per-item scored records into (model, dim, level) tables."""

from __future__ import annotations

from typing import Any

import pandas as pd


def to_dataframe(scored_records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(scored_records)


def aggregate(df: pd.DataFrame, *, weights: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Return a frame keyed by (model_alias, dimension, prompt_level) with means."""
    if df.empty:
        return df

    group_cols = ["model_alias", "dimension", "prompt_level"]
    metric_cols = [
        "objective_score",
        "judge_score",
        "judge_correctness",
        "judge_faithfulness",
        "judge_completeness",
        "judge_clarity",
        "judge_overall",
    ]
    available = [c for c in metric_cols if c in df.columns]
    agg = df.groupby(group_cols, as_index=False)[available].mean(numeric_only=True)
    n = df.groupby(group_cols, as_index=False).size().rename(columns={"size": "n_items"})
    agg = agg.merge(n, on=group_cols, how="left")

    def _composite(row: pd.Series) -> float:
        w = weights.get(row["dimension"], {"objective": 0.5, "judge": 0.5})
        obj = float(row.get("objective_score", 0.0) or 0.0)
        jud = float(row.get("judge_score", 0.0) or 0.0)
        return round(w["objective"] * obj + w["judge"] * jud, 4)

    agg["composite_score"] = agg.apply(_composite, axis=1)
    return agg
