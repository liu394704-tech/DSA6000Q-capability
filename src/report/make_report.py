"""Aggregate a scored file into tables, plots, and a Markdown summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.llm.registry import load_yaml  # noqa: E402
from src.scoring.aggregate import aggregate  # noqa: E402
from src.tasks.base import load_jsonl  # noqa: E402

sns.set_theme(style="whitegrid", context="talk")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate report from scored eval data")
    p.add_argument("--scored", required=True, help="Path to scored_*.jsonl")
    p.add_argument("--config", default=str(ROOT / "configs" / "eval.yaml"))
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    eval_cfg = load_yaml(args.config)
    weights = eval_cfg["composite_weights"]

    scored_path = Path(args.scored)
    out_dir = Path(args.out_dir or eval_cfg["paths"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = scored_path.stem.replace("scored_", "report_")

    records = load_jsonl(scored_path)
    df = pd.DataFrame(records)
    if df.empty:
        raise SystemExit("scored file is empty")

    agg = aggregate(df, weights=weights)

    agg_csv = out_dir / f"{stem}_agg.csv"
    agg.to_csv(agg_csv, index=False)
    print(f"[report] wrote {agg_csv}")

    _plot_levels(agg, out_dir / f"{stem}_level_lines.png")
    _plot_heatmap(agg, out_dir / f"{stem}_heatmap.png")
    _plot_dim_bars(agg, out_dir / f"{stem}_dim_bars.png")

    md_path = out_dir / f"{stem}.md"
    _write_markdown(df, agg, md_path, scored_path)
    print(f"[report] wrote {md_path}")


def _plot_levels(agg: pd.DataFrame, path: Path) -> None:
    g = sns.relplot(
        data=agg,
        x="prompt_level",
        y="composite_score",
        hue="model_alias",
        col="dimension",
        kind="line",
        marker="o",
        height=4.5,
        aspect=1.0,
        facet_kws={"sharey": True},
    )
    g.set_titles("{col_name}")
    g.set_axis_labels("Prompt level", "Composite score (0-1)")
    g.set(ylim=(0, 1))
    g.fig.suptitle("Composite score vs prompt level by dimension", y=1.02)
    g.fig.savefig(path, bbox_inches="tight", dpi=140)
    plt.close(g.fig)


def _plot_heatmap(agg: pd.DataFrame, path: Path) -> None:
    pivot = agg.pivot_table(
        index="model_alias",
        columns=["dimension", "prompt_level"],
        values="composite_score",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * pivot.shape[1]), max(4, 0.55 * pivot.shape[0])))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, ax=ax)
    ax.set_title("Composite score by model x (dimension, prompt level)")
    fig.savefig(path, bbox_inches="tight", dpi=140)
    plt.close(fig)


def _plot_dim_bars(agg: pd.DataFrame, path: Path) -> None:
    by_dim = (
        agg.groupby(["model_alias", "dimension"], as_index=False)["composite_score"].mean()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=by_dim,
        x="dimension",
        y="composite_score",
        hue="model_alias",
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_title("Average composite score per (model, dimension), averaged over prompt levels")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.savefig(path, bbox_inches="tight", dpi=140)
    plt.close(fig)


def _write_markdown(df: pd.DataFrame, agg: pd.DataFrame, path: Path, scored_path: Path) -> None:
    lines: list[str] = []
    lines.append(f"# Capability evaluation report")
    lines.append("")
    lines.append(f"- Source: `{scored_path}`")
    lines.append(f"- Total scored records: **{len(df)}**")
    lines.append(f"- Models: {sorted(df['model_alias'].unique().tolist())}")
    lines.append(f"- Dimensions: {sorted(df['dimension'].unique().tolist())}")
    lines.append(f"- Prompt levels: {sorted(df['prompt_level'].unique().tolist())}")
    lines.append("")

    lines.append("## Aggregate (model x dimension x prompt_level)")
    lines.append("")
    lines.append(agg.round(3).to_markdown(index=False))
    lines.append("")

    by_md = (
        agg.groupby(["model_alias", "dimension"], as_index=False)["composite_score"]
        .mean()
        .pivot(index="model_alias", columns="dimension", values="composite_score")
    )
    lines.append("## Composite per (model, dimension), averaged over prompt levels")
    lines.append("")
    lines.append(by_md.round(3).to_markdown())
    lines.append("")

    by_level = (
        agg.groupby(["dimension", "prompt_level"], as_index=False)["composite_score"]
        .mean()
        .pivot(index="prompt_level", columns="dimension", values="composite_score")
    )
    lines.append("## Average composite by prompt level (averaged over models)")
    lines.append("")
    lines.append(by_level.round(3).to_markdown())
    lines.append("")

    err_count = int((df.get("ok", True) == False).sum()) if "ok" in df.columns else 0
    lines.append(f"## Operational notes")
    lines.append(f"- Failed generations (ok=False): {err_count}")
    if "judge_parse_ok" in df.columns:
        lines.append(
            f"- Judge JSON parse success rate: {df['judge_parse_ok'].mean():.2%}"
        )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
