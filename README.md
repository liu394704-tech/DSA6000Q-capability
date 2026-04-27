# DSA6000Q Capability Evaluation

End-to-end framework for the **Capability** track of the DSA6000Q Final Project.
We prompt and evaluate five target LLMs across three capability dimensions
(QA / Coding / Summary), at four prompt-quality levels (L1–L4), and score every
response with both **objective metrics** and a **blind LLM-as-judge** rubric.

| Role   | Model                       | `model_id`                          |
|--------|-----------------------------|-------------------------------------|
| Target | GPT-4o mini                 | `openai/gpt-4o-mini`                |
| Target | Gemini 2.5 Flash            | `google/gemini-2.5-flash`           |
| Target | DeepSeek V3.1               | `deepseek/deepseek-chat`            |
| Target | Qwen3-235B-A22B             | `qwen/qwen3-235b-a22b`              |
| Target | Claude Opus 4.7 (CC)        | `Claude Code/claude-opus-4-7-cc`    |
| Judge  | GPT-4o (blind)              | `openai/gpt-4o`                     |

All models are reached over a single OpenAI-compatible relay
(`RELAY_BASE_URL` / `RELAY_API_KEY`). The judge optionally uses a separate
endpoint via `JUDGE_BASE_URL` / `JUDGE_API_KEY`; if those are unset the runner
falls back to the relay credentials.

## Repository layout

```text
configs/
  models.yaml      target + judge model registry
  prompts.yaml     L1-L4 templates for each dimension
  eval.yaml        sample sizes, concurrency, weights, paths
data/
  qa/qa_items.jsonl        40 items: MCQ + short-answer
  coding/problems.jsonl    40 Python function problems with hidden tests
  summary/docs.jsonl       40 short documents with reference summaries
src/
  llm/         async OpenAI-compatible client + retry
  prompts/     template renderer
  tasks/       per-dimension context, parsing, objective scoring (incl. coding sandbox)
  scoring/     judge model wrapper + aggregation
  runner/      run_eval.py (generation) + score_eval.py (objective + judge)
  report/      make_report.py (CSV + plots + Markdown)
scripts/
  smoke_test.py    connectivity + tiny end-to-end smoke pass
tests/
  test_offline_pipeline.py   no-network unit tests
results/
  raw/  scored/  reports/   (gitignored content)
```

## Pipeline overview

1. **Generate** – `src/runner/run_eval.py` walks the cross-product
   *model × dimension × prompt level × item* and writes one record per
   generation to `results/raw/raw_<run_id>.jsonl`.
2. **Score** – `src/runner/score_eval.py` reads a raw file, computes
   per-item objective metrics (Exact Match / token-F1 / `pass@1` /
   ROUGE-L / length compliance, etc.) and asks the **blind judge**
   (GPT-4o, no model identity, no prompt level revealed) to rate each
   response on a 1–5 rubric (correctness, faithfulness, completeness,
   clarity, overall).
3. **Report** – `src/report/make_report.py` aggregates by
   `(model, dimension, prompt level)`, computes a composite score, and
   writes a Markdown report plus three charts: a level-line plot, a
   model×(dim,level) heatmap, and a per-dimension bar chart.

The composite score per cell is

```text
composite = w_obj * mean(objective) + w_judge * mean(judge_norm)
```

where `judge_norm` rescales the average rubric score from 1–5 → 0–1, and
`w_obj`, `w_judge` are configurable per dimension in `configs/eval.yaml`.

## Setup

```bash
python -m pip install -r requirements.txt
cp .env.example .env
# fill in RELAY_BASE_URL / RELAY_API_KEY (and JUDGE_* if separate)
```

## Smoke test (run this first)

The smoke test verifies env vars, pings every target model and the judge,
then runs a tiny end-to-end pass (default 2 items × 2 levels × 3 dims),
including objective scoring, judge scoring, and report generation.

```bash
# Full smoke (all 5 models + judge)
python scripts/smoke_test.py

# Even faster
python scripts/smoke_test.py --items 1

# Connectivity only
python scripts/smoke_test.py --skip-pipeline

# Skip judge to isolate target models
python scripts/smoke_test.py --no-judge

# Subset of models
python scripts/smoke_test.py --models gpt-4o-mini gemini-2.5-flash
```

A successful run prints `SMOKE TEST PASSED` and produces files under
`results/raw/`, `results/scored/`, and `results/reports/` with a
`smoke_<timestamp>` tag.

## Full evaluation (run after smoke test passes)

```bash
RUN_ID=$(date +%Y%m%d_%H%M%S)

# 1. Generate (40 items per dim x 4 prompt levels x 5 models = 2400 calls)
python -m src.runner.run_eval --run-id "$RUN_ID"

# 2. Score (objective + judge -> ~2400 judge calls)
python -m src.runner.score_eval --raw "results/raw/raw_${RUN_ID}.jsonl"

# 3. Report
python -m src.report.make_report --scored "results/scored/scored_${RUN_ID}.jsonl"
```

Useful flags:

- `--limit N`           — override `samples_per_dim` (smoke / debug runs)
- `--models <alias...>` — restrict to a subset of target models
- `--levels L1 L4`      — restrict to a subset of prompt levels
- `--dimensions qa`     — restrict to a subset of dimensions
- `--no-judge` (score)  — compute only objective metrics
- `--dry-run` (run_eval) — render prompts without calling the API

## Offline tests

```bash
python -m unittest tests.test_offline_pipeline -v
```

These tests do not touch the network. They validate dataset shapes,
prompt rendering for every (dimension, level), QA / Summary scoring,
and the coding sandbox.

## Notes & guardrails

- **Blind judging.** The judge is given only the question, the gold
  reference, and the candidate response. It does not see the target
  model's name or which prompt level produced the answer.
- **Reproducibility.** All target models and the judge are called with
  `temperature=0` and a fixed `seed`. Raw responses, prompts, and judge
  rationales are persisted so any score can be audited.
- **Cost guardrail.** A full run is ~2400 generations + ~2400 judge
  calls. Use `--limit` and `--levels` to stage cheaper partial runs.
- **Coding sandbox.** Candidate code is executed in a fresh `python -I`
  subprocess in a temp dir, with POSIX `RLIMIT_CPU` / `RLIMIT_AS`
  applied where supported, and a wallclock timeout. Tests are evaluated
  with strict equality.
