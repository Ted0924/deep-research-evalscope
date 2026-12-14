"""EvalScope standardized evaluation bridge for Deep Research.

Bridges Deep Research's internal evaluation datasets (`evals/datasets/*.json`)
and `MetricResult` contracts with ModelScope EvalScope (`evalscope.TaskConfig`
and `evalscope.run_task`), supporting:
  1. Exporting Deep Research datasets into EvalScope `general_qa` JSONL format.
  2. Building standardized EvalScope `TaskConfig` payloads for OpenAI-compatible
     endpoints or local service evaluation.
  3. Aggregating Deep Research `MetricResult` items into EvalScope-style metric
     group summaries.
  4. Optional execution via `evalscope.run_task` (lazy import so offline tests
     and core backend runs do not require `evalscope` at import time).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from evals.evaluators.base import EvalContext
from evals.evaluators.deterministic import DeterministicEvaluator
from evals.schemas import MetricResult

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "mvp_v1_6questions.json"
DEFAULT_EXPORT_PATH = Path(__file__).resolve().parent / "mvp_output" / "evalscope_general_qa.jsonl"
DEFAULT_WORK_DIR = Path(__file__).resolve().parent / "mvp_output" / "evalscope_runs"


def _format_expected_answer(item: dict[str, Any]) -> str:
    """Format required_points and forbidden_claims as reference text for EvalScope."""
    lines: list[str] = []
    for pt in item.get("required_points", []) or []:
        text = str(pt.get("text") or "").strip()
        acceptance = str(pt.get("acceptance") or "").strip()
        if text and acceptance:
            lines.append(f"- {text}: {acceptance}")
        elif text:
            lines.append(f"- {text}")
    forbidden = [str(x).strip() for x in (item.get("forbidden_claims") or []) if str(x).strip()]
    if forbidden:
        lines.append("Forbidden claims: " + "; ".join(forbidden))
    return "\n".join(lines)


def convert_item_to_evalscope_record(item: dict[str, Any]) -> dict[str, Any]:
    """Convert a single Deep Research dataset item to an EvalScope general_qa record."""
    return {
        "id": item.get("item_id"),
        "query": item.get("query_snapshot") or "",
        "response": _format_expected_answer(item),
        "meta": {
            "task_type": item.get("task_type"),
            "language": item.get("language"),
            "as_of_date": item.get("as_of_date"),
            "required_points": item.get("required_points") or [],
            "forbidden_claims": item.get("forbidden_claims") or [],
            "source_policy": item.get("source_policy") or {},
            "evaluation_contract": item.get("evaluation_contract") or {},
        },
    }


def export_evalscope_jsonl(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_path: str | Path = DEFAULT_EXPORT_PATH,
) -> dict[str, Any]:
    """Export a Deep Research dataset JSON file to EvalScope `general_qa` JSONL."""
    src = Path(dataset_path)
    dst = Path(output_path)
    with src.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    items = payload.get("items") or []
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for item in items:
            record = convert_item_to_evalscope_record(item)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "dataset_name": payload.get("dataset_name", src.stem),
        "dataset_version": payload.get("dataset_version"),
        "count": len(items),
        "output_path": str(dst),
    }


def build_evalscope_task_config(
    *,
    model: str,
    api_url: str,
    api_key: str = "EMPTY",
    jsonl_path: str | Path = DEFAULT_EXPORT_PATH,
    work_dir: str | Path = DEFAULT_WORK_DIR,
    limit: int | None = None,
    subset_name: str = "deep_research_mvp",
) -> dict[str, Any]:
    """Build a standardized EvalScope `TaskConfig` dictionary."""
    jsonl = Path(jsonl_path)
    config: dict[str, Any] = {
        "model": model,
        "api_url": api_url,
        "api_key": api_key,
        "eval_type": "service",
        "datasets": ["general_qa"],
        "dataset_args": {
            "general_qa": {
                "local_path": str(jsonl.parent),
                "subset_list": [jsonl.stem],
                "query_template": "{query}",
                "subset_name": subset_name,
            }
        },
        "generation_config": {
            "temperature": 0.0,
            "max_tokens": 2048,
        },
        "work_dir": str(work_dir),
    }
    if limit is not None:
        config["limit"] = limit
    return config


def summarize_metric_results(results: list[MetricResult]) -> dict[str, Any]:
    """Aggregate Deep Research `MetricResult` items into an EvalScope-style summary."""
    groups: dict[str, list[dict[str, Any]]] = {}
    numeric_scores: list[float] = []
    gate_checks: list[int] = []

    for r in results:
        entry = {
            "metric_name": r.metric_name,
            "score_value": r.score_value,
            "label_value": r.label_value,
            "passed": r.passed,
            "evaluator": f"{r.evaluator_name}@{r.evaluator_version}",
            "reason": r.reason,
        }
        groups.setdefault(r.metric_group, []).append(entry)
        if r.score_value is not None:
            numeric_scores.append(float(r.score_value))
        if r.metric_group == "gate" and r.passed is not None:
            gate_checks.append(int(r.passed))

    mean_score = sum(numeric_scores) / len(numeric_scores) if numeric_scores else None
    gate_passed = bool(gate_checks) and all(flag == 1 for flag in gate_checks)

    return {
        "total_metrics": len(results),
        "gate_passed": gate_passed,
        "mean_score": round(mean_score, 4) if mean_score is not None else None,
        "metric_groups": {k: len(v) for k, v in groups.items()},
        "metrics": groups,
    }


async def evaluate_context_for_evalscope(ctx: EvalContext) -> dict[str, Any]:
    """Run deterministic evaluation on `EvalContext` and return EvalScope-style summary."""
    evaluator = DeterministicEvaluator()
    results = await evaluator.evaluate(ctx)
    return summarize_metric_results(results)


def run_evalscope_bridge(
    *,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_path: str | Path = DEFAULT_EXPORT_PATH,
    model: str = "mimo-v2.6-pro",
    api_url: str = "http://127.0.0.1:8080/v1",
    api_key: str = "EMPTY",
    work_dir: str | Path = DEFAULT_WORK_DIR,
    limit: int | None = None,
    run_evalscope: bool = False,
) -> dict[str, Any]:
    """Export dataset, build EvalScope TaskConfig, and optionally invoke `evalscope.run_task`."""
    export_info = export_evalscope_jsonl(dataset_path=dataset_path, output_path=output_path)
    task_config = build_evalscope_task_config(
        model=model,
        api_url=api_url,
        api_key=api_key,
        jsonl_path=output_path,
        work_dir=work_dir,
        limit=limit,
    )

    result: dict[str, Any] = {
        "export": export_info,
        "task_config": task_config,
        "evalscope_executed": False,
        "evalscope_result": None,
    }

    if run_evalscope:
        try:
            from evalscope import TaskConfig, run_task  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "evalscope is not installed in the current environment. "
                "Install it with `pip install evalscope` to execute `run_task`."
            ) from exc

        cfg_obj = TaskConfig(**task_config)
        result["evalscope_executed"] = True
        result["evalscope_result"] = run_task(cfg_obj)

    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deep Research <-> EvalScope evaluation bridge")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to Deep Research dataset JSON")
    parser.add_argument("--output", default=str(DEFAULT_EXPORT_PATH), help="Output JSONL path for EvalScope")
    parser.add_argument("--model", default="mimo-v2.6-pro", help="Target model name for EvalScope TaskConfig")
    parser.add_argument("--api-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default="EMPTY", help="API key for EvalScope service eval")
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR), help="EvalScope work directory")
    parser.add_argument("--limit", type=int, default=None, help="Optional max sample count")
    parser.add_argument("--export-only", action="store_true", help="Only export JSONL without running EvalScope")
    parser.add_argument("--run-evalscope", action="store_true", help="Execute evalscope.run_task")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.export_only:
        summary = export_evalscope_jsonl(dataset_path=args.dataset, output_path=args.output)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    payload = run_evalscope_bridge(
        dataset_path=args.dataset,
        output_path=args.output,
        model=args.model,
        api_url=args.api_url,
        api_key=args.api_key,
        work_dir=args.work_dir,
        limit=args.limit,
        run_evalscope=args.run_evalscope,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
