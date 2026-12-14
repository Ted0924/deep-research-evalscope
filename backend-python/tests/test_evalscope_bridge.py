"""Unit tests for `evals.evalscope_bridge`."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from evals.evalscope_bridge import (
    DEFAULT_DATASET_PATH,
    build_evalscope_task_config,
    evaluate_context_for_evalscope,
    export_evalscope_jsonl,
    main,
    run_evalscope_bridge,
    summarize_metric_results,
)
from evals.evaluators.base import EvalContext
from evals.schemas import MetricResult


def test_export_evalscope_jsonl_from_mvp_dataset(tmp_path: Path) -> None:
    out_file = tmp_path / "mvp_evalscope.jsonl"
    summary = export_evalscope_jsonl(dataset_path=DEFAULT_DATASET_PATH, output_path=out_file)

    assert summary["dataset_name"] == "mvp_v1"
    assert summary["count"] == 6
    assert out_file.exists()

    lines = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 6
    first = lines[0]
    assert first["id"] == "fact_lookup_1"
    assert "全球 AI 市场规模" in first["query"]
    assert "Forbidden claims:" in first["response"]
    assert first["meta"]["task_type"] == "fact_lookup"


def test_build_evalscope_task_config_structure(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "custom_bench.jsonl"
    work_dir = tmp_path / "work"
    cfg = build_evalscope_task_config(
        model="mimo-v2.6-pro",
        api_url="https://api.xiaomimimo.com/v1",
        api_key="sk-test",
        jsonl_path=jsonl_path,
        work_dir=work_dir,
        limit=3,
    )

    assert cfg["model"] == "mimo-v2.6-pro"
    assert cfg["eval_type"] == "service"
    assert cfg["datasets"] == ["general_qa"]
    assert cfg["dataset_args"]["general_qa"]["local_path"] == str(tmp_path)
    assert cfg["dataset_args"]["general_qa"]["subset_list"] == ["custom_bench"]
    assert cfg["limit"] == 3


def test_summarize_metric_results_aggregates_groups_and_gate() -> None:
    results = [
        MetricResult(
            metric_name="workflow_completed",
            metric_group="gate",
            evaluator_name="deterministic",
            evaluator_version="1.0.0",
            passed=1,
            label_value="1",
        ),
        MetricResult(
            metric_name="citation_traceability",
            metric_group="source",
            evaluator_name="deterministic",
            evaluator_version="1.0.0",
            score_value=0.85,
        ),
        MetricResult(
            metric_name="citation_parse_rate",
            metric_group="source",
            evaluator_name="deterministic",
            evaluator_version="1.0.0",
            score_value=0.95,
        ),
    ]

    summary = summarize_metric_results(results)
    assert summary["total_metrics"] == 3
    assert summary["gate_passed"] is True
    assert summary["mean_score"] == pytest.approx(0.9)
    assert summary["metric_groups"] == {"gate": 1, "source": 2}


@pytest.mark.asyncio
async def test_evaluate_context_for_evalscope_deterministic() -> None:
    ctx = EvalContext(
        case_run_id="cr-evalscope-1",
        report="# Report\n\nFact [1](https://example.com/a)\n",
        run={"outcome": "success"},
        sources=[{"url": "https://example.com/a", "title": "Source A"}],
    )
    summary = await evaluate_context_for_evalscope(ctx)
    assert summary["gate_passed"] is True
    assert summary["total_metrics"] >= 2
    assert "gate" in summary["metrics"]


def test_run_evalscope_bridge_with_mocked_evalscope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakeTaskConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    def fake_run_task(cfg: FakeTaskConfig) -> dict[str, object]:
        captured["config"] = cfg.kwargs
        return {"status": "ok", "score": 0.92}

    fake_module = types.ModuleType("evalscope")
    fake_module.TaskConfig = FakeTaskConfig  # type: ignore[attr-defined]
    fake_module.run_task = fake_run_task  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "evalscope", fake_module)

    out_file = tmp_path / "bench.jsonl"
    result = run_evalscope_bridge(
        dataset_path=DEFAULT_DATASET_PATH,
        output_path=out_file,
        model="mimo-v2.6-pro",
        api_url="http://127.0.0.1:8080/v1",
        limit=2,
        run_evalscope=True,
    )

    assert result["evalscope_executed"] is True
    assert result["evalscope_result"] == {"status": "ok", "score": 0.92}
    assert captured["config"]["limit"] == 2  # type: ignore[index]


def test_run_evalscope_bridge_missing_evalscope_raises_helpful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "evalscope", raising=False)

    orig_import = __import__

    def blocked_import(name: str, *args: object, **kwargs: object):
        if name == "evalscope":
            raise ImportError("No module named 'evalscope'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked_import)

    with pytest.raises(ImportError, match="pip install evalscope"):
        run_evalscope_bridge(
            dataset_path=DEFAULT_DATASET_PATH,
            output_path=tmp_path / "bench.jsonl",
            run_evalscope=True,
        )


def test_cli_export_only_returns_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "cli_out.jsonl"
    rc = main(["--export-only", "--output", str(out_file)])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["count"] == 6
    assert out_file.exists()
