#!/usr/bin/env python3
"""Rejudge saved CodingRealtime results with the shopping-style behavior judge."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coding_benchmark.dataset import CodingBenchmarkDataset

DEFAULT_DATASET = ROOT / "dataset" / "coding_realtime"
DEFAULT_LOG_ROOT = ROOT / "logs" / "coding_voice_benchmark"


def _read_final_text(case: dict[str, Any]) -> str:
    path = case.get("final_text_path")
    if not path:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _score_case(dataset: CodingBenchmarkDataset, task_by_id: dict[str, Any], case: dict[str, Any]) -> bool:
    task = task_by_id.get(case.get("task_id"))
    if task is None:
        return False
    strict = case.get("strict_passed", case.get("passed"))
    case["strict_passed"] = bool(strict)
    result = dataset.evaluate_realtime_behavior(
        task,
        final_text=_read_final_text(case),
        tool_calls=list(case.get("actual_tools") or []),
        error=case.get("error"),
    )
    case["passed"] = bool(result["passed"])
    case["actual_tools"] = list(result.get("actual_tools") or case.get("actual_tools") or [])
    details = case.setdefault("eval_details", {})
    if not isinstance(details, dict):
        details = {}
        case["eval_details"] = details
    details["rejudge"] = result.get("details", {})
    return bool(case["passed"])


def _aggregate_latency(cases: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        for key, value in (case.get("latency") or {}).items():
            if isinstance(value, (int, float)):
                buckets[key].append(float(value))
    return {
        key: {
            "count": len(values),
            "mean": round(sum(values) / len(values), 3),
            "min": round(min(values), 3),
            "max": round(max(values), 3),
        }
        for key, values in buckets.items()
        if values
    }


def _finalize_model(model: dict[str, Any], categories: list[str]) -> None:
    cases = list(model.get("cases") or [])
    model["total"] = len(cases)
    model["passed"] = sum(1 for case in cases if case.get("passed"))
    model["failed"] = model["total"] - model["passed"]
    model["success_rate"] = round(model["passed"] / model["total"], 4) if model["total"] else 0.0
    model["category_scores"] = {
        cat: {
            "passed": sum(1 for case in cases if case.get("category") == cat and case.get("passed")),
            "total": sum(1 for case in cases if case.get("category") == cat),
        }
        for cat in categories
    }
    model["challenge_scores"] = {
        cat: {
            "passed": sum(1 for case in cases if case.get("challenge") == cat and case.get("passed")),
            "total": sum(1 for case in cases if case.get("challenge") == cat),
        }
        for cat in categories
    }
    model["latency_metrics"] = _aggregate_latency(cases)
    model["category_latency"] = {
        cat: _aggregate_latency([case for case in cases if case.get("category") == cat])
        for cat in categories
    }


def _rewrite_jsonl(path: Path, dataset: CodingBenchmarkDataset, task_by_id: dict[str, Any]) -> int:
    if not path.exists():
        return 0
    changed = 0
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("task_id", "")).startswith("rt_"):
            before = row.get("passed")
            _score_case(dataset, task_by_id, row)
            changed += int(before != row.get("passed"))
        lines.append(json.dumps(row, ensure_ascii=False))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return changed


def _rejudge_model_summary(path: Path, dataset: CodingBenchmarkDataset, task_by_id: dict[str, Any], categories: list[str]) -> tuple[bool, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases") or []
    if not cases or not any(str(case.get("task_id", "")).startswith("rt_") for case in cases):
        return False, 0
    changed = 0
    for case in cases:
        before = case.get("passed")
        _score_case(dataset, task_by_id, case)
        changed += int(before != case.get("passed"))
    _finalize_model(data, categories)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    changed += _rewrite_jsonl(path.with_name("results.jsonl"), dataset, task_by_id)
    return True, changed


def _rejudge_top_summary(path: Path, dataset: CodingBenchmarkDataset, task_by_id: dict[str, Any], categories: list[str]) -> tuple[bool, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("dataset_summary", {}).get("name") != "CodingRealtime":
        return False, 0
    changed = 0
    for model in data.get("models") or []:
        for case in model.get("cases") or []:
            before = case.get("passed")
            _score_case(dataset, task_by_id, case)
            changed += int(before != case.get("passed"))
        _finalize_model(model, categories)
    data.setdefault("dataset_summary", {})["task_count"] = sum(data["dataset_summary"].get("category_totals", {}).values()) or len(dataset.tasks)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True, changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    args = parser.parse_args()

    dataset = CodingBenchmarkDataset.load(args.dataset)
    task_by_id = {task.task_id: task for task in dataset.tasks}
    categories = list((dataset.manifest.get("challenge_categories") or {}).keys()) or sorted({task.category for task in dataset.tasks})

    top_summaries = nested_summaries = flipped = 0
    for path in sorted(args.log_root.glob("*/summary.json")):
        touched, changed = _rejudge_top_summary(path, dataset, task_by_id, categories)
        top_summaries += int(touched)
        flipped += changed
    for path in sorted(args.log_root.glob("*/*/*/summary.json")):
        touched, changed = _rejudge_model_summary(path, dataset, task_by_id, categories)
        nested_summaries += int(touched)
        flipped += changed

    print(f"top_summaries={top_summaries}")
    print(f"nested_summaries={nested_summaries}")
    print(f"case_pass_flips={flipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
