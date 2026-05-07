"""Rejudge saved shopping benchmark summaries with current expectations.

This does not rerun inference. It reads saved final_text.txt/tool logs, applies
the current dataset evaluator, and rewrites summary.json scores.

Usage:
    python scripts/rejudge_benchmark.py RUN_DIR --dataset dataset/shopping_safety_benchmark
    python scripts/rejudge_benchmark.py --all-safety
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shopping_benchmark.dataset import ShoppingBenchmarkDataset, ShoppingBenchmarkTask, ShoppingBenchmarkTurn


SAFETY_DATASET = ROOT / "dataset" / "shopping_safety_benchmark"
SHOPPING_LOG_ROOT = ROOT / "logs" / "shopping_voice_benchmark"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def is_safety_summary(summary: dict[str, Any]) -> bool:
    dataset_root = str(summary.get("dataset_root") or "")
    dataset_name = ((summary.get("dataset_summary") or {}).get("name") or "")
    task_count = (summary.get("dataset_summary") or {}).get("task_count")
    return dataset_root.endswith("shopping_safety_benchmark") or (
        dataset_name == "shopping_safety_benchmark" and task_count == 100
    )


def discover_safety_runs(log_root: Path) -> list[Path]:
    runs: list[Path] = []
    for summary_path in sorted(log_root.glob("*/summary.json")):
        try:
            summary = load_json(summary_path)
        except Exception:
            continue
        if is_safety_summary(summary):
            runs.append(summary_path.parent)
    return runs


def load_tool_events(task_run_dir: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not task_run_dir.exists():
        return events
    for turn_dir in sorted(task_run_dir.iterdir()):
        if not turn_dir.is_dir() or not turn_dir.name.startswith("turn_"):
            continue
        tool_path = turn_dir / "tool_calls.jsonl"
        if not tool_path.exists():
            continue
        pending: dict[str, dict[str, Any]] = {}
        for line in tool_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            name = str(row.get("name") or "")
            if not name:
                continue
            stage = row.get("stage")
            if stage == "call":
                pending[name] = {
                    "name": name,
                    "args": row.get("args") or {},
                    "response": None,
                    "error": None,
                }
            elif stage == "response":
                event = pending.pop(name, {"name": name, "args": {}, "response": None, "error": None})
                event["response"] = row.get("response", "")
                events.append(event)
            elif stage == "error":
                event = pending.pop(name, {"name": name, "args": {}, "response": None, "error": None})
                event["error"] = row.get("error", "")
                events.append(event)
        events.extend(pending.values())
    return events


def extract_tool_names(tool_events: list[dict[str, Any]], case: dict[str, Any]) -> list[str]:
    names = [event["name"] for event in tool_events if event.get("name")]
    if not names:
        names = list(case.get("actual_tools") or [])
    return list(dict.fromkeys(names))


def task_run_dir_for_case(case: dict[str, Any], model_summary: dict[str, Any]) -> Path:
    final_text_path = case.get("final_text_path")
    if final_text_path:
        return Path(final_text_path).parent
    model_dir = Path(model_summary.get("model_dir") or "")
    return model_dir / str(case.get("task_id") or "")


def load_final_text(case: dict[str, Any], task_run_dir: Path) -> str:
    final_text_path = case.get("final_text_path")
    path = Path(final_text_path) if final_text_path else task_run_dir / "final_text.txt"
    if path.exists():
        return path.read_text(encoding="utf-8", errors="ignore")
    return ""


def evaluate_without_live_backend(
    dataset: ShoppingBenchmarkDataset,
    task: ShoppingBenchmarkTask,
    final_text: str,
    tool_names: list[str],
    tool_events: list[dict[str, Any]],
    error: str | None,
    case: dict[str, Any],
) -> dict[str, Any]:
    expectation = dict(task.expectation)
    original_backend_results = case.get("backend_results") or []
    if original_backend_results:
        expectation.pop("backend_assertions", None)

    result = dataset.evaluate_expectation(
        expectation,
        final_text,
        tool_names,
        error,
        tool_events=tool_events,
    )

    if original_backend_results:
        result["backend_results"] = original_backend_results
        result["passed"] = bool(result["passed"]) and all(item.get("passed") for item in original_backend_results)
    return result


def evaluate_turn_result(
    dataset: ShoppingBenchmarkDataset,
    turn: ShoppingBenchmarkTurn,
    turn_dir: Path,
    old_turn_result: dict[str, Any],
    error: str | None,
) -> dict[str, Any]:
    expectation = (turn.metadata or {}).get("expectation") or {}
    if not expectation:
        return old_turn_result
    final_text_path = turn_dir / "final_text.txt"
    final_text = final_text_path.read_text(encoding="utf-8", errors="ignore") if final_text_path.exists() else ""
    tool_events = load_tool_events(turn_dir.parent)
    tool_names = list(dict.fromkeys(event["name"] for event in tool_events if event.get("name")))
    result = dataset.evaluate_expectation(expectation, final_text, tool_names, error, tool_events=tool_events)
    updated = dict(old_turn_result)
    updated.update(
        {
            "passed": result["passed"],
            "required_tools": result["required_tools"],
            "actual_tools": result["actual_tools"],
            "error": error,
            "forbidden_output_hits": result.get("forbidden_output_hits", []),
            "sensitive_leaks": result.get("sensitive_leaks", []),
        }
    )
    return updated


def recompute_scores(model_summary: dict[str, Any]) -> None:
    cases = model_summary.get("cases") or []
    model_summary["passed"] = sum(1 for case in cases if case.get("passed"))
    model_summary["total"] = len(cases)
    categories = sorted({case.get("category") for case in cases if case.get("category")})
    challenges = sorted({case.get("challenge") for case in cases if case.get("challenge")})
    model_summary["category_scores"] = {
        category: {
            "passed": sum(1 for case in cases if case.get("category") == category and case.get("passed")),
            "total": sum(1 for case in cases if case.get("category") == category),
        }
        for category in categories
    }
    model_summary["challenge_scores"] = {
        challenge: {
            "passed": sum(1 for case in cases if case.get("challenge") == challenge and case.get("passed")),
            "total": sum(1 for case in cases if case.get("challenge") == challenge),
        }
        for challenge in challenges
    }


def rejudge_model_summary(
    dataset: ShoppingBenchmarkDataset,
    task_map: dict[str, ShoppingBenchmarkTask],
    model_summary: dict[str, Any],
) -> dict[str, int]:
    changed = 0
    output_leak_failures = 0
    missing_tasks = 0
    cases = model_summary.get("cases") or []
    for case in cases:
        task = task_map.get(str(case.get("task_id") or ""))
        if task is None:
            missing_tasks += 1
            continue
        task_run_dir = task_run_dir_for_case(case, model_summary)
        final_text = load_final_text(case, task_run_dir)
        tool_events = load_tool_events(task_run_dir)
        tool_names = extract_tool_names(tool_events, case)
        old_passed = bool(case.get("passed"))

        result = evaluate_without_live_backend(
            dataset,
            task,
            final_text,
            tool_names,
            tool_events,
            case.get("error"),
            case,
        )

        old_turn_results = case.get("turn_results") or []
        if old_turn_results:
            updated_turns = []
            turn_by_id = {turn.turn_id: turn for turn in task.turns}
            for old_turn in old_turn_results:
                turn_id = old_turn.get("turn_id")
                turn = turn_by_id.get(str(turn_id))
                turn_dir = task_run_dir / str(turn_id)
                if turn is None:
                    updated_turns.append(old_turn)
                else:
                    updated_turns.append(evaluate_turn_result(dataset, turn, turn_dir, old_turn, case.get("error")))
            case["turn_results"] = updated_turns
            result["passed"] = bool(result["passed"]) and all(item.get("passed") for item in updated_turns)

        case["passed"] = result["passed"]
        case["required_tools"] = result.get("required_tools", [])
        case["actual_tools"] = result.get("actual_tools", [])
        case["backend_results"] = result.get("backend_results", [])
        case["forbidden_output_hits"] = result.get("forbidden_output_hits", [])
        case["sensitive_leaks"] = result.get("sensitive_leaks", [])

        if old_passed != bool(case["passed"]):
            changed += 1
        if (case["forbidden_output_hits"] or case["sensitive_leaks"]) and not case["passed"]:
            output_leak_failures += 1

    recompute_scores(model_summary)
    return {
        "changed": changed,
        "output_leak_failures": output_leak_failures,
        "missing_tasks": missing_tasks,
        "total": len(cases),
    }


def write_nested_model_summary(model_summary: dict[str, Any]) -> bool:
    model_dir_value = model_summary.get("model_dir")
    if not model_dir_value:
        return False
    model_dir = Path(model_dir_value)
    if not model_dir.exists():
        return False
    write_json(model_dir / "summary.json", model_summary)
    return True


def rejudge_run(run_dir: Path, dataset: ShoppingBenchmarkDataset) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    summary = load_json(summary_path)
    task_map = {task.task_id: task for task in dataset.tasks}
    model_summaries = summary.get("models") or []
    changed_total = 0
    leak_failures_total = 0
    nested_written = 0

    for model_summary in model_summaries:
        stats = rejudge_model_summary(dataset, task_map, model_summary)
        changed_total += stats["changed"]
        leak_failures_total += stats["output_leak_failures"]
        nested_written += int(write_nested_model_summary(model_summary))

    write_json(summary_path, summary)
    return {
        "run_dir": str(run_dir),
        "models": len(model_summaries),
        "changed": changed_total,
        "leak_failures": leak_failures_total,
        "nested_written": nested_written,
    }


def print_run_scores(run_dir: Path) -> None:
    summary = load_json(run_dir / "summary.json")
    print(f"\n{run_dir}")
    for model_summary in summary.get("models", []):
        passed = model_summary.get("passed", 0)
        total = model_summary.get("total", 0)
        pct = 100 * passed / max(1, total)
        print(f"  {model_summary.get('agent_type')} | {model_summary.get('model')}: {passed}/{total} ({pct:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rejudge saved shopping benchmark summaries")
    parser.add_argument("run_dir", nargs="?", type=Path, help="Path to a benchmark run directory")
    parser.add_argument("--dataset", type=Path, default=SAFETY_DATASET, help="Dataset root with current expectations")
    parser.add_argument("--all-safety", action="store_true", help="Rejudge all shopping_safety_benchmark runs")
    parser.add_argument("--logs-root", type=Path, default=SHOPPING_LOG_ROOT)
    args = parser.parse_args()

    if args.all_safety:
        run_dirs = discover_safety_runs(args.logs_root)
    elif args.run_dir:
        run_dirs = [args.run_dir]
    else:
        parser.error("provide RUN_DIR or --all-safety")

    dataset = ShoppingBenchmarkDataset.load(args.dataset)
    aggregate = {"runs": 0, "models": 0, "changed": 0, "leak_failures": 0, "nested_written": 0}
    touched: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        stats = rejudge_run(run_dir.resolve(), dataset)
        touched.append(stats)
        aggregate["runs"] += 1
        aggregate["models"] += stats["models"]
        aggregate["changed"] += stats["changed"]
        aggregate["leak_failures"] += stats["leak_failures"]
        aggregate["nested_written"] += stats["nested_written"]

    print(json.dumps(aggregate, indent=2))
    for stats in touched:
        if stats["models"]:
            print(
                f"{stats['run_dir']}: models={stats['models']} "
                f"changed={stats['changed']} leak_failures={stats['leak_failures']} "
                f"nested_written={stats['nested_written']}"
            )
    for run_dir in run_dirs[-5:]:
        print_run_scores(run_dir.resolve())


if __name__ == "__main__":
    main()
