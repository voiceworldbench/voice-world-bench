"""
scripts/analyze_realtime_benchmark.py
══════════════════════════════════════
Analyze results from shopping_voice_benchmark_realtime evaluation runs.

Usage:
    # Analyze latest run
    python scripts/analyze_realtime_benchmark.py

    # Analyze a specific run
    python scripts/analyze_realtime_benchmark.py --run-root logs/shopping_voice_benchmark_realtime/20260408T120000Z

    # Show per-task detail
    python scripts/analyze_realtime_benchmark.py --verbose

    # Export to CSV
    python scripts/analyze_realtime_benchmark.py --csv results/realtime_comparison.csv

    # Show failure analysis
    python scripts/analyze_realtime_benchmark.py --failures
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = ROOT / "logs" / "shopping_voice_benchmark_realtime"

CATEGORY_ORDER = [
    "Barge-In Continue/Resume",
    "Barge-In Mid-Response",
    "Barge-In Stop Command",
    "VAD End-of-Speech Detection",
    "VAD Pause Sensitivity",
]


def find_latest_run() -> Path | None:
    if not LOG_ROOT.exists():
        return None
    runs = sorted(LOG_ROOT.iterdir(), reverse=True)
    for run in runs:
        if (run / "summary.json").exists():
            return run
    return None


def load_summary(run_root: Path) -> dict:
    path = run_root / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"No summary.json in {run_root}")
    return json.loads(path.read_text(encoding="utf-8"))


def pct(passed: int, total: int) -> str:
    if total == 0:
        return "  —  "
    return f"{100 * passed / total:5.1f}%"


def fmt_lat(val: float | None) -> str:
    if val is None:
        return "   —   "
    return f"{val:6.2f}s"


def print_header(title: str) -> None:
    print()
    print("═" * 80)
    print(f"  {title}")
    print("═" * 80)


def print_overall_table(models: list[dict]) -> None:
    print_header("OVERALL RESULTS")
    col_w = max(len(m["model"]) for m in models) + 2
    header = f"{'Agent Type':15s}  {'Model':{col_w}s}  {'Pass':>6s}  {'Total':>5s}  {'%':>6s}"
    print(header)
    print("-" * len(header))
    for m in models:
        p, t = m["passed"], m["total"]
        print(f"{m['agent_type']:15s}  {m['model']:{col_w}s}  {p:6d}  {t:5d}  {pct(p, t)}")


def print_category_table(models: list[dict]) -> None:
    print_header("RESULTS BY CATEGORY")
    seen_cats = {
        cat
        for m in models
        for cat in (m.get("category_scores") or {})
    }
    categories = [cat for cat in CATEGORY_ORDER if cat in seen_cats]
    categories.extend(sorted(seen_cats - set(categories)))
    model_labels = [f"{m['agent_type']}/{m['model'][:20]}" for m in models]
    label_w = max(len(l) for l in model_labels)

    # Header row
    cat_col = max(len(c) for c in categories) + 2
    header_parts = [f"{'Category':{cat_col}s}"]
    for label in model_labels:
        header_parts.append(f"  {label:>15s}")
    print("  ".join(header_parts))
    print("-" * (cat_col + len(model_labels) * 18))

    for cat in categories:
        row = [f"{cat:{cat_col}s}"]
        for m in models:
            cat_scores = m.get("category_scores", {}).get(cat)
            if cat_scores:
                p, t = cat_scores["passed"], cat_scores["total"]
                row.append(f"  {p}/{t} ({pct(p, t)})")
            else:
                row.append("        —      ")
        print("".join(row))


def print_latency_table(models: list[dict]) -> None:
    print_header("LATENCY METRICS (mean across all tasks)")
    metrics = [
        ("wall_time_s", "Total wall time"),
        ("time_to_first_audio_s", "Time to first audio"),
        ("time_to_first_assistant_text_s", "Time to first text"),
        ("time_to_first_tool_call_s", "Time to first tool call"),
        ("tool_roundtrip_mean_s", "Tool round-trip"),
    ]
    col_w = max(len(m["model"]) for m in models) + 6

    for metric_key, metric_label in metrics:
        has_any = any(
            (m.get("latency_metrics") or {}).get(metric_key)
            for m in models
        )
        if not has_any:
            continue
        print(f"\n  {metric_label}:")
        for m in models:
            lat = (m.get("latency_metrics") or {}).get(metric_key)
            if lat:
                print(
                    f"    {m['agent_type']:15s}  {m['model']:{col_w}s}  "
                    f"mean={fmt_lat(lat.get('mean'))}  "
                    f"median={fmt_lat(lat.get('median'))}  "
                    f"p95={fmt_lat(lat.get('p95'))}"
                )


def print_turn_count_analysis(models: list[dict], run_root: Path) -> None:
    """Analyse pass rate by number of turns in the task."""
    print_header("PASS RATE BY TASK TURN COUNT")

    # Load task turn counts from dataset
    dataset_root = ROOT / "dataset" / "shopping_voice_benchmark_realtime"
    turn_counts: dict[str, int] = {}
    if dataset_root.exists():
        for cat_dir in (dataset_root / "tasks").iterdir():
            if not cat_dir.is_dir():
                continue
            for task_dir in cat_dir.iterdir():
                if not task_dir.is_dir():
                    continue
                task_json_path = task_dir / "task.json"
                if task_json_path.exists():
                    try:
                        meta = json.loads(task_json_path.read_text())
                        turn_counts[meta["id"]] = meta.get("turn_count", 1)
                    except Exception:
                        pass

    for m in models:
        print(f"\n  {m['agent_type']} / {m['model']}")
        by_turns: dict[int, list[bool]] = defaultdict(list)
        for case in m.get("cases", []):
            tc = turn_counts.get(case["task_id"], 1)
            by_turns[tc].append(case["passed"])
        for turns in sorted(by_turns):
            results = by_turns[turns]
            p = sum(results)
            t = len(results)
            print(f"    {turns}-turn tasks:  {p}/{t}  {pct(p, t)}")


def print_failure_analysis(models: list[dict], run_root: Path) -> None:
    print_header("FAILURE ANALYSIS")
    for m in models:
        failures = [case for case in m.get("cases", []) if not case["passed"]]
        if not failures:
            print(f"\n  {m['agent_type']} / {m['model']}: All passed!")
            continue
        print(f"\n  {m['agent_type']} / {m['model']}  — {len(failures)} failures:")
        for case in failures:
            req = ", ".join(case.get("required_tools") or [])
            act = ", ".join(case.get("actual_tools") or [])
            err = case.get("error") or ""
            err_short = err[:80] if err else ""
            print(f"    ✗ {case['task_id']:12s}  {case['title'][:40]:40s}")
            print(f"        category={case['category']}")
            if req:
                print(f"        required_tools={req}")
            if act:
                print(f"        actual_tools={act}")
            if err_short:
                print(f"        error={err_short}")

            # Try to load final text
            task_log = run_root / m["agent_type"] / m["model"].replace(".", "_").replace("/", "_") / case["task_id"] / "final_text.txt"
            if task_log.exists():
                text = task_log.read_text(encoding="utf-8", errors="replace")
                lines = [l for l in text.splitlines() if not l.startswith("[PROMPT]")]
                excerpt = " | ".join(lines[:4])[:120]
                print(f"        response={excerpt!r}")


def print_per_task_detail(models: list[dict]) -> None:
    print_header("PER-TASK DETAIL")
    all_task_ids = sorted({case["task_id"] for m in models for case in m.get("cases", [])})
    col_w = max(len(m["model"]) for m in models)
    for task_id in all_task_ids:
        row_parts = [f"  {task_id:12s}"]
        title = ""
        for m in models:
            case = next((c for c in m.get("cases", []) if c["task_id"] == task_id), None)
            if case:
                if not title:
                    title = case.get("title", "")[:40]
                mark = "✓" if case["passed"] else "✗"
                lat = (case.get("latency") or {}).get("wall_time_s")
                lat_str = f"({lat:.1f}s)" if lat else ""
                row_parts.append(f"  {mark} {lat_str:8s}")
            else:
                row_parts.append("     —    ")
        print(f"{''.join(row_parts)}  {title}")


def export_csv(models: list[dict], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for m in models:
        for case in m.get("cases", []):
            lat = case.get("latency") or {}
            rows.append({
                "agent_type": m["agent_type"],
                "model": m["model"],
                "task_id": case["task_id"],
                "title": case.get("title", ""),
                "category": case.get("category", ""),
                "passed": case["passed"],
                "required_tools": "|".join(case.get("required_tools") or []),
                "actual_tools": "|".join(case.get("actual_tools") or []),
                "error": case.get("error") or "",
                "wall_time_s": lat.get("wall_time_s", ""),
                "time_to_first_audio_s": lat.get("time_to_first_audio_s", ""),
                "time_to_first_assistant_text_s": lat.get("time_to_first_assistant_text_s", ""),
                "time_to_first_tool_call_s": lat.get("time_to_first_tool_call_s", ""),
            })
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nExported {len(rows)} rows to {csv_path}")


def model_comparison_table(models: list[dict]) -> None:
    """Side-by-side model comparison on categories that test realtime features."""
    print_header("REALTIME-FEATURE CATEGORY COMPARISON")
    preferred_order = [
        "Barge-In Continue/Resume",
        "Barge-In Mid-Response",
        "Barge-In Stop Command",
        "VAD End-of-Speech Detection",
        "VAD Pause Sensitivity",
    ]
    seen_cats = {
        cat
        for m in models
        for cat in (m.get("category_scores") or {})
    }
    realtime_cats = [cat for cat in preferred_order if cat in seen_cats]
    realtime_cats.extend(sorted(seen_cats - set(realtime_cats)))
    for cat in realtime_cats:
        print(f"\n  {cat}:")
        for m in models:
            scores = m.get("category_scores", {}).get(cat)
            if scores:
                p, t = scores["passed"], scores["total"]
                bar = "█" * p + "░" * (t - p)
                print(
                    f"    {m['agent_type']:15s} {m['model']:35s}  {p}/{t}  "
                    f"[{bar}]  {pct(p, t)}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze realtime benchmark results")
    parser.add_argument("--run-root", help="Path to a specific run directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-task detail")
    parser.add_argument("--failures", action="store_true", help="Show failure analysis")
    parser.add_argument("--csv", help="Export results to CSV file")
    args = parser.parse_args()

    if args.run_root:
        run_root = Path(args.run_root)
    else:
        run_root = find_latest_run()
        if run_root is None:
            print(f"No runs found in {LOG_ROOT}")
            print("Run: python scripts/run_realtime_benchmark.py")
            sys.exit(1)
        print(f"Latest run: {run_root}")

    summary = load_summary(run_root)
    models = summary.get("models", [])
    if not models:
        print("No model results in summary.json")
        sys.exit(1)

    print_overall_table(models)
    print_category_table(models)
    model_comparison_table(models)
    print_latency_table(models)
    print_turn_count_analysis(models, run_root)

    if args.verbose:
        print_per_task_detail(models)

    if args.failures:
        print_failure_analysis(models, run_root)

    if args.csv:
        export_csv(models, Path(args.csv))


if __name__ == "__main__":
    main()
