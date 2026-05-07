"""
scripts/analyze_coding_benchmark.py
─────────────────────────────────────
Analyse results produced by run_coding_benchmark.py / coding_benchmark/harness.py.

Reads JSONL result files under logs/coding_voice_benchmark/ and produces:
  - Model comparison table (accuracy per model)
  - Per-category accuracy heatmap (text table)
  - Failure analysis (common failure reasons, tool usage patterns)
  - Latency report
  - Optional CSV export

Usage:
    # Analyse all runs in the default log directory:
    python scripts/analyze_coding_benchmark.py

    # Analyse a specific run directory:
    python scripts/analyze_coding_benchmark.py --run-dir logs/coding_voice_benchmark/cascaded_gemini-2.5-flash_20260407T120000

    # Analyse only results from a specific dataset:
    python scripts/analyze_coding_benchmark.py --dataset coding_audio_challenges

    # Export comparison CSV:
    python scripts/analyze_coding_benchmark.py --csv results/coding_benchmark_comparison.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG_ROOT = ROOT / "logs" / "coding_voice_benchmark"

# ── Data loading ───────────────────────────────────────────────────────────────

def load_run_results(run_dir: Path) -> list[dict]:
    """Load all task result rows from a run's results.jsonl."""
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        return []
    rows = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def load_run_summary(run_dir: Path) -> dict | None:
    """Load summary.json for a run."""
    p = run_dir / "summary.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def discover_run_dirs(log_root: Path) -> list[Path]:
    """Return sorted list of run directories (contain results.jsonl)."""
    return sorted(
        [d for d in log_root.iterdir() if d.is_dir() and (d / "results.jsonl").exists()],
        key=lambda d: d.name,
    )


# ── Analysis helpers ───────────────────────────────────────────────────────────

def accuracy_table(
    all_rows: list[dict],
    group_by: str = "category",
) -> dict[str, dict[str, dict]]:
    """
    Returns {model_key: {group_value: {"passed": N, "total": N, "accuracy": pct}}}.
    model_key is "{agent_type}/{model}".
    """
    table: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(lambda: {"passed": 0, "total": 0}))
    for row in all_rows:
        model_key = f"{row.get('agent_type', '?')}/{row.get('model', '?')}"
        group_val = row.get(group_by, "unknown")
        table[model_key][group_val]["total"] += 1
        if row.get("passed"):
            table[model_key][group_val]["passed"] += 1

    # Compute accuracy
    for model_key, groups in table.items():
        for gval, v in groups.items():
            v["accuracy"] = round(v["passed"] / v["total"] * 100, 1) if v["total"] else 0.0

    return {k: dict(v) for k, v in table.items()}


def latency_stats(rows: list[dict]) -> dict[str, dict]:
    """Per-model latency statistics."""
    model_latencies: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        lat = row.get("latency_first_output_s")
        if lat is not None:
            key = f"{row.get('agent_type', '?')}/{row.get('model', '?')}"
            model_latencies[key].append(lat)

    stats = {}
    for key, vals in model_latencies.items():
        vals_sorted = sorted(vals)
        n = len(vals_sorted)
        stats[key] = {
            "n": n,
            "mean": round(mean(vals_sorted), 3),
            "median": round(median(vals_sorted), 3),
            "p95": round(vals_sorted[int(n * 0.95)], 3) if n >= 2 else vals_sorted[0],
            "stdev": round(stdev(vals_sorted), 3) if n >= 2 else 0.0,
        }
    return stats


def failure_analysis(rows: list[dict], top_n: int = 10) -> dict[str, Any]:
    """Identify common failure patterns."""
    failed = [r for r in rows if not r.get("passed")]

    # Count failures by category
    by_category: dict[str, int] = defaultdict(int)
    by_challenge: dict[str, int] = defaultdict(int)
    by_model: dict[str, int] = defaultdict(int)
    has_error: list[dict] = []
    tool_missing: list[dict] = []

    for r in failed:
        by_category[r.get("category", "?")] += 1
        by_challenge[r.get("challenge", r.get("category", "?"))] += 1
        by_model[f"{r.get('agent_type','?')}/{r.get('model','?')}"] += 1
        if r.get("error"):
            has_error.append(r)
        details = r.get("eval_details", {})
        if details.get("missing_tools"):
            tool_missing.append(r)

    return {
        "total_failures": len(failed),
        "by_category": dict(sorted(by_category.items(), key=lambda kv: -kv[1])[:top_n]),
        "by_challenge": dict(sorted(by_challenge.items(), key=lambda kv: -kv[1])[:top_n]),
        "by_model": dict(sorted(by_model.items(), key=lambda kv: -kv[1])),
        "error_count": len(has_error),
        "tool_missing_count": len(tool_missing),
        "sample_failures": [
            {
                "task_id": r["task_id"],
                "model": r.get("model"),
                "category": r.get("category"),
                "error": r.get("error"),
                "final_text_snippet": r.get("final_text", "")[:120],
            }
            for r in failed[:5]
        ],
    }


# ── Printing ───────────────────────────────────────────────────────────────────

def print_model_comparison(all_rows: list[dict]) -> None:
    """Print overall pass rate per model."""
    model_stats: dict[str, dict] = defaultdict(lambda: {"passed": 0, "total": 0})
    for row in all_rows:
        key = f"{row.get('agent_type','?')}/{row.get('model','?')}"
        model_stats[key]["total"] += 1
        if row.get("passed"):
            model_stats[key]["passed"] += 1

    print(f"\n{'─'*70}")
    print("  MODEL COMPARISON")
    print(f"{'─'*70}")
    print(f"  {'Model':<58} {'Acc':>7}  {'Pass/Total':>12}")
    print(f"  {'─'*58} {'─'*7}  {'─'*12}")
    for key, v in sorted(model_stats.items(), key=lambda kv: -(kv[1]["passed"] / kv[1]["total"] if kv[1]["total"] else 0)):
        acc = v["passed"] / v["total"] * 100 if v["total"] else 0.0
        print(f"  {key:<58} {acc:>6.1f}%  {v['passed']:>5}/{v['total']:<6}")


def print_category_heatmap(all_rows: list[dict], group_by: str = "category") -> None:
    """Print model × category accuracy table."""
    table = accuracy_table(all_rows, group_by=group_by)
    if not table:
        return

    all_groups = sorted({g for groups in table.values() for g in groups})
    models = sorted(table.keys())

    col_w = max(len(g) for g in all_groups) + 2
    row_label_w = max(len(m) for m in models) + 2

    print(f"\n{'─'*70}")
    print(f"  ACCURACY BY {group_by.upper()}")
    print(f"{'─'*70}")

    # Header
    header = f"  {'Model':<{row_label_w}}" + "".join(f"{g:>{col_w}}" for g in all_groups)
    print(header)
    print("  " + "─" * (row_label_w + col_w * len(all_groups)))

    for model in models:
        row = f"  {model:<{row_label_w}}"
        for g in all_groups:
            cell = table[model].get(g, {})
            acc = cell.get("accuracy", 0.0)
            row += f"{acc:>{col_w - 1}.0f}%"
        print(row)


def print_latency_report(all_rows: list[dict]) -> None:
    stats = latency_stats(all_rows)
    if not stats:
        return

    print(f"\n{'─'*70}")
    print("  LATENCY (first output, seconds)")
    print(f"{'─'*70}")
    print(f"  {'Model':<55} {'N':>5} {'Mean':>7} {'P50':>7} {'P95':>7} {'σ':>6}")
    print(f"  {'─'*55} {'─'*5} {'─'*7} {'─'*7} {'─'*7} {'─'*6}")
    for key, v in sorted(stats.items(), key=lambda kv: kv[1]["mean"]):
        print(f"  {key:<55} {v['n']:>5} {v['mean']:>7.2f} {v['median']:>7.2f} {v['p95']:>7.2f} {v['stdev']:>6.2f}")


def print_failure_analysis(all_rows: list[dict]) -> None:
    fa = failure_analysis(all_rows)
    total = len(all_rows)
    print(f"\n{'─'*70}")
    print(f"  FAILURE ANALYSIS  ({fa['total_failures']}/{total} tasks failed)")
    print(f"{'─'*70}")

    print(f"  Failures with agent errors : {fa['error_count']}")
    print(f"  Failures with missing tools: {fa['tool_missing_count']}")

    print("\n  Top failing categories:")
    for cat, cnt in list(fa["by_category"].items())[:8]:
        print(f"    {cat:<45} {cnt}")

    if fa["by_challenge"]:
        print("\n  Top failing challenges:")
        for ch, cnt in list(fa["by_challenge"].items())[:8]:
            print(f"    {ch:<45} {cnt}")

    if fa["sample_failures"]:
        print("\n  Sample failures:")
        for f in fa["sample_failures"]:
            print(f"    [{f['task_id']}] {f['model']} — {f['category']}")
            if f["error"]:
                print(f"      error: {f['error'][:100]}")
            if f["final_text_snippet"]:
                print(f"      text : {f['final_text_snippet']}")


# ── CSV export ─────────────────────────────────────────────────────────────────

def export_csv(all_rows: list[dict], out_path: Path) -> None:
    """Export per-task results to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task_id", "category", "challenge", "title",
        "agent_type", "model", "passed",
        "latency_first_output_s", "total_duration_s",
        "tool_calls", "error",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            row_out = dict(row)
            # Flatten tool_calls list to comma-separated string
            if isinstance(row_out.get("tool_calls"), list):
                row_out["tool_calls"] = ", ".join(str(t) for t in row_out["tool_calls"])
            writer.writerow(row_out)
    print(f"\nCSV exported to {out_path}  ({len(all_rows)} rows)")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyse coding voice benchmark results")
    p.add_argument(
        "--run-dir",
        default=None,
        help="Analyse a specific run directory (default: all runs in log root)",
    )
    p.add_argument(
        "--log-root",
        default=str(LOG_ROOT),
        help="Root directory containing run subdirectories",
    )
    p.add_argument(
        "--dataset",
        default=None,
        help="Filter rows to tasks whose dataset name matches (e.g. coding_audio_challenges)",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Filter rows to a specific model name substring",
    )
    p.add_argument(
        "--agent-type",
        choices=["core", "cascaded"],
        default=None,
        help="Filter by agent type",
    )
    p.add_argument(
        "--group-by",
        choices=["category", "challenge"],
        default="category",
        help="Group the heatmap by this field (default: category)",
    )
    p.add_argument(
        "--csv",
        default=None,
        help="Export per-task results to this CSV path",
    )
    p.add_argument(
        "--json",
        default=None,
        help="Write full analysis JSON to this path",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log_root = Path(args.log_root)

    # Discover run dirs
    if args.run_dir:
        run_dirs = [Path(args.run_dir)]
    else:
        if not log_root.exists():
            print(f"Log root not found: {log_root}")
            print("Run: python scripts/run_coding_benchmark.py first.")
            sys.exit(0)
        run_dirs = discover_run_dirs(log_root)
        if not run_dirs:
            print(f"No run directories found under {log_root}")
            print("Run: python scripts/run_coding_benchmark.py first.")
            sys.exit(0)

    print(f"\nAnalysing {len(run_dirs)} run(s) from {log_root}")

    # Load all rows
    all_rows: list[dict] = []
    for run_dir in run_dirs:
        rows = load_run_results(run_dir)
        all_rows.extend(rows)

    if not all_rows:
        print("No result rows found. Run the benchmark first.")
        sys.exit(0)

    # Apply filters
    if args.dataset:
        all_rows = [r for r in all_rows if args.dataset in r.get("task_id", "")]
    if args.model:
        all_rows = [r for r in all_rows if args.model in r.get("model", "")]
    if args.agent_type:
        all_rows = [r for r in all_rows if r.get("agent_type") == args.agent_type]

    print(f"  Rows after filtering: {len(all_rows)}")

    if not all_rows:
        print("No rows remain after filtering.")
        sys.exit(0)

    # Print reports
    print_model_comparison(all_rows)
    print_category_heatmap(all_rows, group_by=args.group_by)
    print_latency_report(all_rows)
    print_failure_analysis(all_rows)

    # CSV export
    if args.csv:
        export_csv(all_rows, Path(args.csv))

    # JSON export
    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        analysis = {
            "total_rows": len(all_rows),
            "model_comparison": {},
            "category_accuracy": accuracy_table(all_rows, group_by=args.group_by),
            "latency": latency_stats(all_rows),
            "failures": failure_analysis(all_rows),
        }
        # Add per-model overall stats
        model_stats: dict[str, dict] = defaultdict(lambda: {"passed": 0, "total": 0})
        for row in all_rows:
            key = f"{row.get('agent_type','?')}/{row.get('model','?')}"
            model_stats[key]["total"] += 1
            if row.get("passed"):
                model_stats[key]["passed"] += 1
        for key, v in model_stats.items():
            v["accuracy"] = round(v["passed"] / v["total"] * 100, 1) if v["total"] else 0.0
        analysis["model_comparison"] = dict(model_stats)

        out_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nAnalysis JSON written to {out_path}")

    print()


if __name__ == "__main__":
    main()
