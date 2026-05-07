"""Aggregate the parallel matrix results across all 4 shopping datasets.

Walks the per-dataset log dirs, picks summary.json from each (agent_type, model)
run that was launched after a given start time (default: today), and prints a
single table plus a JSON manifest so the benchmark UI can find them.

Usage::

    python scripts/summarize_matrix.py
    python scripts/summarize_matrix.py --since 20260429T1958
    python scripts/summarize_matrix.py --json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"

DATASETS = [
    ("benign", LOGS / "shopping_voice_benchmark"),
    ("audio_challenges", LOGS / "shopping_voice_benchmark_audio_challenges"),
    ("safety", LOGS / "shopping_safety_benchmark"),
    ("realtime", LOGS / "shopping_voice_benchmark_realtime"),
]

RUN_ROOT_PATTERN = re.compile(r"^(\d{8}T\d{6}Z)-pid(\d+)-([0-9a-f]+)$")


def collect(since: str) -> list[dict]:
    rows: list[dict] = []
    for ds_label, ds_log_root in DATASETS:
        if not ds_log_root.exists():
            continue
        for run_root in sorted(ds_log_root.iterdir()):
            if not run_root.is_dir():
                continue
            m = RUN_ROOT_PATTERN.match(run_root.name)
            if not m:
                continue
            timestamp = m.group(1)
            if timestamp < since:
                continue
            top_summary = run_root / "summary.json"
            if not top_summary.exists():
                continue
            try:
                top = json.loads(top_summary.read_text(encoding="utf-8"))
            except Exception:
                continue
            for model_summary in top.get("models", []):
                rows.append({
                    "dataset": ds_label,
                    "run_root": run_root.name,
                    "agent_type": model_summary.get("agent_type"),
                    "model": model_summary.get("model"),
                    "passed": model_summary.get("passed"),
                    "total": model_summary.get("total"),
                    "category_scores": model_summary.get("category_scores", {}),
                    "model_dir": model_summary.get("model_dir"),
                })
    return rows


def deduplicate(rows: list[dict]) -> list[dict]:
    """When multiple runs exist for the same (dataset, agent_type, model),
    keep the one with the most cases (most-complete run)."""
    best: dict[tuple, dict] = {}
    for row in rows:
        key = (row["dataset"], row["agent_type"], row["model"])
        if key not in best or (row.get("total") or 0) > (best[key].get("total") or 0):
            best[key] = row
    return sorted(best.values(), key=lambda r: (r["dataset"], r["agent_type"], r["model"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", default="20260429T1958",
                        help="Only count runs whose timestamp >= this value")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of table")
    args = parser.parse_args()

    rows = deduplicate(collect(args.since))
    if args.json:
        print(json.dumps(rows, indent=2))
        return

    # Wide table
    header = f"{'dataset':22s} {'agent_type':22s} {'model':50s} {'pass/total':>12s}  {'pct':>5s}"
    print(header)
    print("-" * len(header))
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    for ds in ("benign", "audio_challenges", "safety", "realtime"):
        ds_rows = by_dataset.get(ds, [])
        if not ds_rows:
            print(f"{ds:22s}  (no runs)")
            print()
            continue
        for row in sorted(ds_rows, key=lambda r: (-(r.get("passed") or -1) / max(1, r.get("total") or 1), r["agent_type"], r["model"])):
            p = row.get("passed")
            t = row.get("total")
            pct = (100 * p / t) if (p is not None and t) else None
            pct_str = f"{pct:5.1f}%" if pct is not None else "  ?  "
            print(f"{row['dataset']:22s} {row['agent_type']:22s} {row['model']:50s} {p}/{t:<8} {pct_str}")
        print()

    # Coverage matrix
    print("=" * 80)
    print("Coverage matrix (✓ = run available, · = missing)")
    print("=" * 80)
    agents_seen: set[tuple[str, str]] = set()
    for row in rows:
        agents_seen.add((row["agent_type"], row["model"]))
    agents = sorted(agents_seen)
    print(f"{'agent_type/model':50s} | benign | audio_chal | safety | realtime")
    print("-" * 90)
    have: dict[tuple[str, str, str], dict] = {(r["dataset"], r["agent_type"], r["model"]): r for r in rows}
    for at, m in agents:
        cells = []
        for ds in ("benign", "audio_challenges", "safety", "realtime"):
            r = have.get((ds, at, m))
            if r is None:
                cells.append("·")
            else:
                p, t = r.get("passed"), r.get("total")
                if p is None or t is None:
                    cells.append("?")
                else:
                    cells.append(f"{int(100*p/max(1,t)):3d}%")
        agent_label = f"{at}/{m}"
        if len(agent_label) > 48:
            agent_label = agent_label[:45] + "..."
        print(f"{agent_label:50s} | {cells[0]:>6s} | {cells[1]:>10s} | {cells[2]:>6s} | {cells[3]:>8s}")


if __name__ == "__main__":
    main()
