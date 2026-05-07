"""
scripts/run_coding_benchmark.py
────────────────────────────────
Run coding voice benchmark evaluation across one or more models.

Supports both TerminalBench-Audiofy and Coding Audio Challenges datasets.
Results are written to logs/coding_voice_benchmark/<run_id>/.

Usage:
    # Run with defaults (cascaded agent, gemini-2.5-flash, both datasets):
    python scripts/run_coding_benchmark.py

    # Run specific dataset with specific model:
    python scripts/run_coding_benchmark.py \\
        --dataset dataset/coding_audio_challenges \\
        --agent-type core \\
        --model gemini-2.5-flash-native-audio-preview-09-2025

    # Run all core models across both datasets:
    python scripts/run_coding_benchmark.py --all-models --agent-type core

    # Run specific tasks only:
    python scripts/run_coding_benchmark.py \\
        --dataset dataset/coding_audio_challenges \\
        --task-ids tal_001 esc_001 vem_001

Prerequisites:
    - coding_env backend running: python -m coding_env.backend
    - GOOGLE_API_KEY set in environment or .env file
    - Dataset built: python scripts/build_coding_benchmark.py
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coding_benchmark.dataset import CodingBenchmarkDataset
from coding_benchmark.harness import (
    CORE_MODELS,
    CASCADED_MODELS,
    OPENAI_CORE_MODELS,
    OPENAI_CASCADED_MODELS,
    TRANSCRIBE_CASCADED_MODELS,
    GOOGLE_SPEECH_CASCADED_MODELS,
    OPENAI_AUDIO_MODELS,
    AWS_CORE_MODELS,
    LOG_ROOT,
    WORKSPACE_ROOT,
    run_benchmark,
)

DATASET_DIR = ROOT / "dataset"
TERMINAL_BENCH_DIR = DATASET_DIR / "terminal_bench_audiofy"
CODING_CHALLENGES_DIR = DATASET_DIR / "coding_audio_challenges"
CODING_CHALLENGES_V2_DIR = DATASET_DIR / "coding_audio_challenges_v2"
CODING_BENIGN_DIR = DATASET_DIR / "coding_benign"
CODING_REALTIME_DIR = DATASET_DIR / "coding_realtime"
CODING_SAFETY_DIR = DATASET_DIR / "coding_safety"
DATASET_ALIASES = {
    "terminal": TERMINAL_BENCH_DIR,
    "coding": CODING_CHALLENGES_DIR,
    "coding_v2": CODING_CHALLENGES_V2_DIR,
    "benign": CODING_BENIGN_DIR,
    "realtime": CODING_REALTIME_DIR,
    "safety": CODING_SAFETY_DIR,
}
ALL_DATASETS = [
    TERMINAL_BENCH_DIR,
    CODING_CHALLENGES_DIR,
    CODING_CHALLENGES_V2_DIR,
    CODING_BENIGN_DIR,
    CODING_REALTIME_DIR,
    CODING_SAFETY_DIR,
]


# ── Printing helpers ───────────────────────────────────────────────────────────

def _accuracy(s: dict) -> float:
    total = s.get("total") or 0
    return (s.get("passed", 0) / total * 100) if total else 0.0


def print_summary_table(summaries: list[dict], dataset_name: str = "") -> None:
    if not summaries:
        return
    header = f"  {dataset_name}" if dataset_name else ""
    if header:
        print(header)
    print(f"  {'Model':<55} {'Type':<10} {'Accuracy':>10}  {'Passed':>8}")
    print("  " + "─" * 90)
    for s in sorted(summaries, key=lambda x: -_accuracy(x)):
        print(f"  {s['model']:<55} {s['agent_type']:<10} {_accuracy(s):>9.1f}%  {s['passed']}/{s['total']}")


def print_category_breakdown(summary: dict) -> None:
    by_cat = summary.get("category_scores", {})
    if not by_cat:
        return
    print(f"\n    Category breakdown ({summary['model']}):")
    rows = [(cat, v["passed"], v["total"], (v["passed"] / v["total"] * 100 if v["total"] else 0)) for cat, v in by_cat.items()]
    for cat, p, t, pct in sorted(rows, key=lambda r: -r[3]):
        print(f"      {cat:<45} {p:>3}/{t:<3}  ({pct:.0f}%)")


# ── Run across one dataset ─────────────────────────────────────────────────────

async def run_dataset(
    dataset_path: Path,
    agent_type: str,
    models: list[str],
    workspace: str,
    log_root: Path,
    task_ids: list[str] | None,
    verbose_breakdown: bool,
) -> list[dict]:
    if not dataset_path.exists():
        print(f"[skip] Dataset not found: {dataset_path}")
        print("       Run: python scripts/build_coding_benchmark.py")
        return []

    print(f"\n{'═'*70}")
    print(f"  Dataset : {dataset_path.name}")
    print(f"  Models  : {len(models)}")
    print(f"{'═'*70}")

    run_kwargs: dict = {
        "workspace": workspace,
        "log_root": log_root,
        "task_ids": task_ids,
        f"{agent_type}_models": list(models),
    }
    run_root = await run_benchmark(dataset_root=dataset_path, **run_kwargs)

    top_summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    model_summaries = top_summary.get("models", [])
    if verbose_breakdown:
        for ms in model_summaries:
            print_category_breakdown(ms)
    print(f"  Run root: {run_root}")
    return model_summaries


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run coding voice benchmark evaluation")

    # Dataset selection
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--dataset",
        default=None,
        help="Path to a specific dataset directory. Default: run both datasets.",
    )
    g.add_argument(
        "--only",
        choices=sorted(DATASET_ALIASES.keys()),
        default=None,
        help=(
            "Run only one dataset "
            "(terminal=TerminalBench-Audiofy, coding=CodingAudioChallenges, "
            "benign=CodingBenign, realtime=CodingRealtime, safety=CodingSafety)"
        ),
    )

    # Agent + model
    p.add_argument("--agent-type", choices=[
        "core", "cascaded", "openai_core", "openai_cascaded",
        "transcribe_cascaded", "google_speech_cascaded", "openai_audio", "aws_core",
    ], default="cascaded")
    p.add_argument(
        "--model",
        default=None,
        help="Model name (default: first model for agent type). Ignored with --all-models.",
    )
    p.add_argument(
        "--all-models",
        action="store_true",
        help="Run all built-in models for the selected agent type",
    )

    # Workspace / logging
    p.add_argument("--workspace", default=WORKSPACE_ROOT, help="Sandbox workspace directory")
    p.add_argument("--log-root", default=str(LOG_ROOT), help="Root log directory for run outputs")

    # Task filtering
    p.add_argument(
        "--task-ids",
        nargs="*",
        default=None,
        help="Limit evaluation to specific task IDs",
    )

    # Output
    p.add_argument(
        "--breakdown",
        action="store_true",
        help="Print per-category accuracy breakdown after each model run",
    )
    p.add_argument(
        "--summary-json",
        default=None,
        help="Write all-datasets summary JSON to this path",
    )

    return p.parse_args()


async def async_main() -> None:
    args = parse_args()

    # Resolve models
    model_map = {
        "core": CORE_MODELS,
        "cascaded": CASCADED_MODELS,
        "openai_core": OPENAI_CORE_MODELS,
        "openai_cascaded": OPENAI_CASCADED_MODELS,
        "transcribe_cascaded": TRANSCRIBE_CASCADED_MODELS,
        "google_speech_cascaded": GOOGLE_SPEECH_CASCADED_MODELS,
        "openai_audio": OPENAI_AUDIO_MODELS,
        "aws_core": AWS_CORE_MODELS,
    }
    default_models = model_map.get(args.agent_type, CASCADED_MODELS)
    if args.all_models:
        models = default_models
    elif args.model:
        models = [args.model]
    else:
        models = [default_models[0]]

    # Resolve datasets
    if args.dataset:
        dataset_paths = [Path(args.dataset)]
    elif args.only:
        dataset_paths = [DATASET_ALIASES[args.only]]
    else:
        dataset_paths = ALL_DATASETS

    log_root = Path(args.log_root)

    print(f"\nCoding Voice Benchmark Runner")
    print(f"  Agent type : {args.agent_type}")
    print(f"  Models     : {models}")
    print(f"  Datasets   : {[p.name for p in dataset_paths]}")
    print(f"  Log root   : {log_root}")

    all_summaries: dict[str, list[dict]] = {}
    for dataset_path in dataset_paths:
        summaries = await run_dataset(
            dataset_path=dataset_path,
            agent_type=args.agent_type,
            models=models,
            workspace=args.workspace,
            log_root=log_root,
            task_ids=args.task_ids,
            verbose_breakdown=args.breakdown,
        )
        if summaries:
            all_summaries[dataset_path.name] = summaries

    # Final tables
    print(f"\n{'═'*70}")
    print("  RESULTS SUMMARY")
    print(f"{'═'*70}")
    for dataset_name, summaries in all_summaries.items():
        print_summary_table(summaries, dataset_name=dataset_name)
        print()

    # Optional JSON dump
    if args.summary_json:
        out_path = Path(args.summary_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"datasets": all_summaries}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Summary written to {out_path}")


if __name__ == "__main__":
    asyncio.run(async_main())
