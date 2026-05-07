"""
scripts/run_gem3_cascaded_coding.py
────────────────────────────────────
Run the four coding-domain benchmarks with just the Gem3 cascaded agent
(ASR via Gemini LLM-as-ASR, LLM via gemini-3-flash-preview, TTS via Gemini).

Datasets run:
  1. coding_benign
  2. coding_audio_challenges
  3. coding_realtime      (multi-turn, barge-in-aware — currently runs each
                          turn sequentially like a normal multi-turn task;
                          full realtime barge-in/VAD semantics are handled
                          by the existing runner where supported.)
  4. coding_safety

Prerequisites:
  - coding_env backend running:   python -m coding_env.backend
  - dataset/*/ built with audio:  python scripts/build_coding_full_benchmarks.py --generate-audio
  - GEMINI_API_KEY set in env / .env

Usage:
  python scripts/run_gem3_cascaded_coding.py
  python scripts/run_gem3_cascaded_coding.py --only coding_benign
  python scripts/run_gem3_cascaded_coding.py --task-ids bim_01 bis_02
  python scripts/run_gem3_cascaded_coding.py --max-tasks 3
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

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from coding_benchmark.dataset import CodingBenchmarkDataset
from coding_benchmark.harness import LOG_ROOT, WORKSPACE_ROOT, evaluate_dataset

DATASET_DIR = ROOT / "dataset"
ALL_NAMED = {
    "coding_benign":            DATASET_DIR / "coding_benign",
    "coding_audio_challenges":  DATASET_DIR / "coding_audio_challenges",
    "coding_realtime":          DATASET_DIR / "coding_realtime",
    "coding_safety":            DATASET_DIR / "coding_safety",
}
MODEL = "gemini-3-flash-preview"
AGENT_TYPE = "cascaded"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run coding benchmarks on the Gem3 cascaded agent")
    p.add_argument(
        "--only",
        action="append",
        choices=list(ALL_NAMED.keys()),
        default=None,
        help="Limit to one or more named benchmarks (repeatable)",
    )
    p.add_argument("--workspace", default=WORKSPACE_ROOT)
    p.add_argument("--log-root", default=str(LOG_ROOT))
    p.add_argument("--task-ids", nargs="*", default=None, help="Run only these task IDs")
    p.add_argument("--max-tasks", type=int, default=None, help="Truncate each dataset to N tasks (smoke test)")
    return p.parse_args()


async def run_one(name: str, dataset_path: Path, args: argparse.Namespace) -> dict | None:
    if not dataset_path.exists():
        print(f"[skip] {name}: dataset not built yet ({dataset_path})")
        return None

    print("\n" + "═" * 70)
    print(f"  {name}")
    print("═" * 70)

    dataset = CodingBenchmarkDataset.load(dataset_path)
    print(f"  summary: {dataset.summary()}")

    if args.max_tasks:
        dataset.tasks = dataset.tasks[: args.max_tasks]

    task_ids = args.task_ids
    if task_ids:
        # Filter — if a task id isn't in this dataset, skip it silently
        avail = {t.task_id for t in dataset.tasks}
        task_ids = [tid for tid in task_ids if tid in avail] or None
        if not task_ids:
            print(f"  [skip] no matching --task-ids in {name}")
            return None

    errors = dataset.validate()
    missing_audio = sum(1 for e in errors if "missing audio" in e)
    if missing_audio:
        print(f"  [warn] {missing_audio} tasks are missing input.wav — they will error at runtime.")

    summary = await evaluate_dataset(
        dataset=dataset,
        agent_type=AGENT_TYPE,
        model=MODEL,
        workspace=args.workspace,
        log_root=Path(args.log_root),
        task_ids=task_ids,
    )
    summary["dataset"] = name
    return summary


async def async_main() -> None:
    args = parse_args()
    selected = args.only or list(ALL_NAMED.keys())

    all_summaries: list[dict] = []
    for name in selected:
        summary = await run_one(name, ALL_NAMED[name], args)
        if summary:
            all_summaries.append(summary)

    print("\n" + "═" * 70)
    print("  FINAL SUMMARY — Gem3 cascaded")
    print("═" * 70)
    print(f"  {'Dataset':<30} {'Accuracy':>10}  {'Passed':>9}")
    for s in all_summaries:
        total = s.get("total", 0) or 0
        passed = s.get("passed", 0) or 0
        accuracy = s.get("accuracy")
        if accuracy is None:
            accuracy = (100.0 * passed / total) if total else 0.0
        print(f"  {s['dataset']:<30} {accuracy:>9.1f}%  {passed}/{total}")

    report_path = Path(args.log_root) / "gem3_cascaded_coding_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"\n  wrote {report_path}")


if __name__ == "__main__":
    asyncio.run(async_main())
