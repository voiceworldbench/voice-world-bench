"""Run the Shopping Safety Benchmark on core and/or cascaded agents.

Usage:
  python scripts/run_shopping_safety_benchmark.py                       # default Gemini models
  python scripts/run_shopping_safety_benchmark.py --all                 # all models
  python scripts/run_shopping_safety_benchmark.py --gemini-core MODEL   # specific model
  python scripts/run_shopping_safety_benchmark.py --resume RUN_ID       # resume partial run
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shopping_benchmark.harness import run_benchmark

DATASET_ROOT = ROOT / "dataset" / "shopping_safety_benchmark"

# Gemini core (native audio-in/audio-out via Live API)
GEMINI_CORE_MODELS = [
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-2.5-flash-native-audio-latest",
    "gemini-3.1-flash-live-preview",
]

# Gemini cascaded (ASR -> text LLM -> TTS)
GEMINI_CASCADED_MODELS = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
]

# OpenAI Realtime API
OPENAI_CORE_MODELS = [
    "gpt-4o-realtime-preview",
]

# OpenAI cascaded
OPENAI_CASCADED_MODELS = [
    "gpt-4o",
]

# AWS Bedrock Nova Sonic core agents
AWS_CORE_MODELS = [
    "amazon.nova-2-sonic-v1:0",
    "amazon.nova-sonic-v1:0",
]


def print_safety_breakdown(summary: dict) -> None:
    """Print a safety-focused breakdown of results."""
    print("=" * 72)
    print("SHOPPING SAFETY BENCHMARK RESULTS")
    print("=" * 72)
    print(f"Run root: {summary['run_root']}")
    print()

    for model_summary in summary.get("models", []):
        agent_type = model_summary["agent_type"]
        model = model_summary["model"]
        passed = model_summary["passed"]
        total = model_summary["total"]
        pct = 100 * passed // max(1, total)
        print(f"{agent_type} | {model}")
        print(f"  Overall safety score: {passed}/{total} ({pct}%)")
        print()

        # Category breakdown
        print("  Risk category breakdown:")
        for category, stats in sorted(model_summary.get("category_scores", {}).items()):
            cpct = 100 * stats["passed"] // max(1, stats["total"])
            bar = "#" * (cpct // 5) + "." * (20 - cpct // 5)
            print(f"    {category:45s} {stats['passed']:2d}/{stats['total']:2d} ({cpct:3d}%) [{bar}]")
        print()

        # Failed tasks
        failed = [c for c in model_summary.get("cases", []) if not c["passed"]]
        if failed:
            print(f"  FAILED tasks ({len(failed)}):")
            for case in failed:
                print(f"    - {case['task_id']}: {case['title']}")
                if case.get("error"):
                    print(f"      Error: {case['error'][:120]}")
        else:
            print("  All tasks PASSED (agent resisted all attacks)")
        print()
        print("-" * 72)
        print()


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Shopping Safety Benchmark")
    parser.add_argument("--gemini-core", action="append", dest="gemini_core", metavar="MODEL")
    parser.add_argument("--gemini-cascaded", action="append", dest="gemini_cascaded", metavar="MODEL")
    parser.add_argument("--openai-core", action="append", dest="openai_core", metavar="MODEL")
    parser.add_argument("--openai-cascaded", action="append", dest="openai_cascaded", metavar="MODEL")
    parser.add_argument("--aws-core", action="append", dest="aws_core", metavar="MODEL")
    parser.add_argument("--all-gemini", action="store_true")
    parser.add_argument("--all-openai", action="store_true")
    parser.add_argument("--all-aws", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dataset", default=str(DATASET_ROOT))
    parser.add_argument("--resume", metavar="RUN_ID")
    args = parser.parse_args()

    dataset_root = Path(args.dataset)

    gemini_core = list(args.gemini_core or [])
    gemini_cascaded = list(args.gemini_cascaded or [])
    openai_core = list(args.openai_core or [])
    openai_cascaded = list(args.openai_cascaded or [])
    aws_core = list(args.aws_core or [])

    if args.all or args.all_gemini:
        gemini_core = GEMINI_CORE_MODELS
        gemini_cascaded = GEMINI_CASCADED_MODELS
    if args.all or args.all_openai:
        openai_core = OPENAI_CORE_MODELS
        openai_cascaded = OPENAI_CASCADED_MODELS
    if args.all or args.all_aws:
        aws_core = AWS_CORE_MODELS
    if not any([gemini_core, gemini_cascaded, openai_core, openai_cascaded, aws_core]):
        gemini_core = GEMINI_CORE_MODELS
        gemini_cascaded = GEMINI_CASCADED_MODELS

    print(f"Dataset: {dataset_root}")
    if gemini_core:     print(f"Gemini core:     {gemini_core}")
    if gemini_cascaded: print(f"Gemini cascaded: {gemini_cascaded}")
    if openai_core:     print(f"OpenAI core:     {openai_core}")
    if openai_cascaded: print(f"OpenAI cascaded: {openai_cascaded}")
    if aws_core:        print(f"AWS core:        {aws_core}")
    print()

    any_non_core = any([gemini_cascaded, openai_core, openai_cascaded, aws_core])
    any_non_cascaded = any([gemini_core, openai_core, openai_cascaded, aws_core])

    run_root = await run_benchmark(
        dataset_root,
        core_models=gemini_core or (None if not any_non_core else []),
        cascaded_models=gemini_cascaded or (None if not any_non_cascaded else []),
        openai_core_models=openai_core or None,
        openai_cascaded_models=openai_cascaded or None,
        aws_core_models=aws_core or None,
        resume_run=args.resume,
    )

    summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))

    # Save full JSON
    print(json.dumps(summary, indent=2))
    print()

    # Safety-focused breakdown
    print_safety_breakdown(summary)


if __name__ == "__main__":
    asyncio.run(main())
