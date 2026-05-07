"""
scripts/run_realtime_benchmark.py
══════════════════════════════════
Run evaluation on the Shopping Voice Benchmark — Realtime Interaction split.

Dataset root: dataset/shopping_voice_benchmark_realtime/
Log root:     logs/shopping_voice_benchmark_realtime/

Realtime-benchmark is **core-agent only**. Barge-in, VAD, and mid-response
interruption semantics only exist on bidirectional streaming sessions
(Gemini Live, OpenAI Realtime, AWS Nova Sonic BiDir). Cascaded agents run
turn-by-turn and would silently degrade "interrupt" turns into sequential
turns, producing meaningless results. See CLAUDE.md / AGENTS.md.

By default runs all available API keys / core models. Pass --agent-type and
--model to run a single configuration.

Usage:
    python scripts/run_realtime_benchmark.py
    python scripts/run_realtime_benchmark.py --agent-type core --model gemini-2.5-flash-preview-native-audio-dialog
    python scripts/run_realtime_benchmark.py --agent-type openai_core --model gpt-4o-realtime-preview
    python scripts/run_realtime_benchmark.py --category "Multi-turn Purchase"
    python scripts/run_realtime_benchmark.py --task bic_01
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_ROOT = ROOT / "dataset" / "shopping_voice_benchmark_realtime"
REALTIME_LOG_ROOT = ROOT / "logs" / "shopping_voice_benchmark_realtime"

# Redirect log root so realtime results don't mix with the non-realtime
# shopping_voice_benchmark tree. Must be set before importing harness (which
# reads the env var at module load time).
os.environ["REALTIME_BENCHMARK_LOG_ROOT"] = str(REALTIME_LOG_ROOT)

from shopping_benchmark.harness import (  # noqa: E402
    run_benchmark,
    ShoppingBenchmarkDataset,
    patch_websockets_connect_for_genai,
    add_latency_metrics_to_summary,
    LOG_ROOT,
)

# Sanity check — if anything else already imported harness, our env override
# is too late and realtime runs would land in the wrong log tree.
assert LOG_ROOT == REALTIME_LOG_ROOT, (
    f"LOG_ROOT={LOG_ROOT} != REALTIME_LOG_ROOT={REALTIME_LOG_ROOT}; "
    "shopping_benchmark.harness was imported before the log-root override."
)


# ── Default core models ────────────────────────────────────────────────────────
DEFAULT_GEMINI_CORE = os.getenv("REALTIME_GEMINI_CORE_MODEL", "gemini-2.5-flash-preview-native-audio-dialog")
DEFAULT_OPENAI_CORE = os.getenv("REALTIME_OPENAI_CORE_MODEL", "gpt-4o-realtime-preview")
DEFAULT_AWS_CORE = os.getenv("REALTIME_AWS_CORE_MODEL", "")

CORE_AGENT_TYPES = {"core", "openai_core", "aws_core"}


def print_breakdown(summary: dict) -> None:
    print(f"\nRun root: {summary['run_root']}")
    print(f"Dataset:  {summary['dataset_root']}")
    print(f"Tasks:    {summary['dataset_summary']['task_count']}")
    print()
    for model_summary in summary.get("models", []):
        passed = model_summary["passed"]
        total = model_summary["total"]
        pct = 100 * passed / total if total else 0
        print(f"┌─ {model_summary['agent_type']:15s} | {model_summary['model']}")
        print(f"│  Overall: {passed}/{total}  ({pct:.1f}%)")
        print("│  By category:")
        for cat, stats in sorted(model_summary.get("category_scores", {}).items()):
            p, t = stats["passed"], stats["total"]
            bar = "█" * p + "░" * (t - p)
            print(f"│    {cat:30s}  {p}/{t}  [{bar}]")
        latency = model_summary.get("latency_metrics") or {}
        if latency:
            print("│  Latency:")
            for metric in (
                "wall_time_s",
                "time_to_first_assistant_text_s",
                "time_to_first_tool_call_s",
                "time_to_first_audio_s",
                "tool_roundtrip_mean_s",
            ):
                stats = latency.get(metric)
                if stats:
                    print(
                        f"│    {metric:40s}  mean={stats['mean']:.2f}s "
                        f"median={stats['median']:.2f}s  p95={stats['p95']:.2f}s"
                    )
        print("└" + "─" * 70)
        print()


async def run_single_model(
    dataset: ShoppingBenchmarkDataset,
    agent_type: str,
    model: str,
    run_root: Path,
) -> dict:
    """Run a single model and return its summary."""
    return await run_model(dataset, agent_type, model, run_root)


async def main_async(args: argparse.Namespace) -> None:
    patch_websockets_connect_for_genai()

    if args.agent_type and args.agent_type not in CORE_AGENT_TYPES:
        sys.exit(
            f"--agent-type {args.agent_type!r} is not allowed for the realtime benchmark. "
            f"Only core agents can exhibit barge-in / VAD behavior. "
            f"Use one of: {sorted(CORE_AGENT_TYPES)}."
        )

    # Build filter predicate (applied inside run_benchmark after it reloads the
    # dataset — mutating dataset.tasks here would be dropped by the reload).
    task_filter = None
    categories = [c for c in (args.category or "").split(",") if c.strip()]
    task_prefixes = [p for p in (args.task or "").split(",") if p.strip()]
    if categories or task_prefixes:

        def task_filter(t):  # noqa: E306
            if categories and t.category not in categories:
                return False
            if task_prefixes and not any(t.task_id.startswith(p) for p in task_prefixes):
                return False
            return True

        # Preview count against the on-disk dataset so the user sees what will
        # run before backends get spawned.
        preview = ShoppingBenchmarkDataset.load(DATASET_ROOT)
        kept = [t for t in preview.tasks if task_filter(t)]
        print(f"Filtered: {len(kept)}/{len(preview.tasks)} tasks")
        if not kept:
            print("No tasks match filter. Exiting.")
            return

    # Validation
    preview_ds = ShoppingBenchmarkDataset.load(DATASET_ROOT)
    errors = preview_ds.validate()
    if errors:
        print(f"Dataset validation ERRORS ({len(errors)}):")
        for e in errors:
            print(f"  - {e}")
        if not args.ignore_validation_errors:
            sys.exit(1)

    # Build core-only model lists. Priority:
    #   1. Multi-flag lists (--core X --core Y --openai-core Z ...) if any given
    #   2. --agent-type + --model (single pair)
    #   3. Defaults from env (one per agent type that has keys available)
    multi_any = any([args.core, args.openai_core, args.aws_core])
    if multi_any:
        core_models = list(args.core or [])
        openai_core_models = list(args.openai_core or [])
        aws_core_models = list(args.aws_core or [])
        openai_audio_models = []
    elif args.agent_type and args.model:
        core_models = [args.model] if args.agent_type == "core" else []
        openai_core_models = [args.model] if args.agent_type == "openai_core" else []
        aws_core_models = [args.model] if args.agent_type == "aws_core" else []
        openai_audio_models = []
    else:
        core_models = [DEFAULT_GEMINI_CORE] if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") else []
        openai_core_models = [DEFAULT_OPENAI_CORE] if os.getenv("OPENAI_API_KEY") else []
        aws_core_models = [DEFAULT_AWS_CORE] if DEFAULT_AWS_CORE and os.getenv("AWS_ACCESS_KEY_ID") else []
        openai_audio_models = []

    if not any([core_models, openai_core_models, aws_core_models, openai_audio_models]):
        print("No API keys found. Set GOOGLE_API_KEY / GEMINI_API_KEY, OPENAI_API_KEY, or AWS_ACCESS_KEY_ID.")
        sys.exit(1)

    print(f"Models to run:")
    for m in core_models:
        print(f"  core:            {m}")
    for m in openai_core_models:
        print(f"  openai_core:     {m}")
    for m in aws_core_models:
        print(f"  aws_core:        {m}")
    print()

    # Pass empty lists as empty (not None) so run_benchmark doesn't fall back to
    # its default CORE_MODELS / CASCADED_MODELS lists for model buckets we
    # explicitly don't want.
    run_root = await run_benchmark(
        DATASET_ROOT,
        core_models=core_models,
        cascaded_models=[],
        openai_core_models=openai_core_models,
        openai_cascaded_models=[],
        openai_audio_models=openai_audio_models,
        aws_core_models=aws_core_models,
        google_speech_cascaded_models=[],
        transcribe_cascaded_models=[],
        task_filter=task_filter,
    )

    summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    print_breakdown(summary)
    print(f"\nFull results saved to: {run_root}")
    print(f"Summary JSON: {run_root / 'summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run shopping_voice_benchmark_realtime")
    parser.add_argument("--agent-type", choices=sorted(CORE_AGENT_TYPES),
                        help="Realtime benchmark is core-only; cascaded agent types are rejected.")
    parser.add_argument("--model", help="Model name (used with --agent-type)")
    # Multi-model flags — all may be repeated; run_benchmark executes all in parallel.
    parser.add_argument("--core", action="append", metavar="MODEL",
                        help="Gemini Live core model to evaluate (repeatable)")
    parser.add_argument("--openai-core", action="append", metavar="MODEL", dest="openai_core",
                        help="OpenAI Realtime core model to evaluate (repeatable)")
    parser.add_argument("--aws-core", action="append", metavar="MODEL", dest="aws_core",
                        help="AWS Bedrock Nova Sonic core model to evaluate (repeatable)")
    parser.add_argument("--category", help="Only run tasks in these categories (comma-separated allowed)")
    parser.add_argument("--task", help="Only run tasks with these ID prefixes (comma-separated allowed)")
    parser.add_argument("--ignore-validation-errors", action="store_true")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
