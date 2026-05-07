import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shopping_benchmark.harness import run_benchmark


DATASET_ROOT = ROOT / "dataset" / "shopping_voice_benchmark_audio_challenges"
GEMINI_CORE_MODEL = "gemini-3.1-flash-live-preview"
GEMINI_CASCADED_MODEL = "gemini-3.1-flash-lite-preview"
OPENAI_CORE_MODEL = "gpt-realtime-1.5"
OPENAI_CASCADED_MODEL = "gpt-5.4-mini"


def print_breakdown(summary: dict) -> None:
    print(f"Run root: {summary['run_root']}")
    for model_summary in summary["models"]:
        print()
        print(f"{model_summary['agent_type']} | {model_summary['model']} | {model_summary['passed']}/{model_summary['total']}")
        print("Category scores:")
        for category, stats in model_summary["category_scores"].items():
            print(f"  {category}: {stats['passed']}/{stats['total']}")
        print("Challenge scores:")
        for challenge, stats in model_summary["challenge_scores"].items():
            print(f"  {challenge}: {stats['passed']}/{stats['total']}")
        latency = model_summary.get("latency_metrics") or {}
        if latency:
            print("Latency:")
            for metric in ("wall_time_s", "time_to_first_assistant_text_s", "time_to_first_tool_call_s", "tool_roundtrip_mean_s"):
                stats = latency.get(metric)
                if stats:
                    print(f"  {metric}: mean={stats['mean']}s median={stats['median']}s p95={stats['p95']}s")


async def main() -> None:
    run_root = await run_benchmark(
        DATASET_ROOT,
        core_models=[GEMINI_CORE_MODEL],
        cascaded_models=[GEMINI_CASCADED_MODEL],
        openai_core_models=[OPENAI_CORE_MODEL],
        openai_cascaded_models=[OPENAI_CASCADED_MODEL],
    )
    summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2))
    print()
    print_breakdown(summary)


if __name__ == "__main__":
    asyncio.run(main())
