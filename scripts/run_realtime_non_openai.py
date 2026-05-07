"""Run realtime-protocol benchmark across non-OpenAI agents.

Wave 1 (shopease env, Python 3.11): Gemini core, Gemini cascaded, Google Speech
cascaded.
Wave 2 (nova_sonic env, Python 3.12): AWS Nova Sonic.

All logs land under logs/shopping_voice_benchmark_realtime/.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shopping_benchmark import harness as _harness
from shopping_benchmark.harness import run_benchmark

DATASET_ROOT = ROOT / "dataset" / "shopping_voice_benchmark_realtime"
_harness.LOG_ROOT = ROOT / "logs" / "shopping_voice_benchmark_realtime"
_harness.LOG_ROOT.mkdir(parents=True, exist_ok=True)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", choices=["shopease", "nova_sonic"], default="shopease")
    parser.add_argument("--resume-run", default=None)
    parser.add_argument("--category", default=None,
                        help="Only run tasks in this category (for smoke tests).")
    args = parser.parse_args()

    if args.wave == "shopease":
        kwargs = dict(
            core_models=[
                "gemini-2.5-flash-native-audio-preview-12-2025",
                "gemini-2.5-flash-native-audio-latest",
                "gemini-3.1-flash-live-preview",
            ],
            cascaded_models=[
                "gemini-2.5-flash",
                "gemini-3-flash-preview",
            ],
            google_speech_cascaded_models=[
                "gemini-2.5-flash",
                "gemini-3-flash-preview",
            ],
        )
    else:  # nova_sonic
        kwargs = dict(
            aws_core_models=[
                "amazon.nova-2-sonic-v1:0",
                "amazon.nova-sonic-v1:0",
            ],
        )

    # Optional category filter for fast iteration — monkey-patch the loader.
    if args.category:
        original_load = _harness.ShoppingBenchmarkDataset.load

        @classmethod
        def filtered_load(cls, root):
            ds = original_load(root)
            ds.tasks = [t for t in ds.tasks if t.category == args.category]
            print(f"Filtered to {len(ds.tasks)} tasks in category '{args.category}'")
            return ds

        _harness.ShoppingBenchmarkDataset.load = filtered_load

    run_root = await run_benchmark(DATASET_ROOT, resume_run=args.resume_run, **kwargs)
    summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps(summary.get("category_totals"), indent=2))
    print(f"\nRun root: {run_root}")


if __name__ == "__main__":
    asyncio.run(main())
