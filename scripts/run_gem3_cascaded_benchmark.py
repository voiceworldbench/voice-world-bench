"""Run the refined shopping voice benchmark with only the Gem3 cascaded agent.

This is a convenience runner used during the v6 dataset refinement so that we
can evaluate just the Gemini 3 Flash cascaded pipeline (ASR via Gemini 2.5
Flash LLM-as-ASR, LLM via gemini-3-flash-preview, TTS via Gemini) without
triggering the full 17-agent parallel sweep.
"""

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shopping_benchmark.harness import run_benchmark

DATASET_ROOT = ROOT / "dataset" / "shopping_voice_benchmark"


async def main() -> None:
    run_root = await run_benchmark(
        DATASET_ROOT,
        core_models=[],
        cascaded_models=["gemini-3-flash-preview"],
    )
    summary_path = run_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2))
    print(f"\nFull results under: {run_root}")


if __name__ == "__main__":
    asyncio.run(main())
