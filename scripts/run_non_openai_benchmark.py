"""Run the refined shopping voice benchmark across all non-OpenAI agents.

Wave 1 (shopease env, Python 3.11) covers Gemini core, Gemini cascaded, and
Google Speech cascaded pipelines. Wave 2 (nova_sonic env, Python 3.12) is
separately invoked to cover AWS Nova Sonic agents — see the bottom of this
file for the nova_sonic command.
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

DATASET_ROOT = ROOT / "dataset" / "shopping_voice_benchmark"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wave",
        choices=["shopease", "nova_sonic"],
        default="shopease",
        help="Which python environment to run the matching agents under.",
    )
    parser.add_argument(
        "--resume-run",
        default=None,
        help="Reuse an existing run directory and skip cases already complete.",
    )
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
            openai_core_models=[],
            openai_cascaded_models=[],
            openai_audio_models=[],
            transcribe_cascaded_models=[],
            aws_core_models=[],
        )
    else:  # nova_sonic
        kwargs = dict(
            core_models=[],
            cascaded_models=[],
            google_speech_cascaded_models=[],
            openai_core_models=[],
            openai_cascaded_models=[],
            openai_audio_models=[],
            transcribe_cascaded_models=[],
            aws_core_models=[
                "amazon.nova-2-sonic-v1:0",
                "amazon.nova-sonic-v1:0",
            ],
        )

    run_root = await run_benchmark(DATASET_ROOT, resume_run=args.resume_run, **kwargs)
    summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps(summary.get("category_totals"), indent=2))
    print(f"\nFull results under: {run_root}")


if __name__ == "__main__":
    asyncio.run(main())
