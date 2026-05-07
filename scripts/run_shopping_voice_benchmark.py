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
    run_root = await run_benchmark(DATASET_ROOT)
    summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
