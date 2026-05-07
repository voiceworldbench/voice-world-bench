import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shopping_benchmark.harness import add_latency_metrics_to_summary


def format_stat(summary: dict | None) -> str:
    if not summary:
        return "-"
    mean = summary.get("mean")
    p95 = summary.get("p95")
    if mean is None:
        return "-"
    if p95 is None:
        return f"{mean:.3f}s"
    return f"{mean:.3f}s / p95 {p95:.3f}s"


def build_latency_table(summary: dict) -> str:
    lines = [
        "| Model | Wall Time | First Assistant | First Tool | Tool Roundtrip |",
        "| --- | --- | --- | --- | --- |",
    ]
    for model_summary in summary.get("models", []):
        latency = model_summary.get("latency_metrics") or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{model_summary['model']} ({model_summary['agent_type']})",
                    format_stat(latency.get("wall_time_s")),
                    format_stat(latency.get("time_to_first_assistant_text_s")),
                    format_stat(latency.get("time_to_first_tool_call_s")),
                    format_stat(latency.get("tool_roundtrip_mean_s")),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill latency metrics into an audio benchmark summary.json")
    parser.add_argument("run_root", type=Path, help="Benchmark run root containing summary.json")
    args = parser.parse_args()

    summary_path = args.run_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    add_latency_metrics_to_summary(summary)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    table = build_latency_table(summary)
    (args.run_root / "latency_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
