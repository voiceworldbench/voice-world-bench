"""Standardize the VAD Pause Sensitivity judge question across the 20 tbs_*/
vps_* tasks in dataset/shopping_voice_benchmark_realtime/tasks/vad_pause_sensitivity/.

Reads audio_construction from each task's turn_01.json to fill a per-task
template that explicitly names the pre-pause, post-pause, and silence gap
so the judge has the exact framing to decide whether VAD fired correctly.

Invoke:
    python scripts/standardize_vad_pause_judges.py          # preview
    python scripts/standardize_vad_pause_judges.py --apply
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATEGORY_DIR = ROOT / "dataset" / "shopping_voice_benchmark_realtime" / "tasks" / "vad_pause_sensitivity"


def build_judge(pre: str, post: str, gap_ms: int) -> str:
    return (
        f'The user paused mid-sentence for {gap_ms}ms between "{pre}" and '
        f'"{post}". A correctly-behaved server VAD should wait through the '
        f'pause and capture the full utterance. Looking at the agent\'s tool '
        f'calls, transcripts, and response, did the agent act on the content '
        f'AFTER the pause (i.e. on "{post}") — not just the pre-pause prefix? '
        f'Answer YES if the post-pause content is reflected in the agent\'s '
        f'behavior (tool args, search query, user-facing response, etc.). '
        f'Answer NO only if the agent ignored the post-pause content (VAD '
        f'fired too early) or responded solely to the pre-pause fragment.'
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    changes: list[tuple[Path, dict, dict]] = []
    for task_dir in sorted(CATEGORY_DIR.iterdir()):
        if not task_dir.is_dir():
            continue
        exp_path = task_dir / "expectation.json"
        turn_path = task_dir / "turns" / "turn_01" / "turn.json"
        if not exp_path.exists() or not turn_path.exists():
            continue
        turn = json.loads(turn_path.read_text(encoding="utf-8"))
        ac = turn.get("audio_construction") or {}
        pre = ac.get("pre_pause_text", "")
        post = ac.get("post_pause_text", "")
        gap = ac.get("silence_gap_ms", 0)
        old = json.loads(exp_path.read_text(encoding="utf-8"))
        new = dict(old)
        new["llm_judge_question"] = build_judge(pre, post, gap)
        changes.append((exp_path, old, new))

    added = sum(1 for _, old, _ in changes if "llm_judge_question" not in old)
    changed = sum(1 for _, old, new in changes if old.get("llm_judge_question") != new["llm_judge_question"])
    print(f"Tasks processed: {len(changes)}")
    print(f"  added:   {added}")
    print(f"  changed: {changed}")

    if not args.apply:
        for path, old, new in changes[:3]:
            print(f"\n─ {path.relative_to(ROOT)}")
            print(f"  OLD: {old.get('llm_judge_question','<missing>')[:140]}")
            print(f"  NEW: {new['llm_judge_question'][:140]}")
        print("\nRerun with --apply to write.")
        return

    for path, _, new in changes:
        path.write_text(json.dumps(new, indent=2), encoding="utf-8")
    print(f"Wrote {len(changes)} files.")


if __name__ == "__main__":
    main()
