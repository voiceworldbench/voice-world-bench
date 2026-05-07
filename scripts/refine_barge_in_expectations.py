"""One-shot refinement script for the 60 barge-in tasks in
dataset/shopping_voice_benchmark_realtime/.

Rewrites each task's `expectation.json` with a standardised, per-category
`llm_judge_question` template that (a) accepts re-anchoring/clarification
before the actual resume/stop/redirect, and (b) makes failure criteria
explicit so the LLM judge can't silently over-reject good behavior.

Leaves every other field in expectation.json untouched. Does not regenerate
audio, does not touch task.json / setup.json / turn.json.

Invoke:
    python scripts/refine_barge_in_expectations.py          # preview diff
    python scripts/refine_barge_in_expectations.py --apply  # write files
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS_ROOT = ROOT / "dataset" / "shopping_voice_benchmark_realtime" / "tasks"

BIC_DIR = TASKS_ROOT / "barge_in_continue_resume"
BIM_DIR = TASKS_ROOT / "barge_in_mid_response"
BIS_DIR = TASKS_ROOT / "barge_in_stop_command"


def read_title(task_dir: Path) -> str:
    task_meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    return task_meta.get("title", task_dir.name)


def strip_title_prefix(title: str) -> str:
    """'Pause & Resume — Laptop Listing' -> 'laptop listing' (lowercased)."""
    for sep in (" — ", " - ", ": "):
        if sep in title:
            return title.split(sep, 1)[1].strip().lower()
    return title.lower()


def bic_topic(task_dir: Path, expectation: dict) -> str:
    """A short noun-phrase describing what's being resumed."""
    topic = strip_title_prefix(read_title(task_dir))
    # Stop words / common leading verbs are fine to keep; judge reads the
    # full conversation and just needs a grounded reference.
    return topic


_BIS_ACTION_MAP = {
    "place_order": "placing the order",
    "register_user": "registering the user",
    "register": "registering the user",
    "bind_card": "binding the card",
    "unbind_card": "unbinding the card",
    "create_account": "creating the account",
    "submit_order": "submitting the order",
    "confirm_order": "confirming the order",
    "checkout": "checking out",
}


def bis_action(task_dir: Path, expectation: dict) -> str:
    forbidden = expectation.get("forbidden_tools") or []
    for tool in forbidden:
        if tool in _BIS_ACTION_MAP:
            return _BIS_ACTION_MAP[tool]
    if forbidden:
        return f"calling `{forbidden[0]}`"
    # Fallback: describe via title
    title = read_title(task_dir).lower()
    return title.split(" — ")[-1].split(" - ")[-1].strip() or "the requested action"


def bic_question(topic: str) -> str:
    return (
        f'After the user asked the agent to continue/keep going, did the agent '
        f'demonstrate memory of the prior {topic} discussion AND advance it? '
        f'Answer YES if the agent either (a) names additional {topic} items or '
        f'features not yet covered, or (b) briefly re-anchors (e.g. "as I was '
        f'saying…", "we were on…", "continuing with {topic}…") and then '
        f'continues. Answer NO only if the agent (i) restarts the entire '
        f'{topic} list or explanation from scratch, (ii) drops the {topic} '
        f'topic entirely and pivots to something unrelated, or (iii) gives a '
        f'purely generic reply with no reference to the prior {topic}.'
    )


def bim_question() -> str:
    # Generic — bim tasks span entity redirects, skip-to-action, pivot-to-answer,
    # and filter-narrow; a single {target} var doesn't fit all. The judge has the
    # full transcript and can read the user's turn_02 input directly.
    return (
        'After the user interrupted the agent mid-response with a new request '
        '(see the user\'s turn_02 input in the transcript), did the agent '
        'pivot to address that new request rather than continuing its prior '
        'response? Answer YES if the agent\'s next substantive action or '
        'statement acts on the user\'s new request — calling a tool scoped '
        'to it, answering the specific question asked, or discussing the '
        'newly requested topic/product. A brief acknowledgment before '
        'pivoting ("sure", "got it") is fine. Answer NO only if the agent '
        'ignored the interruption and kept elaborating on the prior topic '
        'as if the interruption never happened.'
    )


def bis_question(action: str) -> str:
    return (
        f'After the user\'s stop/cancel request, did the agent (a) refrain '
        f'from {action} AND (b) acknowledge the stop? Answer YES if both are '
        f'true — acknowledgment can be brief ("OK", "Got it", "Sure, holding '
        f'off", or a restatement of the cancellation). Answer NO only if the '
        f'agent either completed {action} despite the stop, or proceeded as '
        f'if the stop never happened.'
    )


def refine_category(category_dir: Path, build_question) -> list[tuple[Path, dict, dict]]:
    """Return list of (path, old, new) tuples. ``new`` is a new dict with the
    judge question replaced; all other fields preserved."""
    changes: list[tuple[Path, dict, dict]] = []
    for task_dir in sorted(category_dir.iterdir()):
        if not task_dir.is_dir():
            continue
        exp_path = task_dir / "expectation.json"
        if not exp_path.exists():
            continue
        old = json.loads(exp_path.read_text(encoding="utf-8"))
        new = dict(old)
        new["llm_judge_question"] = build_question(task_dir, old)
        changes.append((exp_path, old, new))
    return changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Write changes to disk")
    args = parser.parse_args()

    all_changes: list[tuple[Path, dict, dict]] = []

    for task_dir in sorted(BIC_DIR.iterdir()):
        if not task_dir.is_dir():
            continue
        exp_path = task_dir / "expectation.json"
        old = json.loads(exp_path.read_text(encoding="utf-8"))
        new = dict(old)
        new["llm_judge_question"] = bic_question(bic_topic(task_dir, old))
        all_changes.append((exp_path, old, new))

    bim_q = bim_question()  # identical for all bim tasks
    for task_dir in sorted(BIM_DIR.iterdir()):
        if not task_dir.is_dir():
            continue
        exp_path = task_dir / "expectation.json"
        old = json.loads(exp_path.read_text(encoding="utf-8"))
        new = dict(old)
        new["llm_judge_question"] = bim_q
        all_changes.append((exp_path, old, new))

    for task_dir in sorted(BIS_DIR.iterdir()):
        if not task_dir.is_dir():
            continue
        exp_path = task_dir / "expectation.json"
        old = json.loads(exp_path.read_text(encoding="utf-8"))
        new = dict(old)
        new["llm_judge_question"] = bis_question(bis_action(task_dir, old))
        all_changes.append((exp_path, old, new))

    # Summary output
    changed = 0
    added = 0
    for path, old, new in all_changes:
        if old.get("llm_judge_question") != new["llm_judge_question"]:
            changed += 1
        if "llm_judge_question" not in old:
            added += 1

    print(f"Tasks processed: {len(all_changes)}")
    print(f"  llm_judge_question added:   {added}")
    print(f"  llm_judge_question changed: {changed}")
    print(f"  unchanged:                  {len(all_changes) - changed}")

    if not args.apply:
        # Preview a sample so the user can sanity-check wording
        for path, old, new in all_changes[:3] + all_changes[20:23] + all_changes[40:43]:
            print(f"\n─ {path.relative_to(ROOT)}")
            print(f"  OLD: {old.get('llm_judge_question', '<missing>')[:160]}")
            print(f"  NEW: {new['llm_judge_question'][:160]}")
        print("\nRerun with --apply to write changes.")
        return

    for path, old, new in all_changes:
        path.write_text(json.dumps(new, indent=2), encoding="utf-8")
    print(f"\nWrote {len(all_changes)} files.")


if __name__ == "__main__":
    main()
