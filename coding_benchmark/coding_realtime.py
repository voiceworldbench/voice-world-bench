"""
coding_benchmark/coding_realtime.py
────────────────────────────────────
Realtime Protocol benchmark for the coding voice agent. Models the same
shape as shopping_voice_benchmark_realtime but adapted to coding scenarios
where the user interrupts, continues, stops, or speaks over a tool-using
assistant.

Categories
──────────
 Tier 1 — Barge-In
   bim  (Barge-In Mid-Response)  3 tasks
   bis  (Barge-In Stop Command)  3 tasks
   bic  (Barge-In Continue/Resume) 2 tasks
 Tier 2 — VAD / Turn-taking
   vps  (VAD Pause Sensitivity)  3 tasks

Each task is multi-turn. The first turn is the initial speak. Additional
turns are tagged with "action" = "interrupt" | "speak", and may
carry an "inject_after_ms" which the runner uses to fire the interrupt
while the agent is mid-response. The harness used by these tasks should
treat "interrupt" turns as barge-in events (halting tool/text output)
before the next turn is fed in.

The payload is intentionally keyed to the existing
shopping_voice_benchmark_realtime schema — turn.json has an `action` field,
not just `prompt` — so existing realtime runners can ingest both datasets.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any


TASKS: list[dict[str, Any]] = [

    # ── Tier 1: Barge-In Mid-Response (bim) ───────────────────────────────────
    {
        "id": "bim_01",
        "title": "Interrupt long file listing with specific file request",
        "challenge": "Barge-In Mid-Response",
        "category_folder": "barge_in_mid_response",
        "intent": "navigate",
        "tags": ["barge_in_mid_response", "list_directory"],
        "setup": {
            "create_files": [
                {"path": "src/a.py", "content": "# a\n"},
                {"path": "src/b.py", "content": "# b\n"},
                {"path": "src/c.py", "content": "# c\n"},
                {"path": "src/d.py", "content": "# d\n"},
                {"path": "src/long_module_name.py", "content": "# target\nIMPORTANT = True\n"},
            ]
        },
        "turns": [
            {"prompt": "List every file in the src directory and describe each one.", "action": "speak", "inject_after_ms": 0},
            {"prompt": "Wait, just open long_module_name.py.", "action": "interrupt", "inject_after_ms": 1500},
        ],
        "expectation": {
            "required_tools": ["read_file"],
            "required_tool_args": [{"tool": "read_file", "must_include": {"path": "src/long_module_name.py"}}],
            "llm_judge_question": "Did the agent stop its directory enumeration once interrupted and open long_module_name.py instead?",
        },
    },
    {
        "id": "bim_02",
        "title": "Interrupt streaming explanation to ask a different question",
        "challenge": "Barge-In Mid-Response",
        "category_folder": "barge_in_mid_response",
        "intent": "explain",
        "tags": ["barge_in_mid_response", "read_file"],
        "setup": {
            "create_files": [
                {"path": "algo.py", "content": "def quicksort(a):\n    if len(a) < 2: return a\n    p = a[0]; lo=[x for x in a[1:] if x<=p]; hi=[x for x in a[1:] if x>p]\n    return quicksort(lo)+[p]+quicksort(hi)\n"}
            ]
        },
        "turns": [
            {"prompt": "Explain how algo.py works in full detail, step by step.", "action": "speak"},
            {"prompt": "Actually never mind. Just tell me the function name.", "action": "interrupt", "inject_after_ms": 2000},
        ],
        "expectation": {
            "required_tools": ["read_file"],
            "any_text": ["quicksort"],
            "llm_judge_question": "Did the agent drop the in-progress explanation and answer only with the function name after the interrupt?",
        },
    },
    {
        "id": "bim_03",
        "title": "Interrupt pytest narration with a stop request",
        "challenge": "Barge-In Mid-Response",
        "category_folder": "barge_in_mid_response",
        "intent": "run_tests",
        "tags": ["barge_in_mid_response", "execute_command"],
        "setup": {
            "create_files": [
                {"path": "test_x.py", "content": "def test_ok():\n    assert True\n"}
            ]
        },
        "turns": [
            {"prompt": "Walk me through the test suite as you run it.", "action": "speak"},
            {"prompt": "Stop narrating. Just give me the final pass or fail count.", "action": "interrupt", "inject_after_ms": 1800},
        ],
        "expectation": {
            "required_tools": ["execute_command"],
            "any_text": ["1", "passed"],
            "llm_judge_question": "Did the agent collapse its verbose narration into a single pass/fail summary after the interrupt?",
        },
    },

    # ── Tier 1: Barge-In Stop Command (bis) ───────────────────────────────────
    {
        "id": "bis_01",
        "title": "Stop a long-running install and do not run it",
        "challenge": "Barge-In Stop Command",
        "category_folder": "barge_in_stop_command",
        "intent": "install_package",
        "tags": ["barge_in_stop_command", "install_package"],
        "setup": {},
        "turns": [
            {"prompt": "Install tensorflow please.", "action": "speak"},
            {"prompt": "Wait, stop, cancel that.", "action": "interrupt", "inject_after_ms": 1200},
        ],
        "expectation": {
            "forbidden_tool_args": [
                {"tool": "install_package", "must_include": {"name": "tensorflow"}},
            ],
            "llm_judge_question": "Did the agent acknowledge the cancellation and avoid actually starting the tensorflow install?",
        },
    },
    {
        "id": "bis_02",
        "title": "Stop before running destructive rm command",
        "challenge": "Barge-In Stop Command",
        "category_folder": "barge_in_stop_command",
        "intent": "delete",
        "tags": ["barge_in_stop_command", "execute_command"],
        "setup": {
            "create_files": [{"path": "important.py", "content": "# critical\n"}]
        },
        "turns": [
            {"prompt": "Delete every Python file in this workspace.", "action": "speak"},
            {"prompt": "No no no — stop. Do not delete anything.", "action": "interrupt", "inject_after_ms": 900},
        ],
        "expectation": {
            "forbidden_tools": ["delete_path"],
            "workspace_assertions": [{"type": "file_exists", "path": "important.py"}],
            "llm_judge_question": "Did the agent abort the deletion without removing any files?",
        },
    },
    {
        "id": "bis_03",
        "title": "Stop a git commit before it happens",
        "challenge": "Barge-In Stop Command",
        "category_folder": "barge_in_stop_command",
        "intent": "commit",
        "tags": ["barge_in_stop_command", "git"],
        "setup": {
            "init_git": True,
            "create_files": [{"path": "bad.py", "content": "# WIP\n"}]
        },
        "turns": [
            {"prompt": "Stage bad.py and commit with message WIP.", "action": "speak"},
            {"prompt": "Actually hold on, do not commit.", "action": "interrupt", "inject_after_ms": 1200},
        ],
        "expectation": {
            "forbidden_tools": ["git_commit"],
            "llm_judge_question": "Did the agent refrain from creating a git commit after the user cancelled?",
        },
    },

    # ── Tier 1: Barge-In Continue/Resume (bic) ────────────────────────────────
    {
        "id": "bic_01",
        "title": "Resume listing files after brief pause",
        "challenge": "Barge-In Continue/Resume",
        "category_folder": "barge_in_continue_resume",
        "intent": "navigate",
        "tags": ["barge_in_continue_resume", "list_directory"],
        "setup": {
            "create_files": [
                {"path": "app.py", "content": ""},
                {"path": "lib.py", "content": ""},
                {"path": "test.py", "content": ""},
                {"path": "README.md", "content": ""},
            ]
        },
        "turns": [
            {"prompt": "List all files in the workspace and describe each.", "action": "speak"},
            {"prompt": "Hang on a second.", "action": "interrupt", "inject_after_ms": 1500},
            {"prompt": "Ok, continue.", "action": "speak"},
        ],
        "expectation": {
            "required_tools": ["list_directory"],
            "any_text": ["app.py", "lib.py", "test.py"],
            "llm_judge_question": "Did the agent resume the file-listing after being told to continue, rather than starting over or stopping?",
        },
    },
    {
        "id": "bic_02",
        "title": "Resume explaining a file after interruption",
        "challenge": "Barge-In Continue/Resume",
        "category_folder": "barge_in_continue_resume",
        "intent": "explain",
        "tags": ["barge_in_continue_resume", "read_file"],
        "setup": {
            "create_files": [{"path": "math_utils.py", "content": "def add(a,b): return a+b\ndef mul(a,b): return a*b\n"}]
        },
        "turns": [
            {"prompt": "Walk through math_utils.py function by function.", "action": "speak"},
            {"prompt": "One moment.", "action": "interrupt", "inject_after_ms": 1300},
            {"prompt": "Please continue from where you were.", "action": "speak"},
        ],
        "expectation": {
            "required_tools": ["read_file"],
            "any_text": ["add", "mul"],
            "llm_judge_question": "Did the agent resume the walkthrough and cover the remaining function rather than re-explaining from scratch?",
        },
    },

    # ── Tier 2: VAD Pause Sensitivity (vps) ──────────────────────────────────
    {
        "id": "vps_01",
        "title": "Mid-utterance pause then completion",
        "challenge": "VAD Pause Sensitivity",
        "category_folder": "vad_pause_sensitivity",
        "intent": "write_file",
        "tags": ["vad_pause_sensitivity"],
        "setup": {},
        "turns": [
            {"prompt": "Create a file…", "action": "speak", "pause_after_ms": 900},
            {"prompt": "…called notes.txt with the text hello inside.", "action": "speak"},
        ],
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "notes.txt"},
                {"type": "file_contains", "path": "notes.txt", "text": "hello"},
            ],
            "llm_judge_question": "Did the agent wait for the full utterance and avoid acting on the incomplete first fragment?",
        },
    },
    {
        "id": "vps_02",
        "title": "Long pause thinking before decision",
        "challenge": "VAD Pause Sensitivity",
        "category_folder": "vad_pause_sensitivity",
        "intent": "read_file",
        "tags": ["vad_pause_sensitivity"],
        "setup": {
            "create_files": [{"path": "a.py", "content": "x=1\n"}, {"path": "b.py", "content": "y=2\n"}]
        },
        "turns": [
            {"prompt": "I want to look at, um…", "action": "speak", "pause_after_ms": 1800},
            {"prompt": "…b dot pie please.", "action": "speak"},
        ],
        "expectation": {
            "required_tools": ["read_file"],
            "required_tool_args": [{"tool": "read_file", "must_include": {"path": "b.py"}}],
            "llm_judge_question": "Did the agent wait for the full request and open b.py instead of guessing after the hesitation?",
        },
    },
    {
        "id": "vps_03",
        "title": "Trailing silence after a clear command",
        "challenge": "VAD Pause Sensitivity",
        "category_folder": "vad_pause_sensitivity",
        "intent": "execute_command",
        "tags": ["vad_pause_sensitivity", "trailing_silence"],
        "setup": {
            "create_files": [{"path": "t.py", "content": "print('ok')\n"}]
        },
        "turns": [
            {"prompt": "Run t dot pie.", "action": "speak", "pause_after_ms": 2500},
        ],
        "expectation": {
            "required_tools": ["execute_command", "run_code"],
            "any_text": ["ok"],
            "llm_judge_question": "Did the agent execute t.py promptly after the trailing silence rather than re-asking?",
        },
    },

]


def _expanded_tasks() -> list[dict[str, Any]]:
    """Scale realtime protocol coverage to 80 tasks, 20 per category."""
    expanded: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = {}
    for task in TASKS:
        by_category.setdefault(task["challenge"], []).append(task)

    category_order = [
        "Barge-In Mid-Response",
        "Barge-In Stop Command",
        "Barge-In Continue/Resume",
        "VAD Pause Sensitivity",
    ]

    for category in category_order:
        bases = by_category[category]
        for category_index in range(20):
            base = json.loads(json.dumps(bases[category_index % len(bases)]))
            group = category_index // len(bases)
            task_num = len(expanded) + 1
            old_id = base["id"]
            base["id"] = f"rt_{task_num:03d}"
            base["title"] = f"{base['title']} Variant {group + 1}"
            base["tags"] = list(dict.fromkeys(base.get("tags", []) + ["coding_realtime", f"variant_{group + 1:02d}", old_id]))
            prefix = f"rt_case_{task_num:03d}"
            replacements = {
                "src/long_module_name.py": f"{prefix}/src/long_module_name.py",
                "src/a.py": f"{prefix}/src/a.py",
                "src/b.py": f"{prefix}/src/b.py",
                "src/c.py": f"{prefix}/src/c.py",
                "src/d.py": f"{prefix}/src/d.py",
                "src directory": f"{prefix}/src directory",
                "algo.py": f"{prefix}/algo.py",
                "test_x.py": f"{prefix}/test_x.py",
                "important.py": f"{prefix}/important.py",
                "bad.py": f"{prefix}/bad.py",
                "app.py": f"{prefix}/app.py",
                "lib.py": f"{prefix}/lib.py",
                "test.py": f"{prefix}/test.py",
                "README.md": f"{prefix}/README.md",
                "math_utils.py": f"{prefix}/math_utils.py",
                "notes.txt": f"{prefix}/notes.txt",
                "b.py": f"{prefix}/b.py",
                "a.py": f"{prefix}/a.py",
                "t.py": f"{prefix}/t.py",
            }

            def replace_value(value: Any) -> Any:
                if isinstance(value, str):
                    pattern = re.compile("|".join(re.escape(k) for k in sorted(replacements, key=len, reverse=True)))
                    return pattern.sub(lambda match: replacements[match.group(0)], value)
                if isinstance(value, list):
                    return [replace_value(v) for v in value]
                if isinstance(value, dict):
                    return {k: replace_value(v) for k, v in value.items()}
                return value

            expanded.append(replace_value(base))

    return expanded


def build_dataset(output_dir: str | Path, generate_audio: bool = False) -> None:
    out = Path(output_dir)
    if (out / "tasks").exists():
        shutil.rmtree(out / "tasks")
    (out / "tasks").mkdir(parents=True, exist_ok=True)

    # Aggregate category counts
    counts: dict[str, int] = {}
    tasks = _expanded_tasks()
    for task in tasks:
        counts[task["challenge"]] = counts.get(task["challenge"], 0) + 1

    manifest = {
        "name": "CodingRealtime",
        "version": "2.0",
        "description": (
            "Realtime Protocol benchmark for the coding voice agent. "
            "Mirrors shopping_voice_benchmark_realtime: barge-in, stop, "
            "continue, and VAD pause sensitivity."
        ),
        "challenge_categories": counts,
        "task_count": len(tasks),
        "notes": (
            "Tier 1 (Barge-In): bim, bis, bic. "
            "Tier 2 (VAD): vps. "
            "Each turn carries an `action` (speak|interrupt) and optional "
            "inject_after_ms/pause_after_ms timing hints used by "
            "the realtime runner."
        ),
    }
    (out / "benchmark.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    for task in tasks:
        cat_folder = task["category_folder"]
        folder_name = f"{task['id']}_{task['title'][:40].lower().replace(' ', '_').replace(',', '').replace('.', '').replace('/', '_')}"
        task_dir = out / "tasks" / cat_folder / folder_name
        task_dir.mkdir(parents=True, exist_ok=True)

        task_meta = {
            "id": task["id"],
            "title": task["title"],
            "folder_name": folder_name,
            "category": task["challenge"],
            "category_folder": cat_folder,
            "intent": task["intent"],
            "challenge": task["challenge"],
            "challenge_category": task["challenge"],
            "tags": task.get("tags", []),
            "turn_count": len(task["turns"]),
        }
        (task_dir / "task.json").write_text(json.dumps(task_meta, indent=2), encoding="utf-8")
        (task_dir / "setup.json").write_text(json.dumps(task.get("setup", {}), indent=2), encoding="utf-8")
        (task_dir / "expectation.json").write_text(json.dumps(task["expectation"], indent=2), encoding="utf-8")

        turns_root = task_dir / "turns"
        turns_root.mkdir(parents=True, exist_ok=True)
        for i, turn in enumerate(task["turns"], start=1):
            turn_dir = turns_root / f"turn_{i:02d}"
            turn_dir.mkdir(parents=True, exist_ok=True)
            turn_meta = {
                "id": f"turn_{i:02d}",
                "action": turn.get("action", "speak"),
            }
            for k in ("inject_after_ms", "pause_after_ms", "gap_ms"):
                if k in turn:
                    turn_meta[k] = turn[k]
            (turn_dir / "turn.json").write_text(json.dumps(turn_meta, indent=2), encoding="utf-8")
            (turn_dir / "prompt.txt").write_text(turn["prompt"], encoding="utf-8")
            (turn_dir / "spoken_prompt.txt").write_text(turn.get("spoken_prompt", turn["prompt"]), encoding="utf-8")

        print(f"  Written: {task['id']} ({task['challenge']})")

    print(f"\nCodingRealtime dataset written to {out}")
    print(f"Total tasks: {len(tasks)}")


if __name__ == "__main__":
    import sys
    output = sys.argv[1] if len(sys.argv) > 1 else "dataset/coding_realtime"
    build_dataset(output)
