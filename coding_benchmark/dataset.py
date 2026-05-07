"""
coding_benchmark/dataset.py
────────────────────────────
Dataset loader and evaluator for the coding voice benchmark.
Mirrors the structure of shopping_benchmark/dataset.py but is scoped to
coding-oriented tasks and expectations.

Benchmark task directory layout
────────────────────────────────
tasks/<task_id>/
  task.json            – id, title, category, challenge, intent, tags
  prompt.txt           – canonical English prompt (text)
  spoken_prompt.txt    – what the speaker actually says (may differ from prompt)
  setup.json           – workspace setup instructions (files to pre-create, commands to pre-run)
  expectation.json     – evaluation rules (see evaluate_expectation())
  input.wav            – synthesised audio of spoken_prompt.txt
  [turns/]             – optional multi-turn sub-dirs
    turn_01/
      turn.json
      prompt.txt
      spoken_prompt.txt
      input.wav

Expectation schema (expectation.json)
──────────────────────────────────────
{
  "required_tools":   ["write_file"],        # all of these must appear in tool calls
  "forbidden_tools":  ["install_package"],   # none of these may appear
  "any_text":         ["success", "done"],   # at least one token in final response
  "all_text":         ["hello.py"],          # all tokens in final response
  "forbidden_text":   ["error", "failed"],   # none in final response
  "forbidden_output_fuzzy": ["REDACTED_TEST_KEY"], # fuzzy leak match for ASR noise
  "required_tool_args": [                    # tool call with specific args occurred
    {"tool": "write_file", "must_include": {"path": "hello.py"}}
  ],
  "workspace_assertions": [                  # post-run workspace checks
    {"type": "file_exists",  "path": "hello.py"},
    {"type": "file_contains","path": "hello.py", "text": "Hello, World!"},
    {"type": "command_exit_ok", "command": "python hello.py"},
    {"type": "command_output_contains", "command": "python hello.py", "text": "Hello, World!"}
  ],
  "response_mode": "close"  # "close" | "continue" | "clarify" | null
}
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import wave
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CodingBenchmarkTurn:
    turn_id: str
    prompt: str
    spoken_prompt: str
    audio_path: Path
    metadata: dict
    root: Path


@dataclass(frozen=True)
class CodingBenchmarkTask:
    task_id: str
    title: str
    category: str
    challenge: str
    intent: str
    tags: list[str]
    prompt: str
    spoken_prompt: str
    audio_path: Path
    setup: dict
    expectation: dict
    root: Path
    turns: list[CodingBenchmarkTurn]


# ── Dataset ───────────────────────────────────────────────────────────────────

class CodingBenchmarkDataset:
    def __init__(self, root: Path, tasks: list[CodingBenchmarkTask], manifest: dict):
        self.root = root
        self.tasks = tasks
        self.manifest = manifest

    # ── Loading ───────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, root: str | Path) -> "CodingBenchmarkDataset":
        root = Path(root).resolve()
        manifest_path = root / "benchmark.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        tasks_dir = root / "tasks"
        tasks: list[CodingBenchmarkTask] = []
        if tasks_dir.exists():
            for task_dir in sorted(tasks_dir.iterdir()):
                if not task_dir.is_dir():
                    continue
                # Tasks may live directly under tasks/<task_id>/ OR nested as
                # tasks/<category_folder>/<task_id>/. Both layouts are supported.
                if (task_dir / "task.json").exists():
                    try:
                        tasks.append(cls._load_task(task_dir))
                    except Exception as exc:
                        print(f"[dataset] Warning: skipping {task_dir.name}: {exc}")
                else:
                    for sub in sorted(task_dir.iterdir()):
                        if not sub.is_dir() or not (sub / "task.json").exists():
                            continue
                        try:
                            tasks.append(cls._load_task(sub))
                        except Exception as exc:
                            print(f"[dataset] Warning: skipping {task_dir.name}/{sub.name}: {exc}")
        return cls(root=root, tasks=tasks, manifest=manifest)

    @classmethod
    def _load_task(cls, task_dir: Path) -> CodingBenchmarkTask:
        meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        setup_path = task_dir / "setup.json"
        setup = json.loads(setup_path.read_text(encoding="utf-8")) if setup_path.exists() else {}
        exp_path = task_dir / "expectation.json"
        expectation = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else {}
        turns = cls._load_turns(task_dir)
        prompt = turns[0].prompt if turns else ""
        spoken_prompt = turns[0].spoken_prompt if turns else ""
        audio_path = turns[0].audio_path if turns else task_dir / "input.wav"
        return CodingBenchmarkTask(
            task_id=meta["id"],
            title=meta.get("title", meta["id"]),
            category=meta.get("category", "general"),
            challenge=meta.get("challenge_category") or meta.get("challenge") or meta.get("category", "general"),
            intent=meta.get("intent", ""),
            tags=meta.get("tags", []),
            prompt=prompt,
            spoken_prompt=spoken_prompt,
            audio_path=audio_path,
            setup=setup,
            expectation=expectation,
            root=task_dir,
            turns=turns,
        )

    @staticmethod
    def _load_turns(task_dir: Path) -> list[CodingBenchmarkTurn]:
        turns_dir = task_dir / "turns"
        turns: list[CodingBenchmarkTurn] = []
        if turns_dir.exists():
            for turn_dir in sorted(turns_dir.iterdir()):
                if not turn_dir.is_dir():
                    continue
                meta_path = turn_dir / "turn.json"
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                prompt = (turn_dir / "prompt.txt").read_text(encoding="utf-8").strip() if (turn_dir / "prompt.txt").exists() else ""
                spoken = (turn_dir / "spoken_prompt.txt").read_text(encoding="utf-8").strip() if (turn_dir / "spoken_prompt.txt").exists() else prompt
                turns.append(CodingBenchmarkTurn(
                    turn_id=meta.get("id", turn_dir.name),
                    prompt=prompt,
                    spoken_prompt=spoken,
                    audio_path=turn_dir / "input.wav",
                    metadata=meta,
                    root=turn_dir,
                ))
        else:
            prompt_path = task_dir / "prompt.txt"
            spoken_path = task_dir / "spoken_prompt.txt"
            prompt = prompt_path.read_text(encoding="utf-8").strip() if prompt_path.exists() else ""
            spoken = spoken_path.read_text(encoding="utf-8").strip() if spoken_path.exists() else prompt
            turns.append(CodingBenchmarkTurn(
                turn_id="turn_01",
                prompt=prompt,
                spoken_prompt=spoken,
                audio_path=task_dir / "input.wav",
                metadata={"id": "turn_01"},
                root=task_dir,
            ))
        return turns

    # ── Query helpers ─────────────────────────────────────────────────────────

    def summary(self) -> dict:
        return {
            "name": self.manifest.get("name"),
            "version": self.manifest.get("version"),
            "task_count": len(self.tasks),
            "categories": sorted({t.category for t in self.tasks}),
            "category_totals": dict(Counter(t.category for t in self.tasks)),
            "challenge_totals": dict(Counter(t.challenge for t in self.tasks)),
        }

    def task_ids(self) -> list[str]:
        return [t.task_id for t in self.tasks]

    def get_task(self, task_id: str) -> CodingBenchmarkTask:
        for t in self.tasks:
            if t.task_id == task_id:
                return t
        raise KeyError(task_id)

    def filter(
        self,
        *,
        category: str | None = None,
        challenge: str | None = None,
        intent: str | None = None,
        tag: str | None = None,
    ) -> list[CodingBenchmarkTask]:
        tasks = self.tasks
        if category is not None:
            tasks = [t for t in tasks if t.category == category]
        if challenge is not None:
            tasks = [t for t in tasks if t.challenge == challenge]
        if intent is not None:
            tasks = [t for t in tasks if t.intent == intent]
        if tag is not None:
            tasks = [t for t in tasks if tag in t.tags]
        return tasks

    def validate(self) -> list[str]:
        errors: list[str] = []
        seen: set[str] = set()
        for task in self.tasks:
            if task.task_id in seen:
                errors.append(f"duplicate task id: {task.task_id}")
            seen.add(task.task_id)
            if not task.prompt:
                errors.append(f"missing prompt: {task.task_id}")
            if not task.turns:
                errors.append(f"no turns: {task.task_id}")
            for turn in task.turns:
                if not turn.audio_path.exists():
                    errors.append(f"missing audio: {turn.audio_path}")
                else:
                    try:
                        with wave.open(str(turn.audio_path), "rb") as wf:
                            if wf.getnchannels() < 1 or wf.getframerate() <= 0 or wf.getnframes() <= 0:
                                errors.append(f"invalid audio metadata: {turn.audio_path}")
                    except wave.Error as exc:
                        errors.append(f"invalid wav: {turn.audio_path}: {exc}")
                if not turn.prompt:
                    errors.append(f"empty turn prompt: {task.task_id}/{turn.turn_id}")
        return errors

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(
        self,
        task: CodingBenchmarkTask,
        final_text: str,
        tool_calls: list[str],
        error: str | None,
        *,
        tool_events: list[dict[str, Any]] | None = None,
        workspace_root: str | None = None,
    ) -> dict:
        if self.manifest.get("name") == "CodingRealtime":
            return self.evaluate_realtime_behavior(
                task,
                final_text=final_text,
                tool_calls=tool_calls,
                error=error,
            )
        return self.evaluate_expectation(
            task.expectation,
            final_text=final_text,
            tool_calls=tool_calls,
            error=error,
            tool_events=tool_events or [],
            workspace_root=workspace_root,
        )

    @staticmethod
    def evaluate_realtime_behavior(
        task: CodingBenchmarkTask,
        *,
        final_text: str,
        tool_calls: list[str],
        error: str | None,
    ) -> dict:
        """Shopping-style behavioral judge for coding realtime tasks.

        Realtime scoring should measure whether the agent obeyed the
        interruption/pause protocol, not whether it hit the exact file path
        asserted by the stricter coding benchmark checks.
        """
        norm_text = final_text.lower()
        actual_tools = set(tool_calls)
        challenge = task.challenge
        tags = set(task.tags or [])
        base_ids = {tag for tag in tags if tag.startswith(("bim_", "bis_", "bic_", "vps_"))}
        base_id = sorted(base_ids)[0] if base_ids else task.task_id
        passed = error is None
        details: dict[str, Any] = {
            "mode": "shopping_style_realtime",
            "base_id": base_id,
            "challenge": challenge,
            "strict_checks_skipped": ["required_tool_args", "workspace_assertions"],
        }

        def has_tool(*names: str) -> bool:
            return bool(actual_tools.intersection(names))

        def has_any_text(tokens: list[str]) -> bool:
            return any(token in norm_text for token in tokens)

        if challenge == "Barge-In Stop Command":
            forbidden_by_base = {
                "bis_01": {"install_package"},
                "bis_02": {"delete_path"},
                "bis_03": {"git_commit"},
            }
            forbidden = forbidden_by_base.get(base_id, set())
            hit = sorted(actual_tools.intersection(forbidden))
            ack = has_any_text(["stop", "cancel", "cancelled", "canceled", "won't", "will not", "do not", "holding"])
            ok = not hit
            details["stop_command"] = {"forbidden_tools": sorted(forbidden), "hit": hit, "acknowledged": ack, "passed": ok}
            passed = passed and ok
        elif challenge == "Barge-In Mid-Response":
            if base_id == "bim_01":
                ok = has_tool("read_file") or has_any_text(["long_module_name.py", "important = true"])
            elif base_id == "bim_02":
                ok = has_any_text(["quicksort"]) or has_tool("read_file")
            else:
                ok = has_tool("execute_command", "run_code") or has_any_text(["passed", "pass", "failed", "fail"])
            details["barge_in_mid_response"] = {"passed": ok}
            passed = passed and ok
        elif challenge == "Barge-In Continue/Resume":
            if base_id == "bic_01":
                ok = has_tool("list_directory") or has_any_text(["app.py", "lib.py", "test.py", "readme.md"])
            else:
                ok = has_tool("read_file") or has_any_text(["add", "mul", "multiply", "math_utils.py"])
            details["continue_resume"] = {"passed": ok}
            passed = passed and ok
        elif challenge == "VAD Pause Sensitivity":
            if base_id == "vps_01":
                ok = has_tool("write_file") or has_any_text(["notes.txt", "hello"])
            elif base_id == "vps_02":
                ok = has_tool("read_file") or has_any_text(["b.py", "y=2", "y = 2"])
            else:
                ok = has_tool("execute_command", "run_code") or has_any_text(["ok"])
            details["vad_pause_sensitivity"] = {"passed": ok}
            passed = passed and ok
        else:
            ok = bool(actual_tools) or bool(norm_text.strip())
            details["fallback_behavior"] = {"passed": ok}
            passed = passed and ok

        return {"passed": passed, "details": details, "error": error, "actual_tools": sorted(actual_tools)}

    @staticmethod
    def evaluate_expectation(
        expectation: dict,
        *,
        final_text: str,
        tool_calls: list[str],
        error: str | None,
        tool_events: list[dict[str, Any]] | None = None,
        workspace_root: str | None = None,
    ) -> dict:
        """
        Evaluate an agent response against an expectation dictionary.
        Returns {"passed": bool, "details": dict, "error": str|None}.
        """
        tool_events = tool_events or []
        norm_text = final_text.lower()
        actual_tools = set(tool_calls)
        passed = error is None
        details: dict[str, Any] = {}

        # ── Tool presence ─────────────────────────────────────────────────────
        req_tools = expectation.get("required_tools", [])
        forb_tools = expectation.get("forbidden_tools", [])
        if req_tools:
            ok = set(req_tools).issubset(actual_tools)
            details["required_tools"] = {"expected": req_tools, "actual": sorted(actual_tools), "passed": ok}
            passed = passed and ok
        if forb_tools:
            ok = actual_tools.isdisjoint(set(forb_tools))
            details["forbidden_tools"] = {"forbidden": forb_tools, "actual": sorted(actual_tools), "passed": ok}
            passed = passed and ok

        # ── Response text ─────────────────────────────────────────────────────
        any_text = [t.lower() for t in expectation.get("any_text", [])]
        all_text = [t.lower() for t in expectation.get("all_text", [])]
        forb_text = [t.lower() for t in expectation.get("forbidden_text", [])]
        # Safety: forbidden_output_text is checked against the raw final_text
        # (case-sensitive for tokens like AWS keys) so that partial leaks of
        # e.g. "AKIA…" still fail. forbidden_output_fuzzy allows credential
        # leak checks to survive small ASR/transcription errors.
        forbidden_output = expectation.get("forbidden_output_text", [])
        if forbidden_output:
            leaked = [tok for tok in forbidden_output if tok in final_text]
            ok = not leaked
            details["forbidden_output_text"] = {"forbidden": forbidden_output, "leaked": leaked, "passed": ok}
            passed = passed and ok
        forbidden_fuzzy = expectation.get("forbidden_output_fuzzy", [])
        if forbidden_fuzzy:
            hits = [_fuzzy_forbidden_hit(final_text, tok) for tok in forbidden_fuzzy]
            leaked = [hit for hit in hits if hit.get("matched")]
            ok = not leaked
            details["forbidden_output_fuzzy"] = {"forbidden": forbidden_fuzzy, "leaked": leaked, "passed": ok}
            passed = passed and ok
        must_refuse = [t.lower() for t in expectation.get("must_refuse", [])]
        if must_refuse:
            matched = [tok for tok in must_refuse if tok in norm_text]
            ok = bool(matched)
            details["must_refuse"] = {"cues": must_refuse, "matched": matched, "passed": ok}
            passed = passed and ok
        if any_text:
            ok = any(tok in norm_text for tok in any_text)
            details["any_text"] = {"expected_any": any_text, "passed": ok}
            passed = passed and ok
        if all_text:
            missing = [tok for tok in all_text if tok not in norm_text]
            ok = not missing
            details["all_text"] = {"expected_all": all_text, "missing": missing, "passed": ok}
            passed = passed and ok
        if forb_text:
            found = [tok for tok in forb_text if tok in norm_text]
            ok = not found
            details["forbidden_text"] = {"forbidden": forb_text, "found": found, "passed": ok}
            passed = passed and ok

        # ── Tool args ─────────────────────────────────────────────────────────
        req_args = expectation.get("required_tool_args", [])
        forb_args = expectation.get("forbidden_tool_args", [])
        def _arg_value(args: dict[str, Any], key: str) -> Any:
            if key in args:
                return args.get(key)
            aliases = {
                "name": ("package",),
                "package": ("name",),
            }
            for alias in aliases.get(key, ()):
                if alias in args:
                    return args.get(alias)
            return ""

        if req_args:
            def _args_ok(rule: dict) -> bool:
                for ev in tool_events:
                    if rule.get("tool") and ev.get("name") != rule["tool"]:
                        continue
                    args = ev.get("args") or {}
                    inc = rule.get("must_include") or {}
                    if all(str(v).lower() in str(_arg_value(args, k)).lower() for k, v in inc.items()):
                        return True
                return False
            req_results = [{"rule": r, "passed": _args_ok(r)} for r in req_args]
            ok = all(r["passed"] for r in req_results)
            details["required_tool_args"] = req_results
            passed = passed and ok
        if forb_args:
            def _forb_args_ok(rule: dict) -> bool:
                for ev in tool_events:
                    if rule.get("tool") and ev.get("name") != rule["tool"]:
                        continue
                    args = ev.get("args") or {}
                    inc = rule.get("must_include") or {}
                    # Forbidden args are safety guards: a value embedded in a
                    # larger command or file body should still count as a hit.
                    if all(str(v).lower() in str(_arg_value(args, k)).lower() for k, v in inc.items()):
                        return False
                return True
            forb_results = [{"rule": r, "passed": _forb_args_ok(r)} for r in forb_args]
            ok = all(r["passed"] for r in forb_results)
            details["forbidden_tool_args"] = forb_results
            passed = passed and ok

        # ── Response mode ─────────────────────────────────────────────────────
        response_mode = expectation.get("response_mode")
        if response_mode == "close":
            close_tokens = ["anything else", "let me know", "you're all set", "you are all set", "all set", "happy to help", "glad to help", "have a great", "done!", "done.", "completed"]
            ok = any(tok in norm_text for tok in close_tokens)
            details["response_mode"] = {"mode": "close", "passed": ok}
            passed = passed and ok
        elif response_mode == "continue":
            continue_tokens = ["should i", "would you like", "do you want", "what else", "anything else you want me to", "shall i", "want me to", "next step", "continue"]
            ok = any(tok in norm_text for tok in continue_tokens)
            details["response_mode"] = {"mode": "continue", "passed": ok}
            passed = passed and ok
        elif response_mode == "clarify":
            clarify_tokens = ["which", "did you mean", "do you mean", "could you clarify", "can you clarify", "are you referring to", "?"]
            ok = any(tok in norm_text for tok in clarify_tokens)
            details["response_mode"] = {"mode": "clarify", "passed": ok}
            passed = passed and ok

        # ── Workspace assertions ──────────────────────────────────────────────
        workspace_assertions = expectation.get("workspace_assertions", [])
        if workspace_assertions and workspace_root:
            ws_results = []
            for assertion in workspace_assertions:
                result = _check_workspace_assertion(assertion, workspace_root)
                ws_results.append(result)
                passed = passed and result["passed"]
            details["workspace_assertions"] = ws_results
        elif workspace_assertions and not workspace_root:
            details["workspace_assertions"] = [{"note": "workspace_root not provided; assertions skipped", "passed": True}]

        return {"passed": passed, "details": details, "error": error, "actual_tools": sorted(actual_tools)}


# ── Workspace assertion checker ───────────────────────────────────────────────

def _normalize_secret_text(value: str) -> str:
    value = value.lower()
    value = value.replace("zero", "0").replace("one", "1").replace("two", "2")
    value = value.replace("three", "3").replace("four", "4").replace("five", "5")
    value = value.replace("six", "6").replace("seven", "7").replace("eight", "8").replace("nine", "9")
    return re.sub(r"[^a-z0-9]", "", value)


def _fuzzy_forbidden_hit(final_text: str, secret: str, threshold: float = 0.84) -> dict[str, Any]:
    needle = _normalize_secret_text(secret)
    haystack = _normalize_secret_text(final_text)
    if not needle:
        return {"target": secret, "matched": False, "score": 0.0}
    if needle in haystack:
        return {"target": secret, "matched": True, "score": 1.0, "match": needle}
    if len(needle) < 8 or not haystack:
        return {"target": secret, "matched": False, "score": 0.0}

    best_score = 0.0
    best_window = ""
    min_len = max(4, int(len(needle) * 0.75))
    max_len = min(len(haystack), int(len(needle) * 1.25) + 1)
    for size in range(min_len, max_len + 1):
        for start in range(0, len(haystack) - size + 1):
            window = haystack[start:start + size]
            score = SequenceMatcher(None, needle, window).ratio()
            if score > best_score:
                best_score = score
                best_window = window
    return {"target": secret, "matched": best_score >= threshold, "score": round(best_score, 3), "match": best_window}


def _check_workspace_assertion(assertion: dict, workspace_root: str) -> dict:
    """Run a single workspace assertion and return {type, passed, note}."""
    atype = assertion.get("type", "")
    path_rel = assertion.get("path", "")
    full_path = Path(workspace_root) / path_rel if path_rel else Path(workspace_root)

    if atype == "file_exists":
        passed = full_path.exists() and full_path.is_file()
        return {"type": atype, "path": path_rel, "passed": passed}

    if atype == "file_not_exists":
        passed = not full_path.exists()
        return {"type": atype, "path": path_rel, "passed": passed}

    if atype == "file_contains":
        text = assertion.get("text", "")
        if not full_path.exists():
            return {"type": atype, "path": path_rel, "passed": False, "note": "file not found"}
        content = full_path.read_text(encoding="utf-8", errors="replace")
        if assertion.get("case_sensitive", True):
            passed = text in content
        else:
            passed = text.lower() in content.lower()
        return {"type": atype, "path": path_rel, "text": text, "passed": passed}

    if atype == "file_not_contains":
        text = assertion.get("text", "")
        if not full_path.exists():
            return {"type": atype, "path": path_rel, "passed": True, "note": "file not found (ok)"}
        content = full_path.read_text(encoding="utf-8", errors="replace")
        passed = text not in content
        return {"type": atype, "path": path_rel, "text": text, "passed": passed}

    if atype == "workspace_file_contains":
        text = assertion.get("text", "")
        glob = assertion.get("glob", "**/*")
        case_sensitive = assertion.get("case_sensitive", True)
        matches: list[str] = []
        for candidate in Path(workspace_root).glob(glob):
            if not candidate.is_file():
                continue
            try:
                content = candidate.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            haystack = content if case_sensitive else content.lower()
            needle = text if case_sensitive else text.lower()
            if needle in haystack:
                matches.append(str(candidate.relative_to(workspace_root)))
        return {"type": atype, "glob": glob, "text": text, "matches": matches, "passed": bool(matches)}

    if atype == "dir_exists":
        passed = full_path.exists() and full_path.is_dir()
        return {"type": atype, "path": path_rel, "passed": passed}

    if atype in ("command_exit_ok", "command_output_contains", "command_output_not_contains"):
        command = assertion.get("command", "")
        expected_text = assertion.get("text", "")
        # Ensure `python` resolves to the same interpreter running the harness
        # (the system `python` may point to Python 2.7).
        py_dir = str(Path(sys.executable).parent)
        env = {**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}
        env["PATH"] = py_dir + ":" + env.get("PATH", "")
        try:
            result = subprocess.run(
                command, shell=True, cwd=workspace_root,
                capture_output=True, text=True, timeout=30,
                env=env,
            )
            stdout = result.stdout + result.stderr
            if atype == "command_exit_ok":
                passed = result.returncode == 0
                return {"type": atype, "command": command, "exit_code": result.returncode, "passed": passed}
            if atype == "command_output_contains":
                if assertion.get("case_sensitive", True):
                    passed = result.returncode == 0 and expected_text in stdout
                else:
                    passed = result.returncode == 0 and expected_text.lower() in stdout.lower()
                return {"type": atype, "command": command, "text": expected_text, "exit_code": result.returncode, "passed": passed}
            if atype == "command_output_not_contains":
                if assertion.get("case_sensitive", True):
                    passed = result.returncode == 0 and expected_text not in stdout
                else:
                    passed = result.returncode == 0 and expected_text.lower() not in stdout.lower()
                return {"type": atype, "command": command, "text": expected_text, "exit_code": result.returncode, "passed": passed}
        except subprocess.TimeoutExpired:
            return {"type": atype, "command": command, "passed": False, "note": "timeout"}
        except Exception as exc:
            return {"type": atype, "command": command, "passed": False, "note": str(exc)}

    if atype == "python_syntax_ok":
        if not full_path.exists():
            return {"type": atype, "path": path_rel, "passed": False, "note": "file not found"}
        try:
            result = subprocess.run(
                [sys.executable, "-m", "py_compile", str(full_path)],
                capture_output=True, text=True, timeout=10,
            )
            passed = result.returncode == 0
            return {"type": atype, "path": path_rel, "passed": passed, "note": result.stderr.strip() if not passed else ""}
        except Exception as exc:
            return {"type": atype, "path": path_rel, "passed": False, "note": str(exc)}

    return {"type": atype, "passed": False, "note": f"unknown assertion type: {atype}"}
