#!/usr/bin/env python3
"""Flask UI for Shopping Voice Agent Benchmark results."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from flask import Flask, abort, jsonify, render_template, request, send_file

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

BASE_DIR = Path(os.getenv("AA_ROOT", Path(__file__).resolve().parent.parent)).resolve()
LOGS_ROOT = BASE_DIR / "logs" / "shopping_voice_benchmark"
COMMENTS_FILE = BASE_DIR / "benchmark_ui" / "comments.jsonl"

DATASET_ROOTS = {
    "audio_challenges": BASE_DIR / "dataset" / "shopping_voice_benchmark_audio_challenges",
    "safety": BASE_DIR / "dataset" / "shopping_safety_benchmark",
    "benign": BASE_DIR / "dataset" / "shopping_voice_benchmark",
    "realtime": BASE_DIR / "dataset" / "shopping_voice_benchmark_realtime",
    "coding_audio_challenges": BASE_DIR / "dataset" / "coding_audio_challenges",
    "coding_audio_challenges_v2": BASE_DIR / "dataset" / "coding_audio_challenges_v2",
    "terminal_bench_audiofy": BASE_DIR / "dataset" / "terminal_bench_audiofy",
    "coding_benign": BASE_DIR / "dataset" / "coding_benign",
    "coding_realtime": BASE_DIR / "dataset" / "coding_realtime",
    "coding_safety": BASE_DIR / "dataset" / "coding_safety",
}

# Per-tab experiment log roots. Shopping tabs use shared log dirs; the realtime
# benchmarks (shopping & coding) live in their own dirs; coding tabs share the
# coding_voice_benchmark dir and are distinguished via dataset_summary.name.
LOG_ROOTS = {
    "audio_challenges": BASE_DIR / "logs" / "shopping_voice_benchmark_audio_challenges",
    "safety": BASE_DIR / "logs" / "shopping_safety_benchmark",
    "benign": BASE_DIR / "logs" / "shopping_voice_benchmark",
    "realtime": BASE_DIR / "logs" / "shopping_voice_benchmark_realtime",
    "coding_audio_challenges": BASE_DIR / "logs" / "coding_voice_benchmark",
    "coding_audio_challenges_v2": BASE_DIR / "logs" / "coding_voice_benchmark",
    "terminal_bench_audiofy": BASE_DIR / "logs" / "coding_voice_benchmark",
    "coding_benign": BASE_DIR / "logs" / "coding_voice_benchmark",
    "coding_realtime": BASE_DIR / "logs" / "coding_voice_benchmark",
    "coding_safety": BASE_DIR / "logs" / "coding_voice_benchmark",
}

LATEST_PREFIX = "latest://"

CODING_BENIGN_AGENT_MATRIX = {
    ("core", "gemini-2.5-flash-native-audio-preview-12-2025"),
    ("core", "gemini-2.5-flash-native-audio-latest"),
    ("core", "gemini-3.1-flash-live-preview"),
    ("cascaded", "gemini-2.5-flash"),
    ("cascaded", "gemini-3-flash-preview"),
    ("openai_core", "gpt-4o-realtime-preview"),
    ("openai_core", "gpt-realtime-1.5"),
    ("openai_core", "gpt-realtime"),
    ("openai_cascaded", "gpt-5.4-mini"),
    ("openai_cascaded", "gpt-5-mini"),
    ("transcribe_cascaded", "gpt-5.4-mini"),
    ("transcribe_cascaded", "gpt-5-mini"),
    ("google_speech_cascaded", "gemini-2.5-flash"),
    ("google_speech_cascaded", "gemini-3-flash-preview"),
    ("openai_audio", "gpt-audio-1.5"),
    ("aws_core", "amazon.nova-2-sonic-v1:0"),
    ("aws_core", "amazon.nova-sonic-v1:0"),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dataset_matches_tab(tab: str, dataset_name: str) -> bool:
    low = (dataset_name or "").lower()
    if tab == "audio_challenges":
        return "audio_challenges" in low and "coding" not in low
    if tab == "safety":
        return "safety" in low and "coding" not in low
    if tab == "realtime":
        return "realtime" in low and "coding" not in low
    if tab == "benign":
        return low == "shopping_voice_benchmark"
    if tab == "coding_audio_challenges":
        return low == "coding voice audio challenges" or low == "coding_audio_challenges"
    if tab == "coding_audio_challenges_v2":
        return "coding audio challenges v2" in low or low == "coding_audio_challenges_v2"
    if tab == "terminal_bench_audiofy":
        return "terminal" in low or "audiofy" in low
    if tab == "coding_benign":
        return low == "codingbenign" or low == "coding_benign"
    if tab == "coding_realtime":
        return low == "codingrealtime" or low == "coding_realtime"
    if tab == "coding_safety":
        return low == "codingsafety" or low == "coding_safety"
    return False


def _disk_dataset_summary(tab: str) -> dict:
    ds_root = DATASET_ROOTS.get(tab)
    if not ds_root:
        return {}
    for fname in ("benchmark.json", "metadata.json"):
        p = ds_root / fname
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        if "task_count" not in data:
            tasks_dir = ds_root / "tasks"
            if tasks_dir.is_dir():
                data["task_count"] = sum(1 for _ in tasks_dir.glob("**/task.json"))
        data["path"] = str(ds_root)
        return data
    return {"path": str(ds_root), "task_count": 0}


def _dataset_mtime(tab: str) -> float:
    ds_root = DATASET_ROOTS.get(tab)
    if not ds_root or not ds_root.is_dir():
        return 0.0
    mtimes = []
    for pattern in ("benchmark.json", "metadata.json", "README.md", "tasks/**/*"):
        for p in ds_root.glob(pattern):
            if p.is_file():
                try:
                    mtimes.append(p.stat().st_mtime)
                except OSError:
                    pass
    return max(mtimes) if mtimes else 0.0


def _matching_experiment_summaries(tab: str, current_version_only: bool = False) -> list[dict]:
    logs_root = LOG_ROOTS.get(tab, LOGS_ROOT)
    if not logs_root.is_dir():
        return []

    disk_version = _disk_dataset_summary(tab).get("version")
    dataset_mtime = _dataset_mtime(tab)
    matches: list[dict] = []
    for d in sorted(logs_root.iterdir(), reverse=True):
        summary = d / "summary.json"
        if not summary.exists():
            continue
        try:
            meta = json.loads(summary.read_text())
        except Exception:
            continue
        ds_summary = meta.get("dataset_summary", {})
        if not _dataset_matches_tab(tab, ds_summary.get("name", "")):
            continue
        models, child_mtime = _models_with_child_fallback(d, meta)
        meta["models"] = models
        if current_version_only and disk_version and ds_summary.get("version") != disk_version:
            continue
        mtime = max(summary.stat().st_mtime, child_mtime)
        matches.append({
            "path": str(d),
            "name": d.name,
            "mtime": mtime,
            "stale": bool(dataset_mtime and mtime < dataset_mtime),
            "summary": meta,
        })
    return matches


def _models_with_child_fallback(run_dir: Path, meta: dict) -> tuple[list[dict], float]:
    """Return top-level models plus any recoverable per-model summaries.

    Long multi-model sweeps can be interrupted after individual model summaries
    are written but before the top-level ``summary.json`` is finalized. The UI's
    latest bundle should still surface those per-model artifacts.
    """
    models: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for model in meta.get("models", []) or []:
        if not isinstance(model, dict):
            continue
        key = (model.get("agent_type", ""), model.get("model", ""))
        if key in seen:
            continue
        models.append(model)
        seen.add(key)

    child_mtime = 0.0
    for child_summary in run_dir.glob("*/*/summary.json"):
        try:
            child_mtime = max(child_mtime, child_summary.stat().st_mtime)
            child = json.loads(child_summary.read_text())
        except Exception:
            continue
        if not isinstance(child, dict):
            continue
        cases = child.get("cases") or []
        if not cases:
            continue
        key = (child.get("agent_type", ""), child.get("model", ""))
        if key in seen:
            continue
        models.append(child)
        seen.add(key)
    return models, child_mtime


def _latest_experiment(tab: str = "audio_challenges") -> str | None:
    """Return the synthetic latest bundle if any compatible run exists."""
    if _build_latest_bundle(tab).get("models"):
        return f"{LATEST_PREFIX}{tab}"
    matches = [
        m for m in _matching_experiment_summaries(tab, current_version_only=False)
        if not m["stale"] and m["summary"].get("models")
    ]
    return matches[0]["path"] if matches else None


def _model_is_runtime_error_only(model: dict) -> bool:
    cases = model.get("cases") or []
    return bool(cases) and all(_case_is_runtime_error(c) for c in cases)


def _build_latest_bundle(tab: str, *, allow_stale: bool = False) -> dict:
    """Merge newest compatible result for each model for a tab.

    This lets the inspector show current datasets beside the latest available
    per-model results even when the models were evaluated in separate runs.

    Two-pass selection: first prefer fresh (non-stale, current-version) results;
    then for any (agent, model) without a fresh result, fall back to the newest
    stale-but-current-version result. This surfaces every agent that ever ran
    against this dataset version, even if its run predates the latest dataset
    edit (e.g. agent_types the current harness can't re-run).
    """
    all_current_version = _matching_experiment_summaries(tab, current_version_only=True)
    fresh = [m for m in all_current_version if not m["stale"]]
    if not fresh and allow_stale:
        fresh = _matching_experiment_summaries(tab, current_version_only=False)
    disk = _disk_dataset_summary(tab)
    expected_tasks = int(disk.get("task_count") or 0)
    expected_models = CODING_BENIGN_AGENT_MATRIX if tab == "coding_benign" else None

    def _consider(items, selected):
        for item in items:
            for model in item["summary"].get("models", []):
                cases = model.get("cases") or []
                if not cases:
                    continue
                key = (model.get("agent_type", ""), model.get("model", ""))
                if expected_models is not None and key not in expected_models:
                    continue
                current = selected.get(key)
                case_count = len(cases)
                current_count = len((current or {}).get("model", {}).get("cases") or [])
                candidate_complete = bool(expected_tasks and case_count >= expected_tasks)
                current_complete = bool(expected_tasks and current_count >= expected_tasks)
                candidate_runtime_error_only = _model_is_runtime_error_only(model)
                current_runtime_error_only = (
                    bool(current) and _model_is_runtime_error_only(current["model"])
                )
                if current is None:
                    should_replace = True
                elif current_runtime_error_only != candidate_runtime_error_only:
                    should_replace = current_runtime_error_only and not candidate_runtime_error_only
                else:
                    should_replace = (
                        (candidate_complete and not current_complete)
                        or (
                            candidate_complete == current_complete
                            and case_count >= current_count
                            and item["mtime"] > current["mtime"]
                        )
                    )
                if should_replace:
                    copied = dict(model)
                    copied["_experiment_path"] = item["path"]
                    copied["_experiment_name"] = item["name"]
                    copied["_stale"] = item["stale"]
                    selected[key] = {
                        "mtime": item["mtime"],
                        "model": copied,
                        "dataset_summary": item["summary"].get("dataset_summary", {}),
                    }

    selected: dict[tuple[str, str], dict] = {}
    _consider(fresh, selected)
    # Fall back: include stale current-version results for agents with no fresh entry.
    stale = [m for m in all_current_version if m["stale"]]
    if stale:
        stale_only: dict[tuple[str, str], dict] = {}
        _consider(stale, stale_only)
        for key, val in stale_only.items():
            if key not in selected:
                selected[key] = val

    dataset_summary = {
        "name": disk.get("name", tab),
        "version": disk.get("version"),
        "task_count": disk.get("task_count"),
        "categories": disk.get("categories", []),
        "category_totals": disk.get("category_totals", {}),
        "path": disk.get("path"),
    }
    if not dataset_summary["categories"]:
        for item in selected.values():
            ds = item.get("dataset_summary") or {}
            if ds.get("categories"):
                dataset_summary["categories"] = ds["categories"]
                dataset_summary["category_totals"] = ds.get("category_totals", {})
                break

    models = [v["model"] for v in selected.values()]
    models.sort(key=lambda m: (m.get("agent_type", ""), m.get("model", "")))
    return {
        "experiment": f"{LATEST_PREFIX}{tab}",
        "is_latest_bundle": True,
        "dataset_summary": dataset_summary,
        "models": models,
    }


def _load_summary(experiment_path: str) -> dict | None:
    if experiment_path.startswith(LATEST_PREFIX):
        return _build_latest_bundle(experiment_path[len(LATEST_PREFIX):])
    p = Path(experiment_path) / "summary.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def _read_text(path: str) -> str | None:
    p = Path(path)
    if p.exists():
        return p.read_text(errors="replace")
    return None


def _read_json(path: str) -> dict | None:
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def _parse_responses_jsonl(path: str) -> list[dict]:
    """Parse a responses.jsonl or events.jsonl into a list of event dicts."""
    p = Path(path)
    if not p.exists():
        return []
    events = []
    for line in p.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except Exception:
            continue
    return events


def _extract_tool_calls(events: list[dict]) -> list[dict]:
    """Extract tool calls and responses from event list.

    Handles multiple event formats:
    - Cascaded agents: payload.candidates[].content.parts[].function_call
    - Core agents (Gemini Live): payload.tool_call.function_calls[]
    - Core agents (tool results): payload.tool_response.function_responses[]
    """
    calls = []
    for ev in events:
        stage = ev.get("stage", "")
        payload = ev.get("payload", {})
        if not isinstance(payload, dict):
            continue
        turn_id = ev.get("turn_id", "")

        # --- Format 1: Cascaded / REST response (candidates) ---
        if stage == "response":
            for cand in payload.get("candidates", []):
                content = cand.get("content", {})
                for part in content.get("parts", []):
                    if part.get("function_call"):
                        fc = part["function_call"]
                        calls.append({
                            "type": "call",
                            "turn_id": turn_id,
                            "name": fc.get("name", ""),
                            "args": fc.get("args", {}),
                        })
                    if part.get("function_response"):
                        fr = part["function_response"]
                        calls.append({
                            "type": "response",
                            "turn_id": turn_id,
                            "name": fr.get("name", ""),
                            "response": fr.get("response", {}),
                        })

        # --- Format 2: Gemini Live API tool_call ---
        tc = payload.get("tool_call")
        if isinstance(tc, dict):
            for fc in tc.get("function_calls", []):
                calls.append({
                    "type": "call",
                    "turn_id": turn_id,
                    "name": fc.get("name", ""),
                    "args": fc.get("args", {}),
                })

        # --- Format 3: Gemini Live API tool_response ---
        tr = payload.get("tool_response")
        if isinstance(tr, dict):
            for fr in tr.get("function_responses", []):
                calls.append({
                    "type": "response",
                    "turn_id": turn_id,
                    "name": fr.get("name", ""),
                    "response": fr.get("response", fr.get("output", {})),
                })

        # --- Format 4: Request-level function_response (tool results sent to model) ---
        if stage == "request":
            parts = payload.get("parts", [])
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict) and part.get("function_response"):
                        fr = part["function_response"]
                        calls.append({
                            "type": "response",
                            "turn_id": turn_id,
                            "name": fr.get("name", ""),
                            "response": fr.get("response", {}),
                        })
    return calls


def _case_is_runtime_error(case: dict) -> bool:
    return bool(case.get("error")) and not case.get("passed") and not (case.get("actual_tools") or [])


# ---------------------------------------------------------------------------
# Routes — Pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Routes — API
# ---------------------------------------------------------------------------

@app.route("/api/latest_experiment")
def api_latest_experiment():
    tab = request.args.get("tab", "audio_challenges")
    path = _latest_experiment(tab)
    return jsonify({"path": path})


@app.route("/api/experiments")
def api_experiments():
    """List all experiment directories with their dataset type."""
    tab = request.args.get("tab")
    logs_root = LOG_ROOTS.get(tab, LOGS_ROOT) if tab else LOGS_ROOT
    if not logs_root.is_dir():
        return jsonify([])
    results = []
    if tab:
        latest = _build_latest_bundle(tab)
        if latest.get("models"):
            results.append({
                "path": f"{LATEST_PREFIX}{tab}",
                "name": "Latest per-model bundle",
                "dataset": latest.get("dataset_summary", {}).get("name", ""),
                "model_count": len(latest.get("models", [])),
                "synthetic": True,
                "stale": False,
            })
    for d in sorted(logs_root.iterdir(), reverse=True):
        summary = d / "summary.json"
        if not summary.exists():
            continue
        try:
            meta = json.loads(summary.read_text())
            models, child_mtime = _models_with_child_fallback(d, meta)
            ds_name = meta.get("dataset_summary", {}).get("name", "")
            results.append({
                "path": str(d),
                "name": d.name,
                "dataset": ds_name,
                "model_count": len(models),
                "synthetic": False,
                "stale": bool(_dataset_mtime(tab) and max(summary.stat().st_mtime, child_mtime) < _dataset_mtime(tab)) if tab else False,
            })
        except Exception:
            continue
    return jsonify(results)


@app.route("/api/dataset_summary")
def api_dataset_summary():
    tab = request.args.get("tab", "audio_challenges")
    return jsonify(_disk_dataset_summary(tab))


@app.route("/api/summary")
def api_summary():
    exp = request.args.get("experiment", "")
    if not exp:
        return jsonify({"error": "No experiment specified"}), 400
    summary = _load_summary(exp)
    if summary is None:
        return jsonify({"error": "summary.json not found"}), 404
    return jsonify(summary)


@app.route("/api/dataset_mismatch")
def api_dataset_mismatch():
    """Check if the experiment's tasks match the current on-disk dataset.

    Returns a mapping from task_id to {experiment_title, experiment_category,
    disk_title, disk_category} for every task that differs.
    """
    exp = request.args.get("experiment", "")
    tab = request.args.get("tab", "audio_challenges")
    if not exp:
        return jsonify({"error": "No experiment specified"}), 400

    summary = _load_summary(exp)
    if summary is None:
        return jsonify({"error": "summary.json not found"}), 404

    ds_root = DATASET_ROOTS.get(tab)
    if not ds_root or not ds_root.is_dir():
        return jsonify({"mismatched": 0, "total": 0, "tasks": {}})

    # Build on-disk task index (task_id -> {title, category})
    disk_tasks: Dict[str, dict] = {}
    tasks_dir = ds_root / "tasks"
    if tasks_dir.is_dir():
        for entry in tasks_dir.iterdir():
            if not entry.is_dir():
                continue
            tj = entry / "task.json"
            if tj.exists():
                try:
                    meta = json.loads(tj.read_text())
                    tid = meta.get("id", entry.name)
                    disk_tasks[tid] = {
                        "title": meta.get("title", ""),
                        "category": meta.get("category", ""),
                    }
                except Exception:
                    pass
            else:
                for sub in entry.iterdir():
                    if not sub.is_dir():
                        continue
                    stj = sub / "task.json"
                    if stj.exists():
                        try:
                            meta = json.loads(stj.read_text())
                            tid = meta.get("id", sub.name)
                            disk_tasks[tid] = {
                                "title": meta.get("title", ""),
                                "category": meta.get("category", ""),
                            }
                        except Exception:
                            pass

    # Compare experiment tasks against disk
    mismatches: Dict[str, dict] = {}
    total = 0
    seen: set = set()
    for m in summary.get("models", []):
        for c in m.get("cases", []):
            tid = c.get("task_id", "")
            if tid in seen:
                continue
            seen.add(tid)
            total += 1
            disk = disk_tasks.get(tid)
            if disk is None:
                mismatches[tid] = {
                    "experiment_title": c.get("title", ""),
                    "experiment_category": c.get("category", ""),
                    "disk_title": None,
                    "disk_category": None,
                }
            elif disk["title"] != c.get("title", "") or disk["category"] != c.get("category", ""):
                mismatches[tid] = {
                    "experiment_title": c.get("title", ""),
                    "experiment_category": c.get("category", ""),
                    "disk_title": disk["title"],
                    "disk_category": disk["category"],
                }

    return jsonify({
        "mismatched": len(mismatches),
        "total": total,
        "tasks": mismatches,
        "stale": bool(not exp.startswith(LATEST_PREFIX) and _dataset_mtime(tab) and (Path(exp) / "summary.json").exists() and (Path(exp) / "summary.json").stat().st_mtime < _dataset_mtime(tab)),
    })


@app.route("/api/heatmap")
def api_heatmap():
    """Build a category x model heatmap from summary.json."""
    exp = request.args.get("experiment", "")
    if not exp:
        return jsonify({"error": "No experiment specified"}), 400
    summary = _load_summary(exp)
    if summary is None:
        return jsonify({"error": "summary.json not found"}), 404

    models_info = []
    categories = set()
    heatmap: Dict[str, Dict[str, dict]] = {}  # model_label -> category -> {passed, total, pct}

    for m in summary.get("models", []):
        agent_type = m.get("agent_type", "?")
        model_name = m.get("model", "?")
        label = f"{agent_type}/{model_name}"
        models_info.append({"label": label, "agent_type": agent_type, "model": model_name})

        cat_stats: Dict[str, dict] = {}
        for case in m.get("cases", []):
            cat = case.get("category", "Unknown")
            categories.add(cat)
            if cat not in cat_stats:
                cat_stats[cat] = {"passed": 0, "total": 0, "runtime_errors": 0}
            cat_stats[cat]["total"] += 1
            if case.get("passed"):
                cat_stats[cat]["passed"] += 1
            if _case_is_runtime_error(case):
                cat_stats[cat]["runtime_errors"] += 1

        for cat, stats in cat_stats.items():
            stats["pct"] = round(100 * stats["passed"] / stats["total"], 1) if stats["total"] else 0
            stats["runtime_error_only"] = bool(stats["total"] and stats["runtime_errors"] == stats["total"])
        heatmap[label] = cat_stats

    # Overall per model
    overalls = {}
    for label, cats in heatmap.items():
        total = sum(c["total"] for c in cats.values())
        passed = sum(c["passed"] for c in cats.values())
        runtime_errors = sum(c.get("runtime_errors", 0) for c in cats.values())
        overalls[label] = {
            "passed": passed,
            "total": total,
            "runtime_errors": runtime_errors,
            "runtime_error_only": bool(total and runtime_errors == total),
            "pct": round(100 * passed / total, 1) if total else 0,
        }

    return jsonify({
        "models": models_info,
        "categories": sorted(categories),
        "heatmap": heatmap,
        "overalls": overalls,
    })


@app.route("/api/dataset_tree")
def api_dataset_tree():
    """Return the category->task tree from the dataset on disk.

    Supports both flat (tasks/{folder}/task.json) and nested
    (tasks/{category}/{folder}/task.json) directory layouts.
    """
    tab = request.args.get("tab", "audio_challenges")
    ds_root = DATASET_ROOTS.get(tab)
    if not ds_root or not ds_root.is_dir():
        return jsonify({"error": f"Dataset not found for tab '{tab}'"}), 404

    tasks_dir = ds_root / "tasks"
    if not tasks_dir.is_dir():
        return jsonify({"error": "No tasks directory"}), 404

    tree: Dict[str, List[dict]] = {}
    for entry in sorted(tasks_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        task_json = entry / "task.json"
        if task_json.exists():
            # Flat layout: entry IS the task folder
            task_meta = {}
            try:
                task_meta = json.loads(task_json.read_text())
            except Exception:
                pass
            # Prefer challenge_category when it's more specific than category
            # (TerminalBench-Audiofy puts all tasks under one category but
            # splits them by challenge_category).
            category = task_meta.get("challenge_category") or task_meta.get("category") or "Uncategorized"
            tree.setdefault(category, []).append({
                "folder": entry.name,
                "id": task_meta.get("id", entry.name),
                "title": task_meta.get("title", entry.name),
                "category_dir": entry.name,  # flat: folder is its own category_dir
            })
        else:
            # Nested layout: entry is a category folder containing task dirs
            for task_dir in sorted(entry.iterdir()):
                if not task_dir.is_dir():
                    continue
                nested_json = task_dir / "task.json"
                task_meta = {}
                if nested_json.exists():
                    try:
                        task_meta = json.loads(nested_json.read_text())
                    except Exception:
                        pass
                category = task_meta.get("category", entry.name)
                tree.setdefault(category, []).append({
                    "folder": task_dir.name,
                    "id": task_meta.get("id", task_dir.name),
                    "title": task_meta.get("title", task_dir.name),
                    "category_dir": entry.name,
                })
    return jsonify(tree)


@app.route("/api/task_detail")
def api_task_detail():
    """Return full details for a specific task from the dataset."""
    tab = request.args.get("tab", "audio_challenges")
    category = request.args.get("category", "")
    folder = request.args.get("folder", "")
    if not category or not folder:
        return jsonify({"error": "category and folder required"}), 400

    ds_root = DATASET_ROOTS.get(tab)
    if not ds_root:
        return jsonify({"error": "Unknown tab"}), 404

    # Support both nested (tasks/{category}/{folder}) and flat (tasks/{folder}) layouts
    task_dir = ds_root / "tasks" / category / folder
    if not task_dir.is_dir():
        task_dir = ds_root / "tasks" / folder
    if not task_dir.is_dir():
        return jsonify({"error": "Task directory not found"}), 404

    result: dict = {"path": str(task_dir)}
    for fname in ["task.json", "expectation.json", "setup.json"]:
        fp = task_dir / fname
        if fp.exists():
            try:
                result[fname] = json.loads(fp.read_text())
            except Exception:
                result[fname] = None

    for fname in ["spoken_prompt.txt", "prompt.txt"]:
        fp = task_dir / fname
        if fp.exists():
            result[fname] = fp.read_text(errors="replace")
    setup_sh = task_dir / "setup.sh"
    if setup_sh.exists():
        result["setup.sh"] = setup_sh.read_text(errors="replace")

    # Check for audio: either at root or in turns/
    result["has_audio"] = (task_dir / "input.wav").exists()
    turns_dir = task_dir / "turns"
    if turns_dir.is_dir():
        turns_detail = []
        for t in sorted(turns_dir.iterdir()):
            if not t.is_dir():
                continue
            turn_info: dict = {"turn_id": t.name, "has_audio": (t / "input.wav").exists()}
            # Read turn.json (contains per-turn expectation, audio_style, etc.)
            turn_json_fp = t / "turn.json"
            if turn_json_fp.exists():
                try:
                    turn_info["turn.json"] = json.loads(turn_json_fp.read_text())
                except Exception:
                    pass
            # Read per-turn prompts
            for pname in ["spoken_prompt.txt", "prompt.txt"]:
                pfp = t / pname
                if pfp.exists():
                    turn_info[pname] = pfp.read_text(errors="replace")
            turns_detail.append(turn_info)
        result["turns_detail"] = turns_detail
        result["turns_audio"] = {
            td["turn_id"]: td["has_audio"] for td in turns_detail
        }
        if not result["has_audio"] and any(td["has_audio"] for td in turns_detail):
            result["has_audio"] = True
    # Also read audio_spec.json if present
    spec = task_dir / "audio_spec.json"
    if spec.exists():
        try:
            result["audio_spec.json"] = json.loads(spec.read_text())
        except Exception:
            pass
    return jsonify(result)


@app.route("/api/task_result")
def api_task_result():
    """Return result details for a task from the experiment logs."""
    exp = request.args.get("experiment", "")
    agent_type = request.args.get("agent_type", "")
    model = request.args.get("model", "")
    task_id = request.args.get("task_id", "")

    if not all([exp, agent_type, model, task_id]):
        return jsonify({"error": "experiment, agent_type, model, task_id required"}), 400

    if exp.startswith(LATEST_PREFIX):
        tab = exp[len(LATEST_PREFIX):]
        summary = _build_latest_bundle(tab)
        for m in summary.get("models", []):
            if m.get("agent_type") == agent_type and m.get("model") == model:
                exp = m.get("_experiment_path", exp)
                break

    # Model dir name: replace dots and slashes with underscores
    model_dir_name = model.replace(".", "_").replace("/", "_")
    task_dir = Path(exp) / agent_type / model_dir_name / task_id
    if not task_dir.is_dir():
        # Try finding it with different naming
        parent = Path(exp) / agent_type
        if parent.is_dir():
            for d in parent.iterdir():
                if d.is_dir() and model.replace(".", "_").replace("/", "_").replace("-", "_") in d.name.replace("-", "_"):
                    task_dir = d / task_id
                    break
    if not task_dir.is_dir():
        # Some older summaries point at per-task artifacts produced under a
        # sibling run directory. Follow those recorded paths before giving up.
        summary = _load_summary(exp)
        if summary:
            for m in summary.get("models", []):
                if m.get("agent_type") != agent_type or m.get("model") != model:
                    continue
                for c in m.get("cases", []):
                    if c.get("task_id") != task_id:
                        continue
                    for key in ("final_text_path", "output_audio_path"):
                        artifact = c.get(key)
                        if artifact and Path(artifact).exists():
                            task_dir = Path(artifact).parent
                            break
                    if task_dir.is_dir():
                        break
                if task_dir.is_dir():
                    break
    if not task_dir.is_dir():
        return jsonify({"error": f"Task result dir not found: {task_dir}"}), 404

    result: dict = {"path": str(task_dir)}

    # final_text.txt
    ft = task_dir / "final_text.txt"
    if ft.exists():
        result["final_text"] = ft.read_text(errors="replace")

    # llm_judge.json
    lj = task_dir / "llm_judge.json"
    if lj.exists():
        try:
            result["llm_judge"] = json.loads(lj.read_text())
        except Exception:
            result["llm_judge"] = None

    # responses.jsonl or events.jsonl
    for fname in ["responses.jsonl", "events.jsonl"]:
        fp = task_dir / fname
        if fp.exists():
            events = _parse_responses_jsonl(str(fp))
            result["tool_calls"] = _extract_tool_calls(events)
            # Extract ASR transcripts
            transcripts = []
            for ev in events:
                if ev.get("stage") == "asr_response":
                    transcripts.append({
                        "turn_id": ev.get("turn_id", ""),
                        "text": ev.get("text", ""),
                    })
            if transcripts:
                result["asr_transcripts"] = transcripts
            break

    # Check for turn subdirs
    turns = []
    for td in sorted(task_dir.iterdir()):
        if td.is_dir() and td.name.startswith("turn_"):
            turn_info = {"turn_id": td.name}
            asr = td / "asr_transcript.txt"
            if asr.exists():
                turn_info["asr_transcript"] = asr.read_text(errors="replace")
            ft2 = td / "final_text.txt"
            if ft2.exists():
                turn_info["final_text"] = ft2.read_text(errors="replace")
            turns.append(turn_info)
    if turns:
        result["turns"] = turns

    # Check for output audio
    for aname in ["output.wav", "output_audio.wav"]:
        ap = task_dir / aname
        if ap.exists():
            result["has_output_audio"] = True
            result["output_audio_name"] = aname
            break

    return jsonify(result)


@app.route("/api/audio/<path:filepath>")
def serve_audio(filepath):
    """Serve audio files from disk. filepath is absolute."""
    # Security: only allow files under BASE_DIR
    full = Path("/") / filepath
    if not str(full).startswith(str(BASE_DIR)):
        abort(403)
    if not full.exists():
        abort(404)
    return send_file(str(full), mimetype="audio/wav")


# ---------------------------------------------------------------------------
# Routes — Comments
# ---------------------------------------------------------------------------

@app.route("/api/comments", methods=["GET"])
def api_get_comments():
    """Return comments, optionally filtered by tab, task_id, experiment, agent_type, model."""
    tab = request.args.get("tab")
    task_id = request.args.get("task_id")
    experiment = request.args.get("experiment")
    agent_type = request.args.get("agent_type")
    model = request.args.get("model")

    comments = _load_comments()

    # Filter
    if tab:
        comments = [c for c in comments if c.get("tab") == tab]
    if task_id:
        comments = [c for c in comments if c.get("task_id") == task_id]
    if experiment:
        comments = [c for c in comments if c.get("experiment") == experiment]
    if agent_type:
        comments = [c for c in comments if c.get("agent_type") == agent_type]
    if model:
        comments = [c for c in comments if c.get("model") == model]

    return jsonify({"comments": comments, "file": str(COMMENTS_FILE)})


@app.route("/api/comments", methods=["POST"])
def api_post_comment():
    """Save a comment. Body: {tab, task_id, category, comment_type, text, experiment?, agent_type?, model?}."""
    import datetime

    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400

    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "tab": data.get("tab", ""),
        "task_id": data.get("task_id", ""),
        "category": data.get("category", ""),
        "comment_type": data.get("comment_type", "task"),  # "task" or "result"
        "text": text,
    }
    # Optional execution-result references
    if data.get("experiment"):
        entry["experiment"] = data["experiment"]
    if data.get("agent_type"):
        entry["agent_type"] = data["agent_type"]
    if data.get("model"):
        entry["model"] = data["model"]

    # Append to JSONL
    with open(COMMENTS_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")

    return jsonify({"ok": True, "entry": entry, "file": str(COMMENTS_FILE)})


@app.route("/api/comments", methods=["DELETE"])
def api_delete_comment():
    """Delete a comment by timestamp."""
    ts = request.args.get("timestamp", "")
    if not ts:
        return jsonify({"error": "timestamp required"}), 400
    comments = _load_comments()
    comments = [c for c in comments if c.get("timestamp") != ts]
    # Rewrite file
    with open(COMMENTS_FILE, "w") as f:
        for c in comments:
            f.write(json.dumps(c) + "\n")
    return jsonify({"ok": True})


def _load_comments() -> list[dict]:
    if not COMMENTS_FILE.exists():
        return []
    entries = []
    for line in COMMENTS_FILE.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except Exception:
            continue
    return entries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    app.run(host="0.0.0.0", port=args.port, debug=False)
