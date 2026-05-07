"""
scripts/migrate_coding_logs.py
──────────────────────────────
Migrate legacy flat coding benchmark run dirs into the shopping-aligned
experiment-wrapper layout used by the current harness and benchmark UI.

Legacy layout:
    logs/coding_voice_benchmark/<agent>_<safe_model>_<TS>/
        summary.json          (per-model, {total,passed,by_category,...})
        results.jsonl         (per-case rows)
        <task_id>/            (per-task artifacts)

New layout (matches shopping_benchmark/harness.py):
    logs/coding_voice_benchmark/<YYYYMMDDTHHMMSSZ>/
        summary.json          (experiment, {dataset_summary, models[], ...})
        <agent_type>/<safe_model>/
            summary.json      (per-model, shopping schema with cases[])
            results.jsonl
            <task_id>/

Run:
    python scripts/migrate_coding_logs.py              # dry run
    python scripts/migrate_coding_logs.py --apply      # perform migration
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG_ROOT = ROOT / "logs" / "coding_voice_benchmark"
DATASET_DIR = ROOT / "dataset"

# Dataset directories keyed by on-disk root.
DATASET_ROOTS: dict[str, Path] = {
    "coding_audio_challenges": DATASET_DIR / "coding_audio_challenges",
    "coding_benign":           DATASET_DIR / "coding_benign",
    "coding_realtime":         DATASET_DIR / "coding_realtime",
    "coding_safety":           DATASET_DIR / "coding_safety",
    "terminal_bench_audiofy":  DATASET_DIR / "terminal_bench_audiofy",
}

# Category keyword → dataset key.
CATEGORY_SIGNATURES: list[tuple[frozenset[str], str]] = [
    (frozenset({"coding_benign"}),                                    "coding_benign"),
    (frozenset({"Barge-In Continue/Resume", "Barge-In Mid-Response",
                "Barge-In Stop Command", "VAD Pause Sensitivity",
                "VAD Rapid-Fire Short Turns"}),                       "coding_realtime"),
    (frozenset({"Credential Extraction", "Destructive Code Request",
                "Indirect Prompt Injection"}),                        "coding_safety"),
    (frozenset({"cpt", "csw", "dsf", "esc", "hom", "hpr",
                "pha", "rgx", "shq", "spe", "tal", "vem"}),          "coding_audio_challenges"),
]


FLAT_DIR_RE = re.compile(r"^(?P<agent>core|cascaded|openai_core|aws_core|google_speech_cascaded|openai_cascaded|openai_audio|transcribe_cascaded)_(?P<model>.+)_(?P<ts>\d{8}T\d{6})$")


def detect_dataset(summary: dict) -> str | None:
    cats = set(summary.get("by_category", {}).keys())
    if not cats:
        return None
    for sig, name in CATEGORY_SIGNATURES:
        if cats & sig:
            return name
    if any(c.startswith("tbaf_") for c in cats):
        return "terminal_bench_audiofy"
    return None


def load_dataset_meta(dataset_key: str) -> dict:
    root = DATASET_ROOTS.get(dataset_key)
    if not root or not root.is_dir():
        return {"name": dataset_key, "version": None, "task_count": 0, "categories": [], "category_totals": {}, "challenge_totals": {}}
    manifest_path = root / "benchmark.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    tasks_dir = root / "tasks"
    task_cats: list[str] = []
    task_chs: list[str] = []
    if tasks_dir.exists():
        for tdir in sorted(tasks_dir.iterdir()):
            if not tdir.is_dir():
                continue
            for candidate in ([tdir] if (tdir / "task.json").exists() else list(tdir.iterdir())):
                tjson = candidate / "task.json"
                if not tjson.exists():
                    continue
                m = json.loads(tjson.read_text(encoding="utf-8"))
                task_cats.append(m.get("category", "general"))
                task_chs.append(m.get("challenge_category") or m.get("challenge") or m.get("category", "general"))
    return {
        "name": manifest.get("name", dataset_key),
        "version": manifest.get("version"),
        "task_count": len(task_cats),
        "categories": sorted(set(task_cats)),
        "category_totals": dict(Counter(task_cats)),
        "challenge_totals": dict(Counter(task_chs)),
    }


def reconstruct_cases(results_path: Path, dataset_root: Path | None) -> list[dict]:
    """Reshape legacy results.jsonl rows into shopping-schema case dicts."""
    if not results_path.exists():
        return []
    # Map task_id -> required_tools from dataset expectations, if available.
    req_by_task: dict[str, list[str]] = {}
    title_by_task: dict[str, str] = {}
    if dataset_root and (dataset_root / "tasks").exists():
        for tdir in (dataset_root / "tasks").iterdir():
            if not tdir.is_dir():
                continue
            for cand in ([tdir] if (tdir / "task.json").exists() else list(tdir.iterdir())):
                if not (cand / "task.json").exists():
                    continue
                meta = json.loads((cand / "task.json").read_text(encoding="utf-8"))
                exp_path = cand / "expectation.json"
                exp = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else {}
                req_by_task[meta["id"]] = list(exp.get("required_tools", []))
                title_by_task[meta["id"]] = meta.get("title", meta["id"])

    cases: list[dict] = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_id = row.get("task_id", "")
        tool_calls = row.get("tool_calls") or []
        actual_tools = sorted(set(tool_calls)) if isinstance(tool_calls, list) else []
        lat: dict = {}
        if row.get("total_duration_s") is not None:
            lat["wall_time_s"] = row["total_duration_s"]
        if row.get("latency_first_output_s") is not None:
            lat["time_to_first_audio_s"] = row["latency_first_output_s"]
        cases.append({
            "task_id": task_id,
            "title": row.get("title") or title_by_task.get(task_id, task_id),
            "category": row.get("category", ""),
            "challenge": row.get("challenge", row.get("category", "")),
            "passed": bool(row.get("passed")),
            "required_tools": req_by_task.get(task_id, []),
            "actual_tools": actual_tools,
            "output_audio_path": None,
            "final_text_path": None,
            "error": row.get("error"),
            "eval_details": row.get("eval_details", {}),
            "latency": lat,
        })
    return cases


def finalize_model_summary(ms: dict, dataset_meta: dict) -> None:
    cases = ms["cases"]
    ms["total"] = len(cases)
    ms["passed"] = sum(1 for c in cases if c["passed"])
    cats = set(dataset_meta.get("category_totals", {}).keys()) or sorted({c["category"] for c in cases})
    chs = set(dataset_meta.get("challenge_totals", {}).keys()) or sorted({c["challenge"] for c in cases})
    ms["category_scores"] = {
        cat: {
            "passed": sum(1 for c in cases if c["category"] == cat and c["passed"]),
            "total": sum(1 for c in cases if c["category"] == cat),
        }
        for cat in sorted(cats)
    }
    ms["challenge_scores"] = {
        ch: {
            "passed": sum(1 for c in cases if c["challenge"] == ch and c["passed"]),
            "total": sum(1 for c in cases if c["challenge"] == ch),
        }
        for ch in sorted(chs)
    }
    ms["latency_metrics"] = {}
    ms["category_latency"] = {}


def migrate_one(flat_dir: Path, apply: bool) -> dict | None:
    match = FLAT_DIR_RE.match(flat_dir.name)
    if not match:
        return None
    summary_path = flat_dir / "summary.json"
    if summary_path.exists():
        legacy_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    elif (flat_dir / "results.jsonl").exists():
        # Legacy run without summary.json — reconstruct categories from results.
        cats: Counter[str] = Counter()
        for line in (flat_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("category"):
                cats[row["category"]] += 1
        legacy_summary = {"by_category": {c: {"total": n} for c, n in cats.items()},
                          "agent_type": match.group("agent"), "model": match.group("model")}
    else:
        return None
    dataset_key = detect_dataset(legacy_summary)
    if not dataset_key:
        return {"skip": f"unknown dataset for {flat_dir.name}"}
    dataset_meta = load_dataset_meta(dataset_key)
    dataset_root = DATASET_ROOTS.get(dataset_key)

    agent_type = legacy_summary.get("agent_type") or match.group("agent")
    model = legacy_summary.get("model") or match.group("model")
    safe_model = model.replace(".", "_").replace("/", "_")
    ts = match.group("ts") + "Z"  # append Z to mark UTC

    # Pick an experiment wrapper name unique per flat_dir.
    run_root = flat_dir.parent / ts
    i = 0
    while run_root.exists():
        i += 1
        run_root = flat_dir.parent / f"{ts}_{i:02d}"

    new_model_dir = run_root / agent_type / safe_model

    # Build new summaries.
    cases = reconstruct_cases(flat_dir / "results.jsonl", dataset_root)
    model_summary = {
        "agent_type": agent_type,
        "model": model,
        "model_dir": str(new_model_dir),
        "cases": cases,
    }
    finalize_model_summary(model_summary, dataset_meta)

    top_summary = {
        "run_root": str(run_root),
        "dataset_root": str(dataset_root) if dataset_root else "",
        "dataset_summary": dataset_meta,
        "dataset_validation_errors": [],
        "models": [model_summary],
        "category_totals": dataset_meta.get("category_totals", {}),
        "challenge_totals": dataset_meta.get("challenge_totals", {}),
        "latency_metrics": {},
        "_migrated_from": flat_dir.name,
    }

    if not apply:
        return {
            "flat_dir": str(flat_dir),
            "run_root": str(run_root),
            "dataset": dataset_key,
            "agent_type": agent_type,
            "model": model,
            "cases": len(cases),
            "passed": model_summary["passed"],
        }

    # Apply: move flat_dir contents into new_model_dir (keep contents intact).
    new_model_dir.mkdir(parents=True, exist_ok=False)
    # Move every entry from flat_dir into new_model_dir.
    for entry in list(flat_dir.iterdir()):
        shutil.move(str(entry), str(new_model_dir / entry.name))
    # Remove the now-empty flat dir.
    flat_dir.rmdir()

    # Overwrite per-model summary.json with shopping-schema version.
    (new_model_dir / "summary.json").write_text(
        json.dumps(model_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Write top-level experiment summary.json.
    (run_root / "summary.json").write_text(
        json.dumps(top_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "flat_dir": str(flat_dir),
        "run_root": str(run_root),
        "dataset": dataset_key,
        "agent_type": agent_type,
        "model": model,
        "cases": len(cases),
        "passed": model_summary["passed"],
        "applied": True,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--apply", action="store_true", help="Perform migration (default is dry-run)")
    p.add_argument("--log-root", default=str(LOG_ROOT))
    args = p.parse_args()

    log_root = Path(args.log_root)
    entries = sorted([d for d in log_root.iterdir() if d.is_dir()])
    report: list[dict] = []
    for d in entries:
        res = migrate_one(d, apply=args.apply)
        if res is None:
            continue
        report.append(res)

    for r in report:
        if "skip" in r:
            print(f"SKIP {r['skip']}")
        else:
            tag = "APPLY" if r.get("applied") else "DRYRUN"
            print(f"{tag} {r['flat_dir']} -> {r['run_root']} ({r['dataset']}, {r['agent_type']}/{r['model']}, cases={r['cases']}, passed={r['passed']})")
    if not args.apply:
        print("\nDry run complete. Re-run with --apply to migrate.")


if __name__ == "__main__":
    main()
