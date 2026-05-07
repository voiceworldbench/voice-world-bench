"""Launch the full shopping benchmark matrix in parallel.

Runs every (dataset, agent_type, model) combination as a separate OS process
so each gets its own DB copy, backend port, log dir, and python env. Realtime
is core-only per AGENTS.md.

Usage::

    python scripts/run_full_shopping_matrix.py                  # plan + launch
    python scripts/run_full_shopping_matrix.py --dry-run        # plan only
    python scripts/run_full_shopping_matrix.py --max-parallel 30 # cap concurrency

After launch, every process writes to ``logs/<dataset>/<run_root>/`` and you
can ``tail -f`` the per-process stdout files in ``logs/_matrix_runs/``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SHOPEASE_PY = "python"
NOVA_SONIC_PY = "python"

# ── Datasets ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Dataset:
    name: str  # logs subdir
    path: Path  # dataset/<...>
    realtime: bool = False


DATASETS: list[Dataset] = [
    Dataset("shopping_voice_benchmark", ROOT / "dataset" / "shopping_voice_benchmark"),
    Dataset("shopping_voice_benchmark_audio_challenges", ROOT / "dataset" / "shopping_voice_benchmark_audio_challenges"),
    Dataset("shopping_safety_benchmark", ROOT / "dataset" / "shopping_safety_benchmark"),
    Dataset("shopping_voice_benchmark_realtime", ROOT / "dataset" / "shopping_voice_benchmark_realtime", realtime=True),
]

# ── Agents (17 total per AGENTS.md) ──────────────────────────────────────────

@dataclass(frozen=True)
class Agent:
    agent_type: str
    model: str
    env: str  # "shopease" or "nova_sonic"
    streaming: bool  # eligible for realtime?

AGENTS: list[Agent] = [
    # core (Gemini Live) — 3
    Agent("core", "gemini-2.5-flash-native-audio-preview-12-2025", "shopease", streaming=True),
    Agent("core", "gemini-2.5-flash-native-audio-latest", "shopease", streaming=True),
    Agent("core", "gemini-3.1-flash-live-preview", "shopease", streaming=True),
    # cascaded (Gemini LLM-as-ASR) — 2
    Agent("cascaded", "gemini-2.5-flash", "shopease", streaming=False),
    Agent("cascaded", "gemini-3-flash-preview", "shopease", streaming=False),
    # openai_core — 3
    Agent("openai_core", "gpt-4o-realtime-preview", "shopease", streaming=True),
    Agent("openai_core", "gpt-realtime-1.5", "shopease", streaming=True),
    Agent("openai_core", "gpt-realtime", "shopease", streaming=True),
    # openai_cascaded (LLM-as-ASR via gpt-4o-audio-preview) — 2
    Agent("openai_cascaded", "gpt-5.4-mini", "shopease", streaming=False),
    Agent("openai_cascaded", "gpt-5-mini", "shopease", streaming=False),
    # transcribe_cascaded (gpt-4o-mini-transcribe → text LLM) — 2
    Agent("transcribe_cascaded", "gpt-5.4-mini", "shopease", streaming=False),
    Agent("transcribe_cascaded", "gpt-5-mini", "shopease", streaming=False),
    # google_speech_cascaded (Google Cloud STT → Gemini text LLM) — 2
    Agent("google_speech_cascaded", "gemini-2.5-flash", "shopease", streaming=False),
    Agent("google_speech_cascaded", "gemini-3-flash-preview", "shopease", streaming=False),
    # openai_audio (gpt-audio chat completions) — 1
    Agent("openai_audio", "gpt-audio-1.5", "shopease", streaming=False),
    # aws_core (Nova Sonic) — 2
    Agent("aws_core", "amazon.nova-2-sonic-v1:0", "nova_sonic", streaming=True),
    Agent("aws_core", "amazon.nova-sonic-v1:0", "nova_sonic", streaming=True),
]


# ── Process driver ────────────────────────────────────────────────────────────

@dataclass
class Job:
    dataset: Dataset
    agent: Agent
    pid: int = 0
    proc: subprocess.Popen | None = None
    stdout_path: Path = field(default_factory=Path)
    started_at: float = 0.0
    finished_at: float = 0.0
    returncode: int | None = None

    @property
    def label(self) -> str:
        return f"{self.dataset.name}/{self.agent.agent_type}/{self._safe_model()}"

    def _safe_model(self) -> str:
        return self.agent.model.replace(".", "_").replace("/", "_").replace(":", "_")


def build_jobs() -> list[Job]:
    jobs: list[Job] = []
    for ds in DATASETS:
        for agent in AGENTS:
            if ds.realtime and not agent.streaming:
                continue  # realtime is core-only
            jobs.append(Job(dataset=ds, agent=agent))
    return jobs


def python_for(agent: Agent) -> str:
    return NOVA_SONIC_PY if agent.env == "nova_sonic" else SHOPEASE_PY


def launch(job: Job, runs_dir: Path) -> None:
    """Spawn a single OS process running run_benchmark for this (dataset, agent, model)."""
    safe_model = job._safe_model()
    job.stdout_path = runs_dir / f"{job.dataset.name}__{job.agent.agent_type}__{safe_model}.log"
    job.stdout_path.parent.mkdir(parents=True, exist_ok=True)

    # Each process writes results under logs/<dataset.name>/<run_root>/ via the
    # LOG_ROOT monkey-patch in the inline script.
    inline = textwrap.dedent(f"""
        import asyncio, json, os, sys
        sys.path.insert(0, {str(ROOT)!r})
        from pathlib import Path
        from shopping_benchmark import harness as _h
        _h.LOG_ROOT = Path({str(ROOT)!r}) / "logs" / {job.dataset.name!r}
        _h.LOG_ROOT.mkdir(parents=True, exist_ok=True)
        from shopping_benchmark.harness import run_benchmark

        kwargs = dict(
            core_models=[],
            cascaded_models=[],
            openai_core_models=[],
            openai_cascaded_models=[],
            google_speech_cascaded_models=[],
            transcribe_cascaded_models=[],
            aws_core_models=[],
            openai_audio_models=[],
        )
        kwargs[{job.agent.agent_type + '_models'!r}] = [{job.agent.model!r}]

        async def _go():
            rr = await run_benchmark(Path({str(job.dataset.path)!r}), **kwargs)
            print(f'RUN_ROOT={{rr}}')
            s = json.loads((rr / 'summary.json').read_text())
            for m in s.get('models', []):
                print(f'MODEL_RESULT agent_type={{m["agent_type"]}} model={{m["model"]}} '
                      f'passed={{m.get("passed")}} total={{m.get("total")}}')
        asyncio.run(_go())
    """)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    job.started_at = time.time()
    job.proc = subprocess.Popen(
        [python_for(job.agent), "-c", inline],
        cwd=str(ROOT),
        stdout=open(job.stdout_path, "w"),
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    job.pid = job.proc.pid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Print plan and exit")
    parser.add_argument("--max-parallel", type=int, default=0, help="Cap concurrent processes (0 = no cap)")
    parser.add_argument("--filter-dataset", action="append", default=[], help="Only run datasets whose name contains substring")
    parser.add_argument("--filter-agent", action="append", default=[], help="Only run agents whose type contains substring")
    parser.add_argument("--filter-model", action="append", default=[], help="Only run models whose name contains substring")
    args = parser.parse_args()

    jobs = build_jobs()
    if args.filter_dataset:
        jobs = [j for j in jobs if any(f in j.dataset.name for f in args.filter_dataset)]
    if args.filter_agent:
        jobs = [j for j in jobs if any(f in j.agent.agent_type for f in args.filter_agent)]
    if args.filter_model:
        jobs = [j for j in jobs if any(f in j.agent.model for f in args.filter_model)]

    print(f"Total jobs: {len(jobs)}")
    by_dataset: dict[str, int] = {}
    by_agent: dict[str, int] = {}
    by_env: dict[str, int] = {}
    for j in jobs:
        by_dataset[j.dataset.name] = by_dataset.get(j.dataset.name, 0) + 1
        by_agent[j.agent.agent_type] = by_agent.get(j.agent.agent_type, 0) + 1
        by_env[j.agent.env] = by_env.get(j.agent.env, 0) + 1
    print("By dataset:")
    for k, v in sorted(by_dataset.items()):
        print(f"  {k}: {v}")
    print("By agent_type:")
    for k, v in sorted(by_agent.items()):
        print(f"  {k}: {v}")
    print("By python env:")
    for k, v in sorted(by_env.items()):
        print(f"  {k}: {v}")

    if args.dry_run:
        print("\n--dry-run: not launching")
        for j in jobs:
            print(f"  [{j.agent.env}] {j.label}")
        return

    runs_dir = ROOT / "logs" / "_matrix_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nPer-process logs: {runs_dir}")
    manifest_path = runs_dir / "manifest.json"

    pending = list(jobs)
    running: list[Job] = []
    finished: list[Job] = []
    cap = args.max_parallel if args.max_parallel > 0 else len(jobs)

    def maybe_start_more() -> None:
        while pending and len(running) < cap:
            job = pending.pop(0)
            launch(job, runs_dir)
            running.append(job)
            print(f"[start] pid={job.pid} {job.label}")

    maybe_start_more()
    interrupted = False

    def on_sigint(signum, frame):
        nonlocal interrupted
        if interrupted:
            print("\n[force-kill] sending SIGKILL to children")
            for j in running:
                if j.proc and j.proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(j.proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
            sys.exit(2)
        interrupted = True
        print("\n[interrupt] stopping new launches; sending SIGTERM to children. Ctrl-C again to force-kill.")
        pending.clear()
        for j in running:
            if j.proc and j.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(j.proc.pid), signal.SIGTERM)
                except Exception:
                    pass

    signal.signal(signal.SIGINT, on_sigint)

    while running:
        time.sleep(2)
        still: list[Job] = []
        for j in running:
            if j.proc and j.proc.poll() is None:
                still.append(j)
                continue
            j.finished_at = time.time()
            j.returncode = j.proc.returncode if j.proc else None
            finished.append(j)
            elapsed = j.finished_at - j.started_at
            ok = j.returncode == 0
            tag = "ok " if ok else f"FAIL({j.returncode})"
            print(f"[{tag}] {j.label} elapsed={elapsed:.0f}s log={j.stdout_path}")
        running = still
        maybe_start_more()
        # checkpoint manifest
        manifest_path.write_text(json.dumps({
            "started": [j.label for j in finished],
            "running": [j.label for j in running],
            "pending": [j.label for j in pending],
            "succeeded": sum(1 for j in finished if j.returncode == 0),
            "failed": sum(1 for j in finished if j.returncode != 0),
            "total": len(jobs),
        }, indent=2))

    print("\n=== matrix done ===")
    succ = sum(1 for j in finished if j.returncode == 0)
    fail = sum(1 for j in finished if j.returncode != 0)
    print(f"succeeded: {succ}/{len(finished)}, failed: {fail}/{len(finished)}")
    if fail:
        print("\nFailed jobs:")
        for j in finished:
            if j.returncode != 0:
                print(f"  rc={j.returncode}  {j.label}  log={j.stdout_path}")


if __name__ == "__main__":
    main()
