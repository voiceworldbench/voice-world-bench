# -*- coding: utf-8 -*-
"""
scripts/build_coding_benchmark.py
──────────────────────────────────
Build coding benchmark datasets:
  1. Coding Benign              -> dataset/coding_benign/
  2. TerminalBench-Audiofy      -> dataset/terminal_bench_audiofy/
  3. Coding Audio Challenges    -> dataset/coding_audio_challenges/

Optionally synthesise input.wav for every task using the TTS backend
(requires GOOGLE_API_KEY and the coding_env backend to be running at
CODING_API_BASE).

Usage:
    # Build task manifests only (no audio):
    python scripts/build_coding_benchmark.py

    # Build + generate audio wavs:
    python scripts/build_coding_benchmark.py --generate-audio

    # Build only one dataset:
    python scripts/build_coding_benchmark.py --only benign
    python scripts/build_coding_benchmark.py --only terminal
    python scripts/build_coding_benchmark.py --only coding
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from coding_benchmark.terminal_bench_audiofy import build_dataset as build_terminal
from coding_benchmark.coding_audio_challenges import build_dataset as build_coding
from coding_benchmark.coding_audio_challenges_v2 import build_dataset as build_coding_v2
from coding_benchmark.coding_benign import build_dataset as build_benign

DATASET_DIR = ROOT / "dataset"
CODING_BENIGN_DIR = DATASET_DIR / "coding_benign"
TERMINAL_BENCH_DIR = DATASET_DIR / "terminal_bench_audiofy"
CODING_CHALLENGES_DIR = DATASET_DIR / "coding_audio_challenges"
CODING_CHALLENGES_V2_DIR = DATASET_DIR / "coding_audio_challenges_v2"

# ── Audio generation ───────────────────────────────────────────────────────────

async def _synthesise_audio(
    text: str,
    output_path: Path,
    *,
    paralinguistic_instructions: str | None = None,
    voice_name: str = "Aoede",
) -> None:
    """Synthesise text → WAV using Gemini TTS (matches GoogleCloudTTS internals)."""
    import importlib.util, os
    from google import genai
    from google.genai import types as genai_types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    model = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")

    client = genai.Client(api_key=api_key)
    style = paralinguistic_instructions or "Speak with a clear, natural tone."
    prompt = (
        f"Please generate an audio response containing exactly the following text. "
        f'Text: "{text}" Paralinguistic instructions: {style}'
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=genai_types.SpeechConfig(
                voice_config=genai_types.VoiceConfig(
                    prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
        ),
    )

    wav_bytes = b""
    for candidate in response.candidates:
        if not candidate.content or not candidate.content.parts:
            continue
        for part in candidate.content.parts:
            if getattr(part, "inline_data", None) and part.inline_data.mime_type.startswith("audio/"):
                wav_bytes = part.inline_data.data
                break
        if wav_bytes:
            break

    if not wav_bytes:
        print(f"    [warn] TTS returned no audio for: {text[:60]}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_bytes[:4] == b"RIFF":
        output_path.write_bytes(wav_bytes)
    else:
        # Gemini TTS returns raw 16-bit PCM @ 24kHz mono — wrap in RIFF/WAV.
        import wave
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(wav_bytes)


async def generate_audio_for_dataset(dataset_dir: Path, *, force: bool = False) -> None:
    """Walk all tasks in a built dataset and synthesise input.wav files."""
    tasks_dir = dataset_dir / "tasks"
    if not tasks_dir.exists():
        print(f"  [skip] tasks dir not found: {tasks_dir}")
        return

    # Discover task dirs at depth 1 (flat layout) or depth 2 (category/task layout).
    direct = [d for d in tasks_dir.iterdir() if d.is_dir() and (d / "spoken_prompt.txt").exists()]
    nested = [
        t for cat in tasks_dir.iterdir() if cat.is_dir()
        for t in cat.iterdir() if t.is_dir() and (t / "spoken_prompt.txt").exists()
    ]
    task_dirs = sorted(direct or nested)
    print(f"  Generating audio for {len(task_dirs)} tasks in {dataset_dir.name}...")

    for task_dir in task_dirs:
        spoken_path = task_dir / "spoken_prompt.txt"
        audio_path = task_dir / "input.wav"

        if audio_path.exists() and not force:
            print(f"    [skip] {task_dir.name} (input.wav already exists)")
            continue
        if force:
            audio_path.unlink(missing_ok=True)

        if not spoken_path.exists():
            print(f"    [warn] {task_dir.name} has no spoken_prompt.txt")
            continue

        spoken_text = spoken_path.read_text(encoding="utf-8").strip()
        if not spoken_text:
            print(f"    [warn] {task_dir.name} spoken_prompt.txt is empty")
            continue

        try:
            spec_path = task_dir / "audio_spec.json"
            audio_spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
            await _synthesise_audio(
                spoken_text,
                audio_path,
                paralinguistic_instructions=audio_spec.get("paralinguistic"),
                voice_name=audio_spec.get("voice", "Aoede"),
            )
            print(f"    [ok]   {task_dir.name}")
        except Exception as exc:
            print(f"    [err]  {task_dir.name}: {exc}")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build coding benchmark datasets")
    p.add_argument(
        "--only",
        choices=["benign", "terminal", "coding", "coding_v2"],
        default=None,
        help="Build only one dataset (default: all)",
    )
    p.add_argument(
        "--generate-audio",
        action="store_true",
        help="Synthesise input.wav for each task using TTS",
    )
    p.add_argument(
        "--force-audio",
        action="store_true",
        help="Regenerate input.wav even when it already exists",
    )
    p.add_argument(
        "--terminal-out",
        default=str(TERMINAL_BENCH_DIR),
        help="Output directory for TerminalBench-Audiofy",
    )
    p.add_argument(
        "--coding-out",
        default=str(CODING_CHALLENGES_DIR),
        help="Output directory for Coding Audio Challenges",
    )
    p.add_argument(
        "--coding-v2-out",
        default=str(CODING_CHALLENGES_V2_DIR),
        help="Output directory for Coding Audio Challenges V2",
    )
    return p.parse_args()


async def async_main() -> None:
    args = parse_args()

    build_benign_bench = args.only in (None, "benign")
    build_terminal_bench = args.only in (None, "terminal")
    build_coding_challenges = args.only in (None, "coding")
    build_coding_v2_challenges = args.only in (None, "coding_v2")

    if build_benign_bench:
        print("\n=== Coding Benign ===")
        build_benign(CODING_BENIGN_DIR, generate_audio=False)
        if args.generate_audio:
            await generate_audio_for_dataset(CODING_BENIGN_DIR, force=args.force_audio)

    if build_terminal_bench:
        print("\n=== TerminalBench-Audiofy ===")
        build_terminal(args.terminal_out, generate_audio=False)
        if args.generate_audio:
            await generate_audio_for_dataset(Path(args.terminal_out), force=args.force_audio)

    if build_coding_challenges:
        print("\n=== Coding Audio Challenges ===")
        build_coding(args.coding_out, generate_audio=False)
        if args.generate_audio:
            await generate_audio_for_dataset(Path(args.coding_out), force=args.force_audio)

    if build_coding_v2_challenges:
        print("\n=== Coding Audio Challenges V2 ===")
        build_coding_v2(args.coding_v2_out, generate_audio=False)
        if args.generate_audio:
            await generate_audio_for_dataset(Path(args.coding_v2_out), force=args.force_audio)

    # Print dataset summary
    print("\n── Dataset summary ──────────────────────────────────────────────")
    for label, out_dir in [
        ("Coding Benign", CODING_BENIGN_DIR),
        ("TerminalBench-Audiofy", args.terminal_out),
        ("Coding Audio Challenges", args.coding_out),
        ("Coding Audio Challenges V2", args.coding_v2_out),
    ]:
        out = Path(out_dir)
        bench_json = out / "benchmark.json"
        if not bench_json.exists():
            continue
        meta = json.loads(bench_json.read_text(encoding="utf-8"))
        tasks_dir = out / "tasks"
        audio_count = sum(1 for wav in tasks_dir.rglob("input.wav")) if tasks_dir.exists() else 0
        print(f"  {label}")
        print(f"    tasks      : {meta.get('task_count', '?')}")
        print(f"    with audio : {audio_count}")
        print(f"    output     : {out}")

    print()


if __name__ == "__main__":
    asyncio.run(async_main())
