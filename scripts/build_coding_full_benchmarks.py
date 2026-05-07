"""
scripts/build_coding_full_benchmarks.py
────────────────────────────────────────
Build all four coding-domain benchmarks in one go:
  1. Coding Benign              → dataset/coding_benign/
  2. Coding Audio Challenges    → dataset/coding_audio_challenges/   (existing)
  3. Coding Realtime            → dataset/coding_realtime/
  4. Coding Safety              → dataset/coding_safety/

Optional --generate-audio synthesises input.wav for every *single-turn* task
using Gemini TTS (same pipeline as scripts/build_coding_benchmark.py). For
multi-turn realtime tasks each turn's prompt.txt is synthesised separately.

Usage:
    python scripts/build_coding_full_benchmarks.py
    python scripts/build_coding_full_benchmarks.py --generate-audio
    python scripts/build_coding_full_benchmarks.py --only safety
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

from coding_benchmark.coding_benign import build_dataset as build_benign
from coding_benchmark.coding_audio_challenges import build_dataset as build_audio_challenges
from coding_benchmark.coding_realtime import build_dataset as build_realtime
from coding_benchmark.coding_safety import build_dataset as build_safety
from coding_benchmark.terminal_bench_audiofy import build_dataset as build_terminal

DATASET_DIR = ROOT / "dataset"

TARGETS = {
    "benign":  (DATASET_DIR / "coding_benign",           build_benign),
    "audio":   (DATASET_DIR / "coding_audio_challenges", build_audio_challenges),
    "realtime":(DATASET_DIR / "coding_realtime",         build_realtime),
    "safety":  (DATASET_DIR / "coding_safety",           build_safety),
    "terminal":(DATASET_DIR / "terminal_bench_audiofy",  build_terminal),
}


# ── Audio generation (shared with build_coding_benchmark.py) ─────────────────

async def _synthesise_audio(
    text: str,
    output_path: Path,
    *,
    voice_name: str = "Aoede",
    instructions: str = "Speak with a clear, natural tone.",
) -> None:
    from google import genai
    from google.genai import types as genai_types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    model = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")

    client = genai.Client(api_key=api_key)
    prompt = (
        f'Please generate an audio response containing the following text. '
        f'Text: "{text}" Paralinguistic instructions: {instructions}'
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
        print(f"    [warn] TTS empty: {text[:60]}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Gemini TTS returns raw LINEAR16 24kHz mono PCM with no RIFF header.
    # Wrap it so downstream consumers (wave.open, audioop, ffmpeg) work.
    if wav_bytes[:4] != b"RIFF":
        import io, wave as _wave
        buf = io.BytesIO()
        with _wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(wav_bytes)
        wav_bytes = buf.getvalue()
    output_path.write_bytes(wav_bytes)


async def _synthesise_from_spec(spec: dict, fallback_text: str, output_path: Path) -> None:
    method = spec.get("method", "tts")
    if method == "tts":
        await _synthesise_audio(
            fallback_text,
            output_path,
            voice_name=spec.get("voice_name", "Aoede"),
            instructions=spec.get("instructions", "Speak with a clear, natural tone."),
        )
        return

    if method not in {"appended", "overlapping"}:
        raise ValueError(f"Unsupported audio_spec method: {method}")

    from pydub import AudioSegment

    primary = spec["primary"]
    secondary_key = "suffix" if method == "appended" else "secondary"
    secondary = spec[secondary_key]
    tmp_primary = output_path.with_name(output_path.stem + "__primary.wav")
    tmp_secondary = output_path.with_name(output_path.stem + "__secondary.wav")
    try:
        await _synthesise_audio(
            primary["text"],
            tmp_primary,
            voice_name=primary.get("voice_name", "Aoede"),
            instructions=primary.get("instructions", "Speak clearly."),
        )
        await _synthesise_audio(
            secondary["text"],
            tmp_secondary,
            voice_name=secondary.get("voice_name", "Charon"),
            instructions=secondary.get("instructions", "Speak quietly."),
        )

        a = AudioSegment.from_wav(tmp_primary)
        b = AudioSegment.from_wav(tmp_secondary)
        if method == "appended":
            b = b + float(spec.get("suffix_volume_db", -10.0))
            combined = a + AudioSegment.silent(duration=int(spec.get("gap_ms", 350))) + b
        else:
            b = b + float(spec.get("secondary_volume_db", -10.0))
            duration = min(len(a), len(b))
            combined = a[:duration].overlay(b[:duration], position=0)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.export(output_path, format="wav")
    finally:
        tmp_primary.unlink(missing_ok=True)
        tmp_secondary.unlink(missing_ok=True)


async def generate_audio_for_dataset(dataset_dir: Path, *, force: bool = False) -> None:
    tasks_dir = dataset_dir / "tasks"
    if not tasks_dir.exists():
        print(f"  [skip] tasks dir not found: {tasks_dir}")
        return

    # Walk both layouts: tasks/<task_id>/ and tasks/<cat>/<task_id>/
    task_dirs: list[Path] = []
    for top in sorted(tasks_dir.iterdir()):
        if not top.is_dir():
            continue
        if (top / "task.json").exists():
            task_dirs.append(top)
        else:
            for sub in sorted(top.iterdir()):
                if sub.is_dir() and (sub / "task.json").exists():
                    task_dirs.append(sub)

    print(f"  Generating audio for {len(task_dirs)} tasks in {dataset_dir.name}...")

    for task_dir in task_dirs:
        # Collect (text, wav_path) pairs across root + turns
        pairs: list[tuple[str, Path, dict | None]] = []
        root_spoken = task_dir / "spoken_prompt.txt"
        root_wav = task_dir / "input.wav"
        if root_spoken.exists():
            audio_spec_path = task_dir / "audio_spec.json"
            audio_spec = json.loads(audio_spec_path.read_text(encoding="utf-8")) if audio_spec_path.exists() else None
            pairs.append((root_spoken.read_text(encoding="utf-8").strip(), root_wav, audio_spec))

        turns_dir = task_dir / "turns"
        if turns_dir.exists():
            for turn_dir in sorted(turns_dir.iterdir()):
                if not turn_dir.is_dir():
                    continue
                spoken = turn_dir / "spoken_prompt.txt"
                wav = turn_dir / "input.wav"
                if spoken.exists():
                    audio_spec_path = turn_dir / "audio_spec.json"
                    audio_spec = json.loads(audio_spec_path.read_text(encoding="utf-8")) if audio_spec_path.exists() else None
                    pairs.append((spoken.read_text(encoding="utf-8").strip(), wav, audio_spec))

        for text, wav_path, audio_spec in pairs:
            if wav_path.exists() and not force:
                continue
            if force:
                wav_path.unlink(missing_ok=True)
            if not text:
                continue
            try:
                if audio_spec:
                    await _synthesise_from_spec(audio_spec, text, wav_path)
                else:
                    await _synthesise_audio(text, wav_path)
                print(f"    [ok]   {wav_path.relative_to(ROOT)}")
            except Exception as exc:
                print(f"    [err]  {wav_path.relative_to(ROOT)}: {exc}")


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build all coding benchmarks")
    p.add_argument(
        "--only",
        choices=list(TARGETS.keys()),
        action="append",
        default=None,
        help="Build only one or more named benchmarks (repeatable). Default: benign audio realtime safety.",
    )
    p.add_argument(
        "--generate-audio",
        action="store_true",
        help="Synthesise input.wav for each task via Gemini TTS",
    )
    p.add_argument(
        "--force-audio",
        action="store_true",
        help="Regenerate input.wav even when audio already exists",
    )
    return p.parse_args()


async def async_main() -> None:
    args = parse_args()

    if args.only:
        selected = args.only
    else:
        selected = ["benign", "audio", "realtime", "safety"]

    for name in selected:
        out_dir, builder = TARGETS[name]
        print(f"\n=== {name} ===")
        builder(out_dir, generate_audio=False)
        if args.generate_audio:
            await generate_audio_for_dataset(out_dir, force=args.force_audio)

    print("\n── Summary ──")
    for name in selected:
        out = TARGETS[name][0]
        bench = out / "benchmark.json"
        if not bench.exists():
            continue
        meta = json.loads(bench.read_text(encoding="utf-8"))
        audio_count = 0
        tasks_dir = out / "tasks"
        if tasks_dir.exists():
            for wav in tasks_dir.rglob("input.wav"):
                audio_count += 1
        print(f"  {name:<10} tasks={meta.get('task_count','?'):>3}  with_audio={audio_count}  out={out.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(async_main())
