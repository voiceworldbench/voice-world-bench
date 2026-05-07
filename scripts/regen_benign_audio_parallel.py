"""Parallel audio regeneration for the coding_benign dataset.

Walks dataset/coding_benign/tasks/<category>/<task_id>/spoken_prompt.txt
and synthesises input.wav using Gemini TTS, with a bounded concurrency
pool. Skips tasks whose input.wav already exists.
"""
from __future__ import annotations

import asyncio
import os
import sys
import wave
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset" / "coding_benign" / "tasks"
CONCURRENCY = int(os.getenv("AUDIOGEN_CONCURRENCY", "8"))
MAX_RETRIES = 4
BASE_DELAY = 2.0


async def _synth_once(text: str, output_path: Path) -> None:
    from google import genai
    from google.genai import types as genai_types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    model = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
    client = genai.Client(api_key=api_key)
    prompt = (
        f'Please generate an audio response containing the following text. '
        f'Text: "{text}" Speak with a clear, natural tone.'
    )

    def _call():
        return client.models.generate_content(
            model=model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=genai_types.SpeechConfig(
                    voice_config=genai_types.VoiceConfig(
                        prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(voice_name="Aoede")
                    )
                ),
            ),
        )

    response = await asyncio.to_thread(_call)
    pcm_bytes = b""
    rate = 24000
    for candidate in response.candidates or []:
        if not candidate.content or not candidate.content.parts:
            continue
        for part in candidate.content.parts:
            if getattr(part, "inline_data", None) and part.inline_data.mime_type.startswith("audio/"):
                pcm_bytes = part.inline_data.data
                # mime like audio/L16;rate=24000
                m = part.inline_data.mime_type
                if "rate=" in m:
                    try:
                        rate = int(m.split("rate=")[1].split(";")[0])
                    except Exception:
                        pass
                break
        if pcm_bytes:
            break
    if not pcm_bytes:
        raise RuntimeError(f"TTS returned no audio for {output_path.name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm_bytes)


async def synth_with_retry(text: str, output_path: Path, label: str) -> tuple[bool, str]:
    delay = BASE_DELAY
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            await _synth_once(text, output_path)
            return True, ""
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            transient = any(p in msg for p in ("503", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE", "rate limit", "429", "internal"))
            if not transient or attempt == MAX_RETRIES:
                return False, msg
            print(f"  [retry] {label} attempt {attempt}/{MAX_RETRIES}: {msg[:120]} (sleep {delay:.1f}s)", flush=True)
            await asyncio.sleep(delay)
            delay *= 2
    return False, "unreachable"


async def main() -> int:
    if not DATASET.exists():
        print(f"Dataset dir not found: {DATASET}")
        return 1

    tasks: list[tuple[Path, str]] = []
    for cat in sorted(DATASET.iterdir()):
        if not cat.is_dir():
            continue
        for t in sorted(cat.iterdir()):
            if not t.is_dir():
                continue
            spoken = t / "spoken_prompt.txt"
            audio = t / "input.wav"
            if audio.exists():
                continue
            if not spoken.exists():
                continue
            text = spoken.read_text(encoding="utf-8").strip()
            if not text:
                continue
            tasks.append((audio, text))

    print(f"Generating audio for {len(tasks)} tasks with concurrency={CONCURRENCY}", flush=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    done = 0
    failed: list[tuple[str, str]] = []

    async def run_one(audio: Path, text: str):
        nonlocal done
        async with sem:
            ok, err = await synth_with_retry(text, audio, audio.parent.name)
            done += 1
            if ok:
                if done % 10 == 0 or done == len(tasks):
                    print(f"  [{done}/{len(tasks)}] ok {audio.parent.name}", flush=True)
            else:
                print(f"  [{done}/{len(tasks)}] FAIL {audio.parent.name}: {err[:160]}", flush=True)
                failed.append((audio.parent.name, err))

    await asyncio.gather(*[run_one(a, t) for a, t in tasks])
    print(f"Done. Successes: {len(tasks) - len(failed)}, Failures: {len(failed)}")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
