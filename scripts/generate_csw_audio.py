"""Generate input.wav for the 10 code-switching tasks."""
import asyncio
import io
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from voice_agent.tts import GoogleCloudTTS
from shopping_benchmark.harness import OUTPUT_RATE_HZ

TASKS_ROOT = ROOT / "dataset" / "shopping_voice_benchmark_audio_challenges" / "tasks" / "code_switching"


def pcm_to_wav(pcm_bytes: bytes, rate: int) -> bytes:
    """Wrap raw PCM16 mono bytes in a WAV container."""
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm_bytes)
    return out.getvalue()


async def main():
    tts = GoogleCloudTTS()
    task_dirs = sorted(d for d in TASKS_ROOT.iterdir() if d.is_dir())
    for i, task_dir in enumerate(task_dirs, 1):
        spoken_prompt_path = task_dir / "spoken_prompt.txt"
        if not spoken_prompt_path.exists():
            continue
        output_wav = task_dir / "input.wav"
        spoken = spoken_prompt_path.read_text(encoding="utf-8").strip()
        print(f"[{i}/{len(task_dirs)}] Synthesizing {task_dir.name}: {spoken[:60]}...", flush=True)

        pcm = b""
        for attempt in range(3):
            pcm = await asyncio.wait_for(tts.synthesize(spoken), timeout=90)
            if pcm:
                break
            print(f"  Retry {attempt + 1}...", flush=True)
            await asyncio.sleep(2)

        if not pcm:
            print(f"  FAILED to synthesize audio for {task_dir.name}", flush=True)
            continue

        # TTS may return either raw PCM or a WAV container — detect and handle both
        if pcm[:4] == b"RIFF":
            # Already a WAV; just write it
            output_wav.write_bytes(pcm)
        else:
            wav_bytes = pcm_to_wav(pcm, OUTPUT_RATE_HZ)
            output_wav.write_bytes(wav_bytes)
        print(f"  -> {output_wav} ({output_wav.stat().st_size} bytes)", flush=True)

    print("Done.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
