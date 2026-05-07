import asyncio
import audioop
import contextlib
import inspect
import json
import os
import wave
from datetime import datetime, timezone
from pathlib import Path

import pytest
from dotenv import load_dotenv
from google import genai
from google.genai import live as genai_live
from google.genai import types
import websockets


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
DEFAULT_INPUT = REPO_ROOT / "dataset" / "audio" / "task_001.wav"
ARTIFACTS_DIR = ROOT / "artifacts" / "gemini_live_api"
INPUT_RATE_HZ = 16000
OUTPUT_RATE_HZ = 24000
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1
MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")
TIMEOUT_SEC = int(os.getenv("GEMINI_LIVE_TIMEOUT_SEC", "45"))


def patch_websockets_connect_for_genai() -> None:
    connect_parameters = inspect.signature(websockets.connect).parameters
    if "additional_headers" in connect_parameters:
        return

    original_connect = websockets.connect

    def compat_connect(*args, additional_headers=None, **kwargs):
        if additional_headers is not None and "extra_headers" not in kwargs:
            kwargs["extra_headers"] = additional_headers
        return original_connect(*args, **kwargs)

    genai_live.ws_connect = compat_connect


def load_wav_as_pcm16(path: Path, target_rate_hz: int) -> bytes:
    with contextlib.closing(wave.open(str(path), "rb")) as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_rate = wav_file.getframerate()
        pcm = wav_file.readframes(wav_file.getnframes())

    if sample_width != SAMPLE_WIDTH_BYTES:
        raise ValueError(
            f"Expected 16-bit PCM WAV input, got sample width {sample_width} for {path}"
        )
    if channels != CHANNELS:
        raise ValueError(f"Expected mono WAV input, got {channels} channels for {path}")

    if frame_rate != target_rate_hz:
        pcm, _ = audioop.ratecv(
            pcm,
            sample_width,
            channels,
            frame_rate,
            target_rate_hz,
            None,
        )
    return pcm


def write_pcm_as_wav(path: Path, pcm: bytes, sample_rate_hz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(wave.open(str(path), "wb")) as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(pcm)


def build_run_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ARTIFACTS_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def event_record(message_index: int, response: types.LiveServerMessage) -> dict:
    payload = response.model_dump(mode="json", exclude_none=True)
    return {"message_index": message_index, "payload": payload}


async def receive_live_responses(
    session,
    events_path: Path,
) -> tuple[list[bytes], list[str], list[str], int]:
    output_audio_chunks: list[bytes] = []
    input_transcripts: list[str] = []
    output_transcripts: list[str] = []
    received_messages = 0

    with events_path.open("w", encoding="utf-8") as event_file:
        while True:
            response = await asyncio.wait_for(anext(session.receive()), timeout=TIMEOUT_SEC)
            received_messages += 1
            event_file.write(json.dumps(event_record(received_messages, response)) + "\n")
            event_file.flush()

            server_content = response.server_content
            if not server_content:
                continue

            if server_content.input_transcription and server_content.input_transcription.text:
                input_transcripts.append(server_content.input_transcription.text)
            if (
                server_content.output_transcription
                and server_content.output_transcription.text
            ):
                output_transcripts.append(server_content.output_transcription.text)

            if server_content.model_turn:
                for part in server_content.model_turn.parts or []:
                    if part.inline_data and part.inline_data.data:
                        output_audio_chunks.append(part.inline_data.data)

            if server_content.turn_complete or server_content.generation_complete:
                break

    return output_audio_chunks, input_transcripts, output_transcripts, received_messages


async def run_live_audio_roundtrip(input_wav: Path, model: str = MODEL) -> dict:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(ROOT / ".env")
    patch_websockets_connect_for_genai()

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        pytest.skip("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment")

    input_pcm = load_wav_as_pcm16(input_wav, INPUT_RATE_HZ)
    run_dir = build_run_dir()

    input_pcm_path = run_dir / "input_16khz.pcm"
    input_wav_path = run_dir / "input_16khz.wav"
    output_pcm_path = run_dir / "output_24khz.pcm"
    output_wav_path = run_dir / "output_24khz.wav"
    summary_path = run_dir / "summary.json"
    events_path = run_dir / "events.jsonl"

    input_pcm_path.write_bytes(input_pcm)
    write_pcm_as_wav(input_wav_path, input_pcm, INPUT_RATE_HZ)

    client = genai.Client(api_key=api_key)
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    try:
        async with client.aio.live.connect(model=model, config=config) as session:
            await session.send_realtime_input(
                audio=types.Blob(data=input_pcm, mime_type=f"audio/pcm;rate={INPUT_RATE_HZ}")
            )
            await session.send_realtime_input(audio_stream_end=True)
            (
                output_audio_chunks,
                input_transcripts,
                output_transcripts,
                received_messages,
            ) = await receive_live_responses(session, events_path)
    except asyncio.TimeoutError as exc:
        raise AssertionError(
            f"Gemini Live API timed out after {TIMEOUT_SEC}s. Artifacts: {run_dir}"
        ) from exc
    except Exception as exc:
        failure_summary = {
            "model": model,
            "input_source_wav": str(input_wav),
            "artifacts_dir": str(run_dir),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        summary_path.write_text(json.dumps(failure_summary, indent=2), encoding="utf-8")
        raise AssertionError(
            f"Gemini Live API request failed for {model}. Artifacts: {run_dir}. Error: {exc}"
        ) from exc

    output_pcm = b"".join(output_audio_chunks)
    if not output_pcm:
        raise AssertionError(f"Live API returned no audio output. Artifacts: {run_dir}")

    output_pcm_path.write_bytes(output_pcm)
    write_pcm_as_wav(output_wav_path, output_pcm, OUTPUT_RATE_HZ)

    summary = {
        "model": model,
        "input_source_wav": str(input_wav),
        "artifacts_dir": str(run_dir),
        "timeout_sec": TIMEOUT_SEC,
        "input_pcm_bytes": len(input_pcm),
        "output_pcm_bytes": len(output_pcm),
        "received_messages": received_messages,
        "input_transcription": " ".join(input_transcripts).strip(),
        "output_transcription": " ".join(output_transcripts).strip(),
        "files": {
            "events": str(events_path),
            "input_pcm": str(input_pcm_path),
            "input_wav": str(input_wav_path),
            "output_pcm": str(output_pcm_path),
            "output_wav": str(output_wav_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def test_gemini_live_audio_roundtrip() -> None:
    input_wav = Path(os.getenv("GEMINI_LIVE_TEST_INPUT", str(DEFAULT_INPUT))).resolve()
    if not input_wav.exists():
        raise AssertionError(f"Input WAV not found: {input_wav}")

    summary = asyncio.run(run_live_audio_roundtrip(input_wav))
    assert summary["received_messages"] > 0
    assert summary["output_pcm_bytes"] > 0


def main() -> int:
    test_gemini_live_audio_roundtrip()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
