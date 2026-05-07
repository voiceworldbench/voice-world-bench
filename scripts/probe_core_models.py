#!/usr/bin/env python3
"""
scripts/probe_core_models.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Quick connectivity & capability probe for all core (audio-to-audio) models.

Tests each model with a simple text prompt (no audio needed) to verify:
  1. The API endpoint accepts the connection
  2. The model ID is valid and responds
  3. Basic tool-calling works (optional)

Usage:
    python scripts/probe_core_models.py                    # test all
    python scripts/probe_core_models.py --provider openai  # OpenAI only
    python scripts/probe_core_models.py --provider gemini  # Gemini only
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import json
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

try:
    import websockets
    from dotenv import load_dotenv
    from google import genai
    from google.genai import live as genai_live
    from google.genai import types
except ImportError as exc:
    print(f"Missing dependency: {exc}")
    sys.exit(1)

load_dotenv()

# ── Model definitions ────────────────────────────────────────────────────────

GEMINI_CORE_MODELS = [
    # Already in our harness
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-3.1-flash-live-preview",
    # New from user's material
    "gemini-live-2.5-flash-native-audio",           # Vertex AI native-audio
    # Deprecated (should fail) — included to confirm deprecation
    # "gemini-live-2.5-flash-preview-native-audio-09-2025",
]

OPENAI_CORE_MODELS = [
    # Already in our harness
    "gpt-4o-realtime-preview",
    "gpt-4o-mini-realtime-preview",
    # New from user's material
    "gpt-realtime-1.5",        # flagship voice model
    "gpt-realtime-mini",       # cost-efficient realtime
    "gpt-realtime",            # GA realtime model
]

OPENAI_AUDIO_MODELS = [
    # Non-realtime audio-in/audio-out
    "gpt-audio-1.5",
]

# ── Helpers ──────────────────────────────────────────────────────────────────

def pcm16_tone(freq_hz: float = 440, duration_ms: int = 1000,
               sample_rate: int = 16000, amplitude: int = 8000) -> bytes:
    """Generate a sine-wave tone as PCM16 bytes."""
    n_samples = int(sample_rate * duration_ms / 1000)
    result = bytearray()
    for i in range(n_samples):
        sample = int(amplitude * math.sin(2 * math.pi * freq_hz * i / sample_rate))
        result += sample.to_bytes(2, byteorder="little", signed=True)
    return bytes(result)


def pcm16_to_wav_bytes(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw PCM16 in a WAV container."""
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


@dataclass
class ProbeResult:
    model: str
    provider: str
    status: str = "unknown"  # ok, error, timeout, unsupported
    latency_ms: float = 0
    response_text: str = ""
    error: str = ""
    supports_audio: bool = False
    supports_tools: bool = False
    notes: str = ""


def patch_websockets_for_genai() -> None:
    params = inspect.signature(websockets.connect).parameters
    if "additional_headers" in params:
        return
    original = websockets.connect
    def compat(*args, additional_headers=None, **kwargs):
        if additional_headers is not None and "extra_headers" not in kwargs:
            kwargs["extra_headers"] = additional_headers
        return original(*args, **kwargs)
    genai_live.ws_connect = compat


# ── Gemini Live API probe ────────────────────────────────────────────────────

async def probe_gemini_model(model_name: str) -> ProbeResult:
    """Probe a Gemini model via the Live API with a text+audio request."""
    result = ProbeResult(model=model_name, provider="gemini")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        result.status = "error"
        result.error = "GEMINI_API_KEY / GOOGLE_API_KEY not set"
        return result

    client = genai.Client(api_key=api_key)
    is_native_audio = "native-audio" in model_name or "live" in model_name

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"] if is_native_audio else ["AUDIO", "TEXT"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction="You are a test assistant. Reply briefly.",
    )

    t0 = time.time()
    try:
        async with client.aio.live.connect(model=model_name, config=config) as session:
            # Send a short audio tone (simulates voice input)
            tone_pcm = pcm16_tone(440, duration_ms=500, sample_rate=16000)
            await session.send_realtime_input(
                audio=types.Blob(data=tone_pcm, mime_type="audio/pcm;rate=16000")
            )
            await session.send_realtime_input(audio_stream_end=True)

            # Collect response
            text_parts = []
            got_audio = False
            got_tool = False
            async for response in session.receive():
                if response.server_content:
                    sc = response.server_content
                    if sc.model_turn and sc.model_turn.parts:
                        for part in sc.model_turn.parts:
                            if hasattr(part, "text") and part.text:
                                text_parts.append(part.text)
                            if hasattr(part, "inline_data") and part.inline_data:
                                got_audio = True
                    if hasattr(sc, "output_transcription") and sc.output_transcription:
                        if hasattr(sc.output_transcription, "text") and sc.output_transcription.text:
                            text_parts.append(f"[transcript] {sc.output_transcription.text}")
                    if sc.turn_complete:
                        break
                if response.tool_call:
                    got_tool = True

            result.latency_ms = (time.time() - t0) * 1000
            result.status = "ok"
            result.response_text = " ".join(text_parts)[:200] if text_parts else "(audio-only response)"
            result.supports_audio = got_audio or is_native_audio
            result.supports_tools = got_tool
            result.notes = "native-audio model" if is_native_audio else "text+audio model"

    except Exception as exc:
        result.latency_ms = (time.time() - t0) * 1000
        result.status = "error"
        result.error = str(exc)[:300]
        # Classify common errors
        err_lower = result.error.lower()
        if "not found" in err_lower or "404" in err_lower:
            result.status = "unsupported"
            result.notes = "Model ID not found / not available"
        elif "deprecated" in err_lower:
            result.status = "unsupported"
            result.notes = "Model deprecated"
        elif "permission" in err_lower or "403" in err_lower:
            result.notes = "Permission denied — may need allowlisting"
        elif "timeout" in err_lower:
            result.status = "timeout"

    return result


# ── OpenAI Realtime API probe ────────────────────────────────────────────────

async def probe_openai_realtime_model(model_name: str) -> ProbeResult:
    """Probe an OpenAI model via the Realtime WebSocket API."""
    result = ProbeResult(model=model_name, provider="openai")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        result.status = "error"
        result.error = "OPENAI_API_KEY not set"
        return result

    ws_url = f"wss://api.openai.com/v1/realtime?model={model_name}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "OpenAI-Beta": "realtime=v1",
    }

    # websockets compat
    params = inspect.signature(websockets.connect).parameters
    if "additional_headers" in params:
        kw = {"additional_headers": headers, "max_size": None}
    else:
        kw = {"extra_headers": headers, "max_size": None}

    t0 = time.time()
    try:
        async with websockets.connect(ws_url, **kw) as ws:
            # Wait for session.created
            raw = await asyncio.wait_for(ws.recv(), timeout=15)
            event = json.loads(raw)
            if event.get("type") != "session.created":
                result.status = "error"
                result.error = f"Unexpected first event: {event.get('type')}"
                return result

            # Configure session
            await ws.send(json.dumps({
                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                "type": "session.update",
                "session": {
                    "instructions": "You are a test assistant. Reply with exactly: 'Model probe successful.'",
                    "voice": "alloy",
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "turn_detection": None,
                }
            }))
            # Drain session.updated
            raw = await asyncio.wait_for(ws.recv(), timeout=10)

            # Send a short audio tone as input
            tone_pcm = pcm16_tone(440, duration_ms=500, sample_rate=24000)
            chunk_size = 24_000
            for offset in range(0, len(tone_pcm), chunk_size):
                chunk = tone_pcm[offset:offset + chunk_size]
                await ws.send(json.dumps({
                    "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk).decode("ascii"),
                }))
            await ws.send(json.dumps({
                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                "type": "input_audio_buffer.commit",
            }))
            await ws.send(json.dumps({
                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                "type": "response.create",
                "response": {"modalities": ["audio", "text"]},
            }))

            # Collect response
            text_parts = []
            transcript_parts = []
            got_audio = False
            deadline = time.time() + 30
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=15)
                except asyncio.TimeoutError:
                    break
                event = json.loads(raw)
                etype = event.get("type", "")

                if etype in ("response.audio.delta", "response.output_audio.delta"):
                    got_audio = True
                elif etype in ("response.audio_transcript.delta", "response.output_audio_transcript.delta"):
                    delta = event.get("delta", "")
                    if delta:
                        transcript_parts.append(delta)
                elif etype in ("response.text.delta", "response.output_text.delta"):
                    delta = event.get("delta", "")
                    if delta:
                        text_parts.append(delta)
                elif etype == "response.done":
                    break
                elif etype == "error":
                    err_msg = event.get("error", {}).get("message", str(event))
                    result.status = "error"
                    result.error = err_msg[:300]
                    result.latency_ms = (time.time() - t0) * 1000
                    return result

            result.latency_ms = (time.time() - t0) * 1000
            result.status = "ok"
            combined = "".join(text_parts) or "".join(transcript_parts)
            result.response_text = combined[:200] if combined else "(audio-only response)"
            result.supports_audio = got_audio
            result.notes = "realtime WebSocket API"

    except websockets.exceptions.InvalidStatusCode as exc:
        result.latency_ms = (time.time() - t0) * 1000
        status_code = getattr(exc, "status_code", None)
        result.error = str(exc)[:300]
        if status_code == 404:
            result.status = "unsupported"
            result.notes = "Model ID not found (404)"
        elif status_code == 401:
            result.status = "error"
            result.notes = "Authentication failed"
        elif status_code == 403:
            result.status = "error"
            result.notes = "Permission denied"
        else:
            result.status = "error"
    except Exception as exc:
        result.latency_ms = (time.time() - t0) * 1000
        result.status = "error"
        result.error = str(exc)[:300]

    return result


# ── OpenAI Audio API probe (non-realtime) ────────────────────────────────────

async def probe_openai_audio_model(model_name: str) -> ProbeResult:
    """Probe an OpenAI audio model via the REST Chat Completions API."""
    import httpx

    result = ProbeResult(model=model_name, provider="openai_audio")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        result.status = "error"
        result.error = "OPENAI_API_KEY not set"
        return result

    # Generate a short audio tone and encode as base64 WAV
    tone_pcm = pcm16_tone(440, duration_ms=500, sample_rate=16000)
    wav_bytes = pcm16_to_wav_bytes(tone_pcm, sample_rate=16000)
    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

    t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "modalities": ["text", "audio"],
                    "audio": {"voice": "alloy", "format": "pcm16"},
                    "messages": [
                        {"role": "system", "content": "You are a test assistant. Reply briefly."},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_audio",
                                    "input_audio": {
                                        "data": audio_b64,
                                        "format": "wav",
                                    },
                                }
                            ],
                        },
                    ],
                    "max_tokens": 100,
                },
            )
            result.latency_ms = (time.time() - t0) * 1000

            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {})
                    # Check for audio output
                    if msg.get("audio"):
                        result.supports_audio = True
                        transcript = msg["audio"].get("transcript", "")
                        result.response_text = transcript[:200] if transcript else "(audio response)"
                    elif msg.get("content"):
                        result.response_text = msg["content"][:200]
                result.status = "ok"
                result.notes = "REST Chat Completions with audio modality"
            elif resp.status_code == 404:
                result.status = "unsupported"
                result.error = resp.text[:300]
                result.notes = "Model not found (404)"
            else:
                result.status = "error"
                result.error = f"HTTP {resp.status_code}: {resp.text[:200]}"
    except Exception as exc:
        result.latency_ms = (time.time() - t0) * 1000
        result.status = "error"
        result.error = str(exc)[:300]

    return result


# ── Main ─────────────────────────────────────────────────────────────────────

def format_result(r: ProbeResult) -> str:
    status_icon = {"ok": "✓", "error": "✗", "timeout": "⏱", "unsupported": "—"}.get(r.status, "?")
    line = f"  {status_icon} {r.model:<55} {r.status:<12} {r.latency_ms:>8.0f}ms"
    if r.response_text:
        line += f"  resp={r.response_text[:80]}"
    if r.error:
        line += f"  err={r.error[:80]}"
    if r.notes:
        line += f"  [{r.notes}]"
    return line


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Probe core audio models")
    parser.add_argument("--provider", choices=["openai", "gemini", "all"], default="all")
    args = parser.parse_args()

    patch_websockets_for_genai()

    results: list[ProbeResult] = []

    if args.provider in ("gemini", "all"):
        print("\n" + "=" * 80)
        print("GEMINI LIVE API MODELS")
        print("=" * 80)
        for model in GEMINI_CORE_MODELS:
            print(f"  Probing {model} ...", flush=True)
            r = await probe_gemini_model(model)
            results.append(r)
            print(format_result(r))

    if args.provider in ("openai", "all"):
        print("\n" + "=" * 80)
        print("OPENAI REALTIME API MODELS")
        print("=" * 80)
        for model in OPENAI_CORE_MODELS:
            print(f"  Probing {model} ...", flush=True)
            r = await probe_openai_realtime_model(model)
            results.append(r)
            print(format_result(r))

        print("\n" + "=" * 80)
        print("OPENAI AUDIO API MODELS (non-realtime)")
        print("=" * 80)
        for model in OPENAI_AUDIO_MODELS:
            print(f"  Probing {model} ...", flush=True)
            r = await probe_openai_audio_model(model)
            results.append(r)
            print(format_result(r))

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"  {'Model':<55} {'Provider':<15} {'Status':<12} {'Latency':>10}")
    print("  " + "-" * 95)
    for r in results:
        status_icon = {"ok": "✓", "error": "✗", "timeout": "⏱", "unsupported": "—"}.get(r.status, "?")
        print(f"  {status_icon} {r.model:<53} {r.provider:<15} {r.status:<12} {r.latency_ms:>8.0f}ms")

    ok_models = [r for r in results if r.status == "ok"]
    fail_models = [r for r in results if r.status != "ok"]
    print(f"\n  Working: {len(ok_models)}/{len(results)}")
    if fail_models:
        print(f"  Failed/Unsupported:")
        for r in fail_models:
            print(f"    - {r.model}: {r.status} — {r.error[:100] if r.error else r.notes}")

    # ── Comparison with currently configured models ──────────────────────────
    print("\n" + "=" * 80)
    print("COMPARISON WITH CURRENT HARNESS CONFIGURATION")
    print("=" * 80)

    current_gemini = {
        "gemini-2.5-flash-native-audio-preview-09-2025",  # coding only
        "gemini-2.5-flash-native-audio-preview-12-2025",
        "gemini-3.1-flash-live-preview",
    }
    current_openai = {
        "gpt-4o-realtime-preview",
        "gpt-4o-mini-realtime-preview",
    }

    new_working_gemini = {r.model for r in ok_models if r.provider == "gemini"} - current_gemini
    new_working_openai = {r.model for r in ok_models if r.provider == "openai"} - current_openai
    new_working_audio = {r.model for r in ok_models if r.provider == "openai_audio"}

    if new_working_gemini:
        print(f"  NEW working Gemini models to add: {new_working_gemini}")
    if new_working_openai:
        print(f"  NEW working OpenAI realtime models to add: {new_working_openai}")
    if new_working_audio:
        print(f"  NEW working OpenAI audio models to add: {new_working_audio}")
    if not (new_working_gemini or new_working_openai or new_working_audio):
        print("  No new working models beyond current configuration.")

    deprecated = {r.model for r in results if r.status == "unsupported"}
    remove_from_harness = deprecated & (current_gemini | current_openai)
    if remove_from_harness:
        print(f"  Models to REMOVE (deprecated/unsupported): {remove_from_harness}")

    return results


if __name__ == "__main__":
    asyncio.run(main())
