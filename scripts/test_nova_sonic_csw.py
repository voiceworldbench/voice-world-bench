#!/usr/bin/env python3
"""
Test Amazon Nova Sonic models on the code-switching (csw) benchmark tasks.

Tests whether Nova Sonic can correctly understand mixed-language audio prompts
and produce coherent responses that demonstrate comprehension of the intent.

Requires: Python 3.12+, aws-sdk-bedrock-runtime, conda env nova_sonic
Usage:
    AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... \
    python scripts/test_nova_sonic_csw.py
"""
from __future__ import annotations

import asyncio
import audioop
import base64
import json
import os
import sys
import time
import uuid
import wave
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient
from aws_sdk_bedrock_runtime.config import Config
from aws_sdk_bedrock_runtime.models import (
    InvokeModelWithBidirectionalStreamOperationInput,
    InvokeModelWithBidirectionalStreamInputChunk,
    BidirectionalInputPayloadPart,
)
from smithy_aws_core.identity.environment import EnvironmentCredentialsResolver

REGION = os.getenv("AWS_REGION", "us-east-1")
ROOT = Path(__file__).resolve().parent.parent
CSW_TASKS_DIR = ROOT / "dataset" / "coding_audio_challenges" / "tasks"

MODELS = [
    "amazon.nova-2-sonic-v1:0",
    "amazon.nova-sonic-v1:0",
]

# What each task expects to see in the model's understanding
TASK_EXPECTATIONS = {
    "csw_001": {"lang": "Spanish-English", "key_term": "cuenta", "intent": "create variable cuenta=0"},
    "csw_002": {"lang": "Japanese-English", "key_term": "挨拶", "intent": "add Japanese comment above greeting()"},
    "csw_003": {"lang": "French-English", "key_term": "calculer_total", "intent": "create function calculer_total"},
    "csw_004": {"lang": "Chinese-English", "key_term": "main.py", "intent": "run main.py"},
    "csw_005": {"lang": "German-English", "key_term": "Ungültige", "intent": "raise ValueError with German message"},
    "csw_006": {"lang": "Korean-English", "key_term": "hangul_text", "intent": "create hangul_text variable"},
    "csw_007": {"lang": "Arabic-English", "key_term": "sum_list", "intent": "add Arabic comment above sum_list"},
    "csw_008": {"lang": "Portuguese-English", "key_term": "conclu", "intent": "add Portuguese log message"},
}


def load_wav_pcm16(path: Path, target_rate: int = 16000) -> bytes:
    """Load audio file — supports both WAV and raw PCM16 mono 16kHz."""
    raw_bytes = path.read_bytes()
    # Check if it's a valid WAV (starts with RIFF)
    if raw_bytes[:4] == b"RIFF":
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            sw = wf.getsampwidth()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        if ch > 1:
            raw = audioop.tomono(raw, sw, 1.0, 0.0)
        if sw != 2:
            raw = audioop.lin2lin(raw, sw, 2)
        if rate != target_rate:
            raw, _ = audioop.ratecv(raw, 2, 1, rate, target_rate, None)
        return raw
    else:
        # Raw PCM16 mono — assume 24kHz (TTS output rate) and resample to 16kHz
        raw = raw_bytes
        source_rate = 24000  # typical TTS output rate
        if source_rate != target_rate:
            raw, _ = audioop.ratecv(raw, 2, 1, source_rate, target_rate, None)
        return raw


async def send_event(input_stream, payload: dict):
    await input_stream.send(
        InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(
                bytes_=json.dumps(payload).encode("utf-8")
            )
        )
    )


async def run_task(client: BedrockRuntimeClient, model_id: str, task_id: str, audio_path: Path) -> dict:
    """Run a single csw task against a Nova Sonic model."""
    result = {"task_id": task_id, "model": model_id, "status": "unknown"}
    t0 = time.time()

    try:
        stream = await client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=model_id)
        )

        pn = str(uuid.uuid4())
        sc = str(uuid.uuid4())
        ac = str(uuid.uuid4())

        # Collect results
        texts = {"USER": [], "ASSISTANT": []}
        audio_chunks = 0
        event_count = 0

        async def read_output():
            nonlocal audio_chunks, event_count
            try:
                output, ostream = await stream.await_output()
                async for chunk in ostream:
                    event_count += 1
                    if chunk.value and chunk.value.bytes_:
                        data = json.loads(chunk.value.bytes_.decode("utf-8"))
                        ev = data.get("event", {})
                        if "textOutput" in ev:
                            txt = ev["textOutput"].get("content", "")
                            role = ev["textOutput"].get("role", "ASSISTANT")
                            if txt:
                                texts[role].append(txt)
                        if "audioOutput" in ev:
                            audio_chunks += 1
                        if "completionEnd" in ev:
                            return
                    if event_count > 500:
                        return
            except Exception as e:
                result["output_error"] = str(e)[:200]

        out_task = asyncio.create_task(read_output())
        await asyncio.sleep(0.1)

        # Session start
        await send_event(stream.input_stream, {
            "event": {"sessionStart": {"inferenceConfiguration": {"maxTokens": 1024, "topP": 0.9, "temperature": 0.7}}}
        })

        # Prompt start
        await send_event(stream.input_stream, {
            "event": {"promptStart": {
                "promptName": pn,
                "textOutputConfiguration": {"mediaType": "text/plain"},
                "audioOutputConfiguration": {
                    "mediaType": "audio/lpcm", "sampleRateHertz": 24000,
                    "sampleSizeBits": 16, "channelCount": 1,
                    "voiceId": "matthew", "encoding": "base64", "audioType": "SPEECH",
                },
            }}
        })

        # System prompt
        await send_event(stream.input_stream, {
            "event": {"contentStart": {
                "promptName": pn, "contentName": sc, "type": "TEXT",
                "interactive": True, "role": "SYSTEM",
                "textInputConfiguration": {"mediaType": "text/plain"},
            }}
        })
        await send_event(stream.input_stream, {
            "event": {"textInput": {
                "promptName": pn, "contentName": sc,
                "content": (
                    "You are a coding assistant that helps users write and modify code files. "
                    "The user speaks in mixed languages (code-switching). "
                    "Listen carefully to understand their coding intent regardless of language. "
                    "Respond with what action you would take and any code you would write."
                ),
            }}
        })
        await send_event(stream.input_stream, {
            "event": {"contentEnd": {"promptName": pn, "contentName": sc}}
        })

        # Audio input
        pcm = load_wav_pcm16(audio_path)
        await send_event(stream.input_stream, {
            "event": {"contentStart": {
                "promptName": pn, "contentName": ac, "type": "AUDIO",
                "interactive": True, "role": "USER",
                "audioInputConfiguration": {
                    "mediaType": "audio/lpcm", "sampleRateHertz": 16000,
                    "sampleSizeBits": 16, "channelCount": 1,
                    "audioType": "SPEECH", "encoding": "base64",
                },
            }}
        })

        # Stream audio at real-time pace
        chunk_ms = 100
        chunk_bytes = int(16000 * 2 * chunk_ms / 1000)
        for offset in range(0, len(pcm), chunk_bytes):
            b64 = base64.b64encode(pcm[offset:offset + chunk_bytes]).decode()
            await send_event(stream.input_stream, {
                "event": {"audioInput": {"promptName": pn, "contentName": ac, "content": b64}}
            })
            await asyncio.sleep(chunk_ms / 1000)

        # Silence to trigger VAD
        silence = b"\x00\x00" * int(16000 * 2)
        for offset in range(0, len(silence), chunk_bytes):
            b64 = base64.b64encode(silence[offset:offset + chunk_bytes]).decode()
            await send_event(stream.input_stream, {
                "event": {"audioInput": {"promptName": pn, "contentName": ac, "content": b64}}
            })
            await asyncio.sleep(chunk_ms / 1000)

        # Wait for response
        try:
            await asyncio.wait_for(out_task, timeout=30)
        except asyncio.TimeoutError:
            pass

        # Cleanup
        try:
            await send_event(stream.input_stream, {"event": {"contentEnd": {"promptName": pn, "contentName": ac}}})
            await send_event(stream.input_stream, {"event": {"promptEnd": {"promptName": pn}}})
            await send_event(stream.input_stream, {"event": {"sessionEnd": {}}})
            await stream.input_stream.close()
        except Exception:
            pass

        latency = (time.time() - t0) * 1000
        user_transcript = " ".join(texts["USER"])
        assistant_response = " ".join(texts["ASSISTANT"])

        result["status"] = "ok"
        result["latency_ms"] = latency
        result["user_transcript"] = user_transcript[:300]
        result["assistant_response"] = assistant_response[:500]
        result["audio_chunks"] = audio_chunks
        result["event_count"] = event_count

    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)[:300]
        result["latency_ms"] = (time.time() - t0) * 1000

    return result


def evaluate_comprehension(task_id: str, user_transcript: str, assistant_response: str) -> dict:
    """Check if the model understood the code-switching intent."""
    exp = TASK_EXPECTATIONS.get(task_id, {})
    key_term = exp.get("key_term", "").lower()
    combined = (user_transcript + " " + assistant_response).lower()

    understood_key = key_term in combined if key_term else False

    return {
        "key_term_found": understood_key,
        "expected_key": exp.get("key_term", ""),
        "language": exp.get("lang", ""),
        "intent": exp.get("intent", ""),
    }


async def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Specific model to test (default: all)")
    parser.add_argument("--tasks", nargs="*", default=None, help="Specific task IDs (default: all csw)")
    args = parser.parse_args()

    models = [args.model] if args.model else MODELS
    task_dirs = sorted(CSW_TASKS_DIR.glob("csw_*"))
    if args.tasks:
        task_dirs = [d for d in task_dirs if d.name in args.tasks]

    config = Config(
        endpoint_uri=f"https://bedrock-runtime.{REGION}.amazonaws.com",
        region=REGION,
        aws_credentials_identity_resolver=EnvironmentCredentialsResolver(),
    )

    all_results = []

    for model_id in models:
        print(f"\n{'='*70}")
        print(f"  Model: {model_id}")
        print(f"{'='*70}")

        client = BedrockRuntimeClient(config=config)

        for task_dir in task_dirs:
            task_id = task_dir.name
            audio_path = task_dir / "input.wav"
            if not audio_path.exists():
                print(f"  SKIP {task_id} — no audio file")
                continue

            exp = TASK_EXPECTATIONS.get(task_id, {})
            print(f"\n  [{task_id}] {exp.get('lang', '?')} — {exp.get('intent', '?')}")
            print(f"  Audio: {audio_path.stat().st_size / 1024:.0f}KB", flush=True)

            r = await run_task(client, model_id, task_id, audio_path)
            all_results.append(r)

            if r["status"] == "ok":
                eval_r = evaluate_comprehension(task_id, r.get("user_transcript", ""), r.get("assistant_response", ""))
                r["eval"] = eval_r
                icon = "✓" if eval_r["key_term_found"] else "✗"
                print(f"  {icon} Key term '{eval_r['expected_key']}': {'found' if eval_r['key_term_found'] else 'NOT found'}")
                if r.get("user_transcript"):
                    print(f"    Heard: {r['user_transcript'][:120]}")
                if r.get("assistant_response"):
                    print(f"    Reply: {r['assistant_response'][:150]}")
                print(f"    {r['latency_ms']:.0f}ms  audio_out={r['audio_chunks']}")
            else:
                print(f"  ERROR: {r.get('error', '')[:150]}")

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for model_id in models:
        model_results = [r for r in all_results if r["model"] == model_id and r["status"] == "ok"]
        understood = sum(1 for r in model_results if r.get("eval", {}).get("key_term_found"))
        total = len(model_results)
        print(f"\n  {model_id}")
        print(f"  Comprehension: {understood}/{total}")
        for r in model_results:
            ev = r.get("eval", {})
            icon = "✓" if ev.get("key_term_found") else "✗"
            print(f"    {icon} {r['task_id']:8s} ({ev.get('language', ''):20s}) key='{ev.get('expected_key', '')}'")

    # Save results
    out_path = ROOT / "logs" / "nova_sonic_csw_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
