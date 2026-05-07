#!/usr/bin/env python3
"""
Probe Amazon Nova Sonic via the experimental aws-sdk-python (Python 3.12+).
Based on: https://docs.aws.amazon.com/nova/latest/userguide/s2s-example.html
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
import uuid

from dotenv import load_dotenv
load_dotenv()

from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient
from aws_sdk_bedrock_runtime.config import Config
from aws_sdk_bedrock_runtime.models import (
    InvokeModelWithBidirectionalStreamOperationInput,
    InvokeModelWithBidirectionalStreamInputChunk,
    BidirectionalInputPayloadPart,
)

REGION = os.getenv("AWS_REGION", "us-east-1")
MODELS = [
    "amazon.nova-2-sonic-v1:0",
    "amazon.nova-sonic-v1:0",
]


async def send_event(input_stream, payload: dict):
    event = InvokeModelWithBidirectionalStreamInputChunk(
        value=BidirectionalInputPayloadPart(
            bytes_=json.dumps(payload).encode("utf-8")
        )
    )
    await input_stream.send(event)


async def probe_model(model_id: str) -> dict:
    result = {"model": model_id, "status": "unknown"}
    t0 = time.time()

    try:
        config = Config(
            endpoint_uri=f"https://bedrock-runtime.{REGION}.amazonaws.com",
            region=REGION,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        )
        client = BedrockRuntimeClient(config=config)

        stream = await client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=model_id)
        )

        prompt_name = str(uuid.uuid4())
        content_name = str(uuid.uuid4())

        # 1. Session start
        await send_event(stream.input_stream, {
            "event": {
                "sessionStart": {
                    "inferenceConfiguration": {
                        "maxTokens": 1024,
                        "topP": 0.9,
                        "temperature": 0.7,
                    }
                }
            }
        })

        # 2. Prompt start
        await send_event(stream.input_stream, {
            "event": {
                "promptStart": {
                    "promptName": prompt_name,
                    "textOutputConfiguration": {
                        "mediaType": "text/plain",
                    },
                    "audioOutputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": 24000,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "voiceId": "matthew",
                        "encoding": "base64",
                        "audioType": "SPEECH",
                    },
                }
            }
        })

        # 3. Content start — system prompt
        sys_content = str(uuid.uuid4())
        await send_event(stream.input_stream, {
            "event": {
                "contentStart": {
                    "promptName": prompt_name,
                    "contentName": sys_content,
                    "type": "TEXT",
                    "interactive": True,
                    "role": "SYSTEM",
                    "textInputConfiguration": {
                        "mediaType": "text/plain",
                    },
                }
            }
        })

        # 4. Text input — system instruction
        await send_event(stream.input_stream, {
            "event": {
                "textInput": {
                    "promptName": prompt_name,
                    "contentName": sys_content,
                    "content": "You are a friendly assistant. Keep responses very short.",
                }
            }
        })

        # 5. Content end — system
        await send_event(stream.input_stream, {
            "event": {
                "contentEnd": {
                    "promptName": prompt_name,
                    "contentName": sys_content,
                }
            }
        })

        # 6. Content start — user text
        user_content = str(uuid.uuid4())
        await send_event(stream.input_stream, {
            "event": {
                "contentStart": {
                    "promptName": prompt_name,
                    "contentName": user_content,
                    "type": "TEXT",
                    "interactive": True,
                    "role": "USER",
                    "textInputConfiguration": {
                        "mediaType": "text/plain",
                    },
                }
            }
        })

        # 7. Text input — user message
        await send_event(stream.input_stream, {
            "event": {
                "textInput": {
                    "promptName": prompt_name,
                    "contentName": user_content,
                    "content": "Say hello briefly.",
                }
            }
        })

        # 8. Content end — user
        await send_event(stream.input_stream, {
            "event": {
                "contentEnd": {
                    "promptName": prompt_name,
                    "contentName": user_content,
                }
            }
        })

        # Start processing responses (run concurrently with prompt end)
        text_parts = []
        got_audio = False
        event_count = 0

        async def process_output():
            nonlocal text_parts, got_audio, event_count
            try:
                output, output_stream = await stream.await_output()
                async for chunk in output_stream:
                    event_count += 1
                    if chunk.value and chunk.value.bytes_:
                        try:
                            data = json.loads(chunk.value.bytes_.decode("utf-8"))
                            ev = data.get("event", {})
                            if "textOutput" in ev:
                                txt = ev["textOutput"].get("content", "")
                                role = ev["textOutput"].get("role", "")
                                if txt:
                                    text_parts.append(f"[{role}] {txt}")
                            if "audioOutput" in ev:
                                got_audio = True
                            if "completionEnd" in ev:
                                return
                        except json.JSONDecodeError:
                            pass
                    if event_count > 300:
                        return
            except Exception as e:
                text_parts.append(f"[output_error] {str(e)[:100]}")

        output_task = asyncio.create_task(process_output())

        # Wait for completion with timeout
        try:
            await asyncio.wait_for(output_task, timeout=30)
        except asyncio.TimeoutError:
            text_parts.append("[TIMEOUT after 30s]")

        # 9. Prompt end + session end
        try:
            await send_event(stream.input_stream, {
                "event": {"promptEnd": {"promptName": prompt_name}}
            })
            await send_event(stream.input_stream, {
                "event": {"sessionEnd": {}}
            })
            await stream.input_stream.close()
        except Exception:
            pass

        latency = (time.time() - t0) * 1000
        result["status"] = "ok"
        result["latency_ms"] = latency
        result["got_audio"] = got_audio
        result["event_count"] = event_count
        result["response_text"] = " | ".join(text_parts)[:300]

    except Exception as exc:
        latency = (time.time() - t0) * 1000
        result["latency_ms"] = latency
        result["status"] = "error"
        result["error"] = str(exc)[:300]

    return result


async def main():
    print("=" * 80)
    print(f"Amazon Nova Sonic Probe (region={REGION})")
    print("=" * 80)

    for model_id in MODELS:
        print(f"\n  Probing {model_id} ...", flush=True)
        r = await probe_model(model_id)

        if r["status"] == "ok":
            print(f"  OK  {model_id}")
            print(f"      Latency: {r['latency_ms']:.0f}ms  Audio: {r['got_audio']}  Events: {r['event_count']}")
            if r.get("response_text"):
                print(f"      Response: {r['response_text'][:200]}")
        else:
            print(f"  {r['status'].upper()}  {model_id}  ({r.get('latency_ms', 0):.0f}ms)")
            print(f"      {r.get('error', '')[:200]}")


if __name__ == "__main__":
    asyncio.run(main())
