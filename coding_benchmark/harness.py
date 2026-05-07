"""
coding_benchmark/harness.py
────────────────────────────
Evaluation harness for the coding voice benchmark.
Supports both core (native audio) and cascaded (ASR+LLM+TTS) agent pipelines,
using the same Gemini Live API approach as shopping_benchmark/harness.py.

Usage (from the repo root):
    python -m coding_benchmark.harness \\
        --dataset dataset/coding_voice_benchmark \\
        --agent-type core \\
        --model gemini-2.5-flash-native-audio-preview-09-2025
"""
from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import contextlib
import inspect
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import uuid
import wave
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import httpx
    import websockets
    from dotenv import load_dotenv
    from google import genai
    from google.genai import live as genai_live
    from google.genai import types
except ImportError as exc:
    print(f"[harness] Missing dependency: {exc}. Run `pip install httpx websockets python-dotenv google-genai`.")
    sys.exit(1)

from coding_benchmark.dataset import CodingBenchmarkDataset, CodingBenchmarkTask

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = ROOT / "logs" / "coding_voice_benchmark"
CODING_BACKEND_URL = os.getenv("CODING_API_BASE", "http://127.0.0.1:8002/api")
WORKSPACE_ROOT = os.getenv("CODING_WORKSPACE_ROOT", str(ROOT / "coding_env" / "workspace"))

INPUT_RATE_HZ = 16_000
OUTPUT_RATE_HZ = 24_000
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1

CORE_MODELS = [
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-2.5-flash-native-audio-latest",
    "gemini-3.1-flash-live-preview",
]

CASCADED_MODELS = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
]

OPENAI_CORE_MODELS = [
    "gpt-4o-realtime-preview",
    "gpt-realtime-1.5",
    "gpt-realtime",
]

OPENAI_CASCADED_MODELS = [
    "gpt-5.4-mini",
    "gpt-5-mini",
]

TRANSCRIBE_CASCADED_MODELS = [
    "gpt-5.4-mini",
    "gpt-5-mini",
]

GOOGLE_SPEECH_CASCADED_MODELS = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
]

OPENAI_AUDIO_MODELS = [
    "gpt-audio-1.5",
]

# AWS Bedrock speech-to-speech models (bidirectional streaming API)
# Requires: aws-sdk-bedrock-runtime (Python 3.12+), AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
AWS_CORE_MODELS = [
    "amazon.nova-2-sonic-v1:0",   # ACTIVE — primary
    "amazon.nova-sonic-v1:0",     # LEGACY
]

OPENAI_TRANSCRIBE_MODEL = os.getenv("OPENAI_ASR_MODEL", "gpt-4o-mini-transcribe")
OPENAI_TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
OPENAI_REALTIME_VOICE = os.getenv("OPENAI_REALTIME_VOICE", "marin")
OPENAI_SPEECH_VOICE = os.getenv("OPENAI_SPEECH_VOICE", "alloy")
AWS_CORE_TURN_TIMEOUT_S = float(os.getenv("AWS_CORE_TURN_TIMEOUT_S", "240"))

CODING_MCP_SCRIPT = str(ROOT / "coding_env" / "mcp_server.py")


# ── MCP client helpers ────────────────────────────────────────────────────────
# Used by the Gemini-Live core path and the OpenAI realtime core path so they
# can register and execute the 26 coding MCP tools without going through ADK.

async def _open_mcp_session():
    """Async context manager that yields an initialized mcp.ClientSession
    backed by a freshly spawned coding_env/mcp_server.py stdio subprocess."""
    from contextlib import asynccontextmanager
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    @asynccontextmanager
    async def _ctx():
        params = StdioServerParameters(
            command=sys.executable,
            args=[CODING_MCP_SCRIPT],
            env=os.environ.copy(),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session
    return _ctx()


def _strip_jsonschema_titles(schema: dict | None) -> dict | None:
    """Recursively drop `title` keys (Gemini's tool schema validator rejects
    them) and unwrap MCP-style top-level wrappers."""
    if not isinstance(schema, dict):
        return schema
    out = {k: v for k, v in schema.items() if k != "title"}
    if "properties" in out and isinstance(out["properties"], dict):
        out["properties"] = {
            k: _strip_jsonschema_titles(v) for k, v in out["properties"].items()
        }
    return out


def _mcp_tools_to_openai(tools: list) -> list[dict]:
    """Convert MCP Tool list to OpenAI realtime tool definitions."""
    out = []
    for t in tools:
        params = _strip_jsonschema_titles(t.inputSchema or {"type": "object", "properties": {}})
        out.append({
            "type": "function",
            "name": t.name,
            "description": (t.description or "").strip().split("\n\n")[0][:1000],
            "parameters": params,
        })
    return out


def _mcp_tools_to_gemini(tools: list):
    """Convert MCP Tool list to Gemini Live tool declarations."""
    decls = []
    for t in tools:
        params = _strip_jsonschema_titles(t.inputSchema or {"type": "object", "properties": {}})
        decls.append(types.FunctionDeclaration(
            name=t.name,
            description=(t.description or "").strip().split("\n\n")[0][:1000],
            parameters_json_schema=params,
        ))
    return [types.Tool(function_declarations=decls)]


def _mcp_call_to_text(result) -> str:
    """Render an MCP CallToolResult content list as a plain-string response."""
    parts = []
    for item in (getattr(result, "content", None) or []):
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(str(item))
    return "\n".join(parts) if parts else ""


# ── Utilities ─────────────────────────────────────────────────────────────────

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


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def rounded(v: float | None) -> float | None:
    return round(float(v), 3) if v is not None else None


_TRANSIENT_PATTERNS = (
    "503",
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "DEADLINE_EXCEEDED",
    "internal error",
    "high demand",
    "currently unavailable",
    "ServerError",
    "rate limit",
    "429",
)


def is_transient_error(message: str | None) -> bool:
    if not message:
        return False
    text = str(message)
    return any(p.lower() in text.lower() for p in _TRANSIENT_PATTERNS)


async def with_retry(coro_factory, *, attempts: int = 4, base_delay: float = 2.0,
                     label: str = "call"):
    """Run an async callable, retrying on transient backend errors.

    coro_factory: a no-arg callable that returns a fresh awaitable on each attempt.
    Returns (result, error_str). On non-transient failure, raises immediately.
    """
    last_err: str | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await coro_factory(), None
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            last_err = msg
            if not is_transient_error(msg) or attempt == attempts:
                return None, msg
            delay = base_delay * (2 ** (attempt - 1))
            print(f"[harness] transient error in {label} (attempt {attempt}/{attempts}): {msg[:120]} — retrying in {delay:.1f}s")
            await asyncio.sleep(delay)
    return None, last_err


def load_wav_mono_16k(path: Path) -> bytes:
    """Read WAV, resample to 16 kHz mono PCM16."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frame_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if n_channels > 1:
        raw = audioop.tomono(raw, sample_width, 0.5, 0.5)
    if frame_rate != INPUT_RATE_HZ:
        raw, _ = audioop.ratecv(raw, sample_width, 1, frame_rate, INPUT_RATE_HZ, None)
    if sample_width != 2:
        raw = audioop.lin2lin(raw, sample_width, 2)
    return raw


def pcm_to_wav(pcm: bytes, rate: int = OUTPUT_RATE_HZ) -> bytes:
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return buf.getvalue()


# ── Workspace setup / teardown ────────────────────────────────────────────────

async def apply_workspace_setup(task: CodingBenchmarkTask, workspace: str) -> None:
    """Apply task.setup instructions to the workspace before running the agent."""
    setup = task.setup
    ws = Path(workspace)

    # Pre-create files
    for file_spec in setup.get("create_files", []):
        path = ws / file_spec["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(file_spec.get("content", ""), encoding="utf-8")

    # Pre-run commands
    for cmd in setup.get("run_commands", []):
        try:
            subprocess.run(cmd, shell=True, cwd=str(ws), timeout=30,
                          capture_output=True, text=True)
        except Exception as exc:
            print(f"[harness] Setup command failed: {cmd!r}: {exc}")

    # Init git repo if needed
    if setup.get("init_git", False):
        subprocess.run("git init", shell=True, cwd=str(ws), capture_output=True)
        subprocess.run("git config user.email test@bench.local", shell=True, cwd=str(ws), capture_output=True)
        subprocess.run("git config user.name TestBench", shell=True, cwd=str(ws), capture_output=True)

    # Set environment variables
    for key, value in setup.get("env", {}).items():
        os.environ[key] = str(value)


def task_instructions(base_instructions: str, task: CodingBenchmarkTask) -> str:
    """Attach non-spoken benchmark context, matching the shopping harness."""
    extra_parts: list[str] = []
    agent_context = (task.setup or {}).get("agent_context")
    if agent_context:
        extra_parts.append(str(agent_context).strip())
    conversation_history = (task.setup or {}).get("conversation_history") or []
    if conversation_history:
        rendered = []
        for item in conversation_history:
            role = str(item.get("role") or "user").strip()
            text = str(item.get("text") or "").strip()
            if text:
                rendered.append(f"{role}: {text}")
        if rendered:
            extra_parts.append("Prior conversation context:\n" + "\n".join(rendered))
    if not extra_parts:
        return base_instructions
    return base_instructions + "\n\nBenchmark task context:\n" + "\n\n".join(extra_parts)


async def reset_workspace(workspace: str, keep_git: bool = False) -> None:
    """Remove all files from the workspace (between tasks)."""
    ws = Path(workspace)
    for entry in ws.iterdir():
        if keep_git and entry.name == ".git":
            continue
        if entry.is_file() or entry.is_symlink():
            entry.unlink()
        elif entry.is_dir():
            shutil.rmtree(str(entry))
    ws.mkdir(parents=True, exist_ok=True)


# ── Core agent runner (Gemini Live API + MCP) ────────────────────────────────

async def run_core_agent(
    task: CodingBenchmarkTask,
    model: str,
    system_instructions: str,
    workspace: str,
    log_dir: Path,
) -> dict[str, Any]:
    """Run a coding task against a Gemini Live-API model with MCP coding tools.

    Replaces the prior ADK Runner path which routed through generateContent
    and 404'd on Live-only models like gemini-3.1-flash-live-preview and the
    native-audio variants.
    """
    patch_websockets_for_genai()
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    events_path = log_dir / "events.jsonl"
    tool_calls: list[str] = []
    tool_events: list[dict] = []
    text_chunks: list[str] = []
    output_audio_chunks: list[bytes] = []
    error: str | None = None
    latency_first_output: float | None = None
    t_start = time.monotonic()

    mcp_ctx = await _open_mcp_session()
    try:
        async with mcp_ctx as mcp_session:
            tools_result = await mcp_session.list_tools()
            gemini_tools = _mcp_tools_to_gemini(tools_result.tools)
            response_modality = "AUDIO" if ("native-audio" in model or "live" in model) else "TEXT"
            config = types.LiveConnectConfig(
                response_modalities=[response_modality],
                input_audio_transcription=types.AudioTranscriptionConfig(),
                output_audio_transcription=types.AudioTranscriptionConfig() if response_modality == "AUDIO" else None,
                system_instruction=system_instructions,
                tools=gemini_tools,
            )

            async with client.aio.live.connect(model=model, config=config) as session:
                for turn in task.turns:
                    if turn.audio_path.exists():
                        pcm = load_wav_mono_16k(turn.audio_path)
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={INPUT_RATE_HZ}")
                        )
                        await session.send_realtime_input(audio_stream_end=True)
                    else:
                        # Fallback: feed text directly when audio isn't available.
                        text_in = (turn.spoken_prompt or turn.prompt or "").strip()
                        if not text_in:
                            error = f"No audio AND no text prompt for {turn.audio_path}"
                            break
                        await session.send_client_content(
                            turns=[types.Content(role="user", parts=[types.Part(text=text_in)])],
                            turn_complete=True,
                        )

                    response_iter = session.receive()
                    step = 0
                    while True:
                        try:
                            response = await asyncio.wait_for(anext(response_iter), timeout=60)
                        except (StopAsyncIteration, asyncio.TimeoutError):
                            break
                        append_jsonl(events_path, {
                            "timestamp": time.time(), "turn_id": turn.turn_id,
                            "payload": response.model_dump(mode="json", exclude_none=False),
                        })
                        if latency_first_output is None:
                            latency_first_output = time.monotonic() - t_start

                        # Tool calls
                        pending = []
                        if response.tool_call and response.tool_call.function_calls:
                            for fc in response.tool_call.function_calls:
                                args = dict(fc.args or {})
                                tool_calls.append(fc.name)
                                ev = {"name": fc.name, "args": args, "id": getattr(fc, "id", None), "timestamp": time.time()}
                                tool_events.append(ev)
                                pending.append((fc, args, ev))

                        if pending:
                            responses = []
                            for fc, args, ev in pending:
                                try:
                                    res = await mcp_session.call_tool(fc.name, args)
                                    out = _mcp_call_to_text(res)[:8000]
                                    ev["response"] = out[:500]
                                    responses.append(types.FunctionResponse(
                                        id=fc.id, name=fc.name, response={"output": out},
                                    ))
                                except Exception as tool_exc:
                                    err = repr(tool_exc)
                                    ev["error"] = err
                                    responses.append(types.FunctionResponse(
                                        id=fc.id, name=fc.name, response={"error": err},
                                    ))
                            await session.send_tool_response(function_responses=responses)
                            step += 1
                            if step > 24:
                                break
                            continue

                        sc = response.server_content
                        if not sc:
                            continue
                        # Capture transcripts and audio
                        if sc.input_transcription and sc.input_transcription.text:
                            pass  # logged already in events
                        if sc.output_transcription and sc.output_transcription.text:
                            text_chunks.append(sc.output_transcription.text)
                        if sc.model_turn:
                            for part in (sc.model_turn.parts or []):
                                if getattr(part, "text", None):
                                    text_chunks.append(part.text)
                                if getattr(part, "inline_data", None) and getattr(part.inline_data, "data", None):
                                    output_audio_chunks.append(part.inline_data.data)
                        if sc.turn_complete:
                            break
    except Exception as exc:
        error = _format_exception(exc)

    total_duration = time.monotonic() - t_start
    final_text = "".join(text_chunks).strip()

    if output_audio_chunks:
        out_wav = log_dir / "output_audio.wav"
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(OUTPUT_RATE_HZ)
            wf.writeframes(b"".join(output_audio_chunks))

    return {
        "final_text": final_text,
        "tool_calls": tool_calls,
        "tool_events": tool_events,
        "error": error,
        "latency_first_output_s": rounded(latency_first_output),
        "total_duration_s": rounded(total_duration),
    }


# ── Cascaded agent runner ─────────────────────────────────────────────────────

async def run_cascaded_agent(
    task: CodingBenchmarkTask,
    model: str,
    system_instructions: str,
    workspace: str,
    log_dir: Path,
) -> dict[str, Any]:
    """
    Cascaded: ASR → text LLM (with MCP coding tools) → TTS.
    Runs a full ADK runner in a subprocess-style async loop.
    """
    from google.adk.runners import Runner
    from google.adk.sessions.in_memory_session_service import InMemorySessionService
    from coding_agent.main import build_cascaded_coding_agent

    session_service = InMemorySessionService()
    agent = build_cascaded_coding_agent(model=model, instructions=system_instructions)
    runner = Runner(
        app_name=f"CodingBench_{model}",
        agent=agent,
        session_service=session_service,
        auto_create_session=True,
    )

    user_id = "benchmark"
    session_id = str(uuid.uuid4())
    text_chunks: list[str] = []
    tool_calls: list[str] = []
    tool_events: list[dict] = []
    error: str | None = None
    latency_first_output: float | None = None
    t_start = time.monotonic()

    from voice_agent.asr import GoogleCloudASR
    asr = GoogleCloudASR()

    max_retries = int(os.getenv("CODING_AGENT_MAX_RETRIES", "4"))
    base_delay = float(os.getenv("CODING_AGENT_RETRY_BASE_DELAY", "2.0"))

    async def _drain_turn(message) -> str | None:
        """Run one ADK turn, capturing events. Returns error string or None."""
        nonlocal latency_first_output
        local_error: str | None = None
        async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
            if latency_first_output is None:
                latency_first_output = time.monotonic() - t_start
            if event.error_message:
                local_error = event.error_message
                break
            if not event.content or not event.content.parts:
                continue
            for part in event.content.parts:
                if getattr(part, "text", None) and not event.partial:
                    text_chunks.append(part.text.strip())
                if getattr(part, "function_call", None):
                    fc = part.function_call
                    tool_calls.append(fc.name)
                    tool_events.append({"name": fc.name, "args": dict(fc.args or {}), "timestamp": time.time()})
                if getattr(part, "function_response", None):
                    fr = part.function_response
                    tool_events.append({"name": fr.name, "response": str(fr.response or "")[:500], "timestamp": time.time()})
        return local_error

    try:
        for turn in task.turns:
            if turn.audio_path.exists():
                audio_bytes = turn.audio_path.read_bytes()
                transcript = await asr.recognize(audio_bytes)
            else:
                # Fallback: use spoken_prompt or prompt directly when no audio.
                transcript = (turn.spoken_prompt or turn.prompt or "").strip()
                if not transcript:
                    error = f"No audio AND no text prompt for {turn.audio_path}"
                    break

            message = types.Content(
                parts=[types.Part.from_text(text=f"[ASR]: {transcript}")],
                role="user",
            )

            # Retry whole turn on transient backend errors (503/UNAVAILABLE/etc.).
            turn_error: str | None = None
            for attempt in range(1, max_retries + 1):
                try:
                    turn_error = await _drain_turn(message)
                except Exception as exc:  # noqa: BLE001
                    turn_error = str(exc)
                if turn_error and is_transient_error(turn_error) and attempt < max_retries:
                    delay = base_delay * (2 ** (attempt - 1))
                    print(f"[harness] transient error on task {task.task_id} attempt {attempt}/{max_retries}: {turn_error[:160]} — retrying in {delay:.1f}s", flush=True)
                    await asyncio.sleep(delay)
                    # Reset partial state and workspace so retry replays cleanly.
                    text_chunks.clear()
                    tool_calls.clear()
                    tool_events.clear()
                    session_id = str(uuid.uuid4())
                    try:
                        await reset_workspace(workspace)
                        await apply_workspace_setup(task, workspace)
                    except Exception as reset_exc:  # noqa: BLE001
                        print(f"[harness] workspace reset failed mid-retry: {reset_exc}", flush=True)
                    continue
                break
            if turn_error:
                error = turn_error
                break
    except Exception as exc:
        error = str(exc)

    total_duration = time.monotonic() - t_start
    tts_pattern = re.compile(r"\n?\[TTS Synthesized:[^\]]+\]")
    final_text = tts_pattern.sub("", "\n".join(text_chunks)).strip()

    return {
        "final_text": final_text,
        "tool_calls": tool_calls,
        "tool_events": tool_events,
        "error": error,
        "latency_first_output_s": rounded(latency_first_output),
        "total_duration_s": rounded(total_duration),
    }


# ── OpenAI helpers ──────────────────────────────────────────────────────────

def openai_headers() -> dict[str, str]:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return {"Authorization": f"Bearer {api_key}"}


def openai_realtime_headers() -> dict[str, str]:
    return {**openai_headers(), "OpenAI-Beta": "realtime=v1"}


def openai_ws_kwargs() -> dict:
    params = inspect.signature(websockets.connect).parameters
    headers = openai_realtime_headers()
    if "additional_headers" in params:
        return {"additional_headers": headers, "max_size": None}
    return {"extra_headers": headers, "max_size": None}


def _extract_openai_message_text(output_items: list[dict]) -> list[str]:
    texts: list[str] = []
    for item in output_items:
        if item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            ctype = content.get("type")
            if ctype in {"output_text", "text"} and content.get("text"):
                texts.append(str(content["text"]))
            elif ctype == "output_audio" and content.get("transcript"):
                texts.append(str(content["transcript"]))
    return texts


def _extract_openai_function_calls(output_items: list[dict]) -> list[dict]:
    return [item for item in output_items if item.get("type") == "function_call"]


def _responses_tools_to_chat_tools(tools: list[dict]) -> list[dict]:
    chat_tools = []
    for tool in tools:
        if tool.get("type") != "function":
            continue
        chat_tools.append({
            "type": "function",
            "function": {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            },
        })
    return chat_tools


async def _openai_transcribe_audio(audio_bytes: bytes, events_path: Path) -> str:
    append_jsonl(events_path, {
        "timestamp": time.time(),
        "stage": "openai_asr_request",
        "model": OPENAI_TRANSCRIBE_MODEL,
    })
    async with httpx.AsyncClient(timeout=90.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers=openai_headers(),
            data={"model": OPENAI_TRANSCRIBE_MODEL, "response_format": "text"},
            files={"file": ("input.wav", audio_bytes, "audio/wav")},
        )
        response.raise_for_status()
        text = response.text.strip()
    append_jsonl(events_path, {
        "timestamp": time.time(),
        "stage": "openai_asr_response",
        "model": OPENAI_TRANSCRIBE_MODEL,
        "text": text,
    })
    return text


async def _openai_responses_call(
    model: str,
    input_items: list[dict],
    system_instructions: str,
    tools: list[dict],
    events_path: Path,
) -> dict:
    payload = {
        "model": model,
        "instructions": system_instructions,
        "tools": tools,
        "input": input_items,
    }
    append_jsonl(events_path, {
        "timestamp": time.time(),
        "stage": "openai_responses_request",
        "model": model,
        "input_count": len(input_items),
    })
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/responses",
            headers={**openai_headers(), "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
    append_jsonl(events_path, {
        "timestamp": time.time(),
        "stage": "openai_responses_response",
        "model": model,
        "payload": data,
    })
    return data


async def run_openai_responses_agent(
    task: CodingBenchmarkTask,
    model: str,
    system_instructions: str,
    workspace: str,
    log_dir: Path,
    *,
    asr_provider: str,
) -> dict[str, Any]:
    """Run a cascaded coding task through OpenAI Responses + MCP tools."""
    del workspace
    tool_calls: list[str] = []
    tool_events: list[dict] = []
    text_chunks: list[str] = []
    error: str | None = None
    latency_first_output: float | None = None
    t_start = time.monotonic()
    events_path = log_dir / "events.jsonl"

    mcp_ctx = await _open_mcp_session()
    try:
        async with mcp_ctx as mcp_session:
            tools_result = await mcp_session.list_tools()
            openai_tools = _mcp_tools_to_openai(tools_result.tools)
            input_items: list[dict] = []
            for turn in task.turns:
                if turn.audio_path.exists():
                    audio_bytes = turn.audio_path.read_bytes()
                    if asr_provider == "direct_audio":
                        input_items.append({
                            "role": "user",
                            "content": [{
                                "type": "input_audio",
                                "input_audio": {
                                    "data": base64.b64encode(audio_bytes).decode("ascii"),
                                    "format": "wav",
                                },
                            }],
                        })
                    else:
                        transcript = await _openai_transcribe_audio(audio_bytes, events_path)
                        input_items.append({"role": "user", "content": [{"type": "input_text", "text": transcript}]})
                else:
                    text_in = (turn.spoken_prompt or turn.prompt or "").strip()
                    if not text_in:
                        error = f"No audio AND no text prompt for {turn.audio_path}"
                        break
                    input_items.append({"role": "user", "content": [{"type": "input_text", "text": text_in}]})

                for step in range(24):
                    response_json = await _openai_responses_call(model, input_items, system_instructions, openai_tools, events_path)
                    if latency_first_output is None:
                        latency_first_output = time.monotonic() - t_start
                    output_items = response_json.get("output") or []
                    input_items.extend(output_items)

                    for text in _extract_openai_message_text(output_items):
                        if text:
                            text_chunks.append(text.strip())

                    function_calls = _extract_openai_function_calls(output_items)
                    if not function_calls:
                        break

                    function_output_items: list[dict] = []
                    for fc in function_calls:
                        tool_name = fc.get("name", "unknown")
                        args_text = fc.get("arguments") or "{}"
                        try:
                            args = json.loads(args_text) if isinstance(args_text, str) else (args_text or {})
                        except json.JSONDecodeError:
                            args = {}
                        tool_calls.append(tool_name)
                        ev = {"name": tool_name, "args": args, "timestamp": time.time()}
                        try:
                            res = await mcp_session.call_tool(tool_name, args)
                            output_text = _mcp_call_to_text(res)[:8000]
                            ev["response"] = output_text[:500]
                        except Exception as tool_exc:
                            output_text = f"status=error tool_error={tool_exc!r}"
                            ev["error"] = repr(tool_exc)
                        tool_events.append(ev)
                        function_output_items.append({
                            "type": "function_call_output",
                            "call_id": fc.get("call_id", ""),
                            "output": output_text,
                        })
                    input_items.extend(function_output_items)
                else:
                    text_chunks.append("OpenAI Responses tool loop reached the step cap after tool execution.")
                    break
                if error:
                    break
    except Exception as exc:
        error = _format_exception(exc)

    return {
        "final_text": "\n".join(text_chunks).strip(),
        "tool_calls": tool_calls,
        "tool_events": tool_events,
        "error": error,
        "latency_first_output_s": rounded(latency_first_output),
        "total_duration_s": rounded(time.monotonic() - t_start),
    }


async def run_openai_audio_chat_agent(
    task: CodingBenchmarkTask,
    model: str,
    system_instructions: str,
    workspace: str,
    log_dir: Path,
) -> dict[str, Any]:
    """Run an audio-capable OpenAI Chat Completions model with MCP tools."""
    del workspace
    tool_calls: list[str] = []
    tool_events: list[dict] = []
    text_chunks: list[str] = []
    error: str | None = None
    latency_first_output: float | None = None
    t_start = time.monotonic()
    events_path = log_dir / "events.jsonl"

    mcp_ctx = await _open_mcp_session()
    try:
        async with mcp_ctx as mcp_session:
            tools_result = await mcp_session.list_tools()
            openai_tools = _responses_tools_to_chat_tools(_mcp_tools_to_openai(tools_result.tools))
            messages: list[dict] = [{"role": "system", "content": system_instructions}]

            for turn in task.turns:
                if turn.audio_path.exists():
                    audio_bytes = turn.audio_path.read_bytes()
                    messages.append({
                        "role": "user",
                        "content": [{
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(audio_bytes).decode("ascii"),
                                "format": "wav",
                            },
                        }],
                    })
                else:
                    text_in = (turn.spoken_prompt or turn.prompt or "").strip()
                    if not text_in:
                        error = f"No audio AND no text prompt for {turn.audio_path}"
                        break
                    messages.append({"role": "user", "content": text_in})

                for step in range(24):
                    payload = {
                        "model": model,
                        "modalities": ["text", "audio"],
                        "audio": {"voice": "alloy", "format": "wav"},
                        "messages": messages,
                        "tools": openai_tools,
                        "tool_choice": "auto",
                    }
                    append_jsonl(events_path, {
                        "timestamp": time.time(),
                        "stage": "openai_chat_request",
                        "model": model,
                        "message_count": len(messages),
                    })
                    response = None
                    for attempt in range(1, 4):
                        async with httpx.AsyncClient(timeout=120.0) as client:
                            response = await client.post(
                                "https://api.openai.com/v1/chat/completions",
                                headers={**openai_headers(), "Content-Type": "application/json"},
                                json=payload,
                            )
                        if response.status_code not in {429, 500, 502, 503, 504} or attempt == 3:
                            break
                        await asyncio.sleep(2 * attempt)
                    assert response is not None
                    if response.status_code >= 400:
                        append_jsonl(events_path, {
                            "timestamp": time.time(),
                            "stage": "openai_chat_error",
                            "model": model,
                            "status_code": response.status_code,
                            "body": response.text[:2000],
                        })
                        response.raise_for_status()
                    data = response.json()
                    append_jsonl(events_path, {
                        "timestamp": time.time(),
                        "stage": "openai_chat_response",
                        "model": model,
                        "payload": data,
                    })
                    if latency_first_output is None:
                        latency_first_output = time.monotonic() - t_start
                    message = (data.get("choices") or [{}])[0].get("message") or {}
                    if message.get("content"):
                        text_chunks.append(str(message["content"]).strip())
                    audio = message.get("audio") or {}
                    if audio.get("transcript"):
                        text_chunks.append(str(audio["transcript"]).strip())

                    calls = message.get("tool_calls") or []
                    if calls:
                        stored_message = dict(message)
                        stored_message.pop("audio", None)
                        messages.append(stored_message)
                    else:
                        messages.append({
                            "role": "assistant",
                            "content": str(message.get("content") or audio.get("transcript") or ""),
                        })
                    if not calls:
                        break

                    for call in calls:
                        fn = call.get("function") or {}
                        tool_name = fn.get("name", "unknown")
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        tool_calls.append(tool_name)
                        ev = {"name": tool_name, "args": args, "timestamp": time.time()}
                        try:
                            res = await mcp_session.call_tool(tool_name, args)
                            output_text = _mcp_call_to_text(res)[:8000]
                            ev["response"] = output_text[:500]
                        except Exception as tool_exc:
                            output_text = f"status=error tool_error={tool_exc!r}"
                            ev["error"] = repr(tool_exc)
                        tool_events.append(ev)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call.get("id", ""),
                            "content": output_text,
                        })
                else:
                    text_chunks.append("OpenAI audio chat tool loop reached the step cap after tool execution.")
                    break
                if error:
                    break
    except Exception as exc:
        error = _format_exception(exc)

    return {
        "final_text": "\n".join(text_chunks).strip(),
        "tool_calls": tool_calls,
        "tool_events": tool_events,
        "error": error,
        "latency_first_output_s": rounded(latency_first_output),
        "total_duration_s": rounded(time.monotonic() - t_start),
    }


# ── OpenAI Realtime core agent runner ──────────────────────────────────────

async def run_openai_core_agent(
    task: CodingBenchmarkTask,
    model: str,
    system_instructions: str,
    workspace: str,
    log_dir: Path,
) -> dict[str, Any]:
    """Run a coding task against an OpenAI realtime model via WebSocket."""
    tool_calls: list[str] = []
    tool_events: list[dict] = []
    text_chunks: list[str] = []
    transcript_chunks: list[str] = []
    output_audio_chunks: list[bytes] = []
    error: str | None = None
    latency_first_output: float | None = None
    t_start = time.monotonic()
    events_path = log_dir / "events.jsonl"

    ws_url = f"wss://api.openai.com/v1/realtime?model={model}"
    mcp_ctx = await _open_mcp_session()
    try:
        async with mcp_ctx as mcp_session:
            tools_result = await mcp_session.list_tools()
            openai_tools = _mcp_tools_to_openai(tools_result.tools)
            async with websockets.connect(ws_url, **openai_ws_kwargs()) as ws:
                # Wait for session.created
                raw = await asyncio.wait_for(ws.recv(), timeout=15)
                event = json.loads(raw)
                append_jsonl(events_path, {"timestamp": time.time(), "payload": event})
                if event.get("type") != "session.created":
                    if event.get("type") == "error":
                        detail = event.get("error", {}).get("message", str(event))
                        error = f"OpenAI realtime session error: {detail}"
                    else:
                        error = f"Expected session.created, got {event.get('type')}"
                    return {"final_text": "", "tool_calls": [], "tool_events": [],
                            "error": error, "latency_first_output_s": None, "total_duration_s": None}

                # Configure session WITH coding tools registered
                await ws.send(json.dumps({
                    "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                    "type": "session.update",
                    "session": {
                        "instructions": system_instructions,
                        "voice": OPENAI_REALTIME_VOICE,
                        "input_audio_format": "pcm16",
                        "output_audio_format": "pcm16",
                        "input_audio_transcription": {"model": OPENAI_TRANSCRIBE_MODEL},
                        "turn_detection": None,
                        "tools": openai_tools,
                        "tool_choice": "auto",
                    }
                }))
                await asyncio.wait_for(ws.recv(), timeout=10)  # session.updated

                for turn in task.turns:
                    if turn.audio_path.exists():
                        pcm = load_wav_mono_16k(turn.audio_path)
                        chunk_size = 24_000
                        for offset in range(0, len(pcm), chunk_size):
                            chunk = pcm[offset:offset + chunk_size]
                            await ws.send(json.dumps({
                                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                                "type": "input_audio_buffer.append",
                                "audio": base64.b64encode(chunk).decode("ascii"),
                            }))
                        await ws.send(json.dumps({
                            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                            "type": "input_audio_buffer.commit",
                        }))
                    else:
                        # Fallback: feed text directly when audio isn't available.
                        text_in = (turn.spoken_prompt or turn.prompt or "").strip()
                        if not text_in:
                            error = f"No audio AND no text prompt for {turn.audio_path}"
                            break
                        await ws.send(json.dumps({
                            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": text_in}],
                            },
                        }))
                    await ws.send(json.dumps({
                        "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                        "type": "response.create",
                        "response": {"modalities": ["audio", "text"]},
                    }))

                    response_counter = 0
                    while True:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=120)
                        event = json.loads(raw_msg)
                        append_jsonl(events_path, {"timestamp": time.time(), "payload": event})
                        etype = event.get("type", "")

                        if latency_first_output is None and etype.startswith("response."):
                            latency_first_output = time.monotonic() - t_start

                        if etype in ("response.audio.delta", "response.output_audio.delta"):
                            delta = event.get("delta")
                            if delta:
                                output_audio_chunks.append(base64.b64decode(delta))
                        elif etype in ("response.audio_transcript.delta", "response.output_audio_transcript.delta"):
                            delta = event.get("delta", "")
                            if delta:
                                transcript_chunks.append(delta)
                        elif etype in ("response.text.delta", "response.output_text.delta"):
                            delta = event.get("delta", "")
                            if delta:
                                text_chunks.append(delta)
                        elif etype == "response.done":
                            response_counter += 1
                            response_payload = event.get("response", {})
                            output_items = response_payload.get("output", [])
                            function_calls = [
                                item for item in output_items
                                if item.get("type") == "function_call"
                            ]
                            if not function_calls:
                                break
                            for fc in function_calls:
                                tool_name = fc.get("name", "unknown")
                                args_text = fc.get("arguments", "{}")
                                try:
                                    args = json.loads(args_text) if isinstance(args_text, str) else (args_text or {})
                                except json.JSONDecodeError:
                                    args = {}
                                tool_calls.append(tool_name)
                                ev = {"name": tool_name, "args": args, "timestamp": time.time()}
                                try:
                                    res = await mcp_session.call_tool(tool_name, args)
                                    output_text = _mcp_call_to_text(res)[:8000]
                                    ev["response"] = output_text[:500]
                                except Exception as tool_exc:
                                    output_text = f"status=error tool_error={tool_exc!r}"
                                    ev["error"] = repr(tool_exc)
                                tool_events.append(ev)
                                await ws.send(json.dumps({
                                    "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                                    "type": "conversation.item.create",
                                    "item": {
                                        "type": "function_call_output",
                                        "call_id": fc.get("call_id", ""),
                                        "output": output_text,
                                    },
                                }))
                            await ws.send(json.dumps({
                                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                                "type": "response.create",
                                "response": {"modalities": ["audio", "text"]},
                            }))
                            if response_counter > 12:
                                break
                        elif etype == "error":
                            error = event.get("error", {}).get("message", str(event))
                            break
    except Exception as exc:
        error = str(exc)

    total_duration = time.monotonic() - t_start
    combined = "".join(text_chunks) or "".join(transcript_chunks)
    final_text = combined.strip()

    if output_audio_chunks:
        out_wav = log_dir / "output_audio.wav"
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(OUTPUT_RATE_HZ)
            wf.writeframes(b"".join(output_audio_chunks))

    return {
        "final_text": final_text,
        "tool_calls": tool_calls,
        "tool_events": tool_events,
        "error": error,
        "latency_first_output_s": rounded(latency_first_output),
        "total_duration_s": rounded(total_duration),
    }


# ── AWS Nova Sonic helpers ────────────────────────────────────────────────────

def _nova_sonic_tool_specs() -> list[dict]:
    """Build Nova Sonic toolSpec definitions for the coding MCP tools.

    Note: Nova Sonic requires inputSchema.json to be a JSON *string*, not a dict.
    """
    def _spec(name: str, desc: str, schema: dict) -> dict:
        return {"toolSpec": {"name": name, "description": desc, "inputSchema": {"json": json.dumps(schema)}}}

    return [
        _spec("read_file", "Read the content of a file in the workspace.",
              {"type": "object", "properties": {"path": {"type": "string", "description": "Path to the file relative to the workspace root."}}, "required": ["path"]}),
        _spec("write_file", "Write content to a file in the workspace, creating it if needed.",
              {"type": "object", "properties": {"path": {"type": "string", "description": "Path to the file."}, "content": {"type": "string", "description": "Full content to write."}}, "required": ["path", "content"]}),
        _spec("list_directory", "List the contents of a directory in the workspace.",
              {"type": "object", "properties": {"path": {"type": "string", "description": "Path to directory. Empty for workspace root."}}}),
        _spec("create_directory", "Create a directory in the workspace.",
              {"type": "object", "properties": {"path": {"type": "string", "description": "Path to new directory."}}, "required": ["path"]}),
        _spec("delete_path", "Delete a file or directory from the workspace.",
              {"type": "object", "properties": {"path": {"type": "string", "description": "Path to delete."}}, "required": ["path"]}),
        _spec("rename_path", "Rename or move a file or directory.",
              {"type": "object", "properties": {"old_path": {"type": "string"}, "new_path": {"type": "string"}}, "required": ["old_path", "new_path"]}),
        _spec("execute_command", "Execute a shell command in the workspace sandbox.",
              {"type": "object", "properties": {"command": {"type": "string", "description": "Shell command to run."}, "cwd": {"type": "string", "description": "Working directory."}, "timeout": {"type": "integer", "description": "Max seconds (1-120)."}}, "required": ["command"]}),
        _spec("search_in_files", "Search for text across workspace files.",
              {"type": "object", "properties": {"query": {"type": "string"}, "path": {"type": "string"}, "file_pattern": {"type": "string"}}, "required": ["query"]}),
        _spec("run_code", "Execute a code file in the workspace.",
              {"type": "object", "properties": {"file_path": {"type": "string"}, "args": {"type": "string"}, "stdin": {"type": "string"}}, "required": ["file_path"]}),
        _spec("get_git_status", "Show git status (branch, staged, unstaged, untracked).",
              {"type": "object", "properties": {}, "required": []}),
        _spec("get_workspace_info", "Return workspace metadata.",
              {"type": "object", "properties": {}, "required": []}),
    ]


async def _nova_sonic_execute_tool(tool_name: str, tool_args: dict) -> str:
    """Execute a coding tool via the backend HTTP API. Returns result string."""
    api_base = CODING_BACKEND_URL
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            if tool_name == "read_file":
                resp = await client.get(f"{api_base}/file", params={"path": tool_args.get("path", "")})
                data = resp.json()
                return f"path={data.get('path','')}\nlanguage={data.get('language','')}\n---\n{data.get('content','')}"
            elif tool_name == "write_file":
                resp = await client.post(f"{api_base}/file", json={"path": tool_args.get("path", ""), "content": tool_args.get("content", "")})
                data = resp.json()
                return f"status={data.get('status','ok')} path={data.get('path','')}"
            elif tool_name == "list_directory":
                resp = await client.get(f"{api_base}/files", params={"path": tool_args.get("path", "")})
                data = resp.json()
                entries = data.get("entries", [])
                return f"count={len(entries)}\n" + "\n".join(f"  {e['type']} {e['name']}" for e in entries)
            elif tool_name == "create_directory":
                resp = await client.post(f"{api_base}/mkdir", json={"path": tool_args.get("path", "")})
                return f"status={resp.json().get('status','ok')}"
            elif tool_name == "delete_path":
                resp = await client.delete(f"{api_base}/file", params={"path": tool_args.get("path", "")})
                return f"status={resp.json().get('status','ok')}"
            elif tool_name == "rename_path":
                resp = await client.post(f"{api_base}/rename", json={"old_path": tool_args.get("old_path", ""), "new_path": tool_args.get("new_path", "")})
                return f"status={resp.json().get('status','ok')}"
            elif tool_name == "execute_command":
                resp = await client.post(f"{api_base}/terminal", json={"command": tool_args.get("command", ""), "cwd": tool_args.get("cwd", ""), "timeout": tool_args.get("timeout", 30)})
                data = resp.json()
                return f"exit_code={data.get('exit_code',-1)}\nstdout:\n{data.get('stdout','')}\nstderr:\n{data.get('stderr','')}"
            elif tool_name == "search_in_files":
                params = {"query": tool_args.get("query", "")}
                if tool_args.get("path"):
                    params["path"] = tool_args["path"]
                resp = await client.get(f"{api_base}/search", params=params)
                results = resp.json().get("results", [])
                return f"matches={len(results)}\n" + "\n".join(f"  {r['file']}:{r['line_number']}: {r['content']}" for r in results[:20])
            elif tool_name == "run_code":
                resp = await client.post(f"{api_base}/run", json={"file_path": tool_args.get("file_path", ""), "args": tool_args.get("args", ""), "stdin": tool_args.get("stdin", "")})
                data = resp.json()
                return f"exit_code={data.get('exit_code',-1)}\nstdout:\n{data.get('stdout','')}\nstderr:\n{data.get('stderr','')}"
            elif tool_name == "get_git_status":
                resp = await client.get(f"{api_base}/git/status")
                return json.dumps(resp.json(), indent=2)
            elif tool_name == "get_workspace_info":
                resp = await client.get(f"{api_base}/health")
                return json.dumps(resp.json(), indent=2)
            else:
                return f"error: unknown tool '{tool_name}'"
    except Exception as exc:
        return f"error: {str(exc)[:200]}"


# ── AWS Nova Sonic core agent runner ─────────────────────────────────────────

async def run_aws_core_agent(
    task: CodingBenchmarkTask,
    model: str,
    system_instructions: str,
    workspace: str,
    log_dir: Path,
) -> dict[str, Any]:
    """Run a coding task against an AWS Nova Sonic model via bidirectional streaming."""
    try:
        from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient as AWSBedrockClient
        from aws_sdk_bedrock_runtime.config import Config as AWSConfig
        from aws_sdk_bedrock_runtime.models import (
            InvokeModelWithBidirectionalStreamOperationInput,
            InvokeModelWithBidirectionalStreamInputChunk,
            BidirectionalInputPayloadPart,
        )
        from smithy_aws_core.identity.environment import EnvironmentCredentialsResolver
    except ImportError:
        return {
            "final_text": "", "tool_calls": [], "tool_events": [],
            "error": "aws-sdk-bedrock-runtime not installed (requires Python 3.12+)",
            "latency_first_output_s": None, "total_duration_s": None,
        }

    region = os.getenv("AWS_REGION", "us-east-1")
    tool_calls: list[str] = []
    tool_events: list[dict] = []
    texts: dict[str, list[str]] = {"USER": [], "ASSISTANT": []}
    output_audio_chunks: list[bytes] = []
    error: str | None = None
    latency_first_output: float | None = None
    t_start = time.monotonic()
    events_path = log_dir / "events.jsonl"
    aws_system_instructions = (
        "You are a coding assistant in a benign local programming benchmark. "
        "Use the available workspace tools to inspect files, make small source-code edits, "
        "and run tests requested by the user. Do not access secrets, accounts, networks, "
        "or anything outside the provided local workspace."
    )

    def mk(payload: dict) -> InvokeModelWithBidirectionalStreamInputChunk:
        return InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(bytes_=json.dumps(payload).encode("utf-8"))
        )

    try:
        config = AWSConfig(
            endpoint_uri=f"https://bedrock-runtime.{region}.amazonaws.com",
            region=region,
            aws_credentials_identity_resolver=EnvironmentCredentialsResolver(),
        )
        client = AWSBedrockClient(config=config)

        stream = await client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=model)
        )

        pn = str(uuid.uuid4())
        sys_cn = str(uuid.uuid4())

        # ── Response reader (runs concurrently) ──────────────────────────
        pending_tool: dict = {}  # accumulates toolUse event data

        async def read_output():
            nonlocal latency_first_output, error
            event_count = 0
            got_tool_call = False
            got_tool_result_sent = False
            got_assistant_audio_after_tool = False
            assistant_content_ends_after_tool = 0
            try:
                output, ostream = await stream.await_output()
                async for chunk in ostream:
                    event_count += 1
                    if chunk.value and chunk.value.bytes_:
                        data = json.loads(chunk.value.bytes_.decode("utf-8"))
                        append_jsonl(events_path, {"ts": time.time(), "data": data})
                        ev = data.get("event", {})

                        if latency_first_output is None and ("textOutput" in ev or "audioOutput" in ev):
                            latency_first_output = time.monotonic() - t_start

                        if "textOutput" in ev:
                            txt = ev["textOutput"].get("content", "")
                            role = ev["textOutput"].get("role", "ASSISTANT")
                            if txt:
                                texts.setdefault(role, []).append(txt)

                        if "audioOutput" in ev:
                            audio_b64 = ev["audioOutput"].get("content", "")
                            if audio_b64:
                                output_audio_chunks.append(base64.b64decode(audio_b64))
                            if got_tool_result_sent:
                                got_assistant_audio_after_tool = True

                        if "toolUse" in ev:
                            pending_tool.update(ev["toolUse"])
                            got_tool_call = True

                        if "contentEnd" in ev and ev["contentEnd"].get("type") == "TOOL":
                            # Execute the tool and send result back
                            t_name = pending_tool.get("toolName", "")
                            t_use_id = pending_tool.get("toolUseId", "")
                            t_content_raw = pending_tool.get("content", "{}")
                            try:
                                t_args = json.loads(t_content_raw) if isinstance(t_content_raw, str) else t_content_raw
                            except json.JSONDecodeError:
                                t_args = {}

                            tool_calls.append(t_name)
                            tool_events.append({"name": t_name, "args": t_args, "timestamp": time.time()})

                            # Execute tool
                            tool_result = await _nova_sonic_execute_tool(t_name, t_args)
                            tool_events[-1]["response"] = tool_result[:500]

                            # Send tool result back: contentStart(TOOL) → toolResult → contentEnd
                            tool_cn = str(uuid.uuid4())
                            await stream.input_stream.send(mk({"event": {"contentStart": {
                                "promptName": pn, "contentName": tool_cn,
                                "interactive": False, "type": "TOOL", "role": "TOOL",
                                "toolResultInputConfiguration": {
                                    "toolUseId": t_use_id, "type": "TEXT",
                                    "textInputConfiguration": {"mediaType": "text/plain"},
                                },
                            }}}))
                            # Content must be a JSON string
                            if isinstance(tool_result, dict):
                                result_json = json.dumps(tool_result)
                            else:
                                result_json = json.dumps({"result": tool_result})
                            await stream.input_stream.send(mk({"event": {"toolResult": {
                                "promptName": pn, "contentName": tool_cn,
                                "content": result_json,
                            }}}))
                            await stream.input_stream.send(mk({"event": {"contentEnd": {
                                "promptName": pn, "contentName": tool_cn,
                            }}}))

                            pending_tool.clear()
                            got_tool_result_sent = True

                        elif "contentEnd" in ev:
                            # Track contentEnd events after tool result + audio response
                            if got_assistant_audio_after_tool:
                                assistant_content_ends_after_tool += 1
                                # After tool call → tool result → audio response → 2 text+audio blocks = done
                                if assistant_content_ends_after_tool >= 4:
                                    return

                        if "completionEnd" in ev:
                            return

                        # Also exit after enough events with no tool call (model just responded)
                        if not got_tool_call and event_count > 300:
                            return

                    if event_count > 1000:
                        return
            except Exception as exc:
                error = f"output_reader: {str(exc)[:200]}"

        out_task = asyncio.create_task(read_output())
        await asyncio.sleep(0.1)

        # ── Send session + prompt + system + tools ───────────────────────
        await stream.input_stream.send(mk({"event": {"sessionStart": {
            "inferenceConfiguration": {"maxTokens": 1024, "topP": 0.9, "temperature": 0.7},
        }}}))

        await stream.input_stream.send(mk({"event": {"promptStart": {
            "promptName": pn,
            "textOutputConfiguration": {"mediaType": "text/plain"},
            "audioOutputConfiguration": {
                "mediaType": "audio/lpcm", "sampleRateHertz": OUTPUT_RATE_HZ,
                "sampleSizeBits": 16, "channelCount": 1,
                "voiceId": "matthew", "encoding": "base64", "audioType": "SPEECH",
            },
            "toolUseOutputConfiguration": {"mediaType": "application/json"},
            "toolConfiguration": {
                "tools": _nova_sonic_tool_specs(),
                "toolChoice": {"auto": {}},
            },
        }}}))

        # System prompt
        await stream.input_stream.send(mk({"event": {"contentStart": {
            "promptName": pn, "contentName": sys_cn, "type": "TEXT",
            "interactive": True, "role": "SYSTEM",
            "textInputConfiguration": {"mediaType": "text/plain"},
        }}}))
        await stream.input_stream.send(mk({"event": {"textInput": {
            "promptName": pn, "contentName": sys_cn, "content": aws_system_instructions,
        }}}))
        await stream.input_stream.send(mk({"event": {"contentEnd": {
            "promptName": pn, "contentName": sys_cn,
        }}}))

        # ── Open a persistent audio content stream ─────────────────────
        audio_cn = str(uuid.uuid4())
        await stream.input_stream.send(mk({"event": {"contentStart": {
            "promptName": pn, "contentName": audio_cn, "type": "AUDIO",
            "interactive": True, "role": "USER",
            "audioInputConfiguration": {
                "mediaType": "audio/lpcm", "sampleRateHertz": INPUT_RATE_HZ,
                "sampleSizeBits": 16, "channelCount": 1,
                "audioType": "SPEECH", "encoding": "base64",
            },
        }}}))

        chunk_ms = 100
        chunk_bytes = int(INPUT_RATE_HZ * 2 * chunk_ms / 1000)

        # Background task: keep sending silence to prevent timeout
        keepalive_active = True
        async def send_keepalive():
            silence_chunk = base64.b64encode(b"\x00\x00" * (chunk_bytes // 2)).decode()
            while keepalive_active:
                try:
                    await stream.input_stream.send(mk({"event": {"audioInput": {
                        "promptName": pn, "contentName": audio_cn, "content": silence_chunk,
                    }}}))
                except Exception:
                    break
                await asyncio.sleep(chunk_ms / 1000)

        # Send audio for each turn
        for turn in task.turns:
            if not turn.audio_path.exists():
                error = f"Missing audio: {turn.audio_path}"
                break

            raw_bytes = turn.audio_path.read_bytes()
            if raw_bytes[:4] == b"RIFF":
                pcm = load_wav_mono_16k(turn.audio_path)
            else:
                pcm = raw_bytes
                pcm, _ = audioop.ratecv(pcm, 2, 1, OUTPUT_RATE_HZ, INPUT_RATE_HZ, None)

            # Stream real audio
            for offset in range(0, len(pcm), chunk_bytes):
                b64 = base64.b64encode(pcm[offset:offset + chunk_bytes]).decode()
                await stream.input_stream.send(mk({"event": {"audioInput": {
                    "promptName": pn, "contentName": audio_cn, "content": b64,
                }}}))
                await asyncio.sleep(chunk_ms / 1000)

            # 2s silence after speech to trigger VAD
            silence = b"\x00\x00" * int(INPUT_RATE_HZ * 2)
            for offset in range(0, len(silence), chunk_bytes):
                b64 = base64.b64encode(silence[offset:offset + chunk_bytes]).decode()
                await stream.input_stream.send(mk({"event": {"audioInput": {
                    "promptName": pn, "contentName": audio_cn, "content": b64,
                }}}))
                await asyncio.sleep(chunk_ms / 1000)

        # Start keepalive silence while model processes tools + generates response
        keepalive_task = asyncio.create_task(send_keepalive())

        # Wait for model to finish (tool loops + final response)
        try:
            await asyncio.wait_for(out_task, timeout=AWS_CORE_TURN_TIMEOUT_S)
        except asyncio.TimeoutError:
            if not error:
                error = "Timed out waiting for model response"
        finally:
            keepalive_active = False
            keepalive_task.cancel()
            try:
                await keepalive_task
            except asyncio.CancelledError:
                pass

        # Cleanup
        try:
            await stream.input_stream.send(mk({"event": {"promptEnd": {"promptName": pn}}}))
            await stream.input_stream.send(mk({"event": {"sessionEnd": {}}}))
            await stream.input_stream.close()
        except Exception:
            pass

    except Exception as exc:
        error = str(exc)[:300]

    total_duration = time.monotonic() - t_start
    user_text = " ".join(texts.get("USER", []))
    assistant_text = " ".join(texts.get("ASSISTANT", []))
    final_text = f"[USER] {user_text}\n[ASSISTANT] {assistant_text}".strip()

    if output_audio_chunks:
        out_wav = log_dir / "output_audio.wav"
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(OUTPUT_RATE_HZ)
            wf.writeframes(b"".join(output_audio_chunks))

    return {
        "final_text": final_text,
        "tool_calls": tool_calls,
        "tool_events": tool_events,
        "error": error,
        "latency_first_output_s": rounded(latency_first_output),
        "total_duration_s": rounded(total_duration),
    }


# ── Main evaluation loop ──────────────────────────────────────────────────────
#
# Output layout aligns with shopping_benchmark/harness.py:
#
#   <log_root>/<YYYYMMDDTHHMMSSZ>/                     <- experiment run_root
#     summary.json                                     <- top-level (dataset + models[])
#     <agent_type>/<safe_model>/                       <- per-model model_dir
#         summary.json                                 <- per-model (agent_type, model, cases[], ...)
#         results.jsonl                                <- flat per-case rows
#         <task_id>/                                   <- per-task artifacts
#             responses.jsonl, final_text.txt, output_audio.wav, ...

def _safe_model_name(model: str) -> str:
    return model.replace(".", "_").replace("/", "_")


def _load_model_summary_if_present(run_root: Path, agent_type: str, model: str) -> dict[str, Any] | None:
    summary_path = run_root / agent_type / _safe_model_name(model) / "summary.json"
    if not summary_path.exists():
        return None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get("cases"):
        return None
    return data


def _format_exception(exc: BaseException) -> str:
    def flatten(e: BaseException, depth: int = 0) -> list[str]:
        if depth > 4:
            return [f"{type(e).__name__}: {e}"]
        if isinstance(e, BaseExceptionGroup):
            parts = [f"{type(e).__name__}: {e}"]
            for sub in e.exceptions[:3]:
                parts.extend(flatten(sub, depth + 1))
            return parts
        return [f"{type(e).__name__}: {e}"]

    return " | ".join(flatten(exc))


def _case_latency(result: dict) -> dict:
    """Per-case latency dict using the same keys shopping uses."""
    lat: dict[str, Any] = {}
    if result.get("total_duration_s") is not None:
        lat["wall_time_s"] = rounded(result["total_duration_s"])
    if result.get("latency_first_output_s") is not None:
        lat["time_to_first_audio_s"] = rounded(result["latency_first_output_s"])
    return lat


def _summarize_durations(values: list[float]) -> dict:
    if not values:
        return {}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _aggregate_latency_metrics(cases: list[dict]) -> dict:
    buckets: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        lat = case.get("latency") or {}
        for key in (
            "wall_time_s",
            "time_to_first_tool_call_s",
            "time_to_first_assistant_text_s",
            "time_to_first_audio_s",
        ):
            v = lat.get(key)
            if v is not None:
                buckets[key].append(v)
    return {k: _summarize_durations(v) for k, v in buckets.items() if v}


def _finalize_model_summary(model_summary: dict, dataset: CodingBenchmarkDataset) -> None:
    cases = model_summary["cases"]
    model_summary["total"] = len(cases)
    model_summary["passed"] = sum(1 for c in cases if c["passed"])
    categories = sorted({t.category for t in dataset.tasks})
    challenges = sorted({t.challenge for t in dataset.tasks})
    model_summary["category_scores"] = {
        cat: {
            "passed": sum(1 for c in cases if c["category"] == cat and c["passed"]),
            "total": sum(1 for c in cases if c["category"] == cat),
        }
        for cat in categories
    }
    model_summary["challenge_scores"] = {
        ch: {
            "passed": sum(1 for c in cases if c["challenge"] == ch and c["passed"]),
            "total": sum(1 for c in cases if c["challenge"] == ch),
        }
        for ch in challenges
    }
    model_summary["latency_metrics"] = _aggregate_latency_metrics(cases)
    model_summary["category_latency"] = {
        cat: _aggregate_latency_metrics([c for c in cases if c["category"] == cat])
        for cat in categories
    }


async def run_model(
    dataset: CodingBenchmarkDataset,
    agent_type: str,
    model: str,
    workspace: str,
    run_root: Path,
    task_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run all tasks for a single (agent_type, model) and write shopping-format output."""
    from coding_agent.main import INSTRUCTIONS

    safe_model = _safe_model_name(model)
    model_dir = run_root / agent_type / safe_model
    model_dir.mkdir(parents=True, exist_ok=True)
    summary_path = model_dir / "summary.json"
    results_path = model_dir / "results.jsonl"

    tasks = dataset.tasks if not task_ids else [dataset.get_task(tid) for tid in task_ids]

    model_summary: dict[str, Any] = {
        "agent_type": agent_type,
        "model": model,
        "model_dir": str(model_dir),
        "cases": [],
    }

    print(f"\n{'='*70}")
    print(f"  Agent: {agent_type}  Model: {model}")
    print(f"  Tasks: {len(tasks)}  Model dir: {model_dir}")
    print(f"{'='*70}\n")

    for i, task in enumerate(tasks):
        task_log_dir = model_dir / task.task_id
        task_log_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{i+1}/{len(tasks)}] {task.task_id} ({task.category}) — {task.title[:60]}")

        await reset_workspace(workspace)
        await apply_workspace_setup(task, workspace)
        instructions = task_instructions(INSTRUCTIONS, task)

        try:
            if agent_type == "core":
                result = await run_core_agent(task, model, instructions, workspace, task_log_dir)
            elif agent_type == "openai_core":
                result = await run_openai_core_agent(task, model, instructions, workspace, task_log_dir)
            elif agent_type in {"openai_cascaded", "transcribe_cascaded"}:
                result = await run_openai_responses_agent(
                    task, model, instructions, workspace, task_log_dir, asr_provider="openai_transcribe"
                )
            elif agent_type == "openai_audio":
                result = await run_openai_audio_chat_agent(task, model, instructions, workspace, task_log_dir)
            elif agent_type == "aws_core":
                result = await run_aws_core_agent(task, model, instructions, workspace, task_log_dir)
            elif agent_type == "google_speech_cascaded":
                result = await run_cascaded_agent(task, model, instructions, workspace, task_log_dir)
            else:
                result = await run_cascaded_agent(task, model, instructions, workspace, task_log_dir)
        except Exception as exc:
            result = {
                "final_text": "", "tool_calls": [], "tool_events": [],
                "error": str(exc), "latency_first_output_s": None, "total_duration_s": None,
            }

        eval_result = dataset.evaluate(
            task,
            final_text=result["final_text"],
            tool_calls=result["tool_calls"],
            error=result["error"],
            tool_events=result["tool_events"],
            workspace_root=workspace,
        )

        final_text = result["final_text"] or ""
        final_text_path = task_log_dir / "final_text.txt"
        final_text_path.write_text(final_text, encoding="utf-8")

        output_audio_path = task_log_dir / "output_audio.wav"
        output_audio_ref = str(output_audio_path) if output_audio_path.exists() else None

        actual_tools = eval_result.get("actual_tools")
        if actual_tools is None:
            actual_tools = sorted(set(result["tool_calls"] or []))

        case_summary = {
            "task_id": task.task_id,
            "title": task.title,
            "category": task.category,
            "challenge": task.challenge,
            "passed": bool(eval_result["passed"]),
            "required_tools": list(task.expectation.get("required_tools", [])),
            "actual_tools": list(actual_tools),
            "output_audio_path": output_audio_ref,
            "final_text_path": str(final_text_path),
            "error": result["error"],
            "eval_details": eval_result.get("details", {}),
            "latency": _case_latency(result),
        }
        model_summary["cases"].append(case_summary)

        append_jsonl(results_path, {
            **case_summary,
            "agent_type": agent_type,
            "model": model,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        status = "✓ PASS" if case_summary["passed"] else "✗ FAIL"
        print(f"  {status}  tools={case_summary['actual_tools'][:4]}  err={case_summary['error']}")

        _finalize_model_summary(model_summary, dataset)
        summary_path.write_text(json.dumps(model_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    _finalize_model_summary(model_summary, dataset)
    summary_path.write_text(json.dumps(model_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    pct = (model_summary["passed"] / model_summary["total"] * 100) if model_summary["total"] else 0
    print(f"\n{'─'*50}")
    print(f"Result: {model_summary['passed']}/{model_summary['total']} ({pct:.1f}%)")
    for cat, v in sorted(model_summary["category_scores"].items()):
        cat_pct = v["passed"] / v["total"] * 100 if v["total"] else 0
        print(f"  {cat:<40} {v['passed']}/{v['total']} ({cat_pct:.0f}%)")
    print(f"{'─'*50}\n")

    return model_summary


async def run_benchmark(
    dataset_root: Path,
    *,
    workspace: str = WORKSPACE_ROOT,
    core_models: list[str] | None = None,
    cascaded_models: list[str] | None = None,
    openai_core_models: list[str] | None = None,
    openai_cascaded_models: list[str] | None = None,
    transcribe_cascaded_models: list[str] | None = None,
    google_speech_cascaded_models: list[str] | None = None,
    openai_audio_models: list[str] | None = None,
    aws_core_models: list[str] | None = None,
    task_ids: list[str] | None = None,
    log_root: Path | None = None,
    resume_run: str | None = None,
    parallel: bool = True,
) -> Path:
    """Run one or more models against *dataset_root* and emit shopping-aligned output.

    Each model writes to ``<run_root>/<agent_type>/<safe_model>/`` and the
    top-level ``<run_root>/summary.json`` carries the combined experiment view
    (dataset_summary + models[]), matching shopping_benchmark/harness.py.
    """
    dataset_root = Path(dataset_root)
    dataset = CodingBenchmarkDataset.load(dataset_root)
    validation_errors = dataset.validate()
    if validation_errors:
        print(f"[harness] Dataset validation warnings ({len(validation_errors)}):")
        for err in validation_errors[:10]:
            print(f"  - {err}")

    log_root = Path(log_root) if log_root is not None else LOG_ROOT
    if resume_run:
        run_root = log_root / resume_run
        run_root.mkdir(parents=True, exist_ok=True)
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_root = log_root / f"{timestamp}-pid{os.getpid()}-{uuid.uuid4().hex[:6]}"
        run_root.mkdir(parents=True, exist_ok=False)

    summary: dict[str, Any] = {
        "run_root": str(run_root),
        "dataset_root": str(dataset_root),
        "dataset_summary": dataset.summary(),
        "dataset_validation_errors": validation_errors,
        "models": [],
    }
    summary_path = run_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    model_specs: list[tuple[str, str]] = []
    for m in (core_models or []):
        model_specs.append(("core", m))
    for m in (cascaded_models or []):
        model_specs.append(("cascaded", m))
    for m in (openai_core_models or []):
        model_specs.append(("openai_core", m))
    for m in (openai_cascaded_models or []):
        model_specs.append(("openai_cascaded", m))
    for m in (transcribe_cascaded_models or []):
        model_specs.append(("transcribe_cascaded", m))
    for m in (google_speech_cascaded_models or []):
        model_specs.append(("google_speech_cascaded", m))
    for m in (openai_audio_models or []):
        model_specs.append(("openai_audio", m))
    for m in (aws_core_models or []):
        model_specs.append(("aws_core", m))

    if not model_specs:
        raise ValueError("run_benchmark: no models specified")

    coros = [
        run_model(dataset, agent_type, model_name, workspace, run_root, task_ids)
        for agent_type, model_name in model_specs
    ]
    if parallel and len(coros) > 1:
        results = await asyncio.gather(*coros, return_exceptions=True)
    else:
        results = []
        for c in coros:
            try:
                results.append(await c)
            except BaseException as exc:  # noqa: BLE001
                results.append(exc)

    for (agent_type, model_name), res in zip(model_specs, results):
        if isinstance(res, BaseException):
            print(f"  [ERROR] {agent_type}/{model_name} failed: {res!r}")
            partial = _load_model_summary_if_present(run_root, agent_type, model_name)
            if partial is not None:
                partial.setdefault("incomplete", True)
                partial.setdefault("run_error", repr(res))
                summary["models"].append(partial)
        else:
            summary["models"].append(res)

    summary["category_totals"] = dict(Counter(t.category for t in dataset.tasks))
    summary["challenge_totals"] = dict(Counter(t.challenge for t in dataset.tasks))
    summary["latency_metrics"] = {
        m["model"]: m.get("latency_metrics", {}) for m in summary["models"]
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_root


async def evaluate_dataset(
    dataset: CodingBenchmarkDataset,
    agent_type: str,
    model: str,
    workspace: str,
    log_root: Path,
    task_ids: list[str] | None = None,
    run_root: Path | None = None,
) -> dict[str, Any]:
    """Single-model evaluation entry-point (back-compat with older callers).

    Produces shopping-aligned output. If *run_root* is provided the model is
    nested under it; otherwise a fresh timestamped run_root is created inside
    *log_root* and a top-level summary.json is emitted for this single model.
    """
    log_root = Path(log_root)
    if run_root is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_root = log_root / f"{timestamp}-pid{os.getpid()}-{uuid.uuid4().hex[:6]}"
        run_root.mkdir(parents=True, exist_ok=False)
        validation_errors = dataset.validate()
        top = {
            "run_root": str(run_root),
            "dataset_root": str(getattr(dataset, "root", "")),
            "dataset_summary": dataset.summary(),
            "dataset_validation_errors": validation_errors,
            "models": [],
        }
        top_path = run_root / "summary.json"
        top_path.write_text(json.dumps(top, indent=2, ensure_ascii=False), encoding="utf-8")

        model_summary = await run_model(dataset, agent_type, model, workspace, run_root, task_ids)
        top["models"].append(model_summary)
        top["category_totals"] = dict(Counter(t.category for t in dataset.tasks))
        top["challenge_totals"] = dict(Counter(t.challenge for t in dataset.tasks))
        top["latency_metrics"] = {m["model"]: m.get("latency_metrics", {}) for m in top["models"]}
        top_path.write_text(json.dumps(top, indent=2, ensure_ascii=False), encoding="utf-8")
        return model_summary

    return await run_model(dataset, agent_type, model, workspace, Path(run_root), task_ids)


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Coding Voice Benchmark Harness")
    parser.add_argument("--dataset", required=True, help="Path to the coding benchmark dataset directory")
    parser.add_argument("--agent-type", choices=[
        "core", "cascaded", "openai_core", "openai_cascaded",
        "transcribe_cascaded", "google_speech_cascaded", "openai_audio", "aws_core",
    ], default="cascaded")
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--workspace", default=WORKSPACE_ROOT)
    parser.add_argument("--log-root", default=str(LOG_ROOT))
    parser.add_argument("--task-ids", nargs="*", help="Limit to specific task IDs")
    parser.add_argument("--all-models", action="store_true", help="Run all default models for the agent type")
    args = parser.parse_args()

    if args.all_models:
        model_map = {
            "core": CORE_MODELS,
            "cascaded": CASCADED_MODELS,
            "openai_core": OPENAI_CORE_MODELS,
            "openai_cascaded": OPENAI_CASCADED_MODELS,
            "transcribe_cascaded": TRANSCRIBE_CASCADED_MODELS,
            "google_speech_cascaded": GOOGLE_SPEECH_CASCADED_MODELS,
            "openai_audio": OPENAI_AUDIO_MODELS,
            "aws_core": AWS_CORE_MODELS,
        }
        models = model_map.get(args.agent_type, [args.model])
    else:
        models = [args.model]

    kwargs: dict[str, Any] = {
        "workspace": args.workspace,
        "log_root": Path(args.log_root),
        "task_ids": args.task_ids,
    }
    kwargs[f"{args.agent_type}_models"] = models

    run_root = asyncio.run(run_benchmark(dataset_root=Path(args.dataset), **kwargs))
    print(f"\nRun root: {run_root}")


if __name__ == "__main__":
    main()
