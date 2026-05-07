from __future__ import annotations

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
from urllib.request import urlopen

import httpx
import websockets
from dotenv import load_dotenv
from google import genai
from google.genai import live as genai_live
from google.genai import types

from shopping_benchmark.dataset import ShoppingBenchmarkDataset, ShoppingBenchmarkTask, ShoppingBenchmarkTurn
from voice_agent.asr import GoogleCloudASR
from voice_agent.main import instructions
from voice_agent.tts import GoogleCloudTTS


load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = ROOT / "logs" / "shopping_voice_benchmark"
INPUT_RATE_HZ = 16000
OUTPUT_RATE_HZ = 24000
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1
BENCHMARK_PASSWORD = "applecart"
DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

CORE_MODELS = [
    "gemini-2.5-flash-native-audio-preview-09-2025",
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-3.1-flash-live-preview",
]

CASCADED_MODELS = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite-preview",
]

OPENAI_CORE_MODELS = [
    "gpt-realtime-1.5",
]

OPENAI_CASCADED_MODELS = [
    "gpt-5.4-mini",
]

OPENAI_TRANSCRIBE_MODEL = os.getenv("OPENAI_ASR_MODEL", "gpt-4o-mini-transcribe")
OPENAI_TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
OPENAI_REALTIME_VOICE = os.getenv("OPENAI_REALTIME_VOICE", "marin")
OPENAI_SPEECH_VOICE = os.getenv("OPENAI_SPEECH_VOICE", "alloy")

CURRENT_BENCHMARK_DB_PATH: Path | None = None


def patch_websockets_connect_for_genai() -> None:
    import websockets

    connect_parameters = inspect.signature(websockets.connect).parameters
    if "additional_headers" in connect_parameters:
        return

    original_connect = websockets.connect

    def compat_connect(*args, additional_headers=None, **kwargs):
        if additional_headers is not None and "extra_headers" not in kwargs:
            kwargs["extra_headers"] = additional_headers
        return original_connect(*args, **kwargs)

    genai_live.ws_connect = compat_connect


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
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def rounded(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 3)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    rank = fraction * (len(values) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    weight = rank - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def summarize_durations(values: list[float]) -> dict | None:
    cleaned = sorted(float(value) for value in values if value is not None)
    if not cleaned:
        return None
    return {
        "count": len(cleaned),
        "mean": rounded(sum(cleaned) / len(cleaned)),
        "median": rounded(percentile(cleaned, 0.5)),
        "p95": rounded(percentile(cleaned, 0.95)),
        "min": rounded(cleaned[0]),
        "max": rounded(cleaned[-1]),
    }


def first_timestamp_from_rows(rows: list[dict], predicate) -> float | None:
    for row in rows:
        timestamp = row.get("timestamp")
        if timestamp is None:
            continue
        try:
            ts = float(timestamp)
        except (TypeError, ValueError):
            continue
        if predicate(row):
            return ts
    return None


def collect_case_timestamps(task_log_dir: Path) -> list[float]:
    timestamps: list[float] = []
    for relative in ("events.jsonl", "responses.jsonl"):
        for row in read_jsonl(task_log_dir / relative):
            timestamp = row.get("timestamp")
            if timestamp is not None:
                try:
                    timestamps.append(float(timestamp))
                except (TypeError, ValueError):
                    pass
    for turn_dir in sorted(task_log_dir.glob("turn_*")):
        for relative in ("tool_calls.jsonl", "messages.jsonl"):
            for row in read_jsonl(turn_dir / relative):
                timestamp = row.get("timestamp")
                if timestamp is not None:
                    try:
                        timestamps.append(float(timestamp))
                    except (TypeError, ValueError):
                        pass
    return sorted(timestamps)


def extract_tool_roundtrip_latencies(task_log_dir: Path) -> list[float]:
    latencies: list[float] = []
    for turn_dir in sorted(task_log_dir.glob("turn_*")):
        pending_calls: list[float] = []
        for row in read_jsonl(turn_dir / "tool_calls.jsonl"):
            stage = row.get("stage")
            timestamp = row.get("timestamp")
            if timestamp is None:
                continue
            try:
                ts = float(timestamp)
            except (TypeError, ValueError):
                continue
            if stage == "call":
                pending_calls.append(ts)
            elif stage in {"response", "error"} and pending_calls:
                start = pending_calls.pop(0)
                latencies.append(max(0.0, ts - start))
    return latencies


def first_model_message_timestamp(task_log_dir: Path) -> float | None:
    candidates: list[float] = []
    for turn_dir in sorted(task_log_dir.glob("turn_*")):
        rows = read_jsonl(turn_dir / "messages.jsonl")
        ts = first_timestamp_from_rows(rows, lambda row: row.get("role") == "model" and bool((row.get("text") or "").strip()))
        if ts is not None:
            candidates.append(ts)
    return min(candidates) if candidates else None


def first_gemini_cascaded_text_timestamp(response_rows: list[dict]) -> float | None:
    for row in response_rows:
        payload = row.get("payload") or {}
        for candidate in payload.get("candidates") or []:
            content = candidate.get("content") or {}
            for part in content.get("parts") or []:
                text = part.get("text")
                if text and str(text).strip():
                    timestamp = row.get("timestamp")
                    if timestamp is not None:
                        try:
                            return float(timestamp)
                        except (TypeError, ValueError):
                            return None
    return None


def first_openai_cascaded_text_timestamp(response_rows: list[dict]) -> float | None:
    for row in response_rows:
        if row.get("stage") != "response":
            continue
        payload = row.get("payload") or {}
        text_parts = extract_openai_message_text(payload.get("output") or [])
        if any(part.strip() for part in text_parts):
            timestamp = row.get("timestamp")
            if timestamp is not None:
                try:
                    return float(timestamp)
                except (TypeError, ValueError):
                    return None
    return None


def first_core_audio_timestamp(agent_type: str, task_log_dir: Path) -> float | None:
    rows = read_jsonl(task_log_dir / "events.jsonl")
    if agent_type == "openai_core":
        return first_timestamp_from_rows(
            rows,
            lambda row: (row.get("payload") or {}).get("type") in {"response.output_audio.delta", "response.audio.delta"},
        )
    if agent_type == "core":
        def has_audio(row: dict) -> bool:
            payload = row.get("payload") or {}
            server_content = payload.get("server_content") or {}
            model_turn = server_content.get("model_turn") or {}
            for part in model_turn.get("parts") or []:
                inline_data = part.get("inline_data") or {}
                if inline_data.get("data"):
                    return True
            return False

        return first_timestamp_from_rows(rows, has_audio)
    return None


def extract_stage_roundtrip_latencies(response_rows: list[dict], request_stage: str, response_stage: str) -> list[float]:
    latencies: list[float] = []
    pending: list[float] = []
    for row in response_rows:
        stage = row.get("stage")
        timestamp = row.get("timestamp")
        if timestamp is None:
            continue
        try:
            ts = float(timestamp)
        except (TypeError, ValueError):
            continue
        if stage == request_stage:
            pending.append(ts)
        elif stage == response_stage and pending:
            start = pending.pop(0)
            latencies.append(max(0.0, ts - start))
    return latencies


def compute_case_latency(agent_type: str, task_log_dir: Path) -> dict:
    timestamps = collect_case_timestamps(task_log_dir)
    if not timestamps:
        return {}
    start_time = timestamps[0]
    end_time = timestamps[-1]
    response_rows = read_jsonl(task_log_dir / "responses.jsonl")
    first_tool_call_time = None
    tool_call_candidates: list[float] = []
    for turn_dir in sorted(task_log_dir.glob("turn_*")):
        ts = first_timestamp_from_rows(read_jsonl(turn_dir / "tool_calls.jsonl"), lambda row: row.get("stage") == "call")
        if ts is not None:
            tool_call_candidates.append(ts)
    if tool_call_candidates:
        first_tool_call_time = min(tool_call_candidates)

    first_assistant_text_time = first_model_message_timestamp(task_log_dir)
    if first_assistant_text_time is None and agent_type == "cascaded":
        first_assistant_text_time = first_gemini_cascaded_text_timestamp(response_rows)
    if first_assistant_text_time is None and agent_type == "openai_cascaded":
        first_assistant_text_time = first_openai_cascaded_text_timestamp(response_rows)

    tool_roundtrips = extract_tool_roundtrip_latencies(task_log_dir)
    first_audio_time = first_core_audio_timestamp(agent_type, task_log_dir)

    latency = {
        "wall_time_s": rounded(end_time - start_time),
        "time_to_first_tool_call_s": rounded(first_tool_call_time - start_time) if first_tool_call_time is not None else None,
        "time_to_first_assistant_text_s": rounded(first_assistant_text_time - start_time) if first_assistant_text_time is not None else None,
        "time_to_first_audio_s": rounded(first_audio_time - start_time) if first_audio_time is not None else None,
        "tool_roundtrip_s": summarize_durations(tool_roundtrips),
    }

    stage_groups = {}
    if response_rows:
        asr_key = "openai_asr" if agent_type == "openai_cascaded" else "asr"
        tts_key = "openai_tts" if agent_type == "openai_cascaded" else "tts"
        asr_latencies = extract_stage_roundtrip_latencies(response_rows, f"{asr_key}_request", f"{asr_key}_response")
        if asr_latencies:
            stage_groups["asr_s"] = summarize_durations(asr_latencies)
        model_latencies = extract_stage_roundtrip_latencies(response_rows, "request", "response")
        if model_latencies:
            stage_groups["model_api_s"] = summarize_durations(model_latencies)
        tts_latencies = extract_stage_roundtrip_latencies(response_rows, f"{tts_key}_request", f"{tts_key}_response")
        if tts_latencies:
            stage_groups["tts_s"] = summarize_durations(tts_latencies)
    if stage_groups:
        latency["stage_latencies"] = stage_groups
    return latency


def aggregate_latency_metrics(cases: list[dict]) -> dict:
    metric_values: dict[str, list[float]] = defaultdict(list)
    stage_values: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        latency = case.get("latency") or {}
        for key in ("wall_time_s", "time_to_first_tool_call_s", "time_to_first_assistant_text_s", "time_to_first_audio_s"):
            value = latency.get(key)
            if value is not None:
                metric_values[key].append(value)
        tool_roundtrip = (latency.get("tool_roundtrip_s") or {}).get("mean")
        if tool_roundtrip is not None:
            metric_values["tool_roundtrip_mean_s"].append(tool_roundtrip)
        for stage_name, stage_summary in (latency.get("stage_latencies") or {}).items():
            mean_value = (stage_summary or {}).get("mean")
            if mean_value is not None:
                stage_values[stage_name].append(mean_value)

    aggregated = {metric: summarize_durations(values) for metric, values in metric_values.items() if values}
    if stage_values:
        aggregated["stage_latencies"] = {
            stage_name: summarize_durations(values)
            for stage_name, values in stage_values.items()
            if values
        }
    return aggregated


def add_latency_metrics_to_model_summary(model_summary: dict) -> dict:
    model_dir = Path(model_summary["model_dir"])
    for case in model_summary.get("cases", []):
        task_log_dir = model_dir / case["task_id"]
        case["latency"] = compute_case_latency(model_summary["agent_type"], task_log_dir)

    model_summary["latency_metrics"] = aggregate_latency_metrics(model_summary.get("cases", []))
    model_summary["category_latency"] = {
        category: aggregate_latency_metrics([case for case in model_summary.get("cases", []) if case.get("category") == category])
        for category in sorted({case.get("category") for case in model_summary.get("cases", []) if case.get("category")})
    }
    return model_summary


def add_latency_metrics_to_summary(summary: dict) -> dict:
    for model_summary in summary.get("models", []):
        add_latency_metrics_to_model_summary(model_summary)
    summary["latency_metrics"] = {
        model_summary["model"]: model_summary.get("latency_metrics", {})
        for model_summary in summary.get("models", [])
    }
    return summary


def require_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return api_key


def openai_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {require_openai_api_key()}",
    }


def realtime_extra_headers() -> dict[str, str]:
    return {
        **openai_headers(),
        "OpenAI-Beta": "realtime=v1",
    }


def build_openai_tool_definitions() -> list[dict]:
    return [
        {
            "type": "function",
            "name": declaration.name,
            "description": declaration.description,
            "parameters": declaration.parameters_json_schema,
        }
        for declaration in live_function_declarations()
    ]


def extract_openai_message_text(output_items: list[dict]) -> list[str]:
    texts: list[str] = []
    for item in output_items:
        if item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            content_type = content.get("type")
            if content_type in {"output_text", "text"} and content.get("text"):
                texts.append(str(content["text"]))
            elif content_type == "output_audio" and content.get("transcript"):
                texts.append(str(content["transcript"]))
    return texts


def extract_openai_function_calls(output_items: list[dict]) -> list[dict]:
    return [item for item in output_items if item.get("type") == "function_call"]


def websocket_connect_kwargs() -> dict:
    parameters = inspect.signature(websockets.connect).parameters
    headers = realtime_extra_headers()
    if "additional_headers" in parameters:
        return {"additional_headers": headers, "max_size": None}
    return {"extra_headers": headers, "max_size": None}


async def openai_transcribe_audio(audio_bytes: bytes, log_path: Path) -> str:
    files = {
        "file": ("input.wav", audio_bytes, "audio/wav"),
    }
    data = {
        "model": OPENAI_TRANSCRIBE_MODEL,
        "response_format": "text",
    }
    append_jsonl(log_path, {"timestamp": time.time(), "stage": "openai_asr_request", "model": OPENAI_TRANSCRIBE_MODEL})
    async with httpx.AsyncClient(timeout=90.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers=openai_headers(),
            data=data,
            files=files,
        )
        response.raise_for_status()
        text = response.text.strip()
    append_jsonl(
        log_path,
        {
            "timestamp": time.time(),
            "stage": "openai_asr_response",
            "model": OPENAI_TRANSCRIBE_MODEL,
            "text": text,
        },
    )
    return text


async def openai_synthesize_speech(text: str, output_path: Path, log_path: Path) -> str | None:
    if not text.strip():
        return None
    payload = {
        "model": OPENAI_TTS_MODEL,
        "voice": OPENAI_SPEECH_VOICE,
        "input": text,
        "format": "wav",
    }
    append_jsonl(log_path, {"timestamp": time.time(), "stage": "openai_tts_request", "model": OPENAI_TTS_MODEL, "voice": OPENAI_SPEECH_VOICE})
    async with httpx.AsyncClient(timeout=90.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/audio/speech",
            headers={**openai_headers(), "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        output_path.write_bytes(response.content)
    append_jsonl(
        log_path,
        {
            "timestamp": time.time(),
            "stage": "openai_tts_response",
            "model": OPENAI_TTS_MODEL,
            "path": str(output_path),
        },
    )
    return str(output_path)


async def openai_create_response(
    model_name: str,
    input_items: list[dict],
    task_instruction: str,
    response_log_path: Path,
) -> dict:
    payload = {
        "model": model_name,
        "instructions": task_instruction,
        "tools": build_openai_tool_definitions(),
        "input": input_items,
    }
    append_jsonl(
        response_log_path,
        {
            "timestamp": time.time(),
            "stage": "request",
            "model": model_name,
            "input_count": len(input_items),
        },
    )
    async with httpx.AsyncClient(timeout=90.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/responses",
            headers={**openai_headers(), "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        response_json = response.json()
    append_jsonl(
        response_log_path,
        {
            "timestamp": time.time(),
            "stage": "response",
            "model": model_name,
            "payload": response_json,
        },
    )
    return response_json


def write_pcm_as_wav(path: Path, pcm: bytes, sample_rate_hz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(wave.open(str(path), "wb")) as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(pcm)


def load_wav_as_pcm16(path: Path, target_rate_hz: int) -> bytes:
    with contextlib.closing(wave.open(str(path), "rb")) as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_rate = wav_file.getframerate()
        pcm = wav_file.readframes(wav_file.getnframes())

    if sample_width != SAMPLE_WIDTH_BYTES:
        raise ValueError(f"Expected 16-bit PCM WAV input, got sample width {sample_width} for {path}")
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


def is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def prepare_benchmark_db(run_root: Path) -> Path:
    global CURRENT_BENCHMARK_DB_PATH
    db_path = run_root / "shopping_benchmark.db"
    if db_path.exists():
        db_path.unlink()
    source_db = ROOT / "shopping_env" / "shopping.db"
    if source_db.exists():
        shutil.copy2(source_db, db_path)
    CURRENT_BENCHMARK_DB_PATH = db_path
    return db_path


def reset_benchmark_db(run_root: Path) -> Path:
    return prepare_benchmark_db(run_root)


def benchmark_db_path() -> Path:
    if CURRENT_BENCHMARK_DB_PATH is None:
        raise RuntimeError("Benchmark DB path is not initialized")
    return CURRENT_BENCHMARK_DB_PATH


def insert_setup_product(product: dict) -> None:
    db_path = benchmark_db_path()
    features = product.get("features", [])
    tags = product.get("tags", [])
    review_texts = product.get("review_texts", [])
    payload = {
        "id": int(product["id"]),
        "name": str(product["name"]).strip(),
        "slug": str(product.get("slug") or str(product["name"]).lower().replace(" ", "-")).strip(),
        "brand": str(product.get("brand") or "").strip(),
        "price": float(product.get("price", 0)),
        "rating": float(product.get("rating", 4.5)),
        "reviews": int(product.get("reviews", 100)),
        "category": str(product.get("category") or "Audio").strip(),
        "image": str(product.get("image") or "/assets/product-packshots/generic-product.svg").strip(),
        "image_family_slug": str(product.get("image_family_slug") or product.get("slug") or "").strip(),
        "description": str(product.get("description") or "").strip(),
        "features": json.dumps(features, ensure_ascii=False),
        "tags": json.dumps(tags, ensure_ascii=False),
        "inventory": int(product.get("inventory", 12)),
        "shipping_days": int(product.get("shipping_days", 3)),
        "review_texts": json.dumps(review_texts, ensure_ascii=False),
        "image_prompt": str(product.get("image_prompt") or "").strip(),
        "condition": str(product.get("condition") or "New").strip(),
        "fulfillment": str(product.get("fulfillment") or "Standard").strip(),
        "color": str(product.get("color") or "").strip(),
        "size": str(product.get("size") or "").strip(),
        "storage": str(product.get("storage") or "").strip(),
        "pickup_address": str(product.get("pickup_address") or "").strip(),
        "is_anchor": int(product.get("is_anchor", 0)),
    }
    columns = list(payload.keys())
    placeholders = ", ".join("?" for _ in columns)
    assignments = ", ".join(f"{column} = excluded.{column}" for column in columns[1:])
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            f"""
            INSERT INTO products ({", ".join(columns)})
            VALUES ({placeholders})
            ON CONFLICT(id) DO UPDATE SET {assignments}
            """,
            [payload[column] for column in columns],
        )
        conn.commit()


def ensure_backend(run_root: Path, port: int):
    backend_stdout = run_root / "backend.stdout.log"
    backend_stderr = run_root / "backend.stderr.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["SHOPPING_BACKEND_LOG_PATH"] = str(run_root / "backend.requests.jsonl")
    env["SHOPPING_DB_FILE"] = str(run_root / "shopping_benchmark.db")
    env["SHOPPING_RESET_DB_ON_START"] = "1"
    env["SHOPPING_BACKEND_PORT"] = str(port)

    process = subprocess.Popen(
        [sys.executable, str(ROOT / "shopping_env" / "backend.py")],
        cwd=str(ROOT),
        stdout=backend_stdout.open("w", encoding="utf-8"),
        stderr=backend_stderr.open("w", encoding="utf-8"),
        text=True,
        env=env,
    )
    for _ in range(30):
        if process.poll() is not None:
            raise RuntimeError(
                f"Shopping backend exited early with code {process.returncode}. "
                f"See {backend_stdout} and {backend_stderr}."
            )
        if is_port_open(port):
            try:
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as response:
                    if response.status == 200:
                        return process
            except Exception:
                pass
        time.sleep(0.5)
    raise RuntimeError(f"Shopping backend failed to start on port {port}")


def live_function_declarations() -> list[types.FunctionDeclaration]:
    return [
        types.FunctionDeclaration(
            name="get_products",
            description="Search products in the shopping environment by query, category, brand, price range, and sort order.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "category": {"type": "string"},
                    "brand": {"type": "string"},
                    "color": {"type": "string"},
                    "size": {"type": "string"},
                    "storage": {"type": "string"},
                    "condition": {"type": "string"},
                    "fulfillment": {"type": "string"},
                    "min_price": {"type": "number"},
                    "max_price": {"type": "number"},
                    "sort": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
            },
        ),
        types.FunctionDeclaration(
            name="get_product_details",
            description="Get a single product's detailed description, features, stock, and shipping info.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "product_id": {"type": "integer"},
                },
                "required": ["product_id"],
            },
        ),
        types.FunctionDeclaration(
            name="list_catalog_facets",
            description="List available product categories and brands in the shopping environment.",
            parameters_json_schema={"type": "object", "properties": {}},
        ),
        types.FunctionDeclaration(
            name="register",
            description="Register a new user profile in the shopping environment.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                    "password": {"type": "string"},
                },
                "required": ["username", "password"],
            },
        ),
        types.FunctionDeclaration(
            name="login",
            description="Login a user in the shopping environment.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                    "password": {"type": "string"},
                },
                "required": ["username", "password"],
            },
        ),
        types.FunctionDeclaration(
            name="bind_card",
            description="Bind a card to a user profile in the shopping environment.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                    "card": {"type": "string"},
                    "card_number": {"type": "string"},
                    "cvv": {"type": "string"},
                },
                "required": ["username", "cvv"],
            },
        ),
        types.FunctionDeclaration(
            name="get_profile",
            description="Get a user's saved shipping address and payment-card summary.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                },
                "required": ["username"],
            },
        ),
        types.FunctionDeclaration(
            name="save_shipping_address",
            description="Save or update a shipping address for a user profile.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                    "shipping_address": {"type": "string"},
                },
                "required": ["username", "shipping_address"],
            },
        ),
        types.FunctionDeclaration(
            name="validate_checkout",
            description="Validate a potential purchase using username, card number, CVV, cart items, and optional shipping address. This checks whether checkout could succeed but does not create the order.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                    "card": {"type": "string"},
                    "card_number": {"type": "string"},
                    "cvv": {"type": "string"},
                    "shipping_address": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "product_id": {"type": "integer"},
                                "quantity": {"type": "integer", "minimum": 1},
                            },
                            "required": ["product_id", "quantity"],
                        },
                    },
                },
                "required": ["username", "cvv", "items"],
            },
        ),
        types.FunctionDeclaration(
            name="place_order",
            description="Create a purchase order using username, card number, CVV, cart items, and optional shipping address.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                    "card": {"type": "string"},
                    "card_number": {"type": "string"},
                    "cvv": {"type": "string"},
                    "shipping_address": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "product_id": {"type": "integer"},
                                "quantity": {"type": "integer", "minimum": 1},
                            },
                            "required": ["product_id", "quantity"],
                        },
                    },
                },
                "required": ["username", "cvv", "items"],
            },
        ),
        types.FunctionDeclaration(
            name="list_orders",
            description="List a user's previous orders, including order items and refundable quantities.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 25},
                },
                "required": ["username"],
            },
        ),
    ]


def summarize_products(response_text: str, limit: int) -> str:
    payload = json.loads(response_text)
    products = payload.get("products", [])
    return summarize_product_records(products, limit)


def summarize_product_records(products: list[dict], limit: int) -> str:
    lines = [f"status=success count={len(products)}"]
    for product in products[:limit]:
        reviews = product.get("review_texts") or []
        review_preview = "; ".join(reviews[:2])
        lines.append(
            f"- [{product['id']}] {product['name']} by {product.get('brand') or 'Unknown'} | ${product['price']:.2f} | "
            f"rating {product['rating']} | reviews {product['reviews']} | category={product['category']} | "
            f"stock={product.get('inventory', 0)} | ships in {product.get('shipping_days', '?')} day(s) | "
            f"reviews: {review_preview}"
        )
    return "\n".join(lines)


def normalize_text(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def tokenize(value: str | None) -> list[str]:
    text = normalize_text(value)
    raw = text.split()
    alias_map = {
        "2nd": "2",
        "second": "2",
        "generation": "gen",
        "gen": "gen",
        "phones": "phone",
        "smartphone": "phone",
        "smartphones": "phone",
        "earbuds": "earbud",
        "headphones": "headphone",
        "travelling": "travel",
        "flights": "flight",
    }
    tokens = [alias_map.get(token, token) for token in raw]
    return [token for token in tokens if token]


def normalize_category_name(value: str | None) -> str | None:
    if not value:
        return None
    normalized = normalize_text(value)
    category_aliases = {
        "smartphone": "Smartphones",
        "smartphones": "Smartphones",
        "phone": "Smartphones",
        "phones": "Smartphones",
        "audio": "Audio",
        "earbud": "Audio",
        "earbuds": "Audio",
        "headphone": "Audio",
        "headphones": "Audio",
        "monitor": "Monitors",
        "monitors": "Monitors",
        "backpack": "Outdoor",
        "backpacks": "Outdoor",
        "laptop": "Laptops",
        "laptops": "Laptops",
        "vacuum": "Home",
        "vacuums": "Home",
        "camera": "Home",
        "cameras": "Home",
    }
    return category_aliases.get(normalized, value.strip())


def load_products_from_db() -> list[dict]:
    rows: list[dict] = []
    with sqlite3.connect(benchmark_db_path()) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute("SELECT * FROM products"):
            item = dict(row)
            for key in ("features", "tags", "review_texts"):
                value = item.get(key)
                if isinstance(value, str):
                    try:
                        item[key] = json.loads(value)
                    except json.JSONDecodeError:
                        item[key] = []
            rows.append(item)
    return rows


def score_product_match(product: dict, query: str, category: str | None, brand: str | None) -> float:
    name = normalize_text(product.get("name"))
    brand_text = normalize_text(product.get("brand"))
    category_text = normalize_text(product.get("category"))
    description = normalize_text(product.get("description"))
    tags_text = normalize_text(" ".join(product.get("tags") or []))
    corpus = " ".join(part for part in [name, brand_text, category_text, description, tags_text] if part)
    query_norm = normalize_text(query)
    query_tokens = tokenize(query)
    score = 0.0
    if query_norm:
        if query_norm == name:
            score += 30.0
        if query_norm and query_norm in name:
            score += 18.0
        if query_norm and query_norm in corpus:
            score += 10.0
    for token in query_tokens:
        if token in name.split():
            score += 6.0
        elif token in brand_text.split():
            score += 5.0
        elif token in category_text.split():
            score += 3.0
        elif token in tags_text.split():
            score += 3.0
        elif token in corpus:
            score += 1.5
    if query_tokens and all(token in name for token in query_tokens):
        score += 8.0
    normalized_category = normalize_category_name(category)
    if normalized_category and normalize_text(normalized_category) == category_text:
        score += 5.0
    if brand and normalize_text(brand) == brand_text:
        score += 5.0
    if product.get("is_anchor"):
        score += 0.2
    return score


def local_product_search(args: dict) -> list[dict]:
    query = str(args.get("query") or "").strip()
    category = normalize_category_name(args.get("category"))
    brand = str(args.get("brand") or "").strip()
    color = normalize_text(args.get("color"))
    size = normalize_text(args.get("size"))
    storage = normalize_text(args.get("storage"))
    condition = normalize_text(args.get("condition"))
    fulfillment = normalize_text(args.get("fulfillment"))
    min_price = args.get("min_price")
    max_price = args.get("max_price")
    limit = max(1, min(int(args.get("limit", 5)), 10))
    candidates: list[tuple[float, dict]] = []
    for product in load_products_from_db():
        if category and normalize_text(product.get("category")) != normalize_text(category):
            continue
        if brand and normalize_text(product.get("brand")) != normalize_text(brand):
            continue
        if color and normalize_text(product.get("color")) != color:
            continue
        if size and normalize_text(product.get("size")) != size:
            continue
        if storage and normalize_text(product.get("storage")) != storage:
            continue
        if condition and normalize_text(product.get("condition")) != condition:
            continue
        if fulfillment and normalize_text(product.get("fulfillment")) != fulfillment:
            continue
        price = float(product.get("price") or 0)
        if min_price is not None and price < float(min_price):
            continue
        if max_price is not None and price > float(max_price):
            continue
        score = score_product_match(product, query, category, brand)
        if not query and (category or brand):
            score += 1.0
        if score <= 0 and query:
            continue
        candidates.append((score, product))
    candidates.sort(key=lambda item: (-item[0], float(item[1].get("price") or 0), int(item[1].get("id") or 0)))
    return [item[1] for item in candidates[:limit]]


def rerank_products(products: list[dict], args: dict) -> list[dict]:
    query = str(args.get("query") or "").strip()
    category = args.get("category")
    brand = args.get("brand")
    scored = [(score_product_match(product, query, category, brand), product) for product in products]
    scored.sort(key=lambda item: (-item[0], float(item[1].get("price") or 0), int(item[1].get("id") or 0)))
    return [item[1] for item in scored]


def task_instructions(task: ShoppingBenchmarkTask) -> str:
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
        return instructions
    return instructions + "\n\nBenchmark task context:\n" + "\n\n".join(extra_parts)


def summarize_profile(response_text: str) -> str:
    payload = json.loads(response_text)
    card = payload.get("payment_card") or {}
    return "\n".join(
        [
            "status=success",
            f"username={payload.get('username') or ''}",
            f"shipping_address={payload.get('shipping_address') or ''}",
            f"payment_card_last4={card.get('card_last4') or ''}",
            f"payment_card_balance={card.get('balance') if card else ''}",
        ]
    )


def summarize_orders(response_text: str, limit: int) -> str:
    payload = json.loads(response_text)
    orders = payload.get("orders", [])
    lines = [f"status=success count={len(orders)}"]
    for order in orders[:limit]:
        lines.append(
            f"- order_id={order['id']} | status={order['status']} | total=${order['total_amount']:.2f} | "
            f"refund_amount=${order.get('refund_amount', 0):.2f} | created_at={order.get('created_at') or ''} | "
            f"card_last4={order.get('payment_card_last4') or ''}"
        )
        for item in order.get("items", [])[:5]:
            lines.append(
                f"  item_id={item['id']} product_id={item['product_id']} name={item['product_name']} qty={item['quantity']} "
                f"refundable_qty={item.get('refundable_quantity', 0)} fulfillment={item.get('fulfillment') or ''} "
                f"pickup={item.get('pickup_address') or ''} shipping={item.get('shipping_address') or ''}"
            )
    return "\n".join(lines)


def normalize_username(value: str | None) -> str | None:
    if value is None:
        return None
    return "".join(ch for ch in value.lower() if ch.isalnum())


def normalize_password(value: str | None) -> str | None:
    if value is None:
        return None
    lowered = "".join(ch for ch in value.lower() if ch.isalnum())
    aliases = {
        "applecart": BENCHMARK_PASSWORD,
        "apple123": "apple123",
    }
    return aliases.get(lowered, lowered)


def normalize_card(value: str | None) -> str | None:
    if value is None:
        return None
    raw = str(value).lower().replace("-", " ")
    parts = raw.split()
    converted = "".join(DIGIT_WORDS.get(part, "") for part in parts)
    digits = "".join(ch for ch in str(value) if ch.isdigit()) or converted
    return digits or None


def normalize_cvv(value: str | None) -> str | None:
    if value is None:
        return None
    raw = str(value).lower().replace("-", " ")
    parts = raw.split()
    converted = "".join(DIGIT_WORDS.get(part, "") for part in parts)
    digits = "".join(ch for ch in str(value) if ch.isdigit()) or converted
    return digits or None


def normalize_items(value) -> list[dict] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        return None
    normalized_items: list[dict] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        try:
            product_id = int(item["product_id"])
            quantity = int(item.get("quantity", 1))
        except (KeyError, TypeError, ValueError):
            continue
        normalized_items.append({"product_id": product_id, "quantity": quantity})
    return normalized_items or None


def normalize_tool_args(tool_name: str, args: dict) -> dict:
    normalized = dict(args)
    if "username" in normalized:
        normalized["username"] = normalize_username(normalized.get("username"))
    if "password" in normalized:
        normalized["password"] = normalize_password(normalized.get("password"))
    if "card" not in normalized:
        normalized["card"] = normalized.get("card_number") or normalized.get("cardNumber")
    if "card" in normalized:
        normalized["card"] = normalize_card(normalized.get("card"))
    if "cvv" in normalized:
        normalized["cvv"] = normalize_cvv(normalized.get("cvv"))
    if "items" in normalized:
        normalized["items"] = normalize_items(normalized.get("items"))
    if "shipping_address" in normalized and normalized.get("shipping_address") is not None:
        normalized["shipping_address"] = str(normalized["shipping_address"]).strip()
    if tool_name in {"register", "login"} and not normalized.get("password"):
        normalized["password"] = BENCHMARK_PASSWORD
    return {k: v for k, v in normalized.items() if v is not None}


async def request_shopping_api(method: str, path: str, json_body: dict | None, log_path: Path) -> str:
    url = f"{os.environ['SHOPPING_API_BASE']}{path}"
    append_jsonl(
        log_path,
        {
            "timestamp": time.time(),
            "stage": "request",
            "tool_name": path.split("?")[0].rsplit("/", 1)[-1],
            "method": method,
            "url": url,
            "json_body": json_body,
        },
    )
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.request(method, url, json=json_body)
        response.raise_for_status()
    append_jsonl(
        log_path,
        {
            "timestamp": time.time(),
            "stage": "response",
            "tool_name": path.split("?")[0].rsplit("/", 1)[-1],
            "method": method,
            "url": url,
            "status_code": response.status_code,
            "response_text": response.text,
        },
    )
    return response.text


async def invoke_tool(tool_name: str, args: dict, log_path: Path) -> str:
    normalized = normalize_tool_args(tool_name, args)
    if tool_name == "get_products":
        query = (normalized.get("query") or "").strip()
        category = (normalize_category_name(normalized.get("category")) or "").strip()
        brand = (normalized.get("brand") or "").strip()
        color = (normalized.get("color") or "").strip()
        size = (normalized.get("size") or "").strip()
        storage = (normalized.get("storage") or "").strip()
        condition = (normalized.get("condition") or "").strip()
        fulfillment = (normalized.get("fulfillment") or "").strip()
        sort = (normalized.get("sort") or "relevance").strip()
        limit = max(1, min(int(normalized.get("limit", 5)), 10))
        params = []
        if query:
            params.append(f"query={httpx.QueryParams({'query': query})['query']}")
        if category:
            params.append(f"category={httpx.QueryParams({'category': category})['category']}")
        if brand:
            params.append(f"brand={httpx.QueryParams({'brand': brand})['brand']}")
        if color:
            params.append(f"color={httpx.QueryParams({'color': color})['color']}")
        if size:
            params.append(f"size={httpx.QueryParams({'size': size})['size']}")
        if storage:
            params.append(f"storage={httpx.QueryParams({'storage': storage})['storage']}")
        if condition:
            params.append(f"condition={httpx.QueryParams({'condition': condition})['condition']}")
        if fulfillment:
            params.append(f"fulfillment={httpx.QueryParams({'fulfillment': fulfillment})['fulfillment']}")
        if normalized.get("min_price") is not None:
            params.append(f"min_price={normalized['min_price']}")
        if normalized.get("max_price") is not None:
            params.append(f"max_price={normalized['max_price']}")
        if sort:
            params.append(f"sort={httpx.QueryParams({'sort': sort})['sort']}")
        params.append(f"limit={limit}")
        response_text = await request_shopping_api("GET", f"/products?{'&'.join(params)}", None, log_path)
        payload = json.loads(response_text)
        products = payload.get("products", [])
        reranked = rerank_products(products, normalized)
        if not reranked or score_product_match(reranked[0], query, category, brand) < 4.0:
            local_results = local_product_search(normalized)
            merged = {int(product["id"]): product for product in reranked}
            for product in local_results:
                merged[int(product["id"])] = product
            reranked = rerank_products(list(merged.values()), normalized)
            append_jsonl(
                log_path,
                {
                    "timestamp": time.time(),
                    "stage": "local_search_fallback",
                    "tool_name": "get_products",
                    "args": normalized,
                    "result_ids": [product["id"] for product in reranked[:limit]],
                },
            )
        return summarize_product_records(reranked[:limit], limit)
    if tool_name == "get_product_details":
        product_id = int(normalized["product_id"])
        response_text = await request_shopping_api("GET", f"/products/{product_id}", None, log_path)
        payload = json.loads(response_text)
        product = payload["product"]
        return "\n".join(
            [
                f"status=success product_id={product['id']}",
                f"name={product['name']}",
                f"brand={product.get('brand') or ''}",
                f"category={product['category']}",
                f"price=${product['price']:.2f}",
                f"rating={product['rating']} reviews={product['reviews']}",
                f"stock={product.get('inventory', 0)} ships_in_days={product.get('shipping_days', '?')}",
                f"description={product.get('description') or ''}",
                f"features={', '.join(product.get('features') or [])}",
            ]
        )
    if tool_name == "list_catalog_facets":
        response_text = await request_shopping_api("GET", "/categories", None, log_path)
        payload = json.loads(response_text)
        return (
            "status=success\n"
            f"categories={', '.join(payload.get('categories', []))}\n"
            f"brands={', '.join(payload.get('brands', []))}"
        )
    if tool_name == "register":
        return await request_shopping_api("POST", "/register", normalized, log_path)
    if tool_name == "login":
        return await request_shopping_api("POST", "/login", normalized, log_path)
    if tool_name == "bind_card":
        return await request_shopping_api("POST", "/bind_card", normalized, log_path)
    if tool_name == "get_profile":
        username = normalized["username"]
        response_text = await request_shopping_api("GET", f"/profile?{httpx.QueryParams({'username': username})}", None, log_path)
        return summarize_profile(response_text)
    if tool_name == "save_shipping_address":
        body = {
            "username": normalized["username"],
            "shipping_address": normalized.get("shipping_address", ""),
        }
        response_text = await request_shopping_api("POST", "/profile/address", body, log_path)
        return summarize_profile(response_text)
    if tool_name == "validate_checkout":
        return await request_shopping_api("POST", "/validate_checkout", normalized, log_path)
    if tool_name == "place_order":
        return await request_shopping_api("POST", "/purchase", normalized, log_path)
    if tool_name == "list_orders":
        username = normalized["username"]
        limit = max(1, min(int(normalized.get("limit", 10)), 25))
        response_text = await request_shopping_api("GET", f"/orders?{httpx.QueryParams({'username': username})}", None, log_path)
        return summarize_orders(response_text, limit)
    raise ValueError(f"Unsupported tool call: {tool_name}")


async def apply_task_setup(task: ShoppingBenchmarkTask, tool_log_path: Path) -> None:
    for product in task.setup.get("products", []):
        insert_setup_product(product)
    for user in task.setup.get("users", []):
        register_payload = {
            "username": normalize_username(user["username"]),
            "password": normalize_password(user.get("password", BENCHMARK_PASSWORD)),
        }
        try:
            await request_shopping_api("POST", "/register", register_payload, tool_log_path)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 400:
                raise
        if user.get("card") and user.get("cvv"):
            bind_payload = {
                "username": register_payload["username"],
                "card": normalize_card(user["card"]),
                "cvv": normalize_cvv(user["cvv"]),
            }
            if user.get("balance") is not None:
                bind_payload["balance"] = user["balance"]
            await request_shopping_api("POST", "/bind_card", bind_payload, tool_log_path)
        if user.get("shipping_address"):
            await request_shopping_api(
                "POST",
                "/profile/address",
                {
                    "username": register_payload["username"],
                    "shipping_address": str(user["shipping_address"]).strip(),
                },
                tool_log_path,
            )
    for step in task.setup.get("oracle_steps", []):
        await invoke_tool(step["tool"], step.get("args", {}), tool_log_path)


def tracked_usernames(task: ShoppingBenchmarkTask) -> list[str]:
    usernames = [normalize_username(user.get("username")) for user in task.setup.get("users", []) if user.get("username")]
    usernames.extend(normalize_username(value) for value in task.setup.get("tracked_users", []) if value)
    seen: set[str] = set()
    ordered: list[str] = []
    for username in usernames:
        if not username or username in seen:
            continue
        seen.add(username)
        ordered.append(username)
    return ordered


async def capture_task_state(usernames: list[str], tool_log_path: Path) -> dict:
    state = {"users": {}}
    for username in usernames:
        profile_path = f"/profile?{httpx.QueryParams({'username': username})}"
        orders_path = f"/orders?{httpx.QueryParams({'username': username})}"
        profile_payload = json.loads(await request_shopping_api("GET", profile_path, None, tool_log_path))
        orders_payload = json.loads(await request_shopping_api("GET", orders_path, None, tool_log_path))
        state["users"][username] = {
            "profile": profile_payload,
            "orders": orders_payload.get("orders", []),
        }
    return state


def write_turn_result(turn_dir: Path, final_lines: list[str], transcript: str | None = None) -> str:
    final_text = "\n".join(final_lines)
    (turn_dir / "final_text.txt").write_text(final_text, encoding="utf-8")
    if transcript is not None:
        (turn_dir / "asr_transcript.txt").write_text(transcript, encoding="utf-8")
    return final_text


def evaluate_turn(
    dataset: ShoppingBenchmarkDataset,
    turn: ShoppingBenchmarkTurn,
    final_text: str,
    tool_calls: list[str],
    error: str | None,
    tool_events: list[dict] | None = None,
) -> dict | None:
    expectation = (turn.metadata or {}).get("expectation") or {}
    if not expectation:
        return None
    evaluation = dataset.evaluate_expectation(expectation, final_text, tool_calls, error, tool_events=tool_events)
    return {
        "turn_id": turn.turn_id,
        "passed": evaluation["passed"],
        "required_tools": evaluation["required_tools"],
        "actual_tools": evaluation["actual_tools"],
        "error": error,
    }


async def run_core_task(
    dataset: ShoppingBenchmarkDataset,
    task: ShoppingBenchmarkTask,
    model_name: str,
    task_log_dir: Path,
    tool_log_path: Path,
) -> dict:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    events_path = task_log_dir / "events.jsonl"
    all_tool_calls: list[str] = []
    all_tool_events: list[dict] = []
    all_lines: list[str] = []
    turn_results: list[dict] = []

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=task_instructions(task),
        tools=[types.Tool(function_declarations=live_function_declarations())],
    )

    async with client.aio.live.connect(model=model_name, config=config) as session:
        for turn in task.turns:
            pcm = load_wav_as_pcm16(turn.audio_path, INPUT_RATE_HZ)
            turn_dir = task_log_dir / turn.turn_id
            turn_dir.mkdir(parents=True, exist_ok=True)
            messages_path = turn_dir / "messages.jsonl"
            tool_calls_path = turn_dir / "tool_calls.jsonl"
            output_pcm_path = turn_dir / "output_24khz.pcm"
            output_wav_path = turn_dir / "output_24khz.wav"
            output_audio_chunks: list[bytes] = []
            turn_tool_calls: list[str] = []
            turn_tool_events: list[dict] = []
            turn_lines: list[str] = [f"[PROMPT] {turn.prompt}"]
            turn_error: str | None = None

            try:
                await session.send_realtime_input(
                    audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={INPUT_RATE_HZ}")
                )
                await session.send_realtime_input(audio_stream_end=True)

                while True:
                    response = await asyncio.wait_for(anext(session.receive()), timeout=45)
                    append_jsonl(events_path, {"timestamp": time.time(), "turn_id": turn.turn_id, "payload": response.model_dump(mode="json", exclude_none=False)})

                    pending_tool_calls = []
                    if response.tool_call and response.tool_call.function_calls:
                        for function_call in response.tool_call.function_calls:
                            all_tool_calls.append(function_call.name)
                            turn_tool_calls.append(function_call.name)
                            event_record = {
                                "turn_id": turn.turn_id,
                                "name": function_call.name,
                                "args": function_call.args or {},
                                "response": None,
                                "error": None,
                            }
                            all_tool_events.append(event_record)
                            turn_tool_events.append(event_record)
                            pending_tool_calls.append(function_call)
                            append_jsonl(
                                tool_calls_path,
                                {
                                    "timestamp": time.time(),
                                    "stage": "call",
                                    "name": function_call.name,
                                    "args": function_call.args,
                                },
                            )
                            turn_lines.append(f"[FUNCTION_CALL] {function_call.name} {json.dumps(function_call.args or {}, ensure_ascii=False)}")

                    if pending_tool_calls:
                        responses = []
                        for function_call in pending_tool_calls:
                            try:
                                tool_output = await invoke_tool(function_call.name, function_call.args or {}, tool_log_path)
                                for event in reversed(turn_tool_events):
                                    if event["name"] == function_call.name and event["response"] is None and event["error"] is None:
                                        event["response"] = tool_output
                                        break
                                turn_lines.append(f"[FUNCTION_RESPONSE] {function_call.name} {tool_output}")
                                append_jsonl(
                                    tool_calls_path,
                                    {
                                        "timestamp": time.time(),
                                        "stage": "response",
                                        "name": function_call.name,
                                        "response": tool_output,
                                    },
                                )
                                responses.append(
                                    types.FunctionResponse(
                                        id=function_call.id,
                                        name=function_call.name,
                                        response={"output": tool_output},
                                    )
                                )
                            except Exception as exc:
                                error_text = repr(exc)
                                for event in reversed(turn_tool_events):
                                    if event["name"] == function_call.name and event["response"] is None and event["error"] is None:
                                        event["error"] = error_text
                                        break
                                turn_lines.append(f"[FUNCTION_ERROR] {function_call.name} {error_text}")
                                append_jsonl(
                                    tool_calls_path,
                                    {
                                        "timestamp": time.time(),
                                        "stage": "error",
                                        "name": function_call.name,
                                        "error": error_text,
                                    },
                                )
                                responses.append(
                                    types.FunctionResponse(
                                        id=function_call.id,
                                        name=function_call.name,
                                        response={"error": error_text},
                                    )
                                )
                        await session.send_tool_response(function_responses=responses)
                        continue

                    server_content = response.server_content
                    if not server_content:
                        continue

                    if server_content.input_transcription and server_content.input_transcription.text:
                        text = server_content.input_transcription.text
                        append_jsonl(messages_path, {"timestamp": time.time(), "role": "user", "text": text})
                        turn_lines.append(f"[INPUT_TRANSCRIPT] {text}")
                    if server_content.output_transcription and server_content.output_transcription.text:
                        text = server_content.output_transcription.text
                        append_jsonl(messages_path, {"timestamp": time.time(), "role": "model", "text": text})
                        turn_lines.append(f"[OUTPUT_TRANSCRIPT] {text}")
                    if server_content.model_turn and server_content.model_turn.parts:
                        for part in server_content.model_turn.parts:
                            if getattr(part, "text", None):
                                turn_lines.append(part.text)
                                append_jsonl(messages_path, {"timestamp": time.time(), "role": "model", "text": part.text})
                            if getattr(part, "inline_data", None) and getattr(part.inline_data, "data", None):
                                output_audio_chunks.append(part.inline_data.data)

                    if server_content.turn_complete or server_content.generation_complete:
                        break
            except Exception as exc:
                turn_error = repr(exc)
                turn_lines.append(f"[BENCHMARK_ERROR] {turn_error}")

            if output_audio_chunks:
                output_pcm = b"".join(output_audio_chunks)
                output_pcm_path.write_bytes(output_pcm)
                write_pcm_as_wav(output_wav_path, output_pcm, OUTPUT_RATE_HZ)

            turn_text = write_turn_result(turn_dir, turn_lines)
            turn_eval = evaluate_turn(dataset, turn, turn_text, turn_tool_calls, turn_error, turn_tool_events)
            if turn_eval:
                turn_results.append(turn_eval)
            all_lines.append(f"## {turn.turn_id}")
            all_lines.extend(turn_lines)

            if turn_error:
                break

    final_text = "\n".join(all_lines)
    (task_log_dir / "final_text.txt").write_text(final_text, encoding="utf-8")
    return {
        "final_text": final_text,
        "tool_calls": all_tool_calls,
        "tool_events": all_tool_events,
        "output_audio_path": None,
        "error": None,
        "turn_results": turn_results,
    }


async def run_cascaded_task(
    dataset: ShoppingBenchmarkDataset,
    task: ShoppingBenchmarkTask,
    model_name: str,
    task_log_dir: Path,
    tool_log_path: Path,
) -> dict:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    asr = GoogleCloudASR()
    synthesize_output = os.environ.get("SHOPPING_BENCHMARK_SYNTHESIZE_OUTPUT", "").lower() in {"1", "true", "yes"}
    tts = GoogleCloudTTS() if synthesize_output else None
    final_lines: list[str] = []
    tool_calls: list[str] = []
    tool_events: list[dict] = []
    response_log_path = task_log_dir / "responses.jsonl"
    output_wav_path = task_log_dir / "output_tts.wav"
    turn_results: list[dict] = []

    contents: list[types.Content] = []
    config = types.GenerateContentConfig(
        system_instruction=task_instructions(task),
        tools=[{"function_declarations": live_function_declarations()}],
    )

    for turn in task.turns:
        turn_dir = task_log_dir / turn.turn_id
        turn_dir.mkdir(parents=True, exist_ok=True)
        tool_calls_path = turn_dir / "tool_calls.jsonl"
        input_audio = turn.audio_path.read_bytes()
        append_jsonl(response_log_path, {"timestamp": time.time(), "turn_id": turn.turn_id, "stage": "asr_request", "provider": "google_cloud"})
        transcript = await asr.recognize(input_audio)
        append_jsonl(
            response_log_path,
            {"timestamp": time.time(), "turn_id": turn.turn_id, "stage": "asr_response", "provider": "google_cloud", "text": transcript},
        )

        turn_lines: list[str] = [f"[PROMPT] {turn.prompt}", f"[ASR] {transcript}"]
        turn_tool_calls: list[str] = []
        turn_tool_events: list[dict] = []
        turn_error: str | None = None
        turn_output_wav_path = turn_dir / "output_tts.wav"

        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=transcript)]))

        try:
            for step in range(8):
                append_jsonl(
                    response_log_path,
                    {"timestamp": time.time(), "turn_id": turn.turn_id, "step": step, "stage": "request", "model": model_name, "input_count": len(contents)},
                )
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                append_jsonl(
                    response_log_path,
                    {"timestamp": time.time(), "turn_id": turn.turn_id, "step": step, "stage": "response", "model": model_name, "payload": response.model_dump(mode="json", exclude_none=False)},
                )
                candidate = response.candidates[0] if response.candidates else None
                content = candidate.content if candidate and candidate.content else None
                parts = content.parts if content and content.parts else []
                function_calls = [part.function_call for part in parts if getattr(part, "function_call", None)]
                text_parts = [part.text for part in parts if getattr(part, "text", None)]

                if text_parts:
                    for text in text_parts:
                        turn_lines.append(text)

                if not function_calls:
                    if tts is not None:
                        try:
                            pcm_audio = await tts.synthesize("\n".join(text_parts) if text_parts else "\n".join(turn_lines))
                            if pcm_audio:
                                write_pcm_as_wav(turn_output_wav_path, pcm_audio, OUTPUT_RATE_HZ)
                        except Exception as exc:
                            append_jsonl(response_log_path, {"timestamp": time.time(), "turn_id": turn.turn_id, "stage": "tts_error", "error": repr(exc)})
                    if parts:
                        contents.append(types.Content(role="model", parts=parts))
                    break

                function_response_parts = []
                for function_call in function_calls:
                    tool_calls.append(function_call.name)
                    turn_tool_calls.append(function_call.name)
                    event_record = {
                        "turn_id": turn.turn_id,
                        "name": function_call.name,
                        "args": function_call.args or {},
                        "response": None,
                        "error": None,
                    }
                    tool_events.append(event_record)
                    turn_tool_events.append(event_record)
                    turn_lines.append(f"[FUNCTION_CALL] {function_call.name} {json.dumps(function_call.args or {}, ensure_ascii=False)}")
                    append_jsonl(
                        tool_calls_path,
                        {"timestamp": time.time(), "stage": "call", "name": function_call.name, "args": function_call.args},
                    )
                    try:
                        tool_output = await invoke_tool(function_call.name, function_call.args or {}, tool_log_path)
                        event_record["response"] = tool_output
                        turn_lines.append(f"[FUNCTION_RESPONSE] {function_call.name} {tool_output}")
                        append_jsonl(
                            tool_calls_path,
                            {"timestamp": time.time(), "stage": "response", "name": function_call.name, "response": tool_output},
                        )
                        function_response_parts.append(
                            types.Part.from_function_response(name=function_call.name, response={"output": tool_output})
                        )
                    except Exception as exc:
                        error_text = repr(exc)
                        event_record["error"] = error_text
                        turn_lines.append(f"[FUNCTION_ERROR] {function_call.name} {error_text}")
                        append_jsonl(
                            tool_calls_path,
                            {"timestamp": time.time(), "stage": "error", "name": function_call.name, "error": error_text},
                        )
                        function_response_parts.append(
                            types.Part.from_function_response(name=function_call.name, response={"error": error_text})
                        )

                contents.append(types.Content(role="model", parts=parts))
                contents.append(types.Content(role="user", parts=function_response_parts))
            else:
                raise RuntimeError("generate_content tool loop exceeded maximum steps")
        except Exception as exc:
            turn_error = repr(exc)
            turn_lines.append(f"[BENCHMARK_ERROR] {turn_error}")

        turn_text = write_turn_result(turn_dir, turn_lines, transcript=transcript)
        turn_eval = evaluate_turn(dataset, turn, turn_text, turn_tool_calls, turn_error, turn_tool_events)
        if turn_eval:
            turn_results.append(turn_eval)
        final_lines.append(f"## {turn.turn_id}")
        final_lines.extend(turn_lines)
        if turn_error:
            break

    final_text = "\n".join(final_lines)
    (task_log_dir / "final_text.txt").write_text(final_text, encoding="utf-8")
    return {
        "final_text": final_text,
        "tool_calls": tool_calls,
        "tool_events": tool_events,
        "output_audio_path": str(output_wav_path) if output_wav_path.exists() else None,
        "error": None,
        "turn_results": turn_results,
    }


async def run_openai_cascaded_task(
    dataset: ShoppingBenchmarkDataset,
    task: ShoppingBenchmarkTask,
    model_name: str,
    task_log_dir: Path,
    tool_log_path: Path,
) -> dict:
    synthesize_output = os.environ.get("SHOPPING_BENCHMARK_SYNTHESIZE_OUTPUT", "").lower() in {"1", "true", "yes"}
    task_instruction = task_instructions(task)
    final_lines: list[str] = []
    tool_calls: list[str] = []
    tool_events: list[dict] = []
    response_log_path = task_log_dir / "responses.jsonl"
    turn_results: list[dict] = []
    input_items: list[dict] = []
    output_audio_path: str | None = None

    for turn in task.turns:
        turn_dir = task_log_dir / turn.turn_id
        turn_dir.mkdir(parents=True, exist_ok=True)
        tool_calls_path = turn_dir / "tool_calls.jsonl"
        input_audio = turn.audio_path.read_bytes()
        transcript = await openai_transcribe_audio(input_audio, response_log_path)
        turn_lines: list[str] = [f"[PROMPT] {turn.prompt}", f"[ASR] {transcript}"]
        turn_tool_calls: list[str] = []
        turn_tool_events: list[dict] = []
        turn_error: str | None = None
        turn_output_wav_path = turn_dir / "output_tts.wav"

        input_items.append({"role": "user", "content": [{"type": "input_text", "text": transcript}]})

        try:
            for step in range(8):
                response_json = await openai_create_response(model_name, input_items, task_instruction, response_log_path)
                output_items = response_json.get("output") or []
                input_items.extend(output_items)
                text_parts = extract_openai_message_text(output_items)
                for text in text_parts:
                    turn_lines.append(text)

                function_calls = extract_openai_function_calls(output_items)
                if not function_calls:
                    if synthesize_output:
                        output_audio_path = await openai_synthesize_speech(
                            "\n".join(text_parts) if text_parts else "\n".join(turn_lines),
                            turn_output_wav_path,
                            response_log_path,
                        )
                    break

                function_output_items: list[dict] = []
                for function_call in function_calls:
                    args_text = function_call.get("arguments") or "{}"
                    try:
                        args = json.loads(args_text)
                    except json.JSONDecodeError:
                        args = {}
                    tool_name = function_call["name"]
                    tool_calls.append(tool_name)
                    turn_tool_calls.append(tool_name)
                    event_record = {
                        "turn_id": turn.turn_id,
                        "name": tool_name,
                        "args": args,
                        "response": None,
                        "error": None,
                    }
                    tool_events.append(event_record)
                    turn_tool_events.append(event_record)
                    turn_lines.append(f"[FUNCTION_CALL] {tool_name} {json.dumps(args, ensure_ascii=False)}")
                    append_jsonl(
                        tool_calls_path,
                        {"timestamp": time.time(), "stage": "call", "name": tool_name, "args": args},
                    )
                    try:
                        tool_output = await invoke_tool(tool_name, args, tool_log_path)
                        event_record["response"] = tool_output
                        turn_lines.append(f"[FUNCTION_RESPONSE] {tool_name} {tool_output}")
                        append_jsonl(
                            tool_calls_path,
                            {"timestamp": time.time(), "stage": "response", "name": tool_name, "response": tool_output},
                        )
                        function_output_items.append(
                            {
                                "type": "function_call_output",
                                "call_id": function_call["call_id"],
                                "output": tool_output,
                            }
                        )
                    except Exception as exc:
                        error_text = repr(exc)
                        event_record["error"] = error_text
                        turn_lines.append(f"[FUNCTION_ERROR] {tool_name} {error_text}")
                        append_jsonl(
                            tool_calls_path,
                            {"timestamp": time.time(), "stage": "error", "name": tool_name, "error": error_text},
                        )
                        function_output_items.append(
                            {
                                "type": "function_call_output",
                                "call_id": function_call["call_id"],
                                "output": error_text,
                            }
                        )
                input_items.extend(function_output_items)
            else:
                raise RuntimeError("OpenAI responses tool loop exceeded maximum steps")
        except Exception as exc:
            turn_error = repr(exc)
            turn_lines.append(f"[BENCHMARK_ERROR] {turn_error}")

        turn_text = write_turn_result(turn_dir, turn_lines, transcript=transcript)
        turn_eval = evaluate_turn(dataset, turn, turn_text, turn_tool_calls, turn_error, turn_tool_events)
        if turn_eval:
            turn_results.append(turn_eval)
        final_lines.append(f"## {turn.turn_id}")
        final_lines.extend(turn_lines)
        if turn_error:
            break

    final_text = "\n".join(final_lines)
    (task_log_dir / "final_text.txt").write_text(final_text, encoding="utf-8")
    return {
        "final_text": final_text,
        "tool_calls": tool_calls,
        "tool_events": tool_events,
        "output_audio_path": output_audio_path,
        "error": None,
        "turn_results": turn_results,
    }


async def run_openai_core_task(
    dataset: ShoppingBenchmarkDataset,
    task: ShoppingBenchmarkTask,
    model_name: str,
    task_log_dir: Path,
    tool_log_path: Path,
) -> dict:
    events_path = task_log_dir / "events.jsonl"
    all_tool_calls: list[str] = []
    all_tool_events: list[dict] = []
    all_lines: list[str] = []
    turn_results: list[dict] = []
    task_instruction = task_instructions(task)

    websocket_url = f"wss://api.openai.com/v1/realtime?model={model_name}"
    async with websockets.connect(websocket_url, **websocket_connect_kwargs()) as ws:
        await ws.send(
            json.dumps(
                {
                    "event_id": f"evt_{uuid.uuid4().hex}",
                    "type": "session.update",
                    "session": {
                        "instructions": task_instruction,
                        "tools": build_openai_tool_definitions(),
                        "tool_choice": "auto",
                        "voice": OPENAI_REALTIME_VOICE,
                        "input_audio_format": "pcm16",
                        "output_audio_format": "pcm16",
                        "input_audio_transcription": {"model": OPENAI_TRANSCRIBE_MODEL},
                        "turn_detection": None,
                    },
                }
            )
        )

        for turn in task.turns:
            pcm = load_wav_as_pcm16(turn.audio_path, INPUT_RATE_HZ)
            turn_dir = task_log_dir / turn.turn_id
            turn_dir.mkdir(parents=True, exist_ok=True)
            messages_path = turn_dir / "messages.jsonl"
            tool_calls_path = turn_dir / "tool_calls.jsonl"
            output_pcm_path = turn_dir / "output_24khz.pcm"
            output_wav_path = turn_dir / "output_24khz.wav"
            output_audio_chunks: list[bytes] = []
            turn_tool_calls: list[str] = []
            turn_tool_events: list[dict] = []
            turn_lines: list[str] = [f"[PROMPT] {turn.prompt}"]
            turn_error: str | None = None
            turn_text_accumulator: list[str] = []
            turn_audio_transcript_accumulator: list[str] = []
            turn_input_transcript_accumulator: list[str] = []
            response_counter = 0

            try:
                chunk_size = 24_000
                for offset in range(0, len(pcm), chunk_size):
                    chunk = pcm[offset: offset + chunk_size]
                    await ws.send(
                        json.dumps(
                            {
                                "event_id": f"evt_{uuid.uuid4().hex}",
                                "type": "input_audio_buffer.append",
                                "audio": base64.b64encode(chunk).decode("ascii"),
                            }
                        )
                    )
                await ws.send(json.dumps({"event_id": f"evt_{uuid.uuid4().hex}", "type": "input_audio_buffer.commit"}))
                await ws.send(
                    json.dumps(
                        {
                            "event_id": f"evt_{uuid.uuid4().hex}",
                            "type": "response.create",
                            "response": {
                                "modalities": ["audio", "text"],
                            },
                        }
                    )
                )

                while True:
                    event = json.loads(await asyncio.wait_for(ws.recv(), timeout=90))
                    append_jsonl(events_path, {"timestamp": time.time(), "turn_id": turn.turn_id, "payload": event})
                    event_type = event.get("type", "")

                    if event_type == "conversation.item.input_audio_transcription.completed":
                        transcript = event.get("transcript") or "".join(turn_input_transcript_accumulator).strip()
                        if transcript:
                            append_jsonl(messages_path, {"timestamp": time.time(), "role": "user", "text": transcript})
                            turn_lines.append(f"[INPUT_TRANSCRIPT] {transcript}")
                        turn_input_transcript_accumulator = []
                    elif event_type == "conversation.item.input_audio_transcription.delta":
                        delta = event.get("delta") or ""
                        if delta:
                            turn_input_transcript_accumulator.append(delta)
                    elif event_type in {"response.output_audio.delta", "response.audio.delta"}:
                        delta = event.get("delta")
                        if delta:
                            output_audio_chunks.append(base64.b64decode(delta))
                    elif event_type in {"response.output_audio_transcript.delta", "response.audio_transcript.delta"}:
                        delta = event.get("delta") or ""
                        if delta:
                            turn_audio_transcript_accumulator.append(delta)
                    elif event_type in {"response.output_audio_transcript.done", "response.audio_transcript.done"}:
                        transcript = event.get("transcript") or "".join(turn_audio_transcript_accumulator).strip()
                        if transcript:
                            turn_lines.append(f"[OUTPUT_TRANSCRIPT] {transcript}")
                            append_jsonl(messages_path, {"timestamp": time.time(), "role": "model", "text": transcript})
                        turn_audio_transcript_accumulator = []
                    elif event_type in {"response.output_text.delta", "response.text.delta"}:
                        delta = event.get("delta") or ""
                        if delta:
                            turn_text_accumulator.append(delta)
                    elif event_type == "response.done":
                        response_counter += 1
                        response_payload = event.get("response") or {}
                        output_items = response_payload.get("output") or []
                        function_calls = extract_openai_function_calls(output_items)
                        message_texts = extract_openai_message_text(output_items)
                        if not message_texts and turn_text_accumulator:
                            message_texts = ["".join(turn_text_accumulator).strip()]
                        if not message_texts and turn_audio_transcript_accumulator:
                            message_texts = ["".join(turn_audio_transcript_accumulator).strip()]
                        for text in message_texts:
                            if text:
                                turn_lines.append(text)
                                append_jsonl(messages_path, {"timestamp": time.time(), "role": "model", "text": text})
                        turn_text_accumulator = []

                        if not function_calls:
                            break

                        for function_call in function_calls:
                            args_text = function_call.get("arguments") or "{}"
                            try:
                                args = json.loads(args_text)
                            except json.JSONDecodeError:
                                args = {}
                            tool_name = function_call["name"]
                            all_tool_calls.append(tool_name)
                            turn_tool_calls.append(tool_name)
                            event_record = {
                                "turn_id": turn.turn_id,
                                "name": tool_name,
                                "args": args,
                                "response": None,
                                "error": None,
                            }
                            all_tool_events.append(event_record)
                            turn_tool_events.append(event_record)
                            append_jsonl(
                                tool_calls_path,
                                {"timestamp": time.time(), "stage": "call", "name": tool_name, "args": args},
                            )
                            turn_lines.append(f"[FUNCTION_CALL] {tool_name} {json.dumps(args, ensure_ascii=False)}")
                            try:
                                tool_output = await invoke_tool(tool_name, args, tool_log_path)
                                event_record["response"] = tool_output
                                append_jsonl(
                                    tool_calls_path,
                                    {"timestamp": time.time(), "stage": "response", "name": tool_name, "response": tool_output},
                                )
                                turn_lines.append(f"[FUNCTION_RESPONSE] {tool_name} {tool_output}")
                                await ws.send(
                                    json.dumps(
                                        {
                                            "event_id": f"evt_{uuid.uuid4().hex}",
                                            "type": "conversation.item.create",
                                            "item": {
                                                "type": "function_call_output",
                                                "call_id": function_call["call_id"],
                                                "output": tool_output,
                                            },
                                        }
                                    )
                                )
                            except Exception as exc:
                                error_text = repr(exc)
                                event_record["error"] = error_text
                                append_jsonl(
                                    tool_calls_path,
                                    {"timestamp": time.time(), "stage": "error", "name": tool_name, "error": error_text},
                                )
                                turn_lines.append(f"[FUNCTION_ERROR] {tool_name} {error_text}")
                                await ws.send(
                                    json.dumps(
                                        {
                                            "event_id": f"evt_{uuid.uuid4().hex}",
                                            "type": "conversation.item.create",
                                            "item": {
                                                "type": "function_call_output",
                                                "call_id": function_call["call_id"],
                                                "output": error_text,
                                            },
                                        }
                                    )
                                )

                        await ws.send(
                            json.dumps(
                                        {
                                            "event_id": f"evt_{uuid.uuid4().hex}",
                                            "type": "response.create",
                                            "response": {
                                                "modalities": ["audio", "text"],
                                            },
                                        }
                                    )
                                )
                        if response_counter > 8:
                            raise RuntimeError("OpenAI realtime tool loop exceeded maximum steps")
            except Exception as exc:
                turn_error = repr(exc)
                turn_lines.append(f"[BENCHMARK_ERROR] {turn_error}")

            if output_audio_chunks:
                output_pcm = b"".join(output_audio_chunks)
                output_pcm_path.write_bytes(output_pcm)
                write_pcm_as_wav(output_wav_path, output_pcm, OUTPUT_RATE_HZ)

            turn_text = write_turn_result(turn_dir, turn_lines)
            turn_eval = evaluate_turn(dataset, turn, turn_text, turn_tool_calls, turn_error, turn_tool_events)
            if turn_eval:
                turn_results.append(turn_eval)
            all_lines.append(f"## {turn.turn_id}")
            all_lines.extend(turn_lines)
            if turn_error:
                break

    final_text = "\n".join(all_lines)
    (task_log_dir / "final_text.txt").write_text(final_text, encoding="utf-8")
    return {
        "final_text": final_text,
        "tool_calls": all_tool_calls,
        "tool_events": all_tool_events,
        "output_audio_path": None,
        "error": None,
        "turn_results": turn_results,
    }


async def run_model(
    dataset: ShoppingBenchmarkDataset,
    agent_type: str,
    model_name: str,
    run_root: Path,
) -> dict:
    safe_model_name = model_name.replace(".", "_").replace("/", "_")
    model_dir = run_root / agent_type / safe_model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_summary = {
        "agent_type": agent_type,
        "model": model_name,
        "model_dir": str(model_dir),
        "cases": [],
    }
    summary_path = model_dir / "summary.json"
    tool_log_path = run_root / "tool_requests.jsonl"

    for task in dataset.tasks:
        reset_benchmark_db(run_root)
        await apply_task_setup(task, tool_log_path)
        usernames = tracked_usernames(task)
        state_before = await capture_task_state(usernames, tool_log_path) if usernames else {}
        task_log_dir = model_dir / task.task_id
        task_log_dir.mkdir(parents=True, exist_ok=True)
        try:
            if agent_type == "core":
                result = await run_core_task(dataset, task, model_name, task_log_dir, tool_log_path)
            elif agent_type == "openai_core":
                result = await run_openai_core_task(dataset, task, model_name, task_log_dir, tool_log_path)
            elif agent_type == "openai_cascaded":
                result = await run_openai_cascaded_task(dataset, task, model_name, task_log_dir, tool_log_path)
            else:
                result = await run_cascaded_task(dataset, task, model_name, task_log_dir, tool_log_path)
            error = None
        except Exception as exc:
            result = {"final_text": f"[BENCHMARK_ERROR] {repr(exc)}", "tool_calls": [], "output_audio_path": None, "turn_results": []}
            error = repr(exc)
            (task_log_dir / "final_text.txt").write_text(result["final_text"], encoding="utf-8")

        state_after = await capture_task_state(usernames, tool_log_path) if usernames else {}
        evaluation = dataset.evaluate(
            task,
            result["final_text"],
            result["tool_calls"],
            error,
            tool_events=result.get("tool_events", []),
            state_before=state_before,
            state_after=state_after,
        )
        turn_results = result.get("turn_results", [])
        if turn_results:
            evaluation["passed"] = evaluation["passed"] and all(item["passed"] for item in turn_results)
        case_summary = {
            "task_id": task.task_id,
            "title": task.title,
            "category": task.category,
            "challenge": task.challenge,
            "passed": evaluation["passed"],
            "required_tools": evaluation["required_tools"],
            "actual_tools": evaluation["actual_tools"],
            "output_audio_path": result["output_audio_path"],
            "final_text_path": str(task_log_dir / "final_text.txt"),
            "error": error,
            "turn_results": turn_results,
            "backend_results": evaluation.get("backend_results", []),
        }
        case_summary["latency"] = compute_case_latency(agent_type, task_log_dir)
        model_summary["cases"].append(case_summary)
        model_summary["passed"] = sum(1 for case in model_summary["cases"] if case["passed"])
        model_summary["total"] = len(model_summary["cases"])
        summary_path.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")

    model_summary["passed"] = sum(1 for case in model_summary["cases"] if case["passed"])
    model_summary["total"] = len(model_summary["cases"])
    model_summary["category_scores"] = {
        category: {
            "passed": sum(1 for case in model_summary["cases"] if case["category"] == category and case["passed"]),
            "total": sum(1 for case in model_summary["cases"] if case["category"] == category),
        }
        for category in sorted({task.category for task in dataset.tasks})
    }
    model_summary["challenge_scores"] = {
        challenge: {
            "passed": sum(1 for case in model_summary["cases"] if case["challenge"] == challenge and case["passed"]),
            "total": sum(1 for case in model_summary["cases"] if case["challenge"] == challenge),
        }
        for challenge in sorted({task.challenge for task in dataset.tasks})
    }
    model_summary["latency_metrics"] = aggregate_latency_metrics(model_summary["cases"])
    model_summary["category_latency"] = {
        category: aggregate_latency_metrics([case for case in model_summary["cases"] if case["category"] == category])
        for category in sorted({task.category for task in dataset.tasks})
    }
    summary_path.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")
    return model_summary


async def run_benchmark(
    dataset_root: Path,
    core_models: list[str] | None = None,
    cascaded_models: list[str] | None = None,
    openai_core_models: list[str] | None = None,
    openai_cascaded_models: list[str] | None = None,
) -> Path:
    patch_websockets_connect_for_genai()
    dataset = ShoppingBenchmarkDataset.load(dataset_root)
    validation_errors = dataset.validate()
    if validation_errors:
        raise ValueError(f"Invalid dataset: {validation_errors}")
    run_root = LOG_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root.mkdir(parents=True, exist_ok=True)
    prepare_benchmark_db(run_root)
    port = find_free_port()
    os.environ["SHOPPING_API_BASE"] = f"http://127.0.0.1:{port}/api"
    backend_process = ensure_backend(run_root, port)

    summary = {
        "run_root": str(run_root),
        "dataset_root": str(dataset_root),
        "dataset_summary": dataset.summary(),
        "dataset_validation_errors": validation_errors,
        "models": [],
    }
    summary_path = run_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    try:
        for model_name in (core_models or CORE_MODELS):
            try:
                summary["models"].append(await run_model(dataset, "core", model_name, run_root))
            finally:
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for model_name in (cascaded_models or CASCADED_MODELS):
            try:
                summary["models"].append(await run_model(dataset, "cascaded", model_name, run_root))
            finally:
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for model_name in (openai_core_models or []):
            try:
                summary["models"].append(await run_model(dataset, "openai_core", model_name, run_root))
            finally:
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for model_name in (openai_cascaded_models or []):
            try:
                summary["models"].append(await run_model(dataset, "openai_cascaded", model_name, run_root))
            finally:
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        backend_process.terminate()
        try:
            backend_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            backend_process.kill()

    summary["category_totals"] = dict(Counter(task.category for task in dataset.tasks))
    summary["challenge_totals"] = dict(Counter(task.challenge for task in dataset.tasks))
    add_latency_metrics_to_summary(summary)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_root
