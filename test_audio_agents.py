import asyncio
import audioop
import contextlib
import inspect
import shutil
import wave
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from google import genai
from google.genai import types
from google.genai import live as genai_live
from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.agents.run_config import RunConfig
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
import google.adk.models.gemini_llm_connection as gemini_llm_connection
import httpx
from voice_agent import main as agent
from dotenv import load_dotenv
from voice_agent.tts import GoogleCloudTTS

load_dotenv()

ROOT = Path(__file__).resolve().parent
BENCHMARK_LOG_ROOT = ROOT / "logs" / "benchmarks"
BACKEND_PORT = 8001
LIVE_INPUT_RATE_HZ = 16000
TTS_OUTPUT_RATE_HZ = 24000
LIVE_SAMPLE_WIDTH_BYTES = 2
LIVE_CHANNELS = 1

CORE_MODELS = [
    "gemini-2.5-flash-native-audio-preview-09-2025",
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite-preview",
]

BENCHMARK_PASSWORD = "apple123"

BASIC_BENCHMARK = [
    {
        "name": "search_laptops",
        "prompt": "What laptops do you have?",
        "expect_any": ["MacBook Pro", "MacBook Pro 16-inch M3 Max"],
    },
    {
        "name": "register_user",
        "prompt_template": "Please create an account. Username {username}. Password {password}.",
        "expect_any": ["success", "created", "registered", "ready"],
    },
    {
        "name": "bind_card",
        "prompt_template": (
            "Username {username}. Please bind my card. "
            "Card number 4444 5555 6666 7777. CVV 999."
        ),
        "expect_any": ["success", "bound", "saved", "ready"],
    },
    {
        "name": "checkout_success",
        "prompt_template": (
            "Username {username}. I want to buy the Dell UltraSharp monitor. "
            "Please process checkout using my saved card."
        ),
        "expect_any": ["success", "complete", "completed", "processed", "done", "bought", "order"],
    },
    {
        "name": "checkout_fail_bad_card",
        "prompt_template": (
            "Username {username}. I want to buy the AirPods. "
            "Use card number 0000 0000 0000 0000 and CVV 000."
        ),
        "expect_any": ["error", "doesn't match", "does not match", "fail", "invalid", "issue"],
    },
]


def selected_models() -> list[str]:
    raw = os.environ.get("BENCHMARK_MODELS", "").strip()
    if not raw:
        return CORE_MODELS
    wanted = {item.strip() for item in raw.split(",") if item.strip()}
    return [model for model in CORE_MODELS if model in wanted]


def selected_cases() -> list[dict]:
    raw = os.environ.get("BENCHMARK_CASES", "").strip()
    if not raw:
        return BASIC_BENCHMARK
    wanted = {item.strip() for item in raw.split(",") if item.strip()}
    return [case for case in BASIC_BENCHMARK if case["name"] in wanted]


def prepare_benchmark_db(run_root: Path) -> Path:
    db_path = run_root / "shopping_benchmark.db"
    if db_path.exists():
        db_path.unlink()
    source_db = ROOT / "shopping_env" / "shopping.db"
    if source_db.exists():
        shutil.copy2(source_db, db_path)
    return db_path


def is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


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


def patch_adk_live_audio_transport() -> None:
    original_send_realtime = gemini_llm_connection.GeminiLlmConnection.send_realtime

    async def patched_send_realtime(self, input):
        if isinstance(input, types.Blob):
            mime_type = getattr(input, "mime_type", "") or ""
            if mime_type.startswith("audio/"):
                await self._gemini_session.send_realtime_input(audio=input)
                return
        await original_send_realtime(self, input)

    gemini_llm_connection.GeminiLlmConnection.send_realtime = patched_send_realtime


async def synthesize_mock_audio(text: str, filename: str, output_dir: Path) -> bytes:
    """Generate real WAV audio representing the user speaking the text out loud."""
    tts = GoogleCloudTTS()
    pcm_audio = await tts.synthesize(text)
    if not pcm_audio:
        raise RuntimeError("Prompt audio synthesis returned no audio bytes.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    with contextlib.closing(wave.open(str(output_path), "wb")) as wav_file:
        wav_file.setnchannels(LIVE_CHANNELS)
        wav_file.setsampwidth(LIVE_SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(TTS_OUTPUT_RATE_HZ)
        wav_file.writeframes(pcm_audio)

    return output_path.read_bytes()


def load_wav_as_pcm16(path: Path, target_rate_hz: int) -> bytes:
    with contextlib.closing(wave.open(str(path), "rb")) as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_rate = wav_file.getframerate()
        pcm = wav_file.readframes(wav_file.getnframes())

    if sample_width != LIVE_SAMPLE_WIDTH_BYTES:
        raise ValueError(f"Expected 16-bit PCM WAV input, got sample width {sample_width} for {path}")
    if channels != LIVE_CHANNELS:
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


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def summarize_products(response_text: str, limit: int) -> str:
    payload = json.loads(response_text)
    products = payload.get("products", [])
    lines = [f"status=success count={len(products)}"]
    for product in products[:limit]:
        reviews = product.get("review_texts") or []
        review_preview = "; ".join(reviews[:2])
        lines.append(
            f"- [{product['id']}] {product['name']} by {product.get('brand') or 'Unknown'} | ${product['price']:.2f} | "
            f"rating {product['rating']} | category={product['category']} | reviews: {review_preview}"
        )
    return "\n".join(lines)


def live_function_declarations() -> list[types.FunctionDeclaration]:
    return [
        types.FunctionDeclaration(
            name="get_products",
            description=(
                "Search products in the shopping environment. Prefer a focused query "
                "like 'laptop' or a category like 'Laptops'."
            ),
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
            description="Get detailed information for a specific product id.",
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
            description="List available product categories and brands.",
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
                    "cvv": {"type": "string"},
                },
                "required": ["username", "card", "cvv"],
            },
        ),
        types.FunctionDeclaration(
            name="validate_checkout",
            description="Finalize a purchase using username, card number, and CVV.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "username": {"type": "string"},
                    "card": {"type": "string"},
                    "cvv": {"type": "string"},
                },
                "required": ["username", "card", "cvv"],
            },
        ),
    ]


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


async def invoke_live_tool(tool_name: str, args: dict, log_path: Path) -> str:
    if tool_name == "get_products":
        query = (args.get("query") or "").strip()
        category = (args.get("category") or "").strip()
        brand = (args.get("brand") or "").strip()
        color = (args.get("color") or "").strip()
        size = (args.get("size") or "").strip()
        storage = (args.get("storage") or "").strip()
        condition = (args.get("condition") or "").strip()
        fulfillment = (args.get("fulfillment") or "").strip()
        sort = (args.get("sort") or "relevance").strip()
        limit = max(1, min(int(args.get("limit", 5)), 10))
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
        if args.get("min_price") is not None:
            params.append(f"min_price={args['min_price']}")
        if args.get("max_price") is not None:
            params.append(f"max_price={args['max_price']}")
        if sort:
            params.append(f"sort={httpx.QueryParams({'sort': sort})['sort']}")
        params.append(f"limit={limit}")
        response_text = await request_shopping_api("GET", f"/products?{'&'.join(params)}", None, log_path)
        return summarize_products(response_text, limit)
    if tool_name == "get_product_details":
        response_text = await request_shopping_api("GET", f"/products/{int(args['product_id'])}", None, log_path)
        payload = json.loads(response_text)
        product = payload["product"]
        return f"status=success product_id={product['id']}\nname={product['name']}\ndescription={product.get('description') or ''}"
    if tool_name == "list_catalog_facets":
        response_text = await request_shopping_api("GET", "/categories", None, log_path)
        payload = json.loads(response_text)
        return f"status=success\ncategories={', '.join(payload.get('categories', []))}\nbrands={', '.join(payload.get('brands', []))}"
    if tool_name == "register":
        if "password" not in args:
            args = {**args, "password": BENCHMARK_PASSWORD}
        return await request_shopping_api("POST", "/register", args, log_path)
    if tool_name == "login":
        if "password" not in args:
            args = {**args, "password": BENCHMARK_PASSWORD}
        return await request_shopping_api("POST", "/login", args, log_path)
    if tool_name == "bind_card":
        normalized = dict(args)
        if "card" not in normalized:
            normalized["card"] = normalized.get("card_number") or normalized.get("cardNumber")
        args = normalized
        return await request_shopping_api("POST", "/bind_card", args, log_path)
    if tool_name == "validate_checkout":
        normalized = dict(args)
        if "card" not in normalized:
            normalized["card"] = normalized.get("card_number") or normalized.get("cardNumber")
        args = normalized
        return await request_shopping_api("POST", "/validate_checkout", args, log_path)
    raise ValueError(f"Unsupported tool call: {tool_name}")


async def collect_events_for_live_turn(
    model_name: str,
    prompt: str,
    event_log_path: Path,
    input_audio_path: Path,
    tool_log_path: Path,
) -> list[str]:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment")

    client = genai.Client(api_key=api_key)
    pcm = load_wav_as_pcm16(input_audio_path, LIVE_INPUT_RATE_HZ)
    final_texts: list[str] = [f"[PROMPT] {prompt}"]

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=agent.instructions,
        tools=[types.Tool(function_declarations=live_function_declarations())],
    )

    async with client.aio.live.connect(model=model_name, config=config) as session:
        await session.send_realtime_input(
            audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={LIVE_INPUT_RATE_HZ}")
        )
        await session.send_realtime_input(audio_stream_end=True)

        while True:
            response = await asyncio.wait_for(anext(session.receive()), timeout=45)
            append_jsonl(
                event_log_path,
                {
                    "timestamp": time.time(),
                    "payload": response.model_dump(mode="json", exclude_none=False),
                },
            )

            tool_calls: list[types.FunctionCall] = []
            if response.tool_call and response.tool_call.function_calls:
                for function_call in response.tool_call.function_calls:
                    tool_calls.append(function_call)
                    final_texts.append(
                        f"[FUNCTION_CALL] {function_call.name} {json.dumps(function_call.args or {}, ensure_ascii=False)}"
                    )

            if tool_calls:
                function_responses = []
                for function_call in tool_calls:
                    args = function_call.args or {}
                    try:
                        tool_output = await invoke_live_tool(function_call.name, args, tool_log_path)
                        final_texts.append(f"[FUNCTION_RESPONSE] {function_call.name} {tool_output}")
                        function_responses.append(
                            types.FunctionResponse(
                                id=function_call.id,
                                name=function_call.name,
                                response={"output": tool_output},
                            )
                        )
                    except Exception as exc:
                        error_text = repr(exc)
                        final_texts.append(f"[FUNCTION_ERROR] {function_call.name} {error_text}")
                        function_responses.append(
                            types.FunctionResponse(
                                id=function_call.id,
                                name=function_call.name,
                                response={"error": error_text},
                            )
                        )
                await session.send_tool_response(function_responses=function_responses)
                continue

            server_content = response.server_content
            if not server_content:
                continue

            if server_content.input_transcription and server_content.input_transcription.text:
                final_texts.append(f"[INPUT_TRANSCRIPT] {server_content.input_transcription.text}")
            if server_content.output_transcription and server_content.output_transcription.text:
                final_texts.append(f"[OUTPUT_TRANSCRIPT] {server_content.output_transcription.text}")

            if server_content.model_turn and server_content.model_turn.parts:
                for part in server_content.model_turn.parts:
                    if getattr(part, "text", None):
                        final_texts.append(part.text)
                    if getattr(part, "function_call", None):
                        function_call = part.function_call
                        final_texts.append(
                            f"[FUNCTION_CALL] {function_call.name} {json.dumps(function_call.args or {}, ensure_ascii=False)}"
                        )

            if server_content.turn_complete or server_content.generation_complete:
                break

    return final_texts


async def collect_events_for_generate_content_turn(
    model_name: str,
    prompt: str,
    event_log_path: Path,
    input_audio_path: Path,
    tool_log_path: Path,
) -> list[str]:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment")

    client = genai.Client(api_key=api_key)
    audio_bytes = input_audio_path.read_bytes()
    final_texts: list[str] = [f"[PROMPT] {prompt}"]
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")],
        )
    ]
    config = types.GenerateContentConfig(
        system_instruction=agent.instructions,
        tools=[{"function_declarations": live_function_declarations()}],
    )

    for step in range(8):
        response = await client.aio.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )
        append_jsonl(
            event_log_path,
            {
                "timestamp": time.time(),
                "step": step,
                "payload": response.model_dump(mode="json", exclude_none=False),
            },
        )

        candidate = response.candidates[0] if response.candidates else None
        content = candidate.content if candidate and candidate.content else None
        parts = content.parts if content and content.parts else []
        function_calls = [part.function_call for part in parts if getattr(part, "function_call", None)]
        text_parts = [part.text for part in parts if getattr(part, "text", None)]

        if text_parts:
            for text in text_parts:
                final_texts.append(text)

        if not function_calls:
            return final_texts

        function_response_parts = []
        for function_call in function_calls:
            args = function_call.args or {}
            final_texts.append(
                f"[FUNCTION_CALL] {function_call.name} {json.dumps(args, ensure_ascii=False)}"
            )
            try:
                tool_output = await invoke_live_tool(function_call.name, args, tool_log_path)
                final_texts.append(f"[FUNCTION_RESPONSE] {function_call.name} {tool_output}")
                function_response_parts.append(
                    types.Part.from_function_response(
                        name=function_call.name,
                        response={"output": tool_output},
                    )
                )
            except Exception as exc:
                error_text = repr(exc)
                final_texts.append(f"[FUNCTION_ERROR] {function_call.name} {error_text}")
                function_response_parts.append(
                    types.Part.from_function_response(
                        name=function_call.name,
                        response={"error": error_text},
                    )
                )

        contents.append(types.Content(role="model", parts=parts))
        contents.append(types.Content(role="user", parts=function_response_parts))

    raise RuntimeError("generate_content tool loop exceeded maximum steps")

def summarize_text_from_event(event) -> str:
    texts = []
    if getattr(event, "input_transcription", None) and getattr(event.input_transcription, "text", None):
        texts.append(event.input_transcription.text)
    if getattr(event, "output_transcription", None) and getattr(event.output_transcription, "text", None):
        texts.append(event.output_transcription.text)
    content = getattr(event, "content", None)
    if content and getattr(content, "parts", None):
        for part in content.parts:
            if getattr(part, "text", None):
                texts.append(part.text)
            if getattr(part, "function_call", None):
                function_call = part.function_call
                texts.append(
                    f"[FUNCTION_CALL] {getattr(function_call, 'name', '')} {getattr(function_call, 'args', {})}"
                )
            if getattr(part, "function_response", None):
                function_response = part.function_response
                texts.append(
                    f"[FUNCTION_RESPONSE] {getattr(function_response, 'name', '')} {getattr(function_response, 'response', {})}"
                )
    return "\n".join([t for t in texts if t]).strip()


def is_live_model(model_name: str) -> bool:
    return "native-audio" in model_name or "live-preview" in model_name


async def collect_events_for_turn(
    runner: Runner | None,
    model_name: str,
    user_id: str,
    session_id: str,
    invocation_id: str,
    prompt: str,
    content: types.Content,
    event_log_path: Path,
    input_audio_path: Path,
) -> list[str]:
    if is_live_model(model_name):
        return await collect_events_for_live_turn(
            model_name=model_name,
            prompt=prompt,
            event_log_path=event_log_path,
            input_audio_path=input_audio_path,
            tool_log_path=Path(os.environ["SHOPPING_MCP_LOG_PATH"]),
        )

    return await collect_events_for_generate_content_turn(
        model_name=model_name,
        prompt=prompt,
        event_log_path=event_log_path,
        input_audio_path=input_audio_path,
        tool_log_path=Path(os.environ["SHOPPING_MCP_LOG_PATH"]),
    )


async def run_model_benchmark(model_name: str, run_root: Path) -> dict:
    safe_model_name = model_name.replace(".", "_").replace("/", "_")
    model_dir = run_root / safe_model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    username = f"user{int(time.time()) % 100000}{abs(hash(model_name)) % 1000:03d}"
    model_summary = {
        "model": model_name,
        "model_dir": str(model_dir),
        "cases": [],
        "agent_log_root": str(run_root),
        "mcp_log_path": str(run_root / "mcp.requests.jsonl"),
        "backend_request_log_path": str(run_root / "backend.requests.jsonl"),
    }
    per_case_timeout = 45 if is_live_model(model_name) else 35

    benchmark_cases = selected_cases()
    for case_index, case in enumerate(benchmark_cases, start=1):
        runner = None
        session_id = f"benchmark_{safe_model_name}_{case_index:02d}"
        user_id = f"user_{safe_model_name}"
        if "prompt" in case:
            prompt = case["prompt"]
        else:
            prompt = case["prompt_template"].format(username=username, password=BENCHMARK_PASSWORD)
        invocation_id = f"{safe_model_name}/{case_index:02d}_{case['name']}"
        audio_bytes = await synthesize_mock_audio(
            prompt,
            f"{case_index:02d}_{case['name']}_input.wav",
            model_dir,
        )
        input_audio_path = model_dir / f"{case_index:02d}_{case['name']}_input.wav"
        mock_audio_input = types.Part.from_bytes(
            data=audio_bytes,
            mime_type="audio/wav",
        )
        event_log_path = model_dir / f"{case_index:02d}_{case['name']}_events.jsonl"
        event_log_path.write_text("", encoding="utf-8")
        case_manifest_path = model_dir / f"{case_index:02d}_{case['name']}_manifest.json"
        case_manifest = {
            "name": case["name"],
            "prompt": prompt,
            "input_audio_path": str(input_audio_path),
            "events_log": str(event_log_path),
        }
        case_manifest_path.write_text(json.dumps(case_manifest, indent=2), encoding="utf-8")

        try:
            final_texts = await asyncio.wait_for(
                collect_events_for_turn(
                    runner=runner,
                    model_name=model_name,
                    user_id=user_id,
                    session_id=session_id,
                    invocation_id=invocation_id,
                    prompt=prompt,
                    content=types.Content(parts=[mock_audio_input], role="user"),
                    event_log_path=event_log_path,
                    input_audio_path=input_audio_path,
                ),
                timeout=per_case_timeout,
            )
            error = None
        except Exception as exc:
            final_texts = [f"[BENCHMARK_ERROR] {repr(exc)}"]
            error = repr(exc)

        combined_text = "\n".join(final_texts).lower()
        passed = error is None and any(token.lower() in combined_text for token in case["expect_any"])
        final_text_path = model_dir / f"{case_index:02d}_{case['name']}_final_text.txt"
        final_text_path.write_text("\n\n".join(final_texts), encoding="utf-8")
        model_summary["cases"].append(
            {
                "name": case["name"],
                "prompt": prompt,
                "passed": passed,
                "expect_any": case["expect_any"],
                "events_log": str(event_log_path),
                "case_manifest": str(case_manifest_path),
                "input_audio_path": str(input_audio_path),
                "final_text_path": str(final_text_path),
                "error": error,
            }
        )

        if is_live_model(model_name) and error is not None:
            model_summary["fatal_error"] = error
            break

    model_summary["passed"] = sum(1 for case in model_summary["cases"] if case["passed"])
    model_summary["total"] = len(model_summary["cases"])
    with open(model_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(model_summary, f, indent=2)
    return model_summary


async def main():
    run_root = BENCHMARK_LOG_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root.mkdir(parents=True, exist_ok=True)
    prepare_benchmark_db(run_root)
    backend_port = find_free_port()
    os.environ["VOICE_AGENT_LOG_ROOT"] = str(run_root)
    os.environ["SHOPPING_API_BASE"] = f"http://127.0.0.1:{backend_port}/api"
    os.environ["SHOPPING_MCP_LOG_PATH"] = str(run_root / "mcp.requests.jsonl")
    patch_websockets_connect_for_genai()
    patch_adk_live_audio_transport()

    backend_process = ensure_backend(run_root, backend_port)
    overall = {"run_root": str(run_root), "models": []}
    try:
        for model_name in selected_models():
            print(f"\n=== Running shopping benchmark for {model_name} ===")
            try:
                model_summary = await run_model_benchmark(model_name, run_root)
            except Exception as exc:
                model_summary = {
                    "model": model_name,
                    "cases": [],
                    "passed": 0,
                    "total": len(selected_cases()),
                    "fatal_error": repr(exc),
                }
            overall["models"].append(model_summary)
    finally:
        if backend_process:
            backend_process.terminate()
            try:
                backend_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                backend_process.kill()

    with open(run_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)

    print(json.dumps(overall, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
