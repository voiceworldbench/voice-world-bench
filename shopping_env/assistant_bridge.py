from __future__ import annotations

import asyncio
import re
import sys
import threading
from pathlib import Path
from typing import Any

from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if load_dotenv is not None:
    load_dotenv(ROOT / ".env")

from voice_agent.main import AGENT_CONFIGS, build_voice_agent


PRODUCT_ID_PATTERNS = (
    re.compile(r"\[(\d+)\]"),
    re.compile(r"product_id=(\d+)"),
)
TTS_LOG_PATTERN = re.compile(r"\n?\[TTS Synthesized:[^\]]+\]")


def _unique_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        normalized = (value or "").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_") or "assistant"


class VoiceAssistantBridge:
    def __init__(self) -> None:
        self._session_service = InMemorySessionService()
        self._runners: dict[tuple[str, str], Runner] = {}
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_event_loop, name="voice-assistant-bridge-loop", daemon=True)
        self._thread.start()

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def get_config(self) -> dict[str, Any]:
        agent_types = []
        model_options: dict[str, list[str]] = {}
        for agent_type, config in AGENT_CONFIGS.items():
            agent_types.append(
                {
                    "id": agent_type,
                    "label": config["label"],
                    "description": config["description"],
                    "default_model": config["default_model"],
                }
            )
            model_options[agent_type] = list(config["models"])
        return {
            "default_agent_type": "core",
            "agent_types": agent_types,
            "model_options": model_options,
            "custom_model_allowed": True,
        }

    def normalize_selection(self, agent_type: str | None, model: str | None) -> tuple[str, str]:
        selected_type = (agent_type or self.get_config()["default_agent_type"]).strip().lower()
        if selected_type not in AGENT_CONFIGS:
            selected_type = self.get_config()["default_agent_type"]
        selected_model = (model or "").strip() or AGENT_CONFIGS[selected_type]["default_model"]
        return selected_type, selected_model

    def _runner_for(self, agent_type: str, model: str) -> Runner:
        key = (agent_type, model)
        with self._lock:
            runner = self._runners.get(key)
            if runner is not None:
                return runner
            app_name = f"WebAssistant_{_safe_name(agent_type)}_{_safe_name(model)}"
            runner = Runner(
                app_name=app_name,
                agent=build_voice_agent(agent_type=agent_type, model=model),
                session_service=self._session_service,
                auto_create_session=True,
            )
            self._runners[key] = runner
            return runner

    def _extract_product_ids(self, payload: Any) -> list[int]:
        discovered: list[int] = []
        if payload is None:
            return discovered
        if isinstance(payload, str):
            for pattern in PRODUCT_ID_PATTERNS:
                discovered.extend(int(match) for match in pattern.findall(payload))
            return discovered
        if isinstance(payload, dict):
            for value in payload.values():
                discovered.extend(self._extract_product_ids(value))
            return discovered
        if isinstance(payload, (list, tuple, set)):
            for item in payload:
                discovered.extend(self._extract_product_ids(item))
            return discovered
        return self._extract_product_ids(str(payload))

    async def _chat_async(self, *, session_id: str, message: str, agent_type: str, model: str, user_id: str) -> dict[str, Any]:
        runner = self._runner_for(agent_type, model)
        text_chunks: list[str] = []
        product_ids: list[int] = []
        last_text = ""
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=types.Content(parts=[types.Part.from_text(text=message)], role="user"),
        ):
            if event.error_message:
                raise RuntimeError(event.error_message)
            if not event.content or not event.content.parts:
                continue
            for part in event.content.parts:
                if getattr(part, "text", None):
                    current_text = part.text.strip()
                    if current_text:
                        last_text = current_text
                        if not event.partial:
                            text_chunks.append(current_text)
                        product_ids.extend(self._extract_product_ids(current_text))
                if getattr(part, "function_response", None):
                    response = getattr(part.function_response, "response", None)
                    product_ids.extend(self._extract_product_ids(response))
        deduped_text = _unique_strings(text_chunks)
        final_message = "\n".join(deduped_text).strip() or last_text or "The assistant did not return a response."
        final_message = TTS_LOG_PATTERN.sub("", final_message).strip()
        final_product_ids = []
        seen_ids: set[int] = set()
        for product_id in product_ids:
            if product_id in seen_ids:
                continue
            seen_ids.add(product_id)
            final_product_ids.append(product_id)
        return {
            "message": final_message,
            "product_ids": final_product_ids,
            "agent_type": agent_type,
            "model": model,
        }

    def chat(self, *, session_id: str, message: str, agent_type: str | None = None, model: str | None = None, user_id: str | None = None) -> dict[str, Any]:
        selected_type, selected_model = self.normalize_selection(agent_type, model)
        selected_user_id = (user_id or "web-ui").strip() or "web-ui"
        future = asyncio.run_coroutine_threadsafe(
            self._chat_async(
                session_id=session_id,
                message=message,
                agent_type=selected_type,
                model=selected_model,
                user_id=selected_user_id,
            ),
            self._loop,
        )
        return future.result()
