"""
coding_env/assistant_bridge.py
───────────────────────────────
Bridges the coding environment web backend to the coding voice agent (ADK runner).
Runs an async event loop on a dedicated daemon thread so the sync HTTP handler can
block on agent responses without blocking the server.
"""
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
except ImportError:
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if load_dotenv is not None:
    load_dotenv(ROOT / ".env")

from coding_agent.main import AGENT_CONFIGS, build_coding_agent  # noqa: E402

TTS_LOG_PATTERN = re.compile(r"\n?\[TTS Synthesized:[^\]]+\]")


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        v = (v or "").strip()
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_") or "agent"


class VoiceCodingAssistantBridge:
    """
    Thread-safe bridge between the sync HTTP backend and the async ADK runner.
    Runner instances are cached by (agent_type, model) and reused across requests
    so that multi-turn session history is preserved.
    """

    def __init__(self) -> None:
        self._session_service = InMemorySessionService()
        self._runners: dict[tuple[str, str], Runner] = {}
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            name="coding-bridge-loop",
            daemon=True,
        )
        self._thread.start()

    def get_config(self) -> dict[str, Any]:
        agent_types = []
        model_options: dict[str, list[str]] = {}
        for agent_type, cfg in AGENT_CONFIGS.items():
            agent_types.append({
                "id": agent_type,
                "label": cfg["label"],
                "description": cfg["description"],
                "default_model": cfg["default_model"],
            })
            model_options[agent_type] = list(cfg["models"])
        return {
            "default_agent_type": "core",
            "agent_types": agent_types,
            "model_options": model_options,
            "custom_model_allowed": True,
        }

    def _normalize(self, agent_type: str | None, model: str | None) -> tuple[str, str]:
        t = (agent_type or self.get_config()["default_agent_type"]).strip().lower()
        if t not in AGENT_CONFIGS:
            t = self.get_config()["default_agent_type"]
        m = (model or "").strip() or AGENT_CONFIGS[t]["default_model"]
        return t, m

    def _runner_for(self, agent_type: str, model: str) -> Runner:
        key = (agent_type, model)
        with self._lock:
            if key not in self._runners:
                app_name = f"CodingIDE_{_safe_name(agent_type)}_{_safe_name(model)}"
                self._runners[key] = Runner(
                    app_name=app_name,
                    agent=build_coding_agent(agent_type=agent_type, model=model),
                    session_service=self._session_service,
                    auto_create_session=True,
                )
        return self._runners[key]

    async def _chat_async(
        self,
        *,
        session_id: str,
        message: str,
        agent_type: str,
        model: str,
        user_id: str,
    ) -> dict[str, Any]:
        runner = self._runner_for(agent_type, model)
        chunks: list[str] = []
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
                    text = part.text.strip()
                    if text:
                        last_text = text
                        if not event.partial:
                            chunks.append(text)
        final = "\n".join(_unique(chunks)).strip() or last_text or "The agent did not return a response."
        final = TTS_LOG_PATTERN.sub("", final).strip()
        return {"message": final, "agent_type": agent_type, "model": model}

    def chat(
        self,
        *,
        session_id: str,
        message: str,
        agent_type: str | None = None,
        model: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        t, m = self._normalize(agent_type, model)
        uid = (user_id or "web-ide").strip() or "web-ide"
        future = asyncio.run_coroutine_threadsafe(
            self._chat_async(session_id=session_id, message=message, agent_type=t, model=m, user_id=uid),
            self._loop,
        )
        return future.result()
