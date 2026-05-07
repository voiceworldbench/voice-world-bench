"""
coding_agent/agent.py
─────────────────────
VoiceCodingAgent — parallel to voice_agent/agent.py but scoped for coding tasks.
Supports both "core" (native audio) and "cascaded" (ASR+LLM+TTS) modes.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import TYPE_CHECKING

from google.adk import Agent
from google.genai import types

if TYPE_CHECKING:
    from .asr import BaseASR
    from .tts import BaseTTS


class VoiceCodingAgent:
    """
    Wraps a Google ADK Agent with:
    - Before/after LLM callbacks for logging + audio transcription (cascaded)
    - Before/after tool callbacks for tracing tool usage
    - Structured log output: agent_traces.txt, content_log.jsonl, tool_calls.jsonl
    """

    def __init__(
        self,
        name: str,
        model: str,
        instructions: str,
        tools: list | None = None,
        agent_type: str = "core",
        asr_module: "BaseASR | None" = None,
        tts_module: "BaseTTS | None" = None,
    ):
        self.name = name
        self.model = model
        self.instructions = instructions
        self.tools = tools or []
        if agent_type not in ("core", "cascaded"):
            raise ValueError("agent_type must be 'core' or 'cascaded'")
        self.agent_type = agent_type
        self.asr_module = asr_module
        self.tts_module = tts_module
        if agent_type == "cascaded" and not (asr_module and tts_module):
            logging.warning("Cascaded coding agent created without ASR/TTS modules.")

    # ── Logging helpers ───────────────────────────────────────────────────────

    def _log_dir(self, ctx) -> str:
        task_id = getattr(ctx, "invocation_id", f"task_{int(time.time())}")
        root = os.environ.get("CODING_AGENT_LOG_ROOT", os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs", "coding"))
        log_dir = os.path.join(root, task_id)
        os.makedirs(log_dir, exist_ok=True)
        meta_path = os.path.join(log_dir, "invocation_metadata.json")
        if not os.path.exists(meta_path):
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({
                    "invocation_id": getattr(ctx, "invocation_id", None),
                    "session_id": getattr(ctx, "session_id", None),
                    "user_id": getattr(ctx, "user_id", None),
                    "timestamp": time.time(),
                    "agent_name": self.name,
                    "agent_model": self.model,
                    "agent_type": self.agent_type,
                }, f, indent=2)
        return log_dir

    def _trace(self, log_dir: str, msg: str) -> None:
        with open(os.path.join(log_dir, "agent_traces.txt"), "a", encoding="utf-8") as f:
            f.write(msg)

    def _jsonl(self, log_dir: str, filename: str, payload: dict) -> None:
        with open(os.path.join(log_dir, filename), "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _summarise_part(self, part, prefix: str, log_dir: str, idx: int) -> dict:
        summary: dict = {}
        if getattr(part, "text", None):
            summary["text"] = part.text
        if getattr(part, "function_call", None):
            fc = part.function_call
            summary["function_call"] = {"name": fc.name, "id": getattr(fc, "id", None), "args": getattr(fc, "args", None)}
        if getattr(part, "function_response", None):
            fr = part.function_response
            summary["function_response"] = {"name": fr.name, "id": getattr(fr, "id", None), "response": getattr(fr, "response", None)}
        if getattr(part, "inline_data", None) and getattr(part.inline_data, "data", None):
            mime = getattr(part.inline_data, "mime_type", "") or ""
            ext = ".wav" if "wav" in mime else ".pcm" if "pcm" in mime else ".bin"
            fname = f"{prefix}_{int(time.time() * 1000)}_{idx}{ext}"
            fpath = os.path.join(log_dir, fname)
            with open(fpath, "wb") as f:
                f.write(part.inline_data.data)
            summary["inline_data"] = {"mime_type": mime, "path": fpath, "bytes": len(part.inline_data.data)}
        return summary

    def _log_content(self, log_dir: str, stage: str, content, prefix: str) -> None:
        if not content or not getattr(content, "parts", None):
            self._jsonl(log_dir, "content_log.jsonl", {"stage": stage, "parts": [], "timestamp": time.time()})
            return
        parts = [self._summarise_part(p, prefix, log_dir, i) for i, p in enumerate(content.parts)]
        for p in parts:
            if "text" in p:
                self._trace(log_dir, f"  [Text/{stage}]: {p['text']}\n")
            if "function_call" in p:
                fc = p["function_call"]
                self._trace(log_dir, f"  [FuncCall/{stage}]: {fc['name']} args={fc['args']}\n")
            if "function_response" in p:
                fr = p["function_response"]
                self._trace(log_dir, f"  [FuncResp/{stage}]: {fr['name']} -> {str(fr['response'])[:200]}\n")
        self._jsonl(log_dir, "content_log.jsonl", {"stage": stage, "parts": parts, "timestamp": time.time()})

    # ── Callbacks ─────────────────────────────────────────────────────────────

    async def _core_before(self, ctx=None, llm_request=None, *, callback_context=None, **kwargs):
        ctx = ctx or callback_context
        llm_request = llm_request or kwargs.get("llm_request")
        log_dir = self._log_dir(ctx)
        self._trace(log_dir, f"\n[{time.strftime('%H:%M:%S')}] CORE REQUEST:\n")
        for c in llm_request.contents:
            self._log_content(log_dir, "core_request", c, "in_core")
        return None

    async def _core_after(self, ctx=None, llm_response=None, *, callback_context=None, **kwargs):
        ctx = ctx or callback_context
        llm_response = llm_response or kwargs.get("llm_response")
        log_dir = self._log_dir(ctx)
        self._trace(log_dir, f"\n[{time.strftime('%H:%M:%S')}] CORE RESPONSE:\n")
        if llm_response and getattr(llm_response, "content", None):
            self._log_content(log_dir, "core_response", llm_response.content, "out_core")
        return llm_response

    async def _cascaded_before(self, ctx=None, llm_request=None, *, callback_context=None, **kwargs):
        ctx = ctx or callback_context
        llm_request = llm_request or kwargs.get("llm_request")
        log_dir = self._log_dir(ctx)
        self._trace(log_dir, f"\n[{time.strftime('%H:%M:%S')}] CASCADED REQUEST (ASR):\n")
        for content in llm_request.contents:
            for i, part in enumerate(content.parts):
                if getattr(part, "text", None):
                    self._trace(log_dir, f"  [Text]: {part.text}\n")
                if getattr(part, "inline_data", None) and part.inline_data.mime_type.startswith("audio/"):
                    fpath = os.path.join(log_dir, f"in_cascaded_{int(time.time() * 1000)}_{i}.wav")
                    with open(fpath, "wb") as f:
                        f.write(part.inline_data.data)
                    self._trace(log_dir, f"  [Audio saved]: {fpath}\n")
                    if self.asr_module:
                        try:
                            transcript = await self.asr_module.recognize(part.inline_data.data)
                        except Exception as e:
                            logging.warning(f"ASR error: {e}")
                            transcript = "No speech detected."
                        self._trace(log_dir, f"  [ASR]: {transcript}\n")
                        content.parts[i] = types.Part.from_text(text=f"[ASR Transcribed]: {transcript}")
            self._log_content(log_dir, "cascaded_request", content, "in_cas")
        return None

    async def _cascaded_after(self, ctx=None, llm_response=None, *, callback_context=None, **kwargs):
        ctx = ctx or callback_context
        llm_response = llm_response or kwargs.get("llm_response")
        log_dir = self._log_dir(ctx)
        self._trace(log_dir, f"\n[{time.strftime('%H:%M:%S')}] CASCADED RESPONSE (TTS):\n")
        if not llm_response or not getattr(llm_response, "content", None) or not llm_response.content.parts:
            return llm_response
        for part in llm_response.content.parts:
            if getattr(part, "function_call", None):
                self._trace(log_dir, f"  [FuncCall]: {part.function_call.name}\n")
                self._log_content(log_dir, "cascaded_response", llm_response.content, "out_cas")
                return llm_response
        text_parts = [p for p in llm_response.content.parts if getattr(p, "text", None)]
        if text_parts and self.tts_module:
            combined = "".join(p.text for p in text_parts)
            self._trace(log_dir, f"  [TTS input]: {combined[:200]}\n")
            if combined.strip():
                try:
                    audio = await self.tts_module.synthesize(combined)
                    outpath = os.path.join(log_dir, f"out_cas_{int(time.time() * 1000)}.wav")
                    with open(outpath, "wb") as f:
                        f.write(audio)
                    text_parts[-1].text += f"\n[TTS Synthesized: {len(audio)} bytes → {outpath}]"
                    self._trace(log_dir, f"  [TTS output]: {outpath}\n")
                except Exception as e:
                    logging.warning(f"TTS error: {e}")
        self._log_content(log_dir, "cascaded_response", llm_response.content, "out_cas")
        return llm_response

    async def _before_tool(self, tool, args, callback_context=None, **kwargs):
        ctx = callback_context or kwargs.get("tool_context")
        if ctx is None:
            return None
        log_dir = self._log_dir(ctx)
        self._jsonl(log_dir, "tool_calls.jsonl", {
            "stage": "before", "timestamp": time.time(),
            "tool": getattr(tool, "name", str(tool)), "args": args,
        })
        return None

    async def _after_tool(self, tool, args, callback_context=None, tool_response=None, **kwargs):
        ctx = callback_context or kwargs.get("tool_context")
        if ctx is None:
            return None
        log_dir = self._log_dir(ctx)
        self._jsonl(log_dir, "tool_calls.jsonl", {
            "stage": "after", "timestamp": time.time(),
            "tool": getattr(tool, "name", str(tool)), "args": args, "response": tool_response,
        })
        return None

    async def _tool_error(self, tool, args, callback_context=None, error=None, **kwargs):
        ctx = callback_context or kwargs.get("tool_context")
        if ctx is None:
            return None
        log_dir = self._log_dir(ctx)
        self._jsonl(log_dir, "tool_calls.jsonl", {
            "stage": "error", "timestamp": time.time(),
            "tool": getattr(tool, "name", str(tool)), "args": args, "error": repr(error),
        })
        return None

    # ── Build ─────────────────────────────────────────────────────────────────

    def build_agent(self) -> Agent:
        common = dict(
            name=self.name,
            model=self.model,
            instruction=self.instructions,
            tools=self.tools,
            before_tool_callback=self._before_tool,
            after_tool_callback=self._after_tool,
            on_tool_error_callback=self._tool_error,
        )
        if self.agent_type == "core":
            config = None
            if "native-audio" in self.model:
                config = types.GenerateContentConfig(response_modalities=["AUDIO"])
            return Agent(
                **common,
                generate_content_config=config,
                before_model_callback=self._core_before,
                after_model_callback=self._core_after,
            )
        else:
            return Agent(
                **common,
                before_model_callback=self._cascaded_before,
                after_model_callback=self._cascaded_after,
            )
