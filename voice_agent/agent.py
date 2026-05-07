import os
import time
import logging
import json
from pathlib import Path
from google.adk import Agent
from google.genai import types

from .asr import BaseASR
from .tts import BaseTTS

class VoiceAgent:
    """
    Abstract Voice Agent that can be either "core" (multimodal native) 
    or "cascaded" (text model + external ASR and TTS).
    """
    def __init__(
        self,
        name: str,
        model: str,
        instructions: str,
        tools: list = None,
        agent_type: str = "core",
        asr_module: BaseASR = None,
        tts_module: BaseTTS = None
    ):
        self.name = name
        self.model = model
        self.instructions = instructions
        self.tools = tools or []
        
        if agent_type not in ["core", "cascaded"]:
            raise ValueError("agent_type must be either 'core' or 'cascaded'")
            
        self.agent_type = agent_type
        self.asr_module = asr_module
        self.tts_module = tts_module
        
        if agent_type == "cascaded" and not (asr_module and tts_module):
            logging.warning("cascaded agent requires both asr_module and tts_module. Ensure they are provided.")

    def _get_log_dir(self, callback_context) -> str:
        task_id = getattr(callback_context, 'invocation_id', f"task_{int(time.time())}")
        log_root = os.environ.get("VOICE_AGENT_LOG_ROOT", "logs")
        log_dir = os.path.join(log_root, task_id)
        os.makedirs(log_dir, exist_ok=True)
        metadata_path = os.path.join(log_dir, "invocation_metadata.json")
        if not os.path.exists(metadata_path):
            metadata = {
                "invocation_id": getattr(callback_context, "invocation_id", None),
                "agent_name": getattr(callback_context, "agent_name", None),
                "user_id": getattr(callback_context, "user_id", None),
                "session_id": getattr(callback_context, "session_id", None),
                "timestamp": time.time(),
                "voice_agent_name": self.name,
                "voice_agent_model": self.model,
                "voice_agent_type": self.agent_type,
            }
            with open(metadata_path, "w", encoding="utf-8") as metadata_file:
                json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
        return log_dir

    def _log_trace(self, log_dir: str, message: str):
        with open(os.path.join(log_dir, "agent_traces.txt"), "a") as f:
            f.write(message)

    def _append_jsonl(self, log_dir: str, filename: str, payload: dict):
        with open(os.path.join(log_dir, filename), "a") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _part_to_summary(self, part, audio_filename_prefix: str, log_dir: str, index: int) -> dict:
        summary = {}
        if getattr(part, "text", None):
            summary["text"] = part.text
        if getattr(part, "function_call", None):
            function_call = part.function_call
            summary["function_call"] = {
                "name": getattr(function_call, "name", None),
                "id": getattr(function_call, "id", None),
                "args": getattr(function_call, "args", None),
            }
        if getattr(part, "function_response", None):
            function_response = part.function_response
            summary["function_response"] = {
                "name": getattr(function_response, "name", None),
                "id": getattr(function_response, "id", None),
                "response": getattr(function_response, "response", None),
            }
        if getattr(part, "inline_data", None) and getattr(part.inline_data, "data", None):
            mime_type = getattr(part.inline_data, "mime_type", "") or ""
            ext = ".bin"
            if "wav" in mime_type:
                ext = ".wav"
            elif "pcm" in mime_type:
                ext = ".pcm"
            elif "mpeg" in mime_type or "mp3" in mime_type:
                ext = ".mp3"
            audio_filename = f"{audio_filename_prefix}_{int(time.time()*1000)}_{index}{ext}"
            audio_path = os.path.join(log_dir, audio_filename)
            with open(audio_path, "wb") as af:
                af.write(part.inline_data.data)
            summary["inline_data"] = {
                "mime_type": mime_type,
                "path": audio_path,
                "bytes": len(part.inline_data.data),
            }
        return summary

    def _log_content(self, log_dir: str, stage: str, content, audio_filename_prefix: str):
        if not content or not getattr(content, "parts", None):
            self._append_jsonl(log_dir, "content_log.jsonl", {"stage": stage, "parts": []})
            return

        part_summaries = []
        for i, part in enumerate(content.parts):
            summary = self._part_to_summary(part, audio_filename_prefix, log_dir, i)
            part_summaries.append(summary)
            if "text" in summary:
                self._log_trace(log_dir, f"  [Text/{stage}]: {summary['text']}\n")
            if "function_call" in summary:
                fc = summary["function_call"]
                self._log_trace(log_dir, f"  [Function Call/{stage}]: {fc['name']} args={fc['args']}\n")
            if "function_response" in summary:
                fr = summary["function_response"]
                self._log_trace(log_dir, f"  [Function Response/{stage}]: {fr['name']} -> {fr['response']}\n")
            if "inline_data" in summary:
                inline_data = summary["inline_data"]
                self._log_trace(
                    log_dir,
                    f"  [Audio/{stage}]: {inline_data['mime_type']} saved to {inline_data['path']}\n",
                )

        self._append_jsonl(
            log_dir,
            "content_log.jsonl",
            {"stage": stage, "parts": part_summaries, "timestamp": time.time()},
        )

    async def _core_before_callback(self, callback_context, llm_request):
        log_dir = self._get_log_dir(callback_context)
        self._log_trace(log_dir, f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] CORE AGENT REQUEST:\n")

        for content in llm_request.contents:
            self._log_content(log_dir, "core_request", content, "input_core")
        return None

    async def _core_after_callback(self, callback_context, llm_response):
        log_dir = self._get_log_dir(callback_context)
        self._log_trace(log_dir, f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] CORE AGENT RESPONSE:\n")

        if not llm_response or not getattr(llm_response, 'content', None) or not llm_response.content.parts:
            self._log_trace(log_dir, "  [No Content]\n")
            return llm_response

        self._log_content(log_dir, "core_response", llm_response.content, "output_core")
        return llm_response

    async def _cascaded_before_callback(self, callback_context, llm_request):
        log_dir = self._get_log_dir(callback_context)
        self._log_trace(log_dir, f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] CASCADED AGENT REQUEST (ASR):\n")

        for content in llm_request.contents:
            for i, part in enumerate(content.parts):
                if getattr(part, 'text', None):
                    self._log_trace(log_dir, f"  [Original Text]: {part.text}\n")

                if getattr(part, 'inline_data', None) and part.inline_data.mime_type.startswith("audio/"):
                    audio_path = os.path.join(log_dir, f"input_cascaded_{int(time.time()*1000)}_{i}.wav")
                    with open(audio_path, "wb") as af:
                        af.write(part.inline_data.data)

                    self._log_trace(log_dir, f"  [Saved Audio]: {audio_path}\n")

                    if self.asr_module:
                        try:
                            transcribed_text = await self.asr_module.recognize(part.inline_data.data)
                        except Exception as e:
                            logging.warning(f"ASR failed: {e}")
                            transcribed_text = f"No speech detected."
                    else:
                        transcribed_text = "[No ASR module configured]"

                    self._log_trace(log_dir, f"  [ASR Transcribed]: {transcribed_text}\n")
                    content.parts[i] = types.Part.from_text(text=f"[ASR Transcribed]: {transcribed_text}")
            self._log_content(log_dir, "cascaded_request", content, "input_cascaded")
        return None

    async def _cascaded_after_callback(self, callback_context, llm_response):
        log_dir = self._get_log_dir(callback_context)
        self._log_trace(log_dir, f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] CASCADED AGENT RESPONSE (TTS):\n")

        if not llm_response or not getattr(llm_response, 'content', None) or not llm_response.content.parts:
            self._log_trace(log_dir, "  [No Content]\n")
            return llm_response

        for part in llm_response.content.parts:
            if getattr(part, 'function_call', None):
                self._log_trace(log_dir, f"  [Function Call]: {part.function_call.name}\n")
                self._log_content(log_dir, "cascaded_response", llm_response.content, "output_cascaded")
                return llm_response

        text_parts = [p for p in llm_response.content.parts if getattr(p, 'text', None)]
        if text_parts:
            combined_text = "".join(p.text for p in text_parts)
            self._log_trace(log_dir, f"  [Text to Synthesize]: {combined_text}\n")

            if combined_text.strip() and self.tts_module:
                try:
                    audio_bytes = await self.tts_module.synthesize(combined_text)
                    output_filename = os.path.join(log_dir, f"output_cascaded_{int(time.time()*1000)}.wav")

                    with open(output_filename, "wb") as f_audio:
                        f_audio.write(audio_bytes)

                    text_parts[-1].text += f"\n[TTS Synthesized: {len(audio_bytes)} bytes of audio saved to {output_filename}]"
                    self._log_trace(log_dir, f"  [Audio Output]: Saved back to user at {output_filename}\n")
                except Exception as e:
                    logging.warning(f"Real TTS failed. Error: {e}")
                    self._log_trace(log_dir, f"  [TTS Error]: {e}\n")
        self._log_content(log_dir, "cascaded_response", llm_response.content, "output_cascaded")
        return llm_response

    async def _before_tool_callback(self, tool, args, callback_context=None, **kwargs):
        callback_context = callback_context or kwargs.get("tool_context")
        log_dir = self._get_log_dir(callback_context)
        payload = {
            "timestamp": time.time(),
            "tool_name": getattr(tool, "name", str(tool)),
            "args": args,
        }
        self._append_jsonl(log_dir, "tool_calls.jsonl", {"stage": "before_tool", **payload})
        self._log_trace(log_dir, f"  [Tool Start]: {payload['tool_name']} args={args}\n")
        return None

    async def _after_tool_callback(self, tool, args, callback_context=None, tool_response=None, **kwargs):
        callback_context = callback_context or kwargs.get("tool_context")
        if tool_response is None:
            tool_response = kwargs.get("tool_response")
        log_dir = self._get_log_dir(callback_context)
        payload = {
            "timestamp": time.time(),
            "tool_name": getattr(tool, "name", str(tool)),
            "args": args,
            "response": tool_response,
        }
        self._append_jsonl(log_dir, "tool_calls.jsonl", {"stage": "after_tool", **payload})
        self._log_trace(log_dir, f"  [Tool End]: {payload['tool_name']} response={tool_response}\n")
        return None

    async def _on_tool_error_callback(self, tool, args, callback_context=None, error=None, **kwargs):
        callback_context = callback_context or kwargs.get("tool_context")
        if error is None:
            error = kwargs.get("exception")
        log_dir = self._get_log_dir(callback_context)
        payload = {
            "timestamp": time.time(),
            "tool_name": getattr(tool, "name", str(tool)),
            "args": args,
            "error": repr(error),
        }
        self._append_jsonl(log_dir, "tool_calls.jsonl", {"stage": "tool_error", **payload})
        self._log_trace(log_dir, f"  [Tool Error]: {payload['tool_name']} error={payload['error']}\n")
        return None

    def build_agent(self) -> Agent:
        if self.agent_type == "core":
            config = None
            if "native-audio" in self.model:
                config = types.GenerateContentConfig(response_modalities=["AUDIO"])
            return Agent(
                name=self.name,
                model=self.model,
                instruction=self.instructions,
                tools=self.tools,
                generate_content_config=config,
                before_model_callback=self._core_before_callback,
                after_model_callback=self._core_after_callback,
                before_tool_callback=self._before_tool_callback,
                after_tool_callback=self._after_tool_callback,
                on_tool_error_callback=self._on_tool_error_callback,
            )
        else:
            return Agent(
                name=self.name,
                model=self.model,
                instruction=self.instructions,
                tools=self.tools,
                before_model_callback=self._cascaded_before_callback,
                after_model_callback=self._cascaded_after_callback,
                before_tool_callback=self._before_tool_callback,
                after_tool_callback=self._after_tool_callback,
                on_tool_error_callback=self._on_tool_error_callback,
            )
