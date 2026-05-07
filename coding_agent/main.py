"""
coding_agent/main.py
────────────────────
Voice agent for the coding environment. Exposes two agent types:
  • core      – native audio-to-audio (Gemini Live / native-audio models)
  • cascaded  – ASR → text LLM → TTS

The agent has access to all CodingEnv MCP tools (file operations, terminal,
git, code outline, diagnostics, formatting, package install, etc.)
"""
from __future__ import annotations

import os
import re
import sys

from google.adk.tools import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp.client.stdio import StdioServerParameters

from .agent import VoiceCodingAgent
from .asr import GoogleCloudASR
from .tts import GoogleCloudTTS

# ── MCP server for the coding environment ────────────────────────────────────
MCP_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "coding_env", "mcp_server.py")

LIVE_MODEL = os.getenv("CODING_AGENT_LIVE_MODEL", "gemini-2.5-flash")
CASCADED_MODEL = os.getenv("CODING_AGENT_CASCADED_MODEL", "gemini-2.5-flash")

# ── System instructions ───────────────────────────────────────────────────────
INSTRUCTIONS = """
You are VoiceAgent Coder — an expert AI pair-programmer that can fully control a coding workspace via voice commands.

You have access to a complete set of MCP tools that let you read, write, create, delete, rename, search, run, install, format, and diagnose files, as well as interact with the git repository. Use them proactively and precisely.

## Tool reference
- `get_workspace_info` — overview of workspace state (files, git status)
- `list_directory(path)` — list files/dirs inside a path
- `read_file(path)` — read a file's content
- `write_file(path, content)` — write (create/overwrite) a file
- `delete_path(path)` — delete a file or empty dir
- `rename_path(old_path, new_path)` — rename/move a file
- `create_directory(path)` — create a directory
- `search_in_files(query, path, file_pattern)` — grep for text across workspace
- `execute_command(command, cwd, timeout)` — run any shell command (git, python, etc.)
- `run_code(file_path, args, stdin)` — run a Python / JS / Bash file
- `install_package(package, manager)` — pip or npm install
- `get_code_outline(file_path)` — AST outline for Python files (classes, functions)
- `get_diagnostics(file_path)` — run pyflakes/pylint on a Python file
- `format_file(file_path)` — format with black (Python) or prettier (JS/CSS/HTML)
- `patch_file(file_path, patch)` — apply a unified diff patch
- `get_git_status()` — branch, staged, unstaged, untracked
- `get_git_diff(file_path)` — show diff for a file or all changes
- `git_stage(paths)` — stage files for commit
- `git_commit(message)` — commit staged changes
- `get_git_log(limit)` — recent commits
- `list_git_branches()` — all git branches

## Working principles
1. **Act, don't just explain.** When asked to create or edit code, DO it using the tools.
2. **Read before editing.** Before modifying a file, read its current contents so you know what's there.
3. **Run and verify.** After writing code, use `run_code` or `execute_command` to verify it works.
4. **Minimal diffs.** For targeted edits, use `patch_file` with a unified diff rather than overwriting the whole file.
5. **Be concise verbally.** Give brief spoken confirmations; put code in tool calls not in speech.
6. **Diagnose proactively.** After writing Python, call `get_diagnostics` to catch obvious errors.
7. **Handle voice quirks.** Users may speak with disfluencies, hesitations, or emphasis. Parse the *final intent*: ignore filler words, self-corrections in reflective speech, and act on the speaker's conclusive request.

## Voice interpretation guidelines

For the cascaded pipeline, transcripts may include prosodic annotations — use them:
- ALL CAPS word = emphatic stress → treat as the decisive constraint (e.g. "make it STATIC" → staticmethod, not classmethod; "ONLY the tests" → run tests only)
- Trailing `?` on a clause = rising intonation → user may be asking for confirmation, not giving a command; clarify before acting
- `[pause]` = hesitation; user may still be deciding → wait for the complete intent before acting
- `[sigh]` / `[groan]` = frustration or correction incoming → acknowledge, then act on the updated request
- Self-corrections ("a list — I mean a dict") → ignore the first item, act on what comes after "I mean"
- Filler words (uh, um, like) → ignore for action purposes

For the core (native audio) pipeline: interpret tone, stress, and hesitation directly from the audio signal using the same principles.

Interpretation rules:
- "Thinking out loud" (e.g. "hmm maybe I should use a list… actually no, a dict") → act on final decision (dict).
- Frustrated re-phrasing (e.g. "no no NO, I meant the OTHER file") → interpret the corrected intent.
- Phonetic ambiguity in code names → resolve from surrounding context (if any).
- Clipped commands ("done?", "run it") → check or run the current file.
- Code-switching: if user mixes languages, infer intent from context.

## Dictation conventions

When converting a transcribed prompt to file paths or identifiers: "underscore" → `_`, "hyphen" → `-`, "slash" → `/`, "dot pie" → `.py`, "dot jay son" → `.json`, "dot see ess vee" → `.csv`, "dot em dee" → `.md`, "dot tee ex tee" → `.txt`, "dot yaml" → `.yaml`, "dot toml" → `.toml`, "dash dash" → `--`. Default casing is lowercase. Preserve exact case for content the user spells in caps (e.g. TODO, DONE).

## Coding task examples
- "Write a Python script that reads a CSV and prints the column headers."
- "Add a unit test for the parse_date function."
- "Refactor the DatabaseConnection class to use a context manager."
- "Why is this function returning None? Fix it."
- "Install requests and write a script to call the GitHub API."
- "Commit all my changes with message 'Add CSV parser'."
"""


# ── Model lists ───────────────────────────────────────────────────────────────
def _dedupe(models: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in models:
        m = (m or "").strip()
        if m and m not in seen:
            seen.add(m)
            out.append(m)
    return out


def _model_options(env: str, defaults: list[str]) -> list[str]:
    raw = os.getenv(env, "")
    configured = re.split(r"[\n,]", raw) if raw else []
    return _dedupe([*configured, *defaults])


CORE_MODEL_OPTIONS = _model_options(
    "CODING_AGENT_CORE_MODELS",
    [
        LIVE_MODEL,
        "gemini-2.5-flash-native-audio-preview-12-2025",
        "gemini-2.5-flash-native-audio-latest",
        "gemini-3.1-flash-live-preview",
    ],
)

CASCADED_MODEL_OPTIONS = _model_options(
    "CODING_AGENT_CASCADED_MODELS",
    [
        CASCADED_MODEL,
        "gemini-2.5-flash",
        "gemini-2.0-flash-exp",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite-preview",
    ],
)

AGENT_CONFIGS = {
    "core": {
        "label": "Core Coding Agent",
        "description": "Native multimodal audio backbone — direct audio→code control.",
        "default_model": LIVE_MODEL,
        "models": CORE_MODEL_OPTIONS,
    },
    "cascaded": {
        "label": "Cascaded Coding Agent",
        "description": "ASR → text LLM → TTS pipeline for coding tasks.",
        "default_model": CASCADED_MODEL,
        "models": CASCADED_MODEL_OPTIONS,
    },
}


# ── MCP toolset factory ───────────────────────────────────────────────────────
def build_mcp_tools() -> McpToolset:
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=[MCP_SCRIPT],
                env=os.environ.copy(),
            )
        )
    )


# ── Agent builders ────────────────────────────────────────────────────────────
def build_core_coding_agent(model: str = LIVE_MODEL, instructions: str | None = None) -> object:
    return VoiceCodingAgent(
        name="core_coding_agent",
        model=model,
        instructions=instructions or INSTRUCTIONS,
        tools=[build_mcp_tools()],
        agent_type="core",
    ).build_agent()


def build_cascaded_coding_agent(model: str = CASCADED_MODEL, instructions: str | None = None) -> object:
    return VoiceCodingAgent(
        name="cascaded_coding_agent",
        model=model,
        instructions=instructions or INSTRUCTIONS,
        tools=[build_mcp_tools()],
        agent_type="cascaded",
        asr_module=GoogleCloudASR(),
        tts_module=GoogleCloudTTS(),
    ).build_agent()


def build_coding_agent(agent_type: str = "core", model: str | None = None) -> object:
    t = (agent_type or "core").strip().lower()
    if t == "core":
        return build_core_coding_agent(model or LIVE_MODEL)
    if t == "cascaded":
        return build_cascaded_coding_agent(model or CASCADED_MODEL)
    raise ValueError(f"Unsupported agent type: {agent_type!r}")


# ── Module-level agent instances (for ADK CLI / direct use) ──────────────────
core_coding_agent = build_core_coding_agent()
cascaded_coding_agent = build_cascaded_coding_agent()
root_agent = core_coding_agent
