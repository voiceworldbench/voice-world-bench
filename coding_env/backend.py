from __future__ import annotations

import http.server
import json
import mimetypes
import os
import re
import shlex
import shutil
import socketserver
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PORT = int(os.environ.get("CODING_BACKEND_PORT", "8002"))
WORKSPACE_ROOT = os.environ.get(
    "CODING_WORKSPACE_ROOT",
    os.path.join(os.path.dirname(__file__), "workspace"),
)
BACKEND_LOG_PATH = os.environ.get("CODING_BACKEND_LOG_PATH")
ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Optional assistant bridge import
# ---------------------------------------------------------------------------

try:
    from .assistant_bridge import VoiceCodingAssistantBridge
except ImportError:
    try:
        from assistant_bridge import VoiceCodingAssistantBridge  # type: ignore[no-redef]
    except ImportError:

        class VoiceCodingAssistantBridge:  # type: ignore[no-redef]
            def get_config(self) -> dict:
                return {
                    "default_agent_type": "core",
                    "agent_types": [],
                    "model_options": {},
                    "custom_model_allowed": False,
                    "available": False,
                }

            def chat(
                self,
                *,
                session_id: str,
                message: str,
                agent_type: str | None = None,
                model: str | None = None,
                user_id: str | None = None,
            ) -> dict:
                return {
                    "message": "Assistant bridge is unavailable in this environment.",
                    "agent_type": agent_type or "core",
                    "model": model or "unavailable",
                }


VOICE_CODING_BRIDGE = VoiceCodingAssistantBridge()

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".jsx": "javascript",
    ".tsx": "typescript",
    ".json": "json",
    ".html": "html",
    ".css": "css",
    ".md": "markdown",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".sql": "sql",
    ".xml": "xml",
    ".txt": "plaintext",
}


def detect_language(path: str) -> str:
    suffix = Path(path).suffix.lower()
    return LANGUAGE_MAP.get(suffix, "plaintext")


def append_backend_log(payload: dict) -> None:
    if not BACKEND_LOG_PATH:
        return
    log_dir = os.path.dirname(BACKEND_LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    with open(BACKEND_LOG_PATH, "a", encoding="utf-8") as log_file:
        log_file.write(
            json.dumps({"timestamp": time.time(), **payload}, ensure_ascii=False) + "\n"
        )


# ---------------------------------------------------------------------------
# Path security helpers
# ---------------------------------------------------------------------------

_WORKSPACE = Path(WORKSPACE_ROOT).resolve()


def _safe_path(user_path: str, allow_tmp: bool = False) -> Path:
    """Resolve a user-supplied path and ensure it stays within WORKSPACE_ROOT.

    Raises ValueError on path-traversal attempts.
    """
    if not user_path:
        return _WORKSPACE
    candidate = (_WORKSPACE / user_path).resolve()
    if candidate == _WORKSPACE or str(candidate).startswith(str(_WORKSPACE) + os.sep):
        return candidate
    if allow_tmp:
        tmp = Path("/tmp").resolve()
        if candidate == tmp or str(candidate).startswith(str(tmp) + os.sep):
            return candidate
    raise ValueError(f"Path traversal detected: {user_path!r}")


def _safe_cwd(user_cwd: str) -> Path:
    """Resolve a working directory, defaulting to WORKSPACE_ROOT."""
    if not user_cwd:
        return _WORKSPACE
    return _safe_path(user_cwd, allow_tmp=True)


# ---------------------------------------------------------------------------
# Workspace initialization
# ---------------------------------------------------------------------------

def initialize_workspace() -> None:
    _WORKSPACE.mkdir(parents=True, exist_ok=True)
    entries = list(_WORKSPACE.iterdir())
    if not entries:
        hello = _WORKSPACE / "hello.py"
        hello.write_text('print("Hello, World!")\n', encoding="utf-8")
        readme = _WORKSPACE / "README.md"
        readme.write_text(
            "# Voice Agent Coding Workspace\n\nThis workspace is managed by the Voice Agent Coding Environment.\n",
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
}


class CodingHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:  # silence default access log
        append_backend_log({"stage": "access", "message": fmt % args})

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------

    def _send_cors_preflight(self) -> None:
        self.send_response(204)
        for key, value in CORS_HEADERS.items():
            self.send_header(key, value)
        self.end_headers()

    def _send_json(self, data: object, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for key, value in CORS_HEADERS.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, message: str, status: int = 400) -> None:
        self._send_json({"error": message}, status)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc

    def _parse_qs(self) -> dict[str, str]:
        parsed = urlparse(self.path)
        raw = parse_qs(parsed.query, keep_blank_values=True)
        return {k: v[0] for k, v in raw.items()}

    def _path_info(self) -> str:
        return urlparse(self.path).path

    # ------------------------------------------------------------------
    # Static file serving
    # ------------------------------------------------------------------

    def _serve_static(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_error("Not found", 404)
            return
        mime, _ = mimetypes.guess_type(str(file_path))
        mime = mime or "application/octet-stream"
        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        for key, value in CORS_HEADERS.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    # ------------------------------------------------------------------
    # Endpoint implementations
    # ------------------------------------------------------------------

    def _handle_health(self, _qs: dict) -> None:
        self._send_json({"status": "ok", "workspace": WORKSPACE_ROOT})

    def _handle_list_files(self, qs: dict) -> None:
        try:
            dir_path = _safe_path(qs.get("path", ""))
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not dir_path.exists():
            self._send_error(f"Directory not found: {qs.get('path', '')}", 404)
            return
        if not dir_path.is_dir():
            self._send_error("Not a directory", 400)
            return
        entries = []
        try:
            for entry in sorted(dir_path.iterdir(), key=lambda e: (e.is_file(), e.name.lower())):
                stat = entry.stat()
                rel = entry.relative_to(_WORKSPACE)
                entries.append(
                    {
                        "name": entry.name,
                        "type": "file" if entry.is_file() else "dir",
                        "path": str(rel),
                        "size": stat.st_size if entry.is_file() else 0,
                        "modified": stat.st_mtime,
                    }
                )
        except PermissionError as exc:
            self._send_error(str(exc), 403)
            return
        self._send_json({"entries": entries})

    def _handle_read_file(self, qs: dict) -> None:
        raw = qs.get("path", "")
        if not raw:
            self._send_error("path parameter is required")
            return
        try:
            file_path = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not file_path.exists():
            self._send_error(f"File not found: {raw}", 404)
            return
        if not file_path.is_file():
            self._send_error("Path is not a file", 400)
            return
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except PermissionError as exc:
            self._send_error(str(exc), 403)
            return
        self._send_json({"content": content, "path": raw, "language": detect_language(raw)})

    def _handle_write_file(self, body: dict) -> None:
        raw = (body.get("path") or "").strip()
        if not raw:
            self._send_error("path is required")
            return
        content = body.get("content", "")
        try:
            file_path = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        file_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            file_path.write_text(content, encoding="utf-8")
        except PermissionError as exc:
            self._send_error(str(exc), 403)
            return
        self._send_json({"status": "ok", "path": raw})

    def _handle_delete_file(self, qs: dict) -> None:
        raw = qs.get("path", "")
        if not raw:
            self._send_error("path parameter is required")
            return
        try:
            target = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not target.exists():
            self._send_error(f"Path not found: {raw}", 404)
            return
        try:
            if target.is_file() or target.is_symlink():
                target.unlink()
            else:
                target.rmdir()
        except OSError as exc:
            self._send_error(str(exc))
            return
        self._send_json({"status": "ok", "path": raw})

    def _handle_rename(self, body: dict) -> None:
        old_raw = (body.get("old_path") or "").strip()
        new_raw = (body.get("new_path") or "").strip()
        if not old_raw or not new_raw:
            self._send_error("old_path and new_path are required")
            return
        try:
            old_path = _safe_path(old_raw)
            new_path = _safe_path(new_raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not old_path.exists():
            self._send_error(f"Source not found: {old_raw}", 404)
            return
        new_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(old_path), str(new_path))
        except OSError as exc:
            self._send_error(str(exc))
            return
        self._send_json({"status": "ok", "old_path": old_raw, "new_path": new_raw})

    def _handle_mkdir(self, body: dict) -> None:
        raw = (body.get("path") or "").strip()
        if not raw:
            self._send_error("path is required")
            return
        try:
            dir_path = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._send_error(str(exc))
            return
        self._send_json({"status": "ok", "path": raw})

    def _handle_terminal(self, body: dict) -> None:
        command = (body.get("command") or "").strip()
        if not command:
            self._send_error("command is required")
            return
        raw_cwd = (body.get("cwd") or "").strip()
        timeout = int(body.get("timeout") or 30)
        timeout = max(1, min(timeout, 120))
        try:
            cwd = _safe_cwd(raw_cwd)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not cwd.exists():
            self._send_error(f"Working directory not found: {raw_cwd}", 400)
            return
        timed_out = False
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            stdout = result.stdout
            stderr = result.stderr
            exit_code = result.returncode
        except subprocess.TimeoutExpired as exc:
            stdout = (exc.stdout or b"").decode("utf-8", errors="replace")
            stderr = (exc.stderr or b"").decode("utf-8", errors="replace")
            exit_code = -1
            timed_out = True
        except Exception as exc:
            self._send_error(f"Command execution failed: {exc}")
            return
        self._send_json(
            {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": exit_code,
                "timed_out": timed_out,
            }
        )

    def _handle_search(self, qs: dict) -> None:
        query = qs.get("query", "").strip()
        if not query:
            self._send_error("query parameter is required")
            return
        raw_path = qs.get("path", "")
        pattern = qs.get("pattern", "")
        try:
            search_dir = _safe_path(raw_path)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not search_dir.exists():
            self._send_error(f"Directory not found: {raw_path}", 404)
            return

        cmd = ["grep", "-rn", "--include", pattern or "*", "-F", query, str(search_dir)]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=15,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
        except subprocess.TimeoutExpired:
            self._send_error("Search timed out")
            return
        except Exception as exc:
            self._send_error(f"Search failed: {exc}")
            return

        results = []
        for line in result.stdout.splitlines():
            # format: filepath:lineno:content
            parts = line.split(":", 2)
            if len(parts) < 3:
                continue
            file_abs, line_no, content = parts
            try:
                rel = Path(file_abs).relative_to(_WORKSPACE)
            except ValueError:
                rel = Path(file_abs)
            results.append(
                {
                    "file": str(rel),
                    "line_number": int(line_no) if line_no.isdigit() else 0,
                    "line": int(line_no) if line_no.isdigit() else 0,
                    "content": content,
                }
            )
        self._send_json({"results": results})

    def _handle_git_status(self, _qs: dict) -> None:
        def run_git(*args: str) -> str:
            try:
                r = subprocess.run(
                    ["git"] + list(args),
                    cwd=str(_WORKSPACE),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                return r.stdout.strip()
            except Exception:
                return ""

        branch = run_git("rev-parse", "--abbrev-ref", "HEAD") or "main"
        status_out = run_git("status", "--porcelain")
        staged, unstaged, untracked = [], [], []
        for line in status_out.splitlines():
            if len(line) < 3:
                continue
            x, y = line[0], line[1]
            name = line[3:].strip()
            if x != " " and x != "?":
                staged.append(name)
            if y not in (" ", "?") and x != "?":
                unstaged.append(name)
            if x == "?" and y == "?":
                untracked.append(name)
        self._send_json(
            {"branch": branch, "staged": staged, "unstaged": unstaged, "untracked": untracked}
        )

    def _handle_git_diff(self, qs: dict) -> None:
        raw = qs.get("path", "")
        cmd = ["git", "diff"]
        if raw:
            try:
                file_path = _safe_path(raw)
            except ValueError as exc:
                self._send_error(str(exc))
                return
            cmd.append(str(file_path))
        try:
            result = subprocess.run(
                cmd,
                cwd=str(_WORKSPACE),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self._send_json({"diff": result.stdout})
        except Exception as exc:
            self._send_error(str(exc))

    def _handle_git_stage(self, body: dict) -> None:
        paths = body.get("paths") or []
        if not paths:
            self._send_error("paths is required and must be a non-empty list")
            return
        safe_paths = []
        for p in paths:
            try:
                safe_paths.append(str(_safe_path(str(p))))
            except ValueError as exc:
                self._send_error(str(exc))
                return
        try:
            result = subprocess.run(
                ["git", "add"] + safe_paths,
                cwd=str(_WORKSPACE),
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode != 0:
                self._send_error(result.stderr.strip() or "git add failed")
                return
            self._send_json({"status": "ok", "staged": paths})
        except Exception as exc:
            self._send_error(str(exc))

    def _handle_git_commit(self, body: dict) -> None:
        message = (body.get("message") or "").strip()
        if not message:
            self._send_error("message is required")
            return
        files = body.get("files")
        cmd = ["git", "commit", "-m", message]
        if files:
            safe_files = []
            for f in files:
                try:
                    safe_files.append(str(_safe_path(str(f))))
                except ValueError as exc:
                    self._send_error(str(exc))
                    return
            cmd += safe_files
        try:
            result = subprocess.run(
                cmd,
                cwd=str(_WORKSPACE),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode != 0:
                self._send_error(result.stderr.strip() or result.stdout.strip() or "git commit failed")
                return
            self._send_json({"status": "ok", "output": result.stdout.strip()})
        except Exception as exc:
            self._send_error(str(exc))

    def _handle_run_code(self, body: dict) -> None:
        raw = (body.get("path") or "").strip()
        if not raw:
            self._send_error("path is required")
            return
        try:
            file_path = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not file_path.exists():
            self._send_error(f"File not found: {raw}", 404)
            return

        suffix = file_path.suffix.lower()
        args = body.get("args") or []
        stdin_text = body.get("stdin") or ""

        if suffix == ".py":
            cmd = [sys.executable, str(file_path)] + [str(a) for a in args]
        elif suffix in (".js", ".mjs", ".cjs"):
            cmd = ["node", str(file_path)] + [str(a) for a in args]
        elif suffix in (".sh", ".bash"):
            cmd = ["bash", str(file_path)] + [str(a) for a in args]
        else:
            cmd = [str(file_path)] + [str(a) for a in args]

        try:
            result = subprocess.run(
                cmd,
                cwd=str(_WORKSPACE),
                capture_output=True,
                text=True,
                input=stdin_text or None,
                timeout=60,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            self._send_json(
                {
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "exit_code": result.returncode,
                }
            )
        except subprocess.TimeoutExpired:
            self._send_json({"stdout": "", "stderr": "Execution timed out (60s)", "exit_code": -1})
        except Exception as exc:
            self._send_error(f"Execution failed: {exc}")

    def _handle_install(self, body: dict) -> None:
        package = (body.get("package") or "").strip()
        manager = (body.get("manager") or "pip").strip().lower()
        if not package:
            self._send_error("package is required")
            return
        if manager not in ("pip", "npm"):
            self._send_error("manager must be 'pip' or 'npm'")
            return
        # Validate package name to prevent shell injection
        if not re.match(r"^[a-zA-Z0-9_\-\.\[\]@>=<!, ]+$", package):
            self._send_error("Invalid package name")
            return
        if manager == "pip":
            cmd = [sys.executable, "-m", "pip", "install", package]
        else:
            cmd = ["npm", "install", package]
        try:
            result = subprocess.run(
                cmd,
                cwd=str(_WORKSPACE),
                capture_output=True,
                text=True,
                timeout=120,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            self._send_json(
                {
                    "status": "ok" if result.returncode == 0 else "error",
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "exit_code": result.returncode,
                }
            )
        except subprocess.TimeoutExpired:
            self._send_json({"status": "error", "stdout": "", "stderr": "Installation timed out", "exit_code": -1})
        except Exception as exc:
            self._send_error(f"Installation failed: {exc}")

    def _handle_outline(self, qs: dict) -> None:
        """Return a structural outline (classes, functions, methods) for a Python file via AST."""
        raw = qs.get("path", "")
        if not raw:
            self._send_error("path parameter is required")
            return
        try:
            file_path = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not file_path.exists():
            self._send_error(f"File not found: {raw}", 404)
            return
        if file_path.suffix.lower() != ".py":
            self._send_json({"symbols": [], "note": "outline only available for .py files"})
            return
        import ast as _ast
        try:
            source = file_path.read_text(encoding="utf-8", errors="replace")
            tree = _ast.parse(source, filename=str(file_path))
        except SyntaxError as exc:
            self._send_json({"symbols": [], "error": str(exc)})
            return
        symbols: list[dict] = []
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                symbols.append({
                    "kind": "function",
                    "name": node.name,
                    "line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "col": node.col_offset,
                    "args": [a.arg for a in node.args.args],
                    "decorators": [_ast.unparse(d) if hasattr(_ast, "unparse") else "" for d in node.decorator_list],
                })
            elif isinstance(node, _ast.ClassDef):
                methods = [n.name for n in _ast.walk(node) if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))]
                symbols.append({
                    "kind": "class",
                    "name": node.name,
                    "line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "col": node.col_offset,
                    "bases": [_ast.unparse(b) if hasattr(_ast, "unparse") else "" for b in node.bases],
                    "methods": methods,
                })
        symbols.sort(key=lambda s: s["line"])
        self._send_json({"symbols": symbols, "path": raw})

    def _handle_patch(self, body: dict) -> None:
        """Apply a unified diff patch to a file in the workspace."""
        raw = (body.get("path") or "").strip()
        patch = (body.get("patch") or "").strip()
        if not raw:
            self._send_error("path is required")
            return
        if not patch:
            self._send_error("patch is required")
            return
        try:
            file_path = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not file_path.exists():
            self._send_error(f"File not found: {raw}", 404)
            return
        import tempfile, difflib
        original = file_path.read_text(encoding="utf-8", errors="replace")
        # Write patch to temp file and apply with the `patch` command
        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8") as tmp:
            tmp.write(patch)
            patch_file = tmp.name
        try:
            result = subprocess.run(
                ["patch", "-u", str(file_path), patch_file],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode != 0:
                # Restore original on failure
                file_path.write_text(original, encoding="utf-8")
                self._send_error(f"Patch failed: {result.stderr.strip() or result.stdout.strip()}")
                return
            self._send_json({"status": "ok", "path": raw, "output": result.stdout.strip()})
        except FileNotFoundError:
            # `patch` not available — try pure-Python line-based apply
            try:
                patched = self._apply_unified_diff(original, patch)
                file_path.write_text(patched, encoding="utf-8")
                self._send_json({"status": "ok", "path": raw, "output": "applied via python difflib"})
            except Exception as exc:
                self._send_error(f"Patch failed: {exc}")
        except Exception as exc:
            self._send_error(f"Patch failed: {exc}")
        finally:
            try:
                Path(patch_file).unlink(missing_ok=True)
            except Exception:
                pass

    def _apply_unified_diff(self, original: str, patch_text: str) -> str:
        """Minimal pure-Python unified diff applier for simple hunks."""
        import re as _re
        orig_lines = original.splitlines(keepends=True)
        patch_lines = patch_text.splitlines(keepends=True)
        result: list[str] = list(orig_lines)
        offset = 0
        i = 0
        while i < len(patch_lines):
            line = patch_lines[i]
            m = _re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if m:
                orig_start = int(m.group(1)) - 1
                new_start = int(m.group(3)) - 1
                i += 1
                removes: list[str] = []
                adds: list[str] = []
                while i < len(patch_lines) and not patch_lines[i].startswith("@@") and not patch_lines[i].startswith("---") and not patch_lines[i].startswith("+++"):
                    pl = patch_lines[i]
                    if pl.startswith("-"):
                        removes.append(pl[1:])
                    elif pl.startswith("+"):
                        adds.append(pl[1:])
                    i += 1
                idx = orig_start + offset
                result[idx:idx + len(removes)] = adds
                offset += len(adds) - len(removes)
            else:
                i += 1
        return "".join(result)

    def _handle_diagnostics(self, qs: dict) -> None:
        """Run static analysis (pyflakes/py_compile) on a Python file."""
        raw = qs.get("path", "")
        if not raw:
            self._send_error("path parameter is required")
            return
        try:
            file_path = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not file_path.exists():
            self._send_error(f"File not found: {raw}", 404)
            return
        if file_path.suffix.lower() != ".py":
            self._send_json({"diagnostics": [], "note": "diagnostics only available for .py files"})
            return
        diagnostics: list[dict] = []
        # Try pyflakes first, fallback to py_compile
        for tool, cmd in [
            ("pyflakes", [sys.executable, "-m", "pyflakes", str(file_path)]),
            ("pylint", [sys.executable, "-m", "pylint", "--output-format=text", "--score=no", str(file_path)]),
        ]:
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=15, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                if result.stdout.strip() or result.stderr.strip():
                    output = (result.stdout + result.stderr).strip()
                    for line in output.splitlines():
                        parts = line.split(":", 3)
                        if len(parts) >= 3:
                            try:
                                lineno = int(parts[1])
                            except ValueError:
                                lineno = 0
                            diagnostics.append({"tool": tool, "line": lineno, "message": ":".join(parts[2:]).strip(), "raw": line})
                        elif line.strip():
                            diagnostics.append({"tool": tool, "line": 0, "message": line.strip(), "raw": line})
                    break
            except FileNotFoundError:
                continue
            except subprocess.TimeoutExpired:
                break
        # Fallback: py_compile
        if not diagnostics:
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(file_path)],
                    capture_output=True, text=True, timeout=10,
                )
                if result.returncode != 0:
                    for line in (result.stderr or result.stdout).splitlines():
                        diagnostics.append({"tool": "py_compile", "line": 0, "message": line.strip(), "raw": line})
            except Exception:
                pass
        self._send_json({"diagnostics": diagnostics, "path": raw})

    def _handle_format(self, body: dict) -> None:
        """Format a file using black (Python) or prettier (JS/TS/JSON/CSS/HTML)."""
        raw = (body.get("path") or "").strip()
        if not raw:
            self._send_error("path is required")
            return
        try:
            file_path = _safe_path(raw)
        except ValueError as exc:
            self._send_error(str(exc))
            return
        if not file_path.exists():
            self._send_error(f"File not found: {raw}", 404)
            return
        suffix = file_path.suffix.lower()
        original = file_path.read_text(encoding="utf-8", errors="replace")
        if suffix == ".py":
            cmd = [sys.executable, "-m", "black", "--quiet", str(file_path)]
        elif suffix in (".js", ".ts", ".jsx", ".tsx", ".json", ".css", ".html", ".md"):
            cmd = ["npx", "prettier", "--write", str(file_path)]
        else:
            self._send_json({"status": "skipped", "path": raw, "message": f"no formatter for {suffix}"})
            return
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=str(_WORKSPACE))
            if result.returncode != 0:
                self._send_error(f"Format failed: {(result.stderr or result.stdout).strip()}")
                return
            new_content = file_path.read_text(encoding="utf-8", errors="replace")
            changed = new_content != original
            self._send_json({"status": "ok", "path": raw, "changed": changed})
        except FileNotFoundError:
            self._send_error("Formatter not installed")
        except subprocess.TimeoutExpired:
            self._send_error("Format timed out")
        except Exception as exc:
            self._send_error(f"Format failed: {exc}")

    def _handle_git_log(self, qs: dict) -> None:
        """Return recent git log entries."""
        limit = max(1, min(int(qs.get("limit", "20")), 100))
        try:
            result = subprocess.run(
                ["git", "log", f"--max-count={limit}", "--pretty=format:%H|%h|%an|%ae|%ai|%s"],
                cwd=str(_WORKSPACE), capture_output=True, text=True, timeout=10,
            )
            commits = []
            for line in result.stdout.splitlines():
                parts = line.split("|", 5)
                if len(parts) == 6:
                    commits.append({"hash": parts[0], "short_hash": parts[1], "author": parts[2], "email": parts[3], "date": parts[4], "subject": parts[5]})
            self._send_json({"commits": commits})
        except Exception as exc:
            self._send_error(str(exc))

    def _handle_git_branches(self, _qs: dict) -> None:
        """List git branches."""
        try:
            result = subprocess.run(
                ["git", "branch", "-a", "--format=%(refname:short)|%(HEAD)|%(upstream:short)"],
                cwd=str(_WORKSPACE), capture_output=True, text=True, timeout=10,
            )
            branches = []
            for line in result.stdout.splitlines():
                parts = line.split("|")
                name = parts[0].strip()
                current = parts[1].strip() == "*" if len(parts) > 1 else False
                upstream = parts[2].strip() if len(parts) > 2 else ""
                if name:
                    branches.append({"name": name, "current": current, "upstream": upstream})
            self._send_json({"branches": branches})
        except Exception as exc:
            self._send_error(str(exc))

    def _handle_chat(self, body: dict) -> None:
        message = (body.get("message") or "").strip()
        if not message:
            self._send_error("message is required")
            return
        session_id = (body.get("session_id") or "default").strip() or "default"
        agent_type = body.get("agent_type")
        model = body.get("model")
        user_id = body.get("user_id")
        try:
            result = VOICE_CODING_BRIDGE.chat(
                session_id=session_id,
                message=message,
                agent_type=agent_type,
                model=model,
                user_id=user_id,
            )
            self._send_json(result)
        except Exception as exc:
            append_backend_log({"stage": "chat_error", "error": repr(exc)})
            self._send_error(f"Chat failed: {exc}", 500)

    def _handle_agent_config(self) -> None:
        self._send_json(VOICE_CODING_BRIDGE.get_config())

    # ------------------------------------------------------------------
    # Request dispatch
    # ------------------------------------------------------------------

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_cors_preflight()

    def do_GET(self) -> None:  # noqa: N802
        path = self._path_info()
        qs = self._parse_qs()
        append_backend_log({"stage": "request", "method": "GET", "path": path, "qs": qs})
        try:
            if path in ("/health", "/api/health"):
                self._handle_health(qs)
            elif path == "/api/files":
                self._handle_list_files(qs)
            elif path == "/api/file":
                self._handle_read_file(qs)
            elif path == "/api/search":
                self._handle_search(qs)
            elif path == "/api/git/status":
                self._handle_git_status(qs)
            elif path == "/api/git/diff":
                self._handle_git_diff(qs)
            elif path == "/api/git/log":
                self._handle_git_log(qs)
            elif path == "/api/git/branches":
                self._handle_git_branches(qs)
            elif path == "/api/outline":
                self._handle_outline(qs)
            elif path == "/api/diagnostics":
                self._handle_diagnostics(qs)
            elif path == "/api/agent-config":
                self._handle_agent_config()
            elif path in ("/", "/index.html"):
                self._serve_static(ROOT / "index.html")
            elif path == "/index.css":
                self._serve_static(ROOT / "index.css")
            elif path == "/script.js":
                self._serve_static(ROOT / "script.js")
            else:
                self._send_error("Not found", 404)
        except Exception as exc:
            append_backend_log({"stage": "unhandled_error", "error": repr(exc)})
            self._send_error(f"Internal server error: {exc}", 500)

    def do_POST(self) -> None:  # noqa: N802
        path = self._path_info()
        append_backend_log({"stage": "request", "method": "POST", "path": path})
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_error(str(exc))
            return
        try:
            if path == "/api/file":
                self._handle_write_file(body)
            elif path == "/api/rename":
                self._handle_rename(body)
            elif path == "/api/mkdir":
                self._handle_mkdir(body)
            elif path == "/api/terminal":
                self._handle_terminal(body)
            elif path == "/api/git/stage":
                self._handle_git_stage(body)
            elif path == "/api/git/commit":
                self._handle_git_commit(body)
            elif path == "/api/run":
                self._handle_run_code(body)
            elif path == "/api/install":
                self._handle_install(body)
            elif path == "/api/patch":
                self._handle_patch(body)
            elif path == "/api/format":
                self._handle_format(body)
            elif path == "/api/chat":
                self._handle_chat(body)
            else:
                self._send_error("Not found", 404)
        except Exception as exc:
            append_backend_log({"stage": "unhandled_error", "error": repr(exc)})
            self._send_error(f"Internal server error: {exc}", 500)

    def do_DELETE(self) -> None:  # noqa: N802
        path = self._path_info()
        qs = self._parse_qs()
        append_backend_log({"stage": "request", "method": "DELETE", "path": path, "qs": qs})
        try:
            if path == "/api/file":
                self._handle_delete_file(qs)
            else:
                self._send_error("Not found", 404)
        except Exception as exc:
            append_backend_log({"stage": "unhandled_error", "error": repr(exc)})
            self._send_error(f"Internal server error: {exc}", 500)


# ---------------------------------------------------------------------------
# Server entry point
# ---------------------------------------------------------------------------

class _ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    initialize_workspace()
    print(f"[coding-backend] workspace={WORKSPACE_ROOT}", flush=True)
    print(f"[coding-backend] Listening on http://0.0.0.0:{PORT}", flush=True)
    with _ThreadedTCPServer(("0.0.0.0", PORT), CodingHandler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("[coding-backend] Shutting down.", flush=True)


if __name__ == "__main__":
    main()
