from __future__ import annotations

import json
import os
import time

import httpx
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("CodingEnv")

API_BASE = os.environ.get("CODING_API_BASE", "http://127.0.0.1:8002/api")
MCP_LOG_PATH = os.environ.get("CODING_MCP_LOG_PATH")
HTTP_TIMEOUT_SECONDS = float(os.environ.get("CODING_HTTP_TIMEOUT_SECONDS", "30"))


# ---------------------------------------------------------------------------
# Logging and HTTP helpers
# ---------------------------------------------------------------------------

def log_mcp_event(stage: str, tool_name: str, **payload) -> None:
    if not MCP_LOG_PATH:
        return
    log_dir = os.path.dirname(MCP_LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    with open(MCP_LOG_PATH, "a", encoding="utf-8") as log_file:
        log_file.write(
            json.dumps(
                {"timestamp": time.time(), "stage": stage, "tool_name": tool_name, **payload},
                ensure_ascii=False,
            )
            + "\n"
        )


async def request_api(
    method: str, path: str, tool_name: str, json_body: dict | None = None, params: dict | None = None
) -> dict:
    """Make an HTTP request to the coding backend REST API."""
    url = f"{API_BASE}{path}"
    log_mcp_event("request", tool_name, method=method, url=url, json_body=json_body, params=params)
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = await client.request(method, url, json=json_body, params=params)
    try:
        response.raise_for_status()
    except Exception as exc:
        log_mcp_event(
            "error",
            tool_name,
            method=method,
            url=url,
            json_body=json_body,
            error=repr(exc),
            response_text=response.text,
        )
        raise
    payload = response.json()
    log_mcp_event(
        "response",
        tool_name,
        method=method,
        url=url,
        status_code=response.status_code,
        response_text=response.text[:500],
    )
    return payload


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def read_file(path: str) -> str:
    """Read the content of a file in the workspace.

    Args:
        path: Path to the file relative to the workspace root.

    Returns:
        Formatted string containing the file path, detected language, and content.
    """
    payload = await request_api("GET", "/file", "read_file", params={"path": path})
    language = payload.get("language", "plaintext")
    content = payload.get("content", "")
    return f"path={payload.get('path', path)}\nlanguage={language}\n---\n{content}"


@mcp.tool()
async def write_file(path: str, content: str) -> str:
    """Write content to a file in the workspace, creating it if it does not exist.

    Parent directories are created automatically.

    Args:
        path: Path to the file relative to the workspace root.
        content: The full content to write to the file.

    Returns:
        Status message confirming the write operation.
    """
    payload = await request_api("POST", "/file", "write_file", json_body={"path": path, "content": content})
    return f"status={payload.get('status', 'ok')} path={payload.get('path', path)}"


@mcp.tool()
async def list_directory(path: str = "") -> str:
    """List the contents of a directory in the workspace.

    Args:
        path: Path to the directory relative to the workspace root. Defaults to
              the workspace root when empty.

    Returns:
        Formatted list of entries with name, type (file/dir), size, and modified time.
    """
    payload = await request_api("GET", "/files", "list_directory", params={"path": path})
    entries = payload.get("entries", [])
    if not entries:
        return f"status=success path={path or '.'} count=0\n(empty directory)"
    lines = [f"status=success path={path or '.'} count={len(entries)}"]
    for entry in entries:
        size_str = f"{entry['size']}B" if entry["type"] == "file" else "-"
        lines.append(
            f"  {entry['type']:4s}  {entry['name']}  size={size_str}  modified={entry.get('modified', 0):.0f}"
        )
    return "\n".join(lines)


@mcp.tool()
async def create_directory(path: str) -> str:
    """Create a directory (and any missing parent directories) in the workspace.

    Args:
        path: Path to the new directory relative to the workspace root.

    Returns:
        Status message confirming creation.
    """
    payload = await request_api("POST", "/mkdir", "create_directory", json_body={"path": path})
    return f"status={payload.get('status', 'ok')} path={payload.get('path', path)}"


@mcp.tool()
async def delete_path(path: str) -> str:
    """Delete a file or empty directory from the workspace.

    Args:
        path: Path relative to the workspace root to delete.

    Returns:
        Status message confirming deletion.
    """
    payload = await request_api("DELETE", "/file", "delete_path", params={"path": path})
    return f"status={payload.get('status', 'ok')} path={payload.get('path', path)}"


@mcp.tool()
async def rename_path(old_path: str, new_path: str) -> str:
    """Rename or move a file or directory within the workspace.

    Args:
        old_path: Current path relative to the workspace root.
        new_path: Destination path relative to the workspace root.

    Returns:
        Status message with old and new paths.
    """
    payload = await request_api(
        "POST",
        "/rename",
        "rename_path",
        json_body={"old_path": old_path, "new_path": new_path},
    )
    return (
        f"status={payload.get('status', 'ok')} "
        f"old_path={payload.get('old_path', old_path)} "
        f"new_path={payload.get('new_path', new_path)}"
    )


@mcp.tool()
async def execute_command(command: str, cwd: str = "", timeout: int = 30) -> str:
    """Execute a shell command in the workspace sandbox.

    The working directory is constrained to the workspace root or /tmp.
    Commands are run with a configurable timeout.

    Args:
        command: Shell command string to execute.
        cwd: Working directory relative to the workspace root. Defaults to
             workspace root when empty.
        timeout: Maximum execution time in seconds (1–120). Defaults to 30.

    Returns:
        Formatted output including stdout, stderr, exit code, and timeout status.
    """
    payload = await request_api(
        "POST",
        "/terminal",
        "execute_command",
        json_body={"command": command, "cwd": cwd, "timeout": timeout},
    )
    timed_out = payload.get("timed_out", False)
    lines = [
        f"exit_code={payload.get('exit_code', -1)} timed_out={timed_out}",
        f"stdout:\n{payload.get('stdout', '').strip() or '(empty)'}",
        f"stderr:\n{payload.get('stderr', '').strip() or '(empty)'}",
    ]
    return "\n".join(lines)


@mcp.tool()
async def search_in_files(query: str, path: str = "", file_pattern: str = "") -> str:
    """Search for a text string across files in the workspace using grep.

    Args:
        query: The text string to search for (fixed-string matching).
        path: Directory to search in, relative to workspace root. Defaults to
              the entire workspace root when empty.
        file_pattern: Glob pattern to filter files (e.g. '*.py'). Defaults to
                      all files when empty.

    Returns:
        Formatted list of matches with file path, line number, and matching content.
    """
    params: dict = {"query": query}
    if path:
        params["path"] = path
    if file_pattern:
        params["pattern"] = file_pattern
    payload = await request_api("GET", "/search", "search_in_files", params=params)
    results = payload.get("results", [])
    if not results:
        return f"status=success query={query!r} matches=0\n(no matches found)"
    lines = [f"status=success query={query!r} matches={len(results)}"]
    for match in results:
        lines.append(
            f"  {match.get('file', '?')}:{match.get('line_number', 0)}: {match.get('content', '').rstrip()}"
        )
    return "\n".join(lines)


@mcp.tool()
async def run_code(file_path: str, args: str = "", stdin: str = "") -> str:
    """Execute a code file in the workspace.

    Supports Python (.py), Node.js (.js/.mjs/.cjs), and Bash (.sh/.bash) files.
    The interpreter is selected automatically based on the file extension.

    Args:
        file_path: Path to the file relative to the workspace root.
        args: Space-separated command-line arguments to pass to the script.
        stdin: Optional text to pass as standard input to the process.

    Returns:
        Formatted output containing stdout, stderr, and exit code.
    """
    args_list = args.split() if args.strip() else []
    payload = await request_api(
        "POST",
        "/run",
        "run_code",
        json_body={"path": file_path, "args": args_list, "stdin": stdin},
    )
    lines = [
        f"exit_code={payload.get('exit_code', -1)}",
        f"stdout:\n{payload.get('stdout', '').strip() or '(empty)'}",
        f"stderr:\n{payload.get('stderr', '').strip() or '(empty)'}",
    ]
    return "\n".join(lines)


@mcp.tool()
async def get_git_status() -> str:
    """Get the current git status of the workspace repository.

    Returns:
        Formatted string showing current branch, staged files, unstaged files,
        and untracked files.
    """
    payload = await request_api("GET", "/git/status", "get_git_status")
    staged = payload.get("staged", [])
    unstaged = payload.get("unstaged", [])
    untracked = payload.get("untracked", [])
    lines = [
        f"branch={payload.get('branch', 'unknown')}",
        f"staged ({len(staged)}): {', '.join(staged) or '(none)'}",
        f"unstaged ({len(unstaged)}): {', '.join(unstaged) or '(none)'}",
        f"untracked ({len(untracked)}): {', '.join(untracked) or '(none)'}",
    ]
    return "\n".join(lines)


@mcp.tool()
async def get_git_diff(file_path: str = "") -> str:
    """Get git diff output for a specific file or all unstaged changes.

    Args:
        file_path: Path to the file relative to the workspace root. When empty,
                   returns the diff for all changed files.

    Returns:
        Unified diff output as a string.
    """
    params: dict = {}
    if file_path.strip():
        params["path"] = file_path.strip()
    payload = await request_api("GET", "/git/diff", "get_git_diff", params=params or None)
    diff = payload.get("diff", "")
    if not diff.strip():
        target = file_path.strip() or "all files"
        return f"status=success target={target}\n(no diff)"
    return diff


@mcp.tool()
async def git_stage(paths: str) -> str:
    """Stage one or more files for the next git commit.

    Args:
        paths: Comma-separated list of file paths relative to the workspace root,
               or "." to stage all changes.

    Returns:
        Status message confirming which paths were staged.
    """
    raw = paths.strip()
    if not raw:
        raise ValueError("paths must be a non-empty comma-separated list or '.'")
    path_list = [p.strip() for p in raw.split(",") if p.strip()]
    payload = await request_api(
        "POST",
        "/git/stage",
        "git_stage",
        json_body={"paths": path_list},
    )
    staged = payload.get("staged", path_list)
    return f"status={payload.get('status', 'ok')} staged={', '.join(str(p) for p in staged)}"


@mcp.tool()
async def git_commit(message: str) -> str:
    """Commit all staged changes with the given commit message.

    Files must be staged first using the git_stage tool. Only previously staged
    changes are included in the commit.

    Args:
        message: The commit message describing the changes.

    Returns:
        Status message with git output confirming the commit.
    """
    if not message.strip():
        raise ValueError("message must not be empty")
    payload = await request_api(
        "POST",
        "/git/commit",
        "git_commit",
        json_body={"message": message.strip()},
    )
    return f"status={payload.get('status', 'ok')}\n{payload.get('output', '').strip()}"


@mcp.tool()
async def install_package(package: str, manager: str = "pip") -> str:
    """Install a package using pip or npm.

    Args:
        package: The package name or pip/npm install specifier (e.g. 'requests',
                 'numpy>=1.24', 'lodash').
        manager: Package manager to use: 'pip' for Python packages or 'npm' for
                 Node.js packages. Defaults to 'pip'.

    Returns:
        Formatted output with installation status, stdout, and stderr.
    """
    payload = await request_api(
        "POST",
        "/install",
        "install_package",
        json_body={"package": package.strip(), "manager": manager.strip()},
    )
    lines = [
        f"status={payload.get('status', 'unknown')} exit_code={payload.get('exit_code', -1)}",
        f"stdout:\n{payload.get('stdout', '').strip() or '(empty)'}",
        f"stderr:\n{payload.get('stderr', '').strip() or '(empty)'}",
    ]
    return "\n".join(lines)


@mcp.tool()
async def get_workspace_info() -> str:
    """Get high-level information about the coding workspace.

    Returns workspace path, git repository status (branch, staged/unstaged counts),
    and a directory listing of the workspace root.

    Returns:
        Formatted summary of workspace state.
    """
    health_payload = await request_api("GET", "/health".replace("/api", ""), "get_workspace_info_health")
    git_payload = await request_api("GET", "/git/status", "get_workspace_info_git")
    files_payload = await request_api("GET", "/files", "get_workspace_info_files")

    workspace = health_payload.get("workspace", "unknown")
    branch = git_payload.get("branch", "unknown")
    staged = git_payload.get("staged", [])
    unstaged = git_payload.get("unstaged", [])
    untracked = git_payload.get("untracked", [])
    entries = files_payload.get("entries", [])

    file_names = [e["name"] for e in entries if e["type"] == "file"]
    dir_names = [e["name"] for e in entries if e["type"] == "dir"]

    lines = [
        f"workspace={workspace}",
        f"git_branch={branch}",
        f"git_staged={len(staged)} file(s)",
        f"git_unstaged={len(unstaged)} file(s)",
        f"git_untracked={len(untracked)} file(s)",
        f"root_files={', '.join(file_names) or '(none)'}",
        f"root_dirs={', '.join(dir_names) or '(none)'}",
        f"total_entries={len(entries)}",
    ]
    return "\n".join(lines)


@mcp.tool()
async def get_code_outline(file_path: str) -> str:
    """Get a structural outline of a Python file: classes, functions, methods with line numbers.

    Args:
        file_path: Path to the .py file relative to the workspace root.

    Returns:
        Formatted outline listing all classes and functions with their line numbers.
    """
    payload = await request_api("GET", "/outline", "get_code_outline", params={"path": file_path})
    symbols = payload.get("symbols", [])
    if not symbols:
        note = payload.get("note") or payload.get("error") or "no symbols found"
        return f"status=success path={file_path}\n{note}"
    lines = [f"status=success path={file_path} symbols={len(symbols)}"]
    for sym in symbols:
        kind = sym.get("kind", "?")
        name = sym.get("name", "?")
        lineno = sym.get("line", 0)
        end_line = sym.get("end_line", lineno)
        if kind == "class":
            bases = ", ".join(sym.get("bases") or [])
            methods = ", ".join(sym.get("methods") or [])
            lines.append(f"  class {name}({bases}) L{lineno}-{end_line} methods=[{methods}]")
        else:
            args = ", ".join(sym.get("args") or [])
            decs = ", ".join(sym.get("decorators") or [])
            lines.append(f"  {kind} {name}({args}) L{lineno}-{end_line}" + (f" @{decs}" if decs else ""))
    return "\n".join(lines)


@mcp.tool()
async def patch_file(file_path: str, patch: str) -> str:
    """Apply a unified diff patch to a file in the workspace.

    The patch must be in unified diff format (output of `diff -u` or `git diff`).
    The file will be modified in place.

    Args:
        file_path: Path to the target file relative to the workspace root.
        patch: The unified diff patch text to apply.

    Returns:
        Status message confirming the patch was applied.
    """
    payload = await request_api(
        "POST", "/patch", "patch_file", json_body={"path": file_path, "patch": patch}
    )
    output = payload.get("output", "")
    return f"status={payload.get('status', 'ok')} path={payload.get('path', file_path)}" + (f"\n{output}" if output else "")


@mcp.tool()
async def get_diagnostics(file_path: str) -> str:
    """Run static analysis on a Python file and return warnings/errors.

    Uses pyflakes or pylint if available, falls back to py_compile for syntax errors.

    Args:
        file_path: Path to the .py file relative to the workspace root.

    Returns:
        Formatted list of diagnostic messages with line numbers.
    """
    payload = await request_api("GET", "/diagnostics", "get_diagnostics", params={"path": file_path})
    diagnostics = payload.get("diagnostics", [])
    if not diagnostics:
        note = payload.get("note") or "no issues found"
        return f"status=clean path={file_path}\n{note}"
    lines = [f"status=has_issues path={file_path} count={len(diagnostics)}"]
    for d in diagnostics:
        lineno = d.get("line", 0)
        msg = d.get("message", d.get("raw", ""))
        tool = d.get("tool", "?")
        lines.append(f"  [{tool}] L{lineno}: {msg}")
    return "\n".join(lines)


@mcp.tool()
async def format_file(file_path: str) -> str:
    """Format a source file using black (Python) or prettier (JS/TS/JSON/CSS/HTML).

    Args:
        file_path: Path to the file relative to the workspace root.

    Returns:
        Status message indicating whether the file was reformatted.
    """
    payload = await request_api("POST", "/format", "format_file", json_body={"path": file_path})
    status = payload.get("status", "ok")
    changed = payload.get("changed", False)
    msg = payload.get("message", "")
    return f"status={status} path={payload.get('path', file_path)} changed={changed}" + (f" note={msg}" if msg else "")


@mcp.tool()
async def get_git_log(limit: int = 20) -> str:
    """Get recent git commit history for the workspace repository.

    Args:
        limit: Maximum number of commits to return (1–100). Defaults to 20.

    Returns:
        Formatted list of recent commits with hash, author, date, and subject.
    """
    safe_limit = max(1, min(limit, 100))
    payload = await request_api("GET", "/git/log", "get_git_log", params={"limit": str(safe_limit)})
    commits = payload.get("commits", [])
    if not commits:
        return "status=success count=0\n(no commits)"
    lines = [f"status=success count={len(commits)}"]
    for c in commits:
        lines.append(f"  {c.get('short_hash', '?')} {c.get('date', '?')[:10]} {c.get('author', '?')}: {c.get('subject', '')}")
    return "\n".join(lines)


@mcp.tool()
async def list_git_branches() -> str:
    """List all git branches in the workspace repository.

    Returns:
        Formatted list of branches, marking the current branch with *.
    """
    payload = await request_api("GET", "/git/branches", "list_git_branches")
    branches = payload.get("branches", [])
    if not branches:
        return "status=success count=0\n(no branches)"
    lines = [f"status=success count={len(branches)}"]
    for b in branches:
        marker = "* " if b.get("current") else "  "
        upstream = f" -> {b['upstream']}" if b.get("upstream") else ""
        lines.append(f"{marker}{b['name']}{upstream}")
    return "\n".join(lines)


@mcp.tool()
async def copy_file(source_path: str, dest_path: str) -> str:
    """Copy a file within the workspace.

    Creates a duplicate of the source file at the destination path.
    Parent directories for the destination are created automatically.

    Args:
        source_path: Path to the source file relative to the workspace root.
        dest_path: Path for the copy relative to the workspace root.

    Returns:
        Status message confirming the copy.
    """
    # Read source
    source_payload = await request_api("GET", "/file", "copy_file_read", params={"path": source_path})
    content = source_payload.get("content", "")
    # Write dest
    payload = await request_api("POST", "/file", "copy_file_write", json_body={"path": dest_path, "content": content})
    return f"status={payload.get('status', 'ok')} copied={source_path} -> {dest_path}"


@mcp.tool()
async def get_file_info(path: str) -> str:
    """Get metadata about a file or directory (size, type, modification time).

    Args:
        path: Path to the file or directory relative to the workspace root.

    Returns:
        Formatted string with file metadata.
    """
    # List the parent directory to find the entry
    parts = path.strip("/").rsplit("/", 1)
    parent = parts[0] if len(parts) > 1 else ""
    name = parts[-1]
    payload = await request_api("GET", "/files", "get_file_info", params={"path": parent})
    entries = payload.get("entries", [])
    for entry in entries:
        if entry.get("name") == name:
            return (
                f"name={entry['name']}\n"
                f"type={entry['type']}\n"
                f"size={entry.get('size', 0)} bytes\n"
                f"modified={entry.get('modified', 0):.0f}"
            )
    return f"status=not_found path={path}"


@mcp.tool()
async def git_checkout_file(file_path: str) -> str:
    """Discard unstaged changes to a specific file by checking out the last committed version.

    This is equivalent to ``git checkout -- <file>``.  Use with caution as
    uncommitted changes will be lost.

    Args:
        file_path: Path to the file relative to the workspace root.

    Returns:
        Status message confirming the checkout.
    """
    payload = await request_api(
        "POST",
        "/terminal",
        "git_checkout_file",
        json_body={"command": f"git checkout -- {file_path}", "cwd": "", "timeout": 10},
    )
    exit_code = payload.get("exit_code", -1)
    if exit_code == 0:
        return f"status=ok path={file_path} (reverted to last committed version)"
    stderr = payload.get("stderr", "").strip()
    return f"status=error path={file_path} exit_code={exit_code}\n{stderr}"


@mcp.tool()
async def search_and_replace(
    file_path: str, search: str, replace: str, regex: bool = False
) -> str:
    """Search and replace text in a file.

    Performs a find-and-replace on the file content, then writes the result back.
    By default uses literal string matching; set ``regex=True`` for regular
    expression matching.

    Args:
        file_path: Path to the file relative to the workspace root.
        search: The text (or regex pattern) to find.
        replace: The replacement text.
        regex: Whether to interpret *search* as a regular expression. Defaults to False.

    Returns:
        Status message with the number of replacements made.
    """
    import re as _re

    # Read file
    read_payload = await request_api("GET", "/file", "search_and_replace_read", params={"path": file_path})
    content = read_payload.get("content", "")

    if regex:
        new_content, count = _re.subn(search, replace, content)
    else:
        count = content.count(search)
        new_content = content.replace(search, replace)

    if count == 0:
        return f"status=no_match path={file_path} replacements=0"

    write_payload = await request_api(
        "POST", "/file", "search_and_replace_write", json_body={"path": file_path, "content": new_content}
    )
    return f"status={write_payload.get('status', 'ok')} path={file_path} replacements={count}"


@mcp.tool()
async def append_to_file(path: str, content: str) -> str:
    """Append text to the end of an existing file.

    If the file does not exist it will be created.

    Args:
        path: Path to the file relative to the workspace root.
        content: The text to append.

    Returns:
        Status message confirming the append.
    """
    # Read existing content (may be empty / not-found)
    try:
        read_payload = await request_api("GET", "/file", "append_to_file_read", params={"path": path})
        existing = read_payload.get("content", "")
    except Exception:
        existing = ""

    new_content = existing + content
    payload = await request_api("POST", "/file", "append_to_file_write", json_body={"path": path, "content": new_content})
    return f"status={payload.get('status', 'ok')} path={payload.get('path', path)} appended={len(content)} chars"


if __name__ == "__main__":
    mcp.run()
