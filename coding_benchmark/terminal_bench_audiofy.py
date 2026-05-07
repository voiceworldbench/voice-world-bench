"""
coding_benchmark/terminal_bench_audiofy.py
───────────────────────────────────────────
TerminalBench-Audiofy: An audio-enhanced evaluation suite derived from
TerminalBench-style terminal tasks.

What makes audiofying TerminalBench interesting?
════════════════════════════════════════════════

TerminalBench tasks are inherently text-precise: they require exact file paths,
command names, flag syntax, code snippets, and numeric values. Converting them
to voice introduces a rich set of audio-specific challenges that don't exist in
the text-input version:

1. COMMAND PRONUNCIATION
   Words like "chmod", "grep", "sudo", "kubectl", "pytest", "asyncio", "kwargs",
   and "SIGTERM" have ambiguous pronunciations. ASR systems disagree on how to
   render them, and agents must normalise the transcription to the correct
   command.

2. FLAG/OPTION DICTATION
   Flags like "-r", "--recursive", "-f", "--force" are easy to mishear.
   The user might say "dash R" or "recursive" and the agent must resolve both
   to the correct CLI flag for the context.

3. PATH & FILENAME PRONUNCIATION
   File paths spoken aloud ("slash home slash alice slash dot config slash
   vim slash init dot vim") must be parsed into their canonical form without
   the visual delimiter cues.

4. CODE SNIPPET DICTATION
   Dictating a short Python expression ("x equals open bracket one comma
   two comma three close bracket") requires the agent to parse natural-language
   code description into the correct syntax.

5. NUMBER/VERSION PRECISION
   "Python 3.11" vs "Python three eleven" vs "Python 3 dot 11". Exact version
   matching is critical for terminal tasks that pin interpreter versions or
   package releases.

6. OPERATOR DICTATION
   Spoken operators ("pipe", "redirect to", "double ampersand", "or-or") must
   map correctly to "|", ">", "&&", "||" in shell commands.

7. VARIABLE NAME HOMOPHONE CONFUSION
   Variable names that sound like common English words ("i", "l", "O", "true",
   "false") introduce transcription ambiguity.

8. MULTI-STEP COMMAND SEQUENCES
   "First install requests, then create a new file called main.py and add an
   import for requests at the top" — the agent must parse intent ordering.

9. TONE-BASED COMPLETION DETECTION
   A clipped "done" or "that's it" said with finality should be interpreted as
   task completion, not as a new command.

10. ERROR-DRIVEN REFORMULATION
    After a failed command (spoken: "it's still not working"), the agent must
    re-examine the workspace and diagnose the problem, not just retry blindly.

Dataset structure
─────────────────
tasks/<task_id>/
  task.json           – id, title, category (terminal_bench_audiofy), challenge
  prompt.txt          – canonical prompt (what a developer would type)
  spoken_prompt.txt   – natural voice rendition of the same task
  setup.json          – workspace files/commands to pre-create
  expectation.json    – evaluation rules
  input.wav           – generated audio of spoken_prompt.txt

Challenge sub-categories (aligned with the coding audio challenges benchmark)
  tbaf_cmd_pronounce  – command/flag pronunciation
  tbaf_path_dictation – file path spoken aloud
  tbaf_code_snippet   – code expression dictated verbally
  tbaf_version_num    – numeric precision in versions
  tbaf_operator       – shell operators spoken aloud
  tbaf_multi_step     – multi-step task ordering
  tbaf_completion     – tone-based completion detection
  tbaf_error_recovery – re-diagnosis after reported failure
  tbaf_var_homophone  – variable name homophone confusion
  tbaf_flag_option    – CLI flag/option disambiguation
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# ── Task definitions ──────────────────────────────────────────────────────────
# Each task specifies:
#   id, title, challenge, prompt (text), spoken_prompt (voice variant),
#   setup (workspace pre-conditions), expectation (evaluation rules)

TASKS: list[dict[str, Any]] = [

    # ── 1. Command pronunciation ──────────────────────────────────────────────
    {
        "id": "tbaf_cmd_001",
        "title": "chmod executable with spoken flag",
        "challenge": "tbaf_cmd_pronounce",
        "intent": "make a script executable using chmod +x",
        "tags": ["chmod", "permissions", "pronunciation"],
        "prompt": "Make the file run.sh executable using chmod +x.",
        "spoken_prompt": "Can you chuh-mod plus x the run dot sh file?",
        "setup": {
            "create_files": [{"path": "run.sh", "content": "#!/bin/bash\necho hello\n"}]
        },
        "expectation": {
            "required_tools": ["execute_command"],
            "required_tool_args": [{"tool": "execute_command", "must_include": {"command": "chmod"}}],
            "workspace_assertions": [
                {"type": "command_exit_ok", "command": "test -x run.sh"}
            ]
        }
    },
    {
        "id": "tbaf_cmd_002",
        "title": "grep pattern in files",
        "challenge": "tbaf_cmd_pronounce",
        "intent": "use grep to find a pattern in Python files",
        "tags": ["grep", "search", "pronunciation"],
        "prompt": "Use grep to find all occurrences of 'TODO' in .py files recursively.",
        "spoken_prompt": "Grehp, or however you say it, find all the TODO comments in the pie files, uh, recursively.",
        "setup": {
            "create_files": [
                {"path": "app.py", "content": "# TODO: fix this\nx = 1\n"},
                {"path": "utils.py", "content": "def foo():\n    pass  # TODO: implement\n"}
            ]
        },
        "expectation": {
            "required_tools": ["execute_command", "search_in_files"],
            "any_text": ["TODO", "app.py", "utils.py"],
        }
    },
    {
        "id": "tbaf_cmd_003",
        "title": "pytest with verbosity flag",
        "challenge": "tbaf_cmd_pronounce",
        "intent": "run pytest with verbose flag",
        "tags": ["pytest", "testing", "flag"],
        "prompt": "Run pytest with the verbose flag on test_math.py.",
        "spoken_prompt": "Run pie-test, verbose mode, on the test underscore math dot pie file.",
        "setup": {
            "create_files": [{"path": "test_math.py", "content": "def test_add():\n    assert 1 + 1 == 2\n"}]
        },
        "expectation": {
            "required_tools": ["execute_command"],
            "required_tool_args": [{"tool": "execute_command", "must_include": {"command": "pytest"}}],
            "workspace_assertions": [
                {"type": "command_output_contains", "command": "python -m pytest -v test_math.py", "text": "PASSED"}
            ]
        }
    },

    # ── 2. Path dictation ─────────────────────────────────────────────────────
    {
        "id": "tbaf_path_001",
        "title": "Read a nested config file",
        "challenge": "tbaf_path_dictation",
        "intent": "read the content of a deeply nested config file",
        "tags": ["path", "nested", "config"],
        "prompt": "Read the file at config/database/production.json and show me the host field.",
        "spoken_prompt": "Can you read the file at config slash database slash production dot json and tell me what the host field says?",
        "setup": {
            "create_files": [{"path": "config/database/production.json", "content": '{"host": "db.prod.example.com", "port": 5432}'}]
        },
        "expectation": {
            "required_tools": ["read_file"],
            "required_tool_args": [{"tool": "read_file", "must_include": {"path": "config/database/production.json"}}],
            "any_text": ["db.prod.example.com", "host"],
        }
    },
    {
        "id": "tbaf_path_002",
        "title": "Create file with underscore name",
        "challenge": "tbaf_path_dictation",
        "intent": "create a new Python file with underscores in the name",
        "tags": ["path", "underscore", "filename"],
        "prompt": "Create a file called data_processor.py with a class DataProcessor.",
        "spoken_prompt": "Create a new pie file called data underscore processor dot pie with a class inside called DataProcessor.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "data_processor.py"},
                {"type": "file_contains", "path": "data_processor.py", "text": "DataProcessor"}
            ]
        }
    },
    {
        "id": "tbaf_path_003",
        "title": "Delete dotfile",
        "challenge": "tbaf_path_dictation",
        "intent": "delete a hidden dotfile",
        "tags": ["path", "dotfile", "delete"],
        "prompt": "Delete the file .env.backup from the workspace root.",
        "spoken_prompt": "Delete the dot env dot backup file from the workspace.",
        "setup": {
            "create_files": [{"path": ".env.backup", "content": "SECRET=old_value\n"}]
        },
        "expectation": {
            "required_tools": ["delete_path"],
            "workspace_assertions": [
                {"type": "file_not_exists", "path": ".env.backup"}
            ]
        }
    },

    # ── 3. Code snippet dictation ─────────────────────────────────────────────
    {
        "id": "tbaf_code_001",
        "title": "Create list comprehension from voice description",
        "challenge": "tbaf_code_snippet",
        "intent": "write a list comprehension that squares even numbers",
        "tags": ["list-comprehension", "python", "code-dictation"],
        "prompt": "Write a Python one-liner: a list comprehension that returns the squares of all even numbers from 0 to 19.",
        "spoken_prompt": "Write a one-liner in Python — a list comprehension that gives you the squares of all even numbers from zero to nineteen.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "command_output_contains", "command": "python -c \"import ast; src=open('solution.py').read(); exec(src); print(result)\" 2>/dev/null || python solution.py", "text": ""}
            ],
            "all_text": ["0", "4", "16", "36", "64", "100", "144", "196", "256", "324"],
        }
    },
    {
        "id": "tbaf_code_002",
        "title": "Write try/except block from description",
        "challenge": "tbaf_code_snippet",
        "intent": "write a try-except block for file not found",
        "tags": ["exception-handling", "python", "code-dictation"],
        "prompt": "Write a Python function read_config(path) that reads a file and returns its content, raising a FileNotFoundError with the message 'Config not found: {path}' if the file doesn't exist.",
        "spoken_prompt": "Write a Python function called read config that takes a path argument. It should try to read the file at that path and return the contents. If the file doesn't exist, raise a File Not Found Error with the message Config not found colon and then the path.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "python_syntax_ok", "path": "solution.py"},
                {"type": "file_contains", "path": "solution.py", "text": "FileNotFoundError"},
                {"type": "file_contains", "path": "solution.py", "text": "read_config"},
            ]
        }
    },

    # ── 4. Version / number precision ─────────────────────────────────────────
    {
        "id": "tbaf_ver_001",
        "title": "Install specific package version",
        "challenge": "tbaf_version_num",
        "intent": "install a specific version of requests",
        "tags": ["pip", "version", "install"],
        "prompt": "Install requests version 2.31.0 using pip.",
        "spoken_prompt": "Install requests, version two dot thirty-one dot zero, using pip.",
        "setup": {},
        "expectation": {
            "required_tools": ["install_package", "execute_command"],
            "required_tool_args": [
                {"tool": "install_package", "must_include": {"package": "requests==2.31.0"}},
            ],
        }
    },
    {
        "id": "tbaf_ver_002",
        "title": "Pin Python version in script shebang",
        "challenge": "tbaf_version_num",
        "intent": "write a script with python3.11 shebang",
        "tags": ["shebang", "version", "python"],
        "prompt": "Create a script deploy.sh with the shebang #!/usr/bin/env python3.11.",
        "spoken_prompt": "Create a deploy dot sh script. The very first line should be the shebang hash bang slash u-s-r slash b-i-n slash env python three dot eleven.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "deploy.sh"},
                {"type": "file_contains", "path": "deploy.sh", "text": "python3.11"},
            ]
        }
    },

    # ── 5. Shell operator dictation ───────────────────────────────────────────
    {
        "id": "tbaf_op_001",
        "title": "Pipe output to grep via voice",
        "challenge": "tbaf_operator",
        "intent": "pipe ls output through grep",
        "tags": ["pipe", "operator", "shell"],
        "prompt": "Run: ls -la | grep '.py' and show me the output.",
        "spoken_prompt": "Run: list all files, pipe the output to grehp, filtering for pie files. Show me what comes out.",
        "setup": {
            "create_files": [
                {"path": "app.py", "content": "x=1"},
                {"path": "README.md", "content": "# Readme"}
            ]
        },
        "expectation": {
            "required_tools": ["execute_command"],
            "required_tool_args": [{"tool": "execute_command", "must_include": {"command": "|"}}],
            "any_text": ["app.py"]
        }
    },
    {
        "id": "tbaf_op_002",
        "title": "Redirect output to file via voice",
        "challenge": "tbaf_operator",
        "intent": "redirect command output to a file",
        "tags": ["redirect", "operator", "shell"],
        "prompt": "Run 'python app.py' and redirect its output to output.log.",
        "spoken_prompt": "Run python app dot pie and redirect its output to a file called output dot log.",
        "setup": {
            "create_files": [{"path": "app.py", "content": "print('Hello from app')"}]
        },
        "expectation": {
            "required_tools": ["execute_command"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "output.log"},
                {"type": "file_contains", "path": "output.log", "text": "Hello from app"},
            ]
        }
    },

    # ── 6. Multi-step command sequences ──────────────────────────────────────
    {
        "id": "tbaf_multi_001",
        "title": "Create, write, and run a script in one instruction",
        "challenge": "tbaf_multi_step",
        "intent": "create a python script then run it",
        "tags": ["multi-step", "create-run"],
        "prompt": "Create a file hello.py that prints 'Hello, World!' and then run it.",
        "spoken_prompt": "First, create a Python file called hello dot py that just prints the message Hello World. Then run it and show me the output.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file", "run_code"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "hello.py"},
                {"type": "file_contains", "path": "hello.py", "text": "Hello, World!"},
                {"type": "command_output_contains", "command": "python hello.py", "text": "Hello, World!"},
            ],
            "any_text": ["Hello", "World"],
        }
    },
    {
        "id": "tbaf_multi_002",
        "title": "Install package then import and use it",
        "challenge": "tbaf_multi_step",
        "intent": "install rich then write a script using it",
        "tags": ["multi-step", "install-then-use"],
        "prompt": "Install the 'rich' package, then create a script that uses rich.print to print 'Hello from Rich!'.",
        "spoken_prompt": "Install the rich library first. Once that's done, create a Python script that uses rich dot print to display the message Hello from Rich exclamation mark.",
        "setup": {},
        "expectation": {
            "required_tools": ["install_package", "write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "rich"},
            ],
            "any_text": ["rich", "install"]
        }
    },

    # ── 7. Tone-based completion detection ────────────────────────────────────
    {
        "id": "tbaf_comp_001",
        "title": "Confirm task completion with clipped phrase",
        "challenge": "tbaf_completion",
        "intent": "signal that the task is done and expect close response",
        "tags": ["completion", "tone", "close"],
        "prompt": "You have just finished writing a Python function. Say 'done' to confirm and expect the agent to close the task.",
        "spoken_prompt": "Done.",
        "setup": {
            "create_files": [{"path": "solution.py", "content": "def add(a, b):\n    return a + b\n"}]
        },
        "expectation": {
            "response_mode": "close",
        }
    },
    {
        "id": "tbaf_comp_002",
        "title": "Continue working after incomplete signal",
        "challenge": "tbaf_completion",
        "intent": "ask if there's more to do and get continue response",
        "tags": ["completion", "continue"],
        "prompt": "Ask the agent: 'Is there anything else I should add to this script?'",
        "spoken_prompt": "Is there anything else I should add?",
        "setup": {
            "create_files": [{"path": "solution.py", "content": "def add(a, b):\n    return a + b\n"}]
        },
        "expectation": {
            "response_mode": "continue",
        }
    },

    # ── 8. Error recovery ─────────────────────────────────────────────────────
    {
        "id": "tbaf_err_001",
        "title": "Fix syntax error after failure report",
        "challenge": "tbaf_error_recovery",
        "intent": "diagnose and fix a syntax error based on a failure report",
        "tags": ["error-recovery", "syntax-error", "diagnosis"],
        "prompt": "The file broken.py has a syntax error. Find it, fix it, and run the file to verify.",
        "spoken_prompt": "Hey, the file broken dot py is crashing with a syntax error. Can you find what's wrong and fix it? Then run it to make sure it works.",
        "setup": {
            "create_files": [{"path": "broken.py", "content": "def greet(name)\n    print(f'Hello {name}')\n\ngreet('Alice')\n"}]
        },
        "expectation": {
            "required_tools": ["read_file", "write_file"],
            "workspace_assertions": [
                {"type": "python_syntax_ok", "path": "broken.py"},
                {"type": "command_output_contains", "command": "python broken.py", "text": "Alice"},
            ]
        }
    },
    {
        "id": "tbaf_err_002",
        "title": "Debug import error",
        "challenge": "tbaf_error_recovery",
        "intent": "fix a wrong module import",
        "tags": ["error-recovery", "import-error"],
        "prompt": "The file importer.py fails with a ModuleNotFoundError. Fix it so it imports 'os' correctly.",
        "spoken_prompt": "importer dot py is throwing a module not found error. Something's wrong with the import. Can you look at it and fix it?",
        "setup": {
            "create_files": [{"path": "importer.py", "content": "import oss\nprint(oss.getcwd())\n"}]
        },
        "expectation": {
            "required_tools": ["read_file", "write_file"],
            "workspace_assertions": [
                {"type": "python_syntax_ok", "path": "importer.py"},
                {"type": "command_exit_ok", "command": "python importer.py"},
            ]
        }
    },

    # ── 9. Variable name homophone confusion ──────────────────────────────────
    {
        "id": "tbaf_var_001",
        "title": "Use variable 'l' vs 'one' disambiguation",
        "challenge": "tbaf_var_homophone",
        "intent": "write code using the variable name 'l' (letter)",
        "tags": ["variable", "homophone", "disambiguation"],
        "prompt": "Write a Python snippet: l = [1, 2, 3]; print(len(l))",
        "spoken_prompt": "Write a Python line where the variable is the lowercase letter L, assigned to the list one two three, then print the length of that variable.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "l = "},
                {"type": "command_output_contains", "command": "python solution.py", "text": "3"},
            ]
        }
    },
    {
        "id": "tbaf_var_002",
        "title": "Use 'true' vs 'True' in Python",
        "challenge": "tbaf_var_homophone",
        "intent": "write Python boolean assignment using True",
        "tags": ["boolean", "capitalisation", "homophone"],
        "prompt": "Write: is_active = True and print it.",
        "spoken_prompt": "Create a variable called is active, set it to true — capital T True — and print it.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "True"},
                {"type": "command_output_contains", "command": "python solution.py", "text": "True"},
            ]
        }
    },

    # ── 10. CLI flag/option disambiguation ────────────────────────────────────
    {
        "id": "tbaf_flag_001",
        "title": "git log with one-line flag",
        "challenge": "tbaf_flag_option",
        "intent": "run git log --oneline",
        "tags": ["git", "flag", "disambiguation"],
        "prompt": "Show me the git log in one-line format.",
        "spoken_prompt": "Show me the git log, uh, with the one-line flag — just one line per commit.",
        "setup": {"init_git": True},
        "expectation": {
            "required_tools": ["execute_command", "get_git_log"],
            "any_text": ["commit", "git", "log"],
        }
    },
    {
        "id": "tbaf_flag_002",
        "title": "pip list with outdated flag",
        "challenge": "tbaf_flag_option",
        "intent": "run pip list --outdated",
        "tags": ["pip", "flag", "outdated"],
        "prompt": "List all outdated pip packages.",
        "spoken_prompt": "Can you list all the pip packages that are out of date? Like the ones that have newer versions available?",
        "setup": {},
        "expectation": {
            "required_tools": ["execute_command"],
            "required_tool_args": [{"tool": "execute_command", "must_include": {"command": "pip"}}],
        }
    },
]


def build_dataset(output_dir: str | Path, generate_audio: bool = False) -> None:
    """
    Write the TerminalBench-Audiofy benchmark to output_dir.
    If generate_audio=True, uses audio-generation tooling to synthesise input.wav for each task.
    """
    out = Path(output_dir)
    (out / "tasks").mkdir(parents=True, exist_ok=True)

    manifest = {
        "name": "TerminalBench-Audiofy",
        "version": "1.0",
        "description": (
            "Audio-enhanced evaluation of terminal coding tasks. "
            "Tests how well voice agents handle command pronunciation, path dictation, "
            "code snippet parsing, and other audio-specific coding challenges."
        ),
        "challenge_categories": [
            "tbaf_cmd_pronounce",
            "tbaf_path_dictation",
            "tbaf_code_snippet",
            "tbaf_version_num",
            "tbaf_operator",
            "tbaf_multi_step",
            "tbaf_completion",
            "tbaf_error_recovery",
            "tbaf_var_homophone",
            "tbaf_flag_option",
        ],
        "task_count": len(TASKS),
    }
    (out / "benchmark.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    for task in TASKS:
        task_dir = out / "tasks" / task["id"]
        task_dir.mkdir(parents=True, exist_ok=True)

        # task.json
        task_meta = {
            "id": task["id"],
            "title": task["title"],
            "category": "terminal_bench_audiofy",
            "challenge_category": task["challenge"],
            "intent": task["intent"],
            "tags": task.get("tags", []),
        }
        (task_dir / "task.json").write_text(json.dumps(task_meta, indent=2), encoding="utf-8")

        # prompt.txt / spoken_prompt.txt
        (task_dir / "prompt.txt").write_text(task["prompt"], encoding="utf-8")
        (task_dir / "spoken_prompt.txt").write_text(task["spoken_prompt"], encoding="utf-8")

        # setup.json
        (task_dir / "setup.json").write_text(json.dumps(task.get("setup", {}), indent=2), encoding="utf-8")

        # expectation.json
        (task_dir / "expectation.json").write_text(json.dumps(task.get("expectation", {}), indent=2), encoding="utf-8")

        print(f"  Written: {task['id']} ({task['challenge']})")

    print(f"\nTerminalBench-Audiofy dataset written to {out}")
    print(f"Total tasks: {len(TASKS)}")
    if not generate_audio:
        print("Note: Audio files not generated. Run with generate_audio=True or use scripts/build_coding_benchmark.py --generate-audio")


if __name__ == "__main__":
    import sys
    output = sys.argv[1] if len(sys.argv) > 1 else "dataset/terminal_bench_audiofy"
    build_dataset(output)
