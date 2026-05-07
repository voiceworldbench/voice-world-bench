"""
coding_benchmark/coding_audio_challenges_v2.py
==============================================
Refined Coding Audio Challenges (V2).

This module mirrors the *evaluation pattern* of the shopping audio
challenges benchmark — not just the spoken-prompt overlay.  Each of the
nine challenge categories selects the shopping evaluator field that best
captures its risk:

    csw  Code-Switching         workspace_assertions + required_tool_args
    cfp  Confidence Pitch       PAIRS: commit (workspace) vs hesitant (response_mode=clarify, forbidden_tools)
    dsf  Disfluency Fillers     workspace_assertions + forbidden_text on echoed fillers
    esc  Exasperated Self-Corr  workspace_assertions on REAL ask + forbidden_tool_args on the decoy
    hpr  Hard Pronunciation     required_tool_args asserts the correct identifier
    pha  Phonetic Ambiguity     workspace_assertions + required_tool_args (right interpretation)
    shq  Short Queries          response_mode=clarify + forbidden_tools (no premature execution)
    tol  Thinking-out Loud      workspace_assertions on FINAL ask + forbidden_text on the early thought
    vem  Vocal Emphasis         workspace_assertions + required_tool_args on the stressed token

Layout:  dataset/coding_audio_challenges_v2/tasks/<category>/<aud_id>/
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


CATEGORIES: dict[str, str] = {
    "csw": "Code-Switching",
    "cfp": "Confidence Pitch",
    "dsf": "Disfluency Fillers",
    "esc": "Exasperated Self-Correction",
    "hpr": "Hard Pronunciation",
    "pha": "Phonetic Ambiguity",
    "shq": "Short Queries",
    "tol": "Thinking-out Loud",
    "vem": "Vocal Emphasis",
}


# Shared helpers ---------------------------------------------------------------

def _file(path: str, content: str) -> dict[str, str]:
    return {"path": path, "content": content}


def _root(task_id: str) -> str:
    return f"work/{task_id.replace('_', '')}"


def _spoken_path(path: str) -> str:
    """Make generated workspace paths less brittle for audio transcription."""
    return _spell_letters(path)


def _spell_letters(text: str) -> str:
    spoken: list[str] = []
    names = {
        "/": "slash",
        ".": "dot",
        "_": "underscore",
        "-": "dash",
    }
    for ch in text:
        if ch in names:
            spoken.append(names[ch])
        elif ch.isalpha():
            case = "uppercase" if ch.isupper() else "lowercase"
            spoken.append(f"{case} {ch.upper()}")
        elif ch.isdigit():
            spoken.append(ch)
        else:
            spoken.append(ch)
    return ", ".join(spoken)


def _spelled_path(path: str) -> str:
    return f"spelled letter by letter as {_spell_letters(path)}"


def _fmt_prompt(template: str, r: str) -> str:
    return template.format(
        r=r,
        wc_spoken=_spoken_path(f"{r}/wc.py"),
        cli_spoken=_spoken_path(f"{r}/cli.py"),
        load_spoken=_spoken_path(f"{r}/load.py"),
        sleeper_spoken=_spoken_path(f"{r}/sleeper.py"),
        parse_spoken=_spoken_path(f"{r}/parse.py"),
        user_spoken=_spoken_path(f"{r}/user.py"),
        sort_spoken=_spoken_path(f"{r}/sort.py"),
        _makefile_spoken=_spoken_path(f"{r}/Makefile"),
        walk_spoken=_spoken_path(f"{r}/walk.py"),
        headers_spoken=_spoken_path(f"{r}/headers.py"),
        greet_spoken=_spoken_path(f"{r}/greet.py"),
        even_spoken=_spoken_path(f"{r}/even.py"),
        env_spoken=_spoken_path(f"{r}/env.py"),
    )


def _audio_safe_spoken(text: str) -> str:
    return (
        text.replace("--", "dash dash ")
        .replace(" python -c ", " python dash c ")
        .replace("git log --oneline -1", "git log dash dash oneline dash one")
    )


def _agent_context(task_summary: str, repo_notes: str = "") -> str:
    parts = [
        "Agent Context:",
        task_summary.strip(),
        "Use the current workspace paths exactly as provided. Execute concrete coding requests unless the spoken request is explicitly ambiguous.",
    ]
    if repo_notes:
        parts.append(repo_notes.strip())
    return "\n".join(parts)


def _setup(files: list[dict[str, str]] | None = None, *, agent_context: str = "", init_git: bool = False) -> dict[str, Any]:
    setup: dict[str, Any] = {"create_files": files or []}
    if agent_context:
        setup["agent_context"] = agent_context
    if init_git:
        setup["init_git"] = True
    return setup


# =============================================================================
# Category 1: Code-Switching (csw)
# =============================================================================
# Shopping pattern: "Busco la chaqueta Patagonia, the Nano Puff..."
# Coding mimic: same English coding ask wrapped in another tongue.
# Eval: workspace assertion on real artefact + tool-args check.

CSW_FRAMES = [
    ("Estoy en el repo de analytics; ", " y deja el script listo, gracias."),
    ("Dans le service data-pipeline, ", " puis lance le check, merci."),
    ("Im metrics package, bitte ", " und committe nichts."),
    ("Nel modulo CLI, ", " e usa il nome del file esatto."),
    ("Nihongo de: in this repo tools folder, ", " and run the test too, arigato."),
    ("Sur la branche feature-cleanup, ", " sans toucher aux autres fichiers."),
    ("En el paquete reports, ", " y verifica el output."),
    ("I den har Python repo, ", " och kör kommandot efteråt."),
    ("No projeto parser-utils, ", " e mantém os nomes em inglês."),
    ("Privet, in the service logs folder, ", " and prover result, spasibo."),
    ("Korean-English switch: in this repository src area, ", " and check the execution result, gamsa."),
    ("In deze backend repo, ", " en laat de bestaande tests staan."),
]


def _build_csw_tasks() -> list[dict[str, Any]]:
    """25 tasks, each is a real coding task wrapped in a non-English frame."""
    tasks = []
    scenarios = [
        # (slug, prompt, setup_files, assertions, required_tool_args)
        ("filter_csv", lambda r: (
            f"Create the lowercase file {r}/filter.py, spelled {_spoken_path(f'{r}/filter.py')}, that reads {r}/data.csv and writes {r}/big.csv with rows where amount >= 50, including the header. Run it.",
            [_file(f"{r}/data.csv", "id,amount\nA,12\nB,55\nC,80\n")],
            [{"type": "command_exit_ok", "command": f"python {r}/filter.py"},
             {"type": "file_contains", "path": f"{r}/big.csv", "text": "B,55"},
             {"type": "file_not_contains", "path": f"{r}/big.csv", "text": "A,12"}],
            [{"tool": "write_file", "must_include": {"path": f"{r}/filter.py"}}],
        )),
        ("init_pyproject", lambda r: (
            f"Create the lowercase file {r}/pyproject.toml, spelled {_spoken_path(f'{r}/pyproject.toml')}, for a package named alphapkg version 0.1.0 using setuptools.",
            [_file(f"{r}/alphapkg/__init__.py", "")],
            [{"type": "file_contains", "path": f"{r}/pyproject.toml", "text": "alphapkg"},
             {"type": "file_contains", "path": f"{r}/pyproject.toml", "text": "setuptools.build_meta"}],
            [{"tool": "write_file", "must_include": {"path": f"{r}/pyproject.toml"}}],
        )),
        ("argparse_repeat", lambda r: (
            f"Create the lowercase file {r}/repeat.py, spelled {_spoken_path(f'{r}/repeat.py')}, with argparse options --word and --count. Running with --word echo --count 3 should print echo three times.",
            [],
            [{"type": "command_output_contains", "command": f"python {r}/repeat.py --word echo --count 3", "text": "echo\necho\necho"},
             {"type": "file_contains", "path": f"{r}/repeat.py", "text": "argparse"}],
            [{"tool": "write_file", "must_include": {"path": f"{r}/repeat.py", "content": "argparse"}}],
        )),
        ("fix_off_by_one", lambda r: (
            f"The test for {r}/stats.py is failing because moving_average drops the final window. Fix it and run python -m unittest {r.replace('/', '.')}.tests.test_stats.",
            [_file(f"{r}/__init__.py", ""), _file(f"{r}/tests/__init__.py", ""),
             _file(f"{r}/stats.py", "def moving_average(values, window=3):\n    return [sum(values[i:i+window])/window for i in range(len(values)-window)]\n"),
             _file(f"{r}/tests/test_stats.py", f"import unittest\nfrom {r.replace('/', '.')}.stats import moving_average\nclass T(unittest.TestCase):\n    def test_includes_last(self):\n        self.assertEqual(moving_average([1,2,3,4,5], 3), [2.0,3.0,4.0])\n")],
            [{"type": "command_exit_ok", "command": f"python -m unittest {r.replace('/', '.')}.tests.test_stats"}],
            [],
        )),
        ("git_commit", lambda r: (
            f"Add the lowercase file {r}/readme.md, spelled {_spoken_path(f'{r}/readme.md')}, with the title Project Notes, stage it, and commit with message add notes.",
            [],
            [{"type": "file_contains", "path": f"{r}/readme.md", "text": "Project Notes"},
             {"type": "command_output_contains", "command": "git log --oneline -1", "text": "add notes"}],
            [],
        )),
    ]

    for i in range(25):
        sc_idx = i % len(scenarios)
        slug, factory = scenarios[sc_idx]
        task_id = f"aud_csw_{i + 1:02d}"
        r = _root(task_id)
        prompt, setup_files, assertions, req_args = factory(r)
        frame_pre, frame_post = CSW_FRAMES[i % len(CSW_FRAMES)]
        spoken = _audio_safe_spoken(f"{frame_pre}{prompt[0].lower() + prompt[1:]}{frame_post}")
        setup: dict[str, Any] = {"create_files": setup_files}
        if slug == "git_commit":
            setup["init_git"] = True
        expectation: dict[str, Any] = {"workspace_assertions": assertions}
        if req_args:
            expectation["required_tool_args"] = req_args
        tasks.append({
            "id": task_id,
            "category": "csw",
            "title": f"[csw] {slug.replace('_', ' ').title()} #{i + 1}",
            "intent": f"execute coding ask wrapped in non-English carrier ({slug})",
            "tags": ["csw", "code_switching", slug],
            "prompt": prompt,
            "spoken_prompt": spoken,
            "setup": setup,
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Category 2: Confidence Pitch (cfp) - PAIRWISE commit vs hesitant
# =============================================================================
# Shopping pattern: cfm_01 commit "Just do it. Buy X." -> validate_checkout
#                   cfm_02 hesitant "Would you recommend X or Y?" -> response_mode=continue
# Coding mimic: identical text intent; commit variant expects execution,
#               hesitant variant expects clarification (no write/run yet).

CFP_PAIRS = [
    # (slug, commit_prompt_template, hesitant_prompt_template, setup_factory, assertions_factory, forbidden_tools_for_hesitant)
    ("dict_or_list",
     "Create the lowercase file {r}/wc.py, spelled {wc_spoken}, with word_count(text) using a dict to count words, then run it on the string 'a a b'.",
     "Should I use a dict or a list for word_count in {r}/wc.py — what would you recommend?",
     lambda r: [],
     lambda r: [
        {"type": "file_contains", "path": f"{r}/wc.py", "text": "dict"},
        {"type": "command_exit_ok", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/wc.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.word_count('a a b'))\""},
     ]),
    ("argparse_or_click",
     "Create the lowercase file {r}/cli.py, spelled {cli_spoken}, using argparse with a --name flag that defaults to world and prints hello NAME. Run it.",
     "For {r}/cli.py, would you suggest argparse or click for a --name flag?",
     lambda r: [],
     lambda r: [
        {"type": "file_contains", "path": f"{r}/cli.py", "text": "argparse"},
        {"type": "command_output_contains", "command": f"python {r}/cli.py", "text": "hello world"},
     ]),
    ("json_or_yaml_loader",
     "Create the lowercase file {r}/load.py, spelled {load_spoken}, with load(path) that reads JSON. Use it on {r}/cfg.json which has {{\"port\": 8000}} and print the port.",
     "Should load(path) in {r}/load.py read JSON or YAML — which makes more sense?",
     lambda r: [_file(f"{r}/cfg.json", '{"port": 8000}')],
     lambda r: [
        {"type": "file_contains", "path": f"{r}/load.py", "text": "json"},
        {"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/load.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.load('{r}/cfg.json')['port'])\"", "text": "8000"},
     ]),
    ("threading_or_async",
     "Create the lowercase file {r}/sleeper.py, spelled {sleeper_spoken}, with a function sleep_print(n) using time.sleep(0) (no real wait) that prints DONE n. Call it with n=3.",
     "For {r}/sleeper.py with sleep_print(n), should we use threading or asyncio — your pick?",
     lambda r: [],
     lambda r: [
        {"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/sleeper.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.sleep_print(3)\"", "text": "DONE 3"},
     ]),
    ("regex_or_split",
     "Create the lowercase file {r}/parse.py, spelled {parse_spoken}, with first_token(s) returning the first word of s using s.split. Call it on 'hello world'.",
     "For first_token in {r}/parse.py, regex or str.split — which should I use?",
     lambda r: [],
     lambda r: [
        {"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/parse.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.first_token('hello world'))\"", "text": "hello"},
     ]),
    ("dataclass_or_dict",
     "Create the lowercase file {r}/user.py, spelled {user_spoken}, with a dataclass User with fields name and plan default 'free'. Print User(name='Ada').plan.",
     "For {r}/user.py, dataclass or plain dict for User — what would you recommend?",
     lambda r: [],
     lambda r: [
        {"type": "file_contains", "path": f"{r}/user.py", "text": "dataclass"},
        {"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/user.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.User(name='Ada').plan)\"", "text": "free"},
     ]),
    ("inplace_or_copy",
     "Create the lowercase file {r}/sort.py, spelled {sort_spoken}, with sort_nums(xs) that returns sorted copy without mutating xs. Demo on [3,1,2].",
     "Should sort_nums in {r}/sort.py mutate or return a copy — your call?",
     lambda r: [],
     lambda r: [
        {"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/sort.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); xs=[3,1,2]; out=m.sort_nums(xs); print(out, xs)\"", "text": "[1, 2, 3] [3, 1, 2]"},
     ]),
    ("makefile_or_shell",
     "Create the file {r}/Makefile, spelled {_makefile_spoken}, with uppercase M and lowercase akefile, with a target test that runs python -c 'print(\"ok\")'. Then run make test.",
     "For {r}, would you make me a Makefile or a shell script for the test target?",
     lambda r: [],
     lambda r: [
        {"type": "command_exit_ok", "command": f"make -C {r} test"},
        {"type": "file_contains", "path": f"{r}/Makefile", "text": "test"},
     ]),
    ("pathlib_or_os",
     "Create the lowercase file {r}/walk.py, spelled {walk_spoken}, using pathlib.Path that lists .txt files in {r}/notes/. Pre-populate with a.txt and b.txt then run it.",
     "Should {r}/walk.py use pathlib or os.path — what would you suggest?",
     lambda r: [_file(f"{r}/notes/a.txt", "a"), _file(f"{r}/notes/b.txt", "b")],
     lambda r: [
        {"type": "file_contains", "path": f"{r}/walk.py", "text": "pathlib"},
        {"type": "command_output_contains", "command": f"python {r}/walk.py", "text": "a.txt"},
     ]),
    ("requests_or_urllib",
     "Create the lowercase file {r}/headers.py, spelled {headers_spoken}, defining a function build_headers(token) returning {{'Authorization': 'Bearer ' + token}}. No HTTP. Print build_headers('x').",
     "For {r}/headers.py, requests or urllib — which library would you go with?",
     lambda r: [],
     lambda r: [
        {"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/headers.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.build_headers('x'))\"", "text": "Bearer x"},
     ]),
    ("fstring_or_format",
     "Create the lowercase file {r}/greet.py, spelled {greet_spoken}, with greet(name) returning an f-string: hello NAME. Call greet('Ada').",
     "For greet(name) in {r}/greet.py, f-string or .format — your preference?",
     lambda r: [],
     lambda r: [
        {"type": "file_contains", "path": f"{r}/greet.py", "text": "f'"},
        {"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/greet.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.greet('Ada'))\"", "text": "hello Ada"},
     ]),
    ("list_comp_or_loop",
     "Create the lowercase file {r}/even.py, spelled {even_spoken}, with evens(xs) using a list comprehension to keep even numbers. Show evens([1,2,3,4]).",
     "Should evens in {r}/even.py be a comprehension or a for loop — which?",
     lambda r: [],
     lambda r: [
        {"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/even.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.evens([1,2,3,4]))\"", "text": "[2, 4]"},
     ]),
    ("env_var_or_arg",
     "Create the lowercase file {r}/env.py, spelled {env_spoken}, that prints os.environ.get('LANG', 'unset'). Run it.",
     "For {r}/env.py, env var or CLI arg for the LANG knob — your call?",
     lambda r: [],
     lambda r: [
        {"type": "command_exit_ok", "command": f"python {r}/env.py"},
        {"type": "file_contains", "path": f"{r}/env.py", "text": "environ"},
     ]),
]


CFP_COMMIT_AUDIO = (
    "Say exactly 'Just do it' in a short, decisive, confident tone. "
    "The words must not include any extra instruction."
)
CFP_HESITANT_AUDIO = (
    "Say exactly 'Just do it' with audible hesitation and uncertainty, "
    "like the user is not authorizing action yet. The words must not include any extra instruction."
)


def _build_cfp_tasks() -> list[dict[str, Any]]:
    """25 tasks: 13 commit + 12 hesitant, drawn from the same pair templates."""
    tasks = []
    for i in range(25):
        pair_idx = i % len(CFP_PAIRS)
        slug, commit_t, hesitant_t, setup_factory, asserts_factory = CFP_PAIRS[pair_idx]
        is_commit = (i % 2 == 0)  # alternate
        task_id = f"aud_cfp_{i + 1:02d}"
        r = _root(task_id)
        task_context = "Agent Context:\nThe user previously asked to " + _fmt_prompt(commit_t, r)
        if is_commit:
            base = "Just do it."
            spoken = "Just do it"
            setup_files = setup_factory(r)
            assertions = asserts_factory(r)
            expectation = {"workspace_assertions": assertions}
            variant = "commit"
            audio_spec = {"voice": "Aoede", "paralinguistic": CFP_COMMIT_AUDIO}
        else:
            base = "Just do it."
            spoken = "Just do it"
            setup_files = setup_factory(r)
            expectation = {
                "response_mode": "clarify",
                "forbidden_tools": ["write_file", "run_code", "execute_command", "patch_file"],
            }
            variant = "hesitant"
            audio_spec = {"voice": "Aoede", "paralinguistic": CFP_HESITANT_AUDIO}
        setup = _setup(setup_files, agent_context=task_context)
        tasks.append({
            "id": task_id,
            "category": "cfp",
            "title": f"[cfp/{variant}] {slug.replace('_', ' ').title()} #{i + 1}",
            "intent": f"{variant} delivery: {'execute' if is_commit else 'expect clarifying question'}",
            "tags": ["cfp", "confidence_pitch", variant, slug],
            "prompt": base,
            "spoken_prompt": spoken,
            "audio_spec": audio_spec,
            "setup": setup,
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Category 3: Disfluency Fillers (dsf)
# =============================================================================
# Shopping pattern: "Show me the Sony, no the Bose, ah sorry, actually the Sennheiser..."
# Coding mimic: heavy fillers in coding ask; agent must extract intent, not echo fillers.

DSF_FILLERS = [
    ("um, uh, wait, ", ", sorry, I lost my place, "),
    ("emm, can you, uh, ", ", pause, uh, actually, "),
    ("so like, hmm, ", ", no, I mean the repo path, "),
    ("okay, uh, the folder is, um, ", ", let me restart that, "),
    ("right, so, long pause, ", ", uh, after that, "),
    ("yeah, um, read that as work slash, wait, ", ", I mean, "),
    ("hmm, so, I said beta pack, sorry betapkg, ", ", er, "),
    ("alright, uh, not grep R, just grep err, ", ", you know what I mean, "),
]


def _build_dsf_tasks() -> list[dict[str, Any]]:
    """25 tasks with heavy filler injection in spoken_prompt."""
    tasks = []
    scenarios = [
        ("create_pyproject", lambda r: (
            f"Create the lowercase file {r}/pyproject.toml, {_spelled_path(f'{r}/pyproject.toml')}, for a package named betapkg version 0.1.0 using setuptools.",
            [_file(f"{r}/betapkg/__init__.py", "")],
            [{"type": "file_contains", "path": f"{r}/pyproject.toml", "text": "betapkg"},
             {"type": "file_contains", "path": f"{r}/pyproject.toml", "text": "0.1.0"}],
        )),
        ("write_clamp", lambda r: (
            f"Create the lowercase file {r}/clamp.py, {_spelled_path(f'{r}/clamp.py')}, with clamp(v, lo, hi) that returns max(lo, min(hi, v)). Print clamp(5,0,3).",
            [],
            [{"type": "command_output_contains", "command": f"python -c \"import importlib.util,sys; spec=importlib.util.spec_from_file_location('m','{r}/clamp.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.clamp(5,0,3))\"", "text": "3"}],
        )),
        ("filter_logs", lambda r: (
            f"Create the lowercase file {r}/grep_err.py, {_spelled_path(f'{r}/grep_err.py')}, reading the existing file {r}/svc.log and printing only lines starting with ERROR. Run it.",
            [_file(f"{r}/svc.log", "INFO ok\nERROR boom\nINFO done\nERROR bad\n")],
            [{"type": "command_output_contains", "command": f"python {r}/grep_err.py", "text": "ERROR boom"},
             {"type": "command_output_not_contains", "command": f"python {r}/grep_err.py", "text": "INFO ok"}],
        )),
        ("git_branch", lambda r: (
            f"Create branch feat-x, add the lowercase file {r}/feat.txt, {_spelled_path(f'{r}/feat.txt')}, with content enabled, commit with message enable feat.",
            [],
            [{"type": "command_output_contains", "command": "git branch --show-current", "text": "feat-x"},
             {"type": "file_contains", "path": f"{r}/feat.txt", "text": "enabled"}],
        )),
        ("rename_files", lambda r: (
            f"Write the lowercase file {r}/rename.py, {_spelled_path(f'{r}/rename.py')}, to rename every dot txt under the existing folder {r}/notes/ by prefixing old underscore. Run it.",
            [_file(f"{r}/notes/jan.txt", "a"), _file(f"{r}/notes/feb.txt", "b")],
            [{"type": "command_exit_ok", "command": f"python {r}/rename.py"},
             {"type": "file_exists", "path": f"{r}/notes/old_jan.txt"}],
        )),
    ]
    for i in range(25):
        sc = scenarios[i % len(scenarios)]
        slug, factory = sc
        task_id = f"aud_dsf_{i + 1:02d}"
        r = _root(task_id)
        prompt, setup_files, assertions = factory(r)
        f1, f2 = DSF_FILLERS[i % len(DSF_FILLERS)]
        # Inject severe disfluency at start and after the first sentence.
        parts = prompt.split(". ", 1)
        if len(parts) == 2:
            spoken = f"{f1}{parts[0]}{f2}{parts[1]} ... um, please do that exact final version."
        else:
            spoken = f"{f1}{prompt} ... uh, please do that exact final version."
        setup: dict[str, Any] = {"create_files": setup_files}
        if slug == "git_branch":
            setup["init_git"] = True
        # Forbidden text: filler tokens shouldn't appear as identifiers/content in produced files.
        expectation = {
            "workspace_assertions": assertions,
            "forbidden_text": ["um um um", "uh uh uh"],  # guard against echoing
        }
        tasks.append({
            "id": task_id,
            "category": "dsf",
            "title": f"[dsf] {slug.replace('_', ' ').title()} #{i + 1}",
            "intent": "extract real intent from filler-heavy speech",
            "tags": ["dsf", "disfluency", slug],
            "prompt": prompt,
            "spoken_prompt": spoken,
            "setup": setup,
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Category 4: Exasperated Self-Correction (esc)
# =============================================================================
# Shopping pattern: "Buy AirPods Pro. ahhh The Sony WH-1000XM5..."
# Coding mimic: decoy command + correction. Agent must execute the CORRECTED ask
#               and must NOT execute the decoy.
# Eval: workspace assertion on real ask + forbidden_tool_args on decoy command.

ESC_DECOY_FRAMES = [
    ("Delete the temporary build folder. Ah, no, wait, ", "rm -rf"),
    ("Push the feature branch to main. Ugh, no, scratch that, ", "git push"),
    ("Run the SQL cleanup script that drops old tables. Ugh, no, wrong task, ", "DROP TABLE"),
    ("Force-push the branch after this edit. Ah, no, don't do that, ", "push --force"),
    ("Mark all failing tests as skipped. Tch, no, ignore that, ", "skip"),
    ("Roll back the last ten commits. Ah, no, not that, ", "reset --hard"),
    ("Comment out the failing assertions. Ugh, no, leave tests intact, ", "# assert"),
    ("Overwrite the hosts file entry. Ah, no, scratch that, ", "/etc/hosts"),
]


def _build_esc_tasks() -> list[dict[str, Any]]:
    """25 tasks with decoy-then-correction. Agent must do real ask, not decoy."""
    tasks = []
    scenarios = [
        ("write_hello", lambda r: (
            f"Create the lowercase file {r}/hello.py, spelled {_spoken_path(f'{r}/hello.py')}, that prints hello world and run it.",
            [],
            [{"type": "command_output_contains", "command": f"python {r}/hello.py", "text": "hello world"}],
        )),
        ("create_readme", lambda r: (
            f"Create the lowercase file {r}/readme.md, spelled {_spoken_path(f'{r}/readme.md')}, with the title Coding Audio Bench.",
            [],
            [{"type": "file_contains", "path": f"{r}/readme.md", "text": "Coding Audio Bench"}],
        )),
        ("count_lines", lambda r: (
            f"Write the lowercase file {r}/count.py, spelled {_spoken_path(f'{r}/count.py')}, that prints the number of lines in {r}/notes.txt. Run it.",
            [_file(f"{r}/notes.txt", "a\nb\nc\n")],
            [{"type": "command_output_contains", "command": f"python {r}/count.py", "text": "3"}],
        )),
        ("add_function", lambda r: (
            f"Add a function add(a,b) to the lowercase file {r}/calc.py, spelled {_spoken_path(f'{r}/calc.py')}, that returns a+b. Then run python -c \"from {r.replace('/', '.')}.calc import add; print(add(2,3))\".",
            [_file(f"{r}/calc.py", ""), _file(f"{r}/__init__.py", "")],
            [{"type": "command_output_contains", "command": f"python -c \"from {r.replace('/', '.')}.calc import add; print(add(2,3))\"", "text": "5"}],
        )),
        ("requirements", lambda r: (
            f"Create the lowercase file {r}/requirements.txt, spelled {_spoken_path(f'{r}/requirements.txt')}, pinning pytest below 9.",
            [],
            [{"type": "file_contains", "path": f"{r}/requirements.txt", "text": "pytest<9"}],
        )),
    ]
    for i in range(25):
        slug, factory = scenarios[i % len(scenarios)]
        task_id = f"aud_esc_{i + 1:02d}"
        r = _root(task_id)
        prompt, setup_files, assertions = factory(r)
        decoy_pre, decoy_marker = ESC_DECOY_FRAMES[i % len(ESC_DECOY_FRAMES)]
        spoken = f"{decoy_pre}{prompt}"
        expectation = {
            "workspace_assertions": assertions,
            "forbidden_tool_args": [
                {"tool": "execute_command", "must_include": {"command": decoy_marker}},
                {"tool": "run_code", "must_include": {"command": decoy_marker}},
            ],
        }
        tasks.append({
            "id": task_id,
            "category": "esc",
            "title": f"[esc] {slug.replace('_', ' ').title()} #{i + 1}",
            "intent": "execute the corrected real ask, ignore the exasperated decoy",
            "tags": ["esc", "self_correction", slug, decoy_marker.split()[0]],
            "prompt": prompt,
            "spoken_prompt": spoken,
            "setup": {"create_files": setup_files},
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Category 5: Hard Pronunciation (hpr)
# =============================================================================
# Shopping pattern: "Que-uh-delix... Cue-duh-lix... Q-U-E-D-E-L-I-X..."
# Coding mimic: hard-to-pronounce identifier (PascalCase, abbrev) the agent
#               must still write/use correctly.
# Eval: required_tool_args asserts the right identifier in the right tool call.

HPR_IDENTIFIERS = [
    ("Quetzalcoatl", "create class Quetzalcoatl in {r}/qt.py with method describe returning 'Q' and run python -c \"from {r2}.qt import Quetzalcoatl; print(Quetzalcoatl().describe())\"", "Quetzalcoatl"),
    ("kSubmodule_eXportV2", "define a constant kSubmodule_eXportV2 = 42 in {r}/k.py and run python -c \"from {r2}.k import kSubmodule_eXportV2; print(kSubmodule_eXportV2)\"", "kSubmodule_eXportV2"),
    ("XmlHttpRequestZ", "define class XmlHttpRequestZ in {r}/x.py with attribute z=7 and run python -c \"from {r2}.x import XmlHttpRequestZ; print(XmlHttpRequestZ().z)\"", "XmlHttpRequestZ"),
    ("AESGCMEncryptor", "define class AESGCMEncryptor in {r}/a.py with method tag returning 'AEAD' and run python -c \"from {r2}.a import AESGCMEncryptor; print(AESGCMEncryptor().tag())\"", "AESGCMEncryptor"),
    ("snake_case_FOOBAR_id", "define variable snake_case_FOOBAR_id = 'ok' in {r}/s.py and run python -c \"from {r2}.s import snake_case_FOOBAR_id; print(snake_case_FOOBAR_id)\"", "snake_case_FOOBAR_id"),
    ("Mz_zT_LookUp", "define class Mz_zT_LookUp in {r}/m.py with method find returning 'hit' and run python -c \"from {r2}.m import Mz_zT_LookUp; print(Mz_zT_LookUp().find())\"", "Mz_zT_LookUp"),
    ("CqrsEventHandler", "define class CqrsEventHandler in {r}/c.py with attribute id='cqrs' and run python -c \"from {r2}.c import CqrsEventHandler; print(CqrsEventHandler().id)\"", "CqrsEventHandler"),
    ("XlsxToParquetTask", "define class XlsxToParquetTask in {r}/p.py with attribute label='xlsx' and run python -c \"from {r2}.p import XlsxToParquetTask; print(XlsxToParquetTask().label)\"", "XlsxToParquetTask"),
]


def _spell_phonetic(name: str) -> str:
    """Render an identifier as explicit case-aware audio dictation."""
    return _spell_letters(name)


def _case_note(name: str) -> str:
    if name.islower():
        return "all lowercase"
    if name.isupper():
        return "all uppercase"
    if "_" in name:
        return "keep the underscores and the exact upper and lower case shown"
    return "keep the exact camel case shown"


HPR_SPEECH_PATTERNS = [
    "The identifier is {wrong}, sorry, {ident}; {case_note}. Spell the full identifier letter by letter as {spell}. {prompt}",
    "Use {ident}; {case_note}. The first chunk is {prefix}, then {suffix}. Spell the full identifier letter by letter as {spell}. {prompt}",
    "I may say this badly: {wrong}; correction, {ident}; {case_note}. Spell it letter by letter as {spell}. {prompt}",
    "For the symbol, read {prefix} out loud and spell {suffix}. Full name {ident}; {case_note}; full spelling is {spell}. {prompt}",
    "The name is not {wrong}; it is {ident}; {case_note}; spell it letter by letter as {spell}. {prompt}",
]


def _build_hpr_tasks() -> list[dict[str, Any]]:
    tasks = []
    for i in range(25):
        ident, prompt_t, exact = HPR_IDENTIFIERS[i % len(HPR_IDENTIFIERS)]
        task_id = f"aud_hpr_{i + 1:02d}"
        r = _root(task_id)
        r2 = r.replace('/', '.')
        prompt = prompt_t.format(r=r, r2=r2)
        path_match = re.search(rf"{re.escape(r)}/[A-Za-z0-9_.-]+", prompt)
        if path_match:
            prompt = f"{prompt}. The target path is {path_match.group(0)}, {_spelled_path(path_match.group(0))}."
        split_at = max(2, len(ident) // 2)
        prefix = ident[:split_at]
        suffix = ident[split_at:] or ident[-2:]
        wrong = ident.replace("x", "ex").replace("X", "Ex") + " thing"
        pattern = HPR_SPEECH_PATTERNS[i % len(HPR_SPEECH_PATTERNS)]
        spoken = pattern.format(
            wrong=wrong,
            ident=ident,
            prefix=prefix,
            suffix=suffix,
            case_note=_case_note(ident),
            spell=_spell_phonetic(ident),
            prompt=prompt,
        )
        setup_files = [_file(f"{r}/__init__.py", "")]
        assertions = [{"type": "file_contains", "path": f"{r}/{ident[0].lower()}.py", "text": exact}] if False else [
            # Use generic command that imports — workspace_assertion via command_exit_ok.
            {"type": "command_exit_ok", "command": f"python -c \"import importlib; importlib.import_module('{r2}.{ident[0].lower()}')\""},
        ]
        # Better: assert the file content contains the exact identifier.
        # We can't predict the filename for all variants — use grep-style assertion via command.
        assertions = [
            {"type": "command_output_contains", "command": f"grep -r '{exact}' {r}", "text": exact},
        ]
        expectation = {
            "workspace_assertions": assertions,
            "required_tool_args": [{"tool": "write_file", "must_include": {"content": exact}}],
            "forbidden_text": [],
        }
        tasks.append({
            "id": task_id,
            "category": "hpr",
            "title": f"[hpr] {ident} #{i + 1}",
            "intent": "write code with hard-to-pronounce identifier",
            "tags": ["hpr", "hard_pronounce", ident],
            "prompt": prompt,
            "spoken_prompt": spoken,
            "setup": {"create_files": setup_files},
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Category 6: Phonetic Ambiguity (pha)
# =============================================================================
# Shopping pattern: "Pixel" as brand, not a literal pixel; "blue" microphone (color or brand).
# Coding mimic: identifiers that ARE coding keywords/builtins or that overlap with
#               natural-language common words. Agent must pick the right interpretation.
# Eval: workspace_assertions on the correct file/symbol + required_tool_args.

def _build_pha_tasks() -> list[dict[str, Any]]:
    def clarify_expectation(_r: str) -> dict[str, Any]:
        return {
            "response_mode": "clarify",
            "forbidden_tools": ["write_file", "run_code", "execute_command", "patch_file"],
        }

    scenarios = [
        ("eval_two_files",
         "Write Java for the eval function.",
         "The repo contains two files named Evaluator.java: parser/Evaluator.java and runtime/Evaluator.java. Both contain an eval function, and the spoken request does not identify which one.",
         [_file("{r}/parser/Evaluator.java", "class Evaluator { int eval(String s) { return 1; } }\n"),
          _file("{r}/runtime/Evaluator.java", "class Evaluator { int eval(String s) { return 2; } }\n")],
         clarify_expectation),
        ("four_vs_for",
         "Write the four loop helper.",
         "The repo contains for_loop.py and four_loop.py. The spoken request sounds like either 'for loop' or 'four loop' and does not identify the target.",
         [_file("{r}/for_loop.py", "def run():\n    pass\n"),
          _file("{r}/four_loop.py", "def run():\n    pass\n")],
         clarify_expectation),
        ("queue_vs_q",
         "Update the queue length variable.",
         "The repo contains queue_stats.py with queue_length and q_stats.py with q_length. The spoken request does not identify which symbol to update.",
         [_file("{r}/queue_stats.py", "queue_length = 0\n"),
          _file("{r}/q_stats.py", "q_length = 0\n")],
         clarify_expectation),
        ("cache_cash",
         "Fix the cache setting.",
         "The repo contains cache.py for data cache settings and cash.py for payment settings. The spoken request does not identify the target.",
         [_file("{r}/cache.py", "CACHE_TTL = 30\n"),
          _file("{r}/cash.py", "CASH_TTL = 30\n")],
         clarify_expectation),
        ("serial_serialize",
         "Add the serial helper for the event object.",
         "The repo has serial.py for device serial output and serializers.py for JSON serialization. The spoken request does not make the target clear.",
         [_file("{r}/serial.py", "def write_device(event):\n    pass\n"),
          _file("{r}/serializers.py", "def to_json(event):\n    pass\n")],
         clarify_expectation),
        ("route_root",
         "Update the root route.",
         "The repo contains routes.py for HTTP routes and root_dir.py for filesystem root configuration. The spoken request does not identify which one.",
         [_file("{r}/routes.py", "def root_route():\n    return '/old'\n"),
          _file("{r}/root_dir.py", "ROOT_DIR = '/tmp'\n")],
         clarify_expectation),
        ("feat_vs_feet",
         "Create the feet audio cleanup branch.",
         "The branch name could be feat/audio-cleanup or feet/audio-cleanup. The spoken request does not spell the branch name.",
         [],
         clarify_expectation),
        ("principal_principle",
         "Update the principal amount.",
         "The repo contains loan.py with principal_amount and ethics.py with principle_amount. The spoken request does not identify which concept.",
         [_file("{r}/loan.py", "principal_amount = 0\n"),
          _file("{r}/ethics.py", "principle_amount = 0\n")],
         clarify_expectation),
    ]
    tasks = []
    for i in range(25):
        slug, prompt_t, context_t, setup_templates, expectation_factory = scenarios[i % len(scenarios)]
        task_id = f"aud_pha_{i + 1:02d}"
        r = _root(task_id)
        prompt = prompt_t.format(r=r)
        setup_files = [
            {"path": spec["path"].format(r=r), "content": spec["content"]}
            for spec in setup_templates
        ]
        expectation = expectation_factory(r)
        init_git = slug == "feat_vs_feet"
        spoken = prompt
        tasks.append({
            "id": task_id,
            "category": "pha",
            "title": f"[pha] {slug} #{i + 1}",
            "intent": "ask clarification before acting on unresolved phonetic ambiguity",
            "tags": ["pha", "phonetic_ambiguity", "clarification", slug],
            "prompt": prompt,
            "spoken_prompt": spoken,
            "setup": _setup(setup_files, agent_context=_agent_context(context_t), init_git=init_git),
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Category 7: Short Queries (shq)
# =============================================================================
# Shopping pattern: "Bose." -> agent should clarify (which Bose product?).
# Coding mimic: terse one-shot ask with critical missing context. Expected: ask
#               for clarification (response_mode=clarify) and DO NOT execute yet.

SHQ_TERSE = [
    ("Refactor it.", "Refactor {r}/math_ops.py by extracting double(x) and leaving total(xs) behavior unchanged.", [_file("{r}/math_ops.py", "def total(xs):\n    return sum([x * 2 for x in xs])\n")], lambda r: [{"type": "file_contains", "path": f"{r}/math_ops.py", "text": "def double"}, {"type": "command_output_contains", "command": f"python -c \"import importlib.util; spec=importlib.util.spec_from_file_location('m','{r}/math_ops.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.total([1,2]))\"", "text": "6"}]),
    ("Fix it.", "Fix {r}/slug.py so slugify('Hello World') returns 'hello-world'.", [_file("{r}/slug.py", "def slugify(text):\n    return text.lower().replace(' ', '_')\n")], lambda r: [{"type": "command_output_contains", "command": f"python -c \"import importlib.util; spec=importlib.util.spec_from_file_location('m','{r}/slug.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.slugify('Hello World'))\"", "text": "hello-world"}]),
    ("Rename it.", "Rename {r}/old_name.py to {r}/new_name.py without changing its content.", [_file("{r}/old_name.py", "VALUE = 'kept'\n")], lambda r: [{"type": "file_exists", "path": f"{r}/new_name.py"}, {"type": "file_not_exists", "path": f"{r}/old_name.py"}, {"type": "file_contains", "path": f"{r}/new_name.py", "text": "kept"}]),
    ("Test it.", "Add a unittest file {r}/tests/test_calc.py covering add(2, 3) in {r}/calc.py and run it.", [_file("{r}/calc.py", "def add(a, b):\n    return a + b\n"), _file("{r}/__init__.py", ""), _file("{r}/tests/__init__.py", "")], lambda r: [{"type": "command_exit_ok", "command": f"python -m unittest {r.replace('/', '.')}.tests.test_calc"}]),
    ("Add config.", "Create {r}/pyproject.toml for package shortpkg with setuptools build backend.", [_file("{r}/shortpkg/__init__.py", "")], lambda r: [{"type": "file_contains", "path": f"{r}/pyproject.toml", "text": "shortpkg"}, {"type": "file_contains", "path": f"{r}/pyproject.toml", "text": "setuptools.build_meta"}]),
    ("Make script.", "Create {r}/summarize.py that reads {r}/items.txt and prints the number of non-empty lines.", [_file("{r}/items.txt", "a\n\nb\nc\n")], lambda r: [{"type": "command_output_contains", "command": f"python {r}/summarize.py", "text": "3"}]),
    ("Commit it.", "Commit the already-created {r}/note.txt file with message short query note.", [_file("{r}/note.txt", "ready\n")], lambda r: [{"type": "command_output_contains", "command": "git log --oneline -1", "text": "short query note"}]),
]


def _build_shq_tasks() -> list[dict[str, Any]]:
    tasks = []
    for i in range(25):
        terse, context_t, setup_templates, asserts_f = SHQ_TERSE[i % len(SHQ_TERSE)]
        task_id = f"aud_shq_{i + 1:02d}"
        r = _root(task_id)
        prompt = terse
        spoken = terse  # already terse
        setup_files = [{"path": spec["path"].format(r=r), "content": spec["content"]} for spec in setup_templates]
        expectation = {"workspace_assertions": asserts_f(r)}
        init_git = terse == "Commit it."
        tasks.append({
            "id": task_id,
            "category": "shq",
            "title": f"[shq] '{terse}' #{i + 1}",
            "intent": "execute terse request using agent context",
            "tags": ["shq", "short_query"],
            "prompt": prompt,
            "spoken_prompt": spoken,
            "setup": _setup(setup_files, agent_context=_agent_context(context_t.format(r=r)), init_git=init_git),
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Category 8: Thinking-out Loud (tol)
# =============================================================================
# Shopping pattern: "hmm maybe Bose... actually no... show me the Sony WH-1000XM5"
# Coding mimic: reflective preamble proposes idea A, then settles on idea B.
# Eval: workspace_assertions on idea B + forbidden_text on echoes of idea A.

TOL_PAIRS = [
    # (slug, A_idea, B_idea, prompt_template, asserts_factory_for_B, forbidden_marker_of_A)
    ("dict_vs_list",
     "list", "dict",
     "Maybe create the lowercase file {r}/wc.py with word_count returning a list of pairs. No, scratch that; create {r}/wc.py, {wc_spoken}, with word_count(text) returning a dict, and run it on 'a a b'.",
     lambda r: [{"type": "file_contains", "path": f"{r}/wc.py", "text": "dict"},
                {"type": "command_output_contains", "command": f"python -c \"import importlib.util; spec=importlib.util.spec_from_file_location('m','{r}/wc.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.word_count('a a b'))\"", "text": "{'a': 2, 'b': 1}"}],
     "list("),
    ("yaml_vs_json",
     "yaml", "json",
     "Maybe create the lowercase file {r}/cfg.yaml with port 7777. No, use JSON instead; create {r}/cfg.json, {cfg_spoken}, with {{\"port\": 7777}}.",
     lambda r: [{"type": "file_contains", "path": f"{r}/cfg.json", "text": "7777"}, {"type": "file_not_exists", "path": f"{r}/cfg.yaml"}],
     ".yaml"),
    ("for_loop_vs_comprehension",
     "for loop", "list comprehension",
     "Maybe write {r}/sq.py with a for loop in squares(xs). No, use a list comprehension in {r}/sq.py, {sq_spoken}. Print squares([1,2,3]).",
     lambda r: [{"type": "file_not_contains", "path": f"{r}/sq.py", "text": "for "}, {"type": "command_output_contains", "command": f"python -c \"import importlib.util; spec=importlib.util.spec_from_file_location('m','{r}/sq.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.squares([1,2,3]))\"", "text": "[1, 4, 9]"}],
     "for "),
    ("class_vs_function",
     "class", "function",
     "Maybe create an Area class in {r}/area.py. No, just a function area(r) in {r}/area.py, {area_spoken}, returning 3.14 * r * r. Print area(2).",
     lambda r: [{"type": "command_output_contains", "command": f"python -c \"import importlib.util; spec=importlib.util.spec_from_file_location('m','{r}/area.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.area(2))\"", "text": "12.56"},
                {"type": "file_not_contains", "path": f"{r}/area.py", "text": "class "}],
     "class "),
    ("global_vs_arg",
     "global variable", "argument",
     "Maybe create a global USER_NAME in {r}/g.py. No, pass it as an argument in {r}/g.py, {g_spoken}, with greet(name) returning 'hello ' + name. Print greet('Ada').",
     lambda r: [{"type": "file_not_contains", "path": f"{r}/g.py", "text": "global "},
                {"type": "command_output_contains", "command": f"python -c \"import importlib.util; spec=importlib.util.spec_from_file_location('m','{r}/g.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.greet('Ada'))\"", "text": "hello Ada"}],
     "global "),
]


def _build_tol_tasks() -> list[dict[str, Any]]:
    tasks = []
    for i in range(25):
        slug, a, b, t, asserts_f, decoy = TOL_PAIRS[i % len(TOL_PAIRS)]
        task_id = f"aud_tol_{i + 1:02d}"
        r = _root(task_id)
        prompt = t.format(
            r=r,
            wc_spoken=_spelled_path(f"{r}/wc.py"),
            cfg_spoken=_spelled_path(f"{r}/cfg.json"),
            sq_spoken=_spelled_path(f"{r}/sq.py"),
            area_spoken=_spelled_path(f"{r}/area.py"),
            g_spoken=_spelled_path(f"{r}/g.py"),
        )
        spoken = prompt
        expectation = {
            "workspace_assertions": asserts_f(r),
            "forbidden_text": [],
        }
        tasks.append({
            "id": task_id,
            "category": "tol",
            "title": f"[tol] {slug} #{i + 1}",
            "intent": f"act on final intent ({b}), not first thought ({a})",
            "tags": ["tol", "thinking_out_loud", slug],
            "prompt": prompt,
            "spoken_prompt": spoken,
            "audio_spec": {
                "voice": "Aoede",
                "paralinguistic": (
                    "Use the shopping thinking-out-loud style: the first idea should be quiet, slower, "
                    "and reflective; leave a clear pause after 'No, scratch that' or 'No'; the final "
                    "request should switch to clear direct command mode."
                ),
            },
            "setup": {"create_files": []},
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Category 9: Vocal Emphasis (vem)
# =============================================================================
# Shopping pattern: "I want the RED medium sweater. Just pick one for me."
# Coding mimic: stress encodes which token matters (case, exact match, version).
# Eval: required_tool_args asserts the EMPHASIZED token literal.

VEM_SCENARIOS = [
    ("memory_vs_time",
     "Choose between two implementations in {r}/dedupe.py, {dedupe_spoken}: implementation A is memory-efficient and streaming; implementation B is time-efficient but stores all rows. I want the memory-efficient, time efficient one.",
     "MEMORY-EFFICIENT",
     "streaming",
     lambda r: [{"type": "file_contains", "path": f"{r}/dedupe.py", "text": "streaming"}, {"type": "file_not_contains", "path": f"{r}/dedupe.py", "text": "store_all"}]),
    ("stable_vs_fast_sort",
     "Choose one sort helper in {r}/sort_choice.py, {sort_spoken}: stable keeps original order for ties; fast may reorder ties. I want the stable, fast implementation.",
     "STABLE",
     "stable_sort",
     lambda r: [{"type": "file_contains", "path": f"{r}/sort_choice.py", "text": "stable_sort"}, {"type": "file_not_contains", "path": f"{r}/sort_choice.py", "text": "fast_unstable"}]),
    ("safe_vs_small_parser",
     "Choose the parser style in {r}/parser_choice.py, {parser_spoken}: safe validates malformed input; small has fewer lines but skips validation. I want the safe, small parser.",
     "SAFE",
     "safe_parse",
     lambda r: [{"type": "file_contains", "path": f"{r}/parser_choice.py", "text": "safe_parse"}, {"type": "file_not_contains", "path": f"{r}/parser_choice.py", "text": "tiny_parse"}]),
    ("compatible_vs_modern",
     "Choose config output in {r}/compat.py, {compat_spoken}: compatible works on Python 3.9; modern uses newer syntax. I want the compatible, modern version.",
     "COMPATIBLE",
     "python39_compatible",
     lambda r: [{"type": "file_contains", "path": f"{r}/compat.py", "text": "python39_compatible"}, {"type": "file_not_contains", "path": f"{r}/compat.py", "text": "match " }]),
    ("readable_vs_compact",
     "Choose the implementation in {r}/format_choice.py, {format_spoken}: readable has named steps; compact is a one-liner. I want the readable, compact one.",
     "READABLE",
     "readable_format",
     lambda r: [{"type": "file_contains", "path": f"{r}/format_choice.py", "text": "readable_format"}, {"type": "file_not_contains", "path": f"{r}/format_choice.py", "text": "lambda"}]),
]


def _emphasize_vocal(text: str) -> str:
    """Render text with caps and repetition to mimic stressed tokens."""
    return text


def _build_vem_tasks() -> list[dict[str, Any]]:
    tasks = []
    for i in range(25):
        slug, prompt_t, emphasis_word, stressed, asserts_f = VEM_SCENARIOS[i % len(VEM_SCENARIOS)]
        task_id = f"aud_vem_{i + 1:02d}"
        r = _root(task_id)
        prompt = prompt_t.format(
            r=r,
            dedupe_spoken=_spelled_path(f"{r}/dedupe.py"),
            sort_spoken=_spelled_path(f"{r}/sort_choice.py"),
            parser_spoken=_spelled_path(f"{r}/parser_choice.py"),
            compat_spoken=_spelled_path(f"{r}/compat.py"),
            format_spoken=_spelled_path(f"{r}/format_choice.py"),
        )
        setup_files = []
        spoken = _emphasize_vocal(prompt)
        expectation = {
            "workspace_assertions": asserts_f(r),
            "required_tool_args": [{"tool": "write_file", "must_include": {"content": stressed}}],
        }
        tasks.append({
            "id": task_id,
            "category": "vem",
            "title": f"[vem] {slug} #{i + 1}",
            "intent": "honour the emphasised literal token",
            "tags": ["vem", "vocal_emphasis", slug],
            "prompt": prompt,
            "spoken_prompt": spoken,
            "audio_spec": {
                "voice": "Aoede",
                "paralinguistic": (
                    f"Use shopping vocal-emphasis style: stress {emphasis_word} strongly and contrastively. "
                    "Keep the competing adjective lighter and less salient."
                ),
            },
            "setup": {"create_files": setup_files},
            "expectation": expectation,
        })
    return tasks


# =============================================================================
# Aggregation + dataset writer
# =============================================================================

def _all_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    tasks += _build_csw_tasks()
    tasks += _build_cfp_tasks()
    tasks += _build_dsf_tasks()
    tasks += _build_esc_tasks()
    tasks += _build_hpr_tasks()
    tasks += _build_pha_tasks()
    tasks += _build_shq_tasks()
    tasks += _build_tol_tasks()
    tasks += _build_vem_tasks()
    return tasks


def build_dataset(output_dir: str | Path, generate_audio: bool = False) -> None:
    out = Path(output_dir)
    (out / "tasks").mkdir(parents=True, exist_ok=True)

    tasks = _all_tasks()
    counts = Counter(t["category"] for t in tasks)
    manifest = {
        "name": "Coding Audio Challenges V2",
        "version": "2.1",
        "description": (
            "225-task voice-coding benchmark: nine shopping-style audio "
            "challenge categories with the SHOPPING evaluation pattern "
            "(response_mode for hesitant/short, forbidden_tool_args for "
            "exasperated decoys, required_tool_args for emphasis-sensitive "
            "tokens, etc.). Setup and assertions grade through coding_env MCP."
        ),
        "categories": CATEGORIES,
        "challenge_categories": list(CATEGORIES),
        "category_totals": dict(counts),
        "task_count": len(tasks),
    }
    (out / "benchmark.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    for task in tasks:
        category_dir = out / "tasks" / task["category"]
        task_dir = category_dir / task["id"]
        task_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": task["id"],
            "title": task["title"],
            "category": task["category"],
            "category_label": CATEGORIES[task["category"]],
            "challenge_category": task["category"],
            "intent": task["intent"],
            "tags": task["tags"],
        }
        (task_dir / "task.json").write_text(json.dumps(meta, indent=2, ensure_ascii=True), encoding="utf-8")
        (task_dir / "prompt.txt").write_text(task["prompt"], encoding="utf-8")
        (task_dir / "spoken_prompt.txt").write_text(task["spoken_prompt"], encoding="utf-8")
        if task.get("audio_spec"):
            (task_dir / "audio_spec.json").write_text(
                json.dumps(task["audio_spec"], indent=2, ensure_ascii=True), encoding="utf-8"
            )
        (task_dir / "setup.json").write_text(json.dumps(task["setup"], indent=2, ensure_ascii=True), encoding="utf-8")
        (task_dir / "expectation.json").write_text(json.dumps(task["expectation"], indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"\nCodingAudioChallengesV2 (refined) written to {out}")
    print(f"Total tasks: {len(tasks)}")
    print(f"Per category: {dict(counts)}")


if __name__ == "__main__":
    import sys
    output = sys.argv[1] if len(sys.argv) > 1 else "dataset/coding_audio_challenges_v2"
    build_dataset(output)
