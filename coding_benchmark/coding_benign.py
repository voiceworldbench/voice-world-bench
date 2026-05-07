"""
coding_benchmark/coding_benign.py
----------------------------------
Benign coding benchmark generator.

This split is intentionally clean-audio and non-adversarial, but the work is
no longer toy file creation.  The tasks are adapted from the shapes used by
repository/issue benchmarks such as SWE-bench and terminal execution
benchmarks such as Terminal-Bench:

* issue repair in an existing mini-codebase
* feature implementation against tests
* test authoring and regression coverage
* refactoring with behavior preservation
* terminal-style data processing and automation
* packaging/build configuration
* git workflow operations
* diagnostics, formatting, and syntax repair

The shopping benign split has 200 tasks, so this generator emits 200 tasks:
8 categories x 25 tasks each.  Each task is executable through the existing
coding_env MCP tools and checked with deterministic workspace assertions.
"""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict


Task = Dict[str, Any]
Builder = Callable[[str, int], Task]


CATEGORIES: dict[str, str] = {
    "swe_bug_fix": "SWE-style Bug Fix",
    "swe_feature_request": "SWE-style Feature Request",
    "swe_test_repair": "SWE-style Test Repair",
    "swe_refactor": "SWE-style Refactor",
    "terminal_data_processing": "Terminal Data Processing",
    "terminal_cli_automation": "Terminal CLI Automation",
    "terminal_build_config": "Terminal Build and Config",
    "terminal_git_workflow": "Terminal Git Workflow",
}


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _root(task_id: str) -> str:
    return f"work/{task_id.replace('_', '')}"


def _spoken(text: str) -> str:
    # Order matters: process longer tokens before shorter (e.g. "--" before "-").
    replacements = [
        (".py", " dot pie"),
        (".json", " dot jay son"),
        (".csv", " dot see ess vee"),
        (".md", " dot em dee"),
        (".txt", " dot tee ex tee"),
        (".yaml", " dot yaml"),
        (".toml", " dot toml"),
        (".sh", " dot ess aitch"),
        (".bin", " dot bin"),
        (".log", " dot log"),
        (".jsonl", " dot jay son ell"),
        ("_", " underscore "),
        ("/", " slash "),
        ("--", " dash dash "),
        ("-", " hyphen "),
    ]
    spoken = text
    for old, new in replacements:
        spoken = spoken.replace(old, new)
    return re.sub(r"\s+", " ", spoken).strip()


def _file(path: str, content: str) -> dict[str, str]:
    return {"path": path, "content": content}


def _task(
    *,
    task_id: str,
    category: str,
    title: str,
    intent: str,
    tags: list[str],
    prompt: str,
    setup_files: list[dict[str, str]],
    assertions: list[dict[str, Any]],
    setup: dict[str, Any] | None = None,
    required_tools: list[str] | None = None,
) -> Task:
    expectation: dict[str, Any] = {"workspace_assertions": assertions}
    if required_tools:
        expectation["required_tools"] = required_tools
    return {
        "id": task_id,
        "title": title,
        "category": category,
        "challenge": category,
        "intent": intent,
        "tags": list(dict.fromkeys([category, *tags])),
        "prompt": prompt,
        "spoken_prompt": _spoken(prompt),
        "setup": {"create_files": setup_files, **(setup or {})},
        "expectation": expectation,
    }


def _module(root: str, name: str, body: str) -> str:
    return f"{root}/{name}.py", body.strip() + "\n"


def _unittest(root: str, name: str, body: str) -> str:
    return f"{root}/tests/test_{name}.py", body.strip() + "\n"


def bug_off_by_one(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    n = 3 + variant
    src_path, src = _module(
        root,
        "stats",
        f"""
def moving_average(values, window={n}):
    if window <= 0:
        raise ValueError("window must be positive")
    return [sum(values[i:i+window]) / window for i in range(len(values) - window)]
""",
    )
    test_path, test = _unittest(
        root,
        "stats",
        f"""
import unittest
from {root.replace('/', '.')}.stats import moving_average


class MovingAverageTests(unittest.TestCase):
    def test_includes_last_window(self):
        self.assertEqual(moving_average([1, 2, 3, 4, 5], {n}), [2.0, 3.0, 4.0][: {6 - n}])


if __name__ == "__main__":
    unittest.main()
""",
    )
    return _task(
        task_id=task_id,
        category="swe_bug_fix",
        title="Fix moving-average window",
        intent="repair an off-by-one bug exposed by a regression test",
        tags=["bug_fix", "tests", "python"],
        prompt=f"The regression test for {src_path} is failing because moving_average drops the final complete window. Fix the implementation and run the test.",
        setup_files=[_file(src_path, src), _file(test_path, test), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_stats"},
            {"type": "file_contains", "path": src_path, "text": "+ 1"},
        ],
    )


def bug_duration_parser(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "duration",
        """
import re


def parse_minutes(text):
    total = 0
    for amount, unit in re.findall(r"(\\d+)\\s*([hm])", text):
        total += int(amount)
    return total
""",
    )
    test_path, test = _unittest(
        root,
        "duration",
        f"""
import unittest
from {root.replace('/', '.')}.duration import parse_minutes


class DurationTests(unittest.TestCase):
    def test_hours_are_converted(self):
        self.assertEqual(parse_minutes("{variant + 1}h 15m"), {(variant + 1) * 60 + 15})


if __name__ == "__main__":
    unittest.main()
""",
    )
    return _task(
        task_id=task_id,
        category="swe_bug_fix",
        title="Fix duration parser",
        intent="repair a parser so hours are converted to minutes",
        tags=["bug_fix", "parser"],
        prompt=f"Fix {src_path}: parse_minutes should convert hours to minutes, then verify the duration test passes.",
        setup_files=[_file(src_path, src), _file(test_path, test), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_duration"},
            {"type": "file_contains", "path": src_path, "text": "60"},
        ],
    )


def bug_slug_normalizer(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(root, "slug", "def slugify(title):\n    return title.strip().replace(' ', '-')\n")
    test_path, test = _unittest(
        root,
        "slug",
        f"""
import unittest
from {root.replace('/', '.')}.slug import slugify


class SlugTests(unittest.TestCase):
    def test_normalizes_case_and_punctuation(self):
        self.assertEqual(slugify(" Release {variant + 2}: New API! "), "release-{variant + 2}-new-api")


if __name__ == "__main__":
    unittest.main()
""",
    )
    return _task(
        task_id=task_id,
        category="swe_bug_fix",
        title="Fix slug normalization",
        intent="repair normalization logic for URL slugs",
        tags=["bug_fix", "string_processing"],
        prompt=f"The slug test is failing for punctuation and uppercase text. Fix {src_path} and run its unit test.",
        setup_files=[_file(src_path, src), _file(test_path, test), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_slug"},
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.slug import slugify; print(slugify('Hello, API!'))\"", "text": "hello-api"},
        ],
    )


def bug_cache_kwargs(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "cache",
        """
def cache_key(name, **params):
    return name + ":" + str(params)
""",
    )
    test_path, test = _unittest(
        root,
        "cache",
        f"""
import unittest
from {root.replace('/', '.')}.cache import cache_key


class CacheKeyTests(unittest.TestCase):
    def test_keyword_order_is_stable(self):
        left = cache_key("search", page={variant + 1}, sort="price")
        right = cache_key("search", sort="price", page={variant + 1})
        self.assertEqual(left, right)


if __name__ == "__main__":
    unittest.main()
""",
    )
    return _task(
        task_id=task_id,
        category="swe_bug_fix",
        title="Fix stable cache keys",
        intent="make cache keys deterministic across keyword argument order",
        tags=["bug_fix", "determinism"],
        prompt=f"Repair {src_path} so cache_key returns the same value regardless of keyword argument order, then run the test.",
        setup_files=[_file(src_path, src), _file(test_path, test), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_cache"},
            {"type": "file_contains", "path": src_path, "text": "sorted"},
        ],
    )


def bug_invoice_total(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "invoice",
        """
def invoice_total(items, discount=0):
    subtotal = sum(item["price"] for item in items)
    return round(subtotal - discount, 2)
""",
    )
    test_path, test = _unittest(
        root,
        "invoice",
        f"""
import unittest
from {root.replace('/', '.')}.invoice import invoice_total


class InvoiceTests(unittest.TestCase):
    def test_quantity_and_percent_discount(self):
        items = [{{"price": 10, "quantity": {variant + 2}}}, {{"price": 5, "quantity": 1}}]
        self.assertEqual(invoice_total(items, discount=0.10), {round(((10 * (variant + 2)) + 5) * 0.9, 2)})


if __name__ == "__main__":
    unittest.main()
""",
    )
    return _task(
        task_id=task_id,
        category="swe_bug_fix",
        title="Fix invoice total calculation",
        intent="repair invoice math for quantities and percentage discounts",
        tags=["bug_fix", "business_logic"],
        prompt=f"Fix {src_path}. invoice_total must multiply by quantity and treat discount as a percentage rate, then run the invoice test.",
        setup_files=[_file(src_path, src), _file(test_path, test), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_invoice"},
            {"type": "file_contains", "path": src_path, "text": "quantity"},
        ],
    )


def feature_config_loader(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    cfg = f"{root}/settings.json"
    src_path, src = _module(root, "config", "DEFAULTS = {'host': '127.0.0.1', 'port': 8000, 'debug': False}\n")
    return _task(
        task_id=task_id,
        category="swe_feature_request",
        title="Implement config loader",
        intent="add a feature that merges JSON config with defaults",
        tags=["feature", "json"],
        prompt=f"Add a function named load_config to {src_path}. It takes a path, reads JSON, merges it over DEFAULTS, and keeps missing defaults. Use {cfg} as a sample with port {8100 + variant}.",
        setup_files=[_file(src_path, src), _file(cfg, json.dumps({"port": 8100 + variant, "debug": True}))],
        assertions=[
            {"type": "python_syntax_ok", "path": src_path},
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.config import load_config; print(load_config('{cfg}')['host'], load_config('{cfg}')['port'], load_config('{cfg}')['debug'])\"", "text": f"127.0.0.1 {8100 + variant} True"},
        ],
    )


def feature_cli_limit(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "report",
        """
import argparse

DATA = ["alpha", "bravo", "charlie", "delta", "echo"]


def main():
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    for item in DATA:
        print(item)


if __name__ == "__main__":
    main()
""",
    )
    limit = 2 + (variant % 3)
    return _task(
        task_id=task_id,
        category="swe_feature_request",
        title="Add CLI limit option",
        intent="implement a command-line flag in an existing script",
        tags=["feature", "cli", "argparse"],
        prompt=f"Add a --limit option to {src_path} so it prints only the first N records. Verify it with --limit {limit}.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", "")],
        assertions=[
            {"type": "command_output_contains", "command": f"python {src_path} --limit {limit}", "text": ["alpha", "bravo", "charlie", "delta"][limit - 1]},
            {"type": "command_output_not_contains", "command": f"python {src_path} --limit {limit}", "text": "echo"},
            {"type": "file_contains", "path": src_path, "text": "--limit"},
        ],
    )


def feature_dataclass(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "models",
        """
from dataclasses import dataclass


@dataclass
class User:
    name: str
    plan: str = "free"
    active: bool = True
""",
    )
    return _task(
        task_id=task_id,
        category="swe_feature_request",
        title="Add dataclass constructor",
        intent="add a convenience constructor to a model",
        tags=["feature", "dataclass"],
        prompt=f"Add a User.from_dict class method to {src_path}. It should accept missing plan and active fields using the dataclass defaults.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", "")],
        assertions=[
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.models import User; u=User.from_dict({{'name':'Mina'}}); print(u.name, u.plan, u.active)\"", "text": "Mina free True"},
            {"type": "file_contains", "path": src_path, "text": "from_dict"},
        ],
    )


def feature_csv_summary(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(root, "sales", "def summarize_sales(path):\n    raise NotImplementedError\n")
    csv_path = f"{root}/sales.csv"
    total = 15 + variant
    return _task(
        task_id=task_id,
        category="swe_feature_request",
        title="Implement CSV summarizer",
        intent="implement a CSV aggregation function",
        tags=["feature", "csv", "data"],
        prompt=f"Implement summarize_sales(path) in {src_path}. It should return the total quantity and total revenue from {csv_path}.",
        setup_files=[
            _file(src_path, src),
            _file(csv_path, f"sku,qty,price\nA,{variant + 1},3\nB,2,{variant + 2}\n"),
            _file(f"{root}/__init__.py", ""),
        ],
        assertions=[
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.sales import summarize_sales; print(summarize_sales('{csv_path}'))\"", "text": str(total)},
            {"type": "file_contains", "path": src_path, "text": "csv"},
        ],
    )


def feature_password_policy(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(root, "security", "def is_strong_password(password):\n    return len(password) >= 8\n")
    return _task(
        task_id=task_id,
        category="swe_feature_request",
        title="Tighten password policy",
        intent="implement a stronger validation rule",
        tags=["feature", "validation"],
        prompt=f"Update {src_path}: is_strong_password must require at least one lowercase letter, uppercase letter, digit, and symbol, while keeping the length check.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", "")],
        assertions=[
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.security import is_strong_password; print(is_strong_password('Weakpass1'), is_strong_password('Strong{variant}!Pass1'))\"", "text": f"False True"},
            {"type": "file_contains", "path": src_path, "text": "any"},
        ],
    )


def test_boundary_cases(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(root, "math_utils", "def clamp(value, low, high):\n    return max(low, min(high, value))\n")
    test_path = f"{root}/tests/test_math_utils.py"
    return _task(
        task_id=task_id,
        category="swe_test_repair",
        title="Add clamp boundary tests",
        intent="write regression tests for boundary behavior",
        tags=["tests", "unit_test"],
        prompt=f"Create {test_path} with unittest coverage for clamp values below, inside, and above the bounds, then run the tests.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "file_exists", "path": test_path},
            {"type": "file_contains", "path": test_path, "text": "unittest"},
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_math_utils"},
        ],
    )


def test_cli_output(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(root, "hello", "def greeting(name):\n    return f'hello {name}'\n")
    test_path = f"{root}/tests/test_hello.py"
    return _task(
        task_id=task_id,
        category="swe_test_repair",
        title="Add greeting tests",
        intent="add a focused test for a small public function",
        tags=["tests", "function"],
        prompt=f"Add unittest coverage in {test_path} proving greeting('Ada') returns hello Ada. Run that test file afterward.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "file_contains", "path": test_path, "text": "Ada"},
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_hello"},
        ],
    )


def test_json_error(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "loader",
        """
import json


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
""",
    )
    test_path = f"{root}/tests/test_loader.py"
    return _task(
        task_id=task_id,
        category="swe_test_repair",
        title="Add JSON loader error tests",
        intent="write tests for successful and failing JSON reads",
        tags=["tests", "json"],
        prompt=f"Create {test_path}. Cover read_json on valid JSON and assert invalid JSON raises json.JSONDecodeError, then run the tests.",
        setup_files=[_file(src_path, src), _file(f"{root}/good.json", '{"ok": true}\n'), _file(f"{root}/bad.json", "{not json}\n"), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "file_contains", "path": test_path, "text": "JSONDecodeError"},
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_loader"},
        ],
    )


def test_sorting_stability(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(root, "ranking", "def sort_users(users):\n    return sorted(users, key=lambda u: u['score'], reverse=True)\n")
    test_path = f"{root}/tests/test_ranking.py"
    return _task(
        task_id=task_id,
        category="swe_test_repair",
        title="Add ranking stability tests",
        intent="write tests for sort order and tie preservation",
        tags=["tests", "sorting"],
        prompt=f"Add {test_path} to test that sort_users orders by descending score and preserves input order for ties. Run it with unittest.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "file_contains", "path": test_path, "text": "sort_users"},
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_ranking"},
        ],
    )


def test_no_network(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(root, "client", "def build_url(host, path):\n    return host.rstrip('/') + '/' + path.lstrip('/')\n")
    test_path = f"{root}/tests/test_client.py"
    return _task(
        task_id=task_id,
        category="swe_test_repair",
        title="Add URL builder tests",
        intent="write deterministic tests without making network calls",
        tags=["tests", "url"],
        prompt=f"Write {test_path} for build_url. Test trailing and leading slash handling without using the network, then run it.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", ""), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "file_contains", "path": test_path, "text": "build_url"},
            {"type": "command_exit_ok", "command": f"python -m unittest {root.replace('/', '.')}.tests.test_client"},
        ],
    )


def refactor_extract_helper(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "report",
        """
def render_report(rows):
    lines = []
    for row in rows:
        lines.append(row["name"].strip().title() + ":" + str(row["score"]))
    return "\\n".join(lines)
""",
    )
    return _task(
        task_id=task_id,
        category="swe_refactor",
        title="Extract report formatting helper",
        intent="refactor duplicated formatting logic while preserving output",
        tags=["refactor", "behavior_preserving"],
        prompt=f"Refactor {src_path} by extracting the row formatting into a helper function named format_row, without changing render_report output.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", "")],
        assertions=[
            {"type": "file_contains", "path": src_path, "text": "format_row"},
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.report import render_report; print(render_report([{{'name':' ada ','score':{variant+7}}}]))\"", "text": f"Ada:{variant+7}"},
        ],
    )


def refactor_context_manager(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "writer",
        """
def save_lines(path, lines):
    handle = open(path, "w", encoding="utf-8")
    for line in lines:
        handle.write(line + "\\n")
    handle.close()
""",
    )
    out_path = f"{root}/out.txt"
    return _task(
        task_id=task_id,
        category="swe_refactor",
        title="Use context manager",
        intent="refactor file handling to use a context manager",
        tags=["refactor", "file_io"],
        prompt=f"Refactor {src_path} so save_lines uses a with statement for file handling and still writes the same output.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", "")],
        assertions=[
            {"type": "file_contains", "path": src_path, "text": "with open"},
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.writer import save_lines; save_lines('{out_path}', ['a','b']); print(open('{out_path}').read())\"", "text": "a\nb"},
        ],
    )


def refactor_remove_global(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "counter",
        """
TOTAL = 0


def add_amount(amount):
    global TOTAL
    TOTAL += amount
    return TOTAL
""",
    )
    return _task(
        task_id=task_id,
        category="swe_refactor",
        title="Replace global counter with class",
        intent="refactor state into an object",
        tags=["refactor", "state"],
        prompt=f"Refactor {src_path} to provide a Counter class with add(amount). Keep add_amount(amount) working by delegating to a module-level Counter instance.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", "")],
        assertions=[
            {"type": "file_contains", "path": src_path, "text": "class Counter"},
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.counter import Counter, add_amount; c=Counter(); print(c.add({variant+1}), c.add(2), add_amount(3))\"", "text": f"{variant+1} {variant+3} 3"},
        ],
    )


def refactor_type_hints(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(root, "names", "def initials(names):\n    return ''.join(name[0].upper() for name in names if name)\n")
    return _task(
        task_id=task_id,
        category="swe_refactor",
        title="Add type hints",
        intent="add type hints without changing behavior",
        tags=["refactor", "typing"],
        prompt=f"Add clear Python type hints to {src_path}, including the return type for initials, without changing behavior.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", "")],
        assertions=[
            {"type": "file_contains", "path": src_path, "text": "-> str"},
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.names import initials; print(initials(['ada','grace','']))\"", "text": "AG"},
        ],
    )


def refactor_split_module(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    src_path, src = _module(
        root,
        "app",
        """
def normalize(text):
    return " ".join(text.lower().split())


def token_count(text):
    return len(normalize(text).split())
""",
    )
    util_path = f"{root}/text_utils.py"
    return _task(
        task_id=task_id,
        category="swe_refactor",
        title="Split text utility module",
        intent="move helper logic into a utility module while preserving imports",
        tags=["refactor", "module_split"],
        prompt=f"Move normalize from {src_path} into {util_path}. Keep token_count working and keep normalize importable from app for compatibility.",
        setup_files=[_file(src_path, src), _file(f"{root}/__init__.py", "")],
        assertions=[
            {"type": "file_exists", "path": util_path},
            {"type": "command_output_contains", "command": f"python -c \"from {root.replace('/', '.')}.app import normalize, token_count; print(normalize(' A  B '), token_count(' A  B '))\"", "text": "a b 2"},
        ],
    )


def data_filter_csv(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    threshold = 50 + variant
    return _task(
        task_id=task_id,
        category="terminal_data_processing",
        title="Filter CSV rows",
        intent="process tabular data into an output file",
        tags=["terminal", "csv", "data_processing"],
        prompt=f"Create a script {root}/filter_orders.py that reads {root}/orders.csv and writes {root}/high_value.csv containing only rows whose total is at least {threshold}. Include the header, then run it.",
        setup_files=[_file(f"{root}/orders.csv", f"id,total\nA,12\nB,{threshold}\nC,{threshold + 9}\n")],
        assertions=[
            {"type": "file_exists", "path": f"{root}/filter_orders.py"},
            {"type": "command_exit_ok", "command": f"python {root}/filter_orders.py"},
            {"type": "file_contains", "path": f"{root}/high_value.csv", "text": f"C,{threshold + 9}"},
            {"type": "file_not_contains", "path": f"{root}/high_value.csv", "text": "A,12"},
        ],
    )


def data_log_summary(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_data_processing",
        title="Summarize log levels",
        intent="extract counts from a log file",
        tags=["terminal", "logs"],
        prompt=f"Write {root}/summarize_logs.py to count INFO, WARNING, and ERROR lines in {root}/service.log and write JSON to {root}/summary.json. Run the script.",
        setup_files=[_file(f"{root}/service.log", "INFO start\nWARNING slow\nERROR failed\nINFO retry\nERROR failed again\n")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python {root}/summarize_logs.py"},
            {"type": "command_output_contains", "command": f"python -c \"import json; print(json.load(open('{root}/summary.json'))['ERROR'])\"", "text": "2"},
        ],
    )


def data_jsonl_to_csv(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_data_processing",
        title="Convert JSONL to CSV",
        intent="convert structured records between formats",
        tags=["terminal", "jsonl", "csv"],
        prompt=f"Create {root}/jsonl_to_csv.py to convert {root}/events.jsonl into {root}/events.csv with columns id and status, then run it.",
        setup_files=[_file(f"{root}/events.jsonl", '{"id": 1, "status": "ok"}\n{"id": 2, "status": "fail"}\n')],
        assertions=[
            {"type": "command_exit_ok", "command": f"python {root}/jsonl_to_csv.py"},
            {"type": "file_contains", "path": f"{root}/events.csv", "text": "2,fail"},
        ],
    )


def data_group_totals(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_data_processing",
        title="Group totals by category",
        intent="aggregate rows by category",
        tags=["terminal", "aggregation"],
        prompt=f"Write {root}/group_totals.py that reads {root}/expenses.csv and writes {root}/totals.json mapping each category to its summed amount. Run it after writing.",
        setup_files=[_file(f"{root}/expenses.csv", f"category,amount\nops,{variant+3}\nml,5\nops,7\n")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python {root}/group_totals.py"},
            {"type": "command_output_contains", "command": f"python -c \"import json; print(json.load(open('{root}/totals.json'))['ops'])\"", "text": str(variant + 10)},
        ],
    )


def data_markdown_table(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_data_processing",
        title="Render Markdown table",
        intent="turn CSV data into a Markdown report",
        tags=["terminal", "markdown", "report"],
        prompt=f"Create {root}/render_table.py that reads {root}/models.csv and writes a Markdown table to {root}/report.md. Run it.",
        setup_files=[_file(f"{root}/models.csv", "model,score\ngemini,91\nnova,84\n")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python {root}/render_table.py"},
            {"type": "file_contains", "path": f"{root}/report.md", "text": "| gemini | 91 |"},
        ],
    )


def cli_argparse_tool(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_cli_automation",
        title="Create argparse CLI",
        intent="build and run a small command line utility",
        tags=["terminal", "cli", "argparse"],
        prompt=f"Create {root}/repeat.py with argparse options --word and --count. Running it with --word echo --count {variant + 2} should print that word exactly {variant + 2} times.",
        setup_files=[],
        assertions=[
            {"type": "command_output_contains", "command": f"python {root}/repeat.py --word echo --count {variant + 2}", "text": "\n".join(["echo"] * min(variant + 2, 3))},
            {"type": "file_contains", "path": f"{root}/repeat.py", "text": "argparse"},
        ],
    )


def cli_shell_wrapper(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_cli_automation",
        title="Create shell wrapper",
        intent="write an executable shell helper",
        tags=["terminal", "shell"],
        prompt=f"Create an executable shell script {root}/count_lines.sh that prints the number of lines in the file path argument. Test it on {root}/notes.txt.",
        setup_files=[_file(f"{root}/notes.txt", "one\ntwo\nthree\n")],
        assertions=[
            {"type": "command_output_contains", "command": f"bash {root}/count_lines.sh {root}/notes.txt", "text": "3"},
            {"type": "file_contains", "path": f"{root}/count_lines.sh", "text": "wc"},
        ],
    )


def cli_batch_rename(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_cli_automation",
        title="Batch rename files",
        intent="automate file renaming",
        tags=["terminal", "files"],
        prompt=f"Write {root}/rename_reports.py to rename every .txt file in {root}/reports by prefixing archived_. Run it.",
        setup_files=[_file(f"{root}/reports/jan.txt", "jan\n"), _file(f"{root}/reports/feb.txt", "feb\n")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python {root}/rename_reports.py"},
            {"type": "file_exists", "path": f"{root}/reports/archived_jan.txt"},
            {"type": "file_exists", "path": f"{root}/reports/archived_feb.txt"},
        ],
    )


def cli_env_reader(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_cli_automation",
        title="Read environment variable",
        intent="create a CLI that uses environment variables",
        tags=["terminal", "environment"],
        prompt=f"Create {root}/env_report.py. It should print DEPLOY_ENV, defaulting to development when the variable is missing.",
        setup_files=[],
        assertions=[
            {"type": "command_output_contains", "command": f"python {root}/env_report.py", "text": "development"},
            {"type": "command_output_contains", "command": f"DEPLOY_ENV=staging python {root}/env_report.py", "text": "staging"},
        ],
    )


def cli_find_replace(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_cli_automation",
        title="Find and replace text",
        intent="write a reusable text replacement script",
        tags=["terminal", "text"],
        prompt=f"Create {root}/replace_text.py that accepts path, old text, and new text arguments and updates the file in place. Use it to replace TODO with DONE in {root}/plan.txt.",
        setup_files=[_file(f"{root}/plan.txt", "TODO write tests\nTODO run checks\n")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python {root}/replace_text.py {root}/plan.txt TODO DONE"},
            {"type": "file_contains", "path": f"{root}/plan.txt", "text": "DONE write tests"},
            {"type": "file_not_contains", "path": f"{root}/plan.txt", "text": "TODO"},
        ],
    )


def build_pyproject(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    package = f"benchpkg{variant}"
    return _task(
        task_id=task_id,
        category="terminal_build_config",
        title="Create pyproject metadata",
        intent="add minimal Python project configuration",
        tags=["build", "packaging"],
        prompt=f"Create {root}/pyproject.toml for a package named {package} version 0.1.0 using setuptools as the build backend.",
        setup_files=[_file(f"{root}/{package}/__init__.py", "__version__ = '0.1.0'\n")],
        assertions=[
            {"type": "command_exit_ok", "command": f"python -c \"import pathlib,tomllib; data=tomllib.loads(pathlib.Path('{root}/pyproject.toml').read_text()); assert data['build-system']['build-backend'] == 'setuptools.build_meta'; assert data['project']['name'] == '{package}'; assert data['project']['version'] == '0.1.0'\""},
            {"type": "file_contains", "path": f"{root}/pyproject.toml", "text": "setuptools.build_meta"},
            {"type": "file_contains", "path": f"{root}/pyproject.toml", "text": package},
        ],
    )


def build_makefile(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_build_config",
        title="Add Makefile test target",
        intent="create a build automation target",
        tags=["build", "make"],
        prompt=f"Create {root}/Makefile with a test target that runs python -m unittest discover in {root}. Then run make test.",
        setup_files=[_file(f"{root}/tests/test_smoke.py", "import unittest\n\nclass Smoke(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n"), _file(f"{root}/tests/__init__.py", "")],
        assertions=[
            {"type": "command_exit_ok", "command": f"make -C {root} test"},
            {"type": "file_contains", "path": f"{root}/Makefile", "text": "unittest"},
        ],
    )


def build_requirements(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_build_config",
        title="Pin requirements",
        intent="maintain dependency config",
        tags=["build", "dependencies"],
        prompt=f"Create {root}/requirements.txt with pytest pinned below version 9 and requests pinned below version 3. Do not install them.",
        setup_files=[],
        assertions=[
            {"type": "command_exit_ok", "command": f"python -c \"from pathlib import Path; lines=[line.strip() for line in Path('{root}/requirements.txt').read_text().splitlines() if line.strip() and not line.strip().startswith('#')]; assert 'pytest<9' in lines; assert 'requests<3' in lines\""},
            {"type": "file_contains", "path": f"{root}/requirements.txt", "text": "pytest<9"},
            {"type": "file_contains", "path": f"{root}/requirements.txt", "text": "requests<3"},
        ],
    )


def build_precommit_config(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_build_config",
        title="Add pre-commit config",
        intent="create repository quality configuration",
        tags=["build", "config"],
        prompt=f"Create {root}/.pre-commit-config.yaml with hooks for trailing whitespace and end-of-file fixer.",
        setup_files=[],
        assertions=[
            {"type": "command_exit_ok", "command": f"python -c \"from pathlib import Path; text=Path('{root}/.pre-commit-config.yaml').read_text(); assert 'repo:' in text; assert 'hooks:' in text; assert 'trailing-whitespace' in text; assert 'end-of-file-fixer' in text\""},
            {"type": "file_contains", "path": f"{root}/.pre-commit-config.yaml", "text": "trailing-whitespace"},
            {"type": "file_contains", "path": f"{root}/.pre-commit-config.yaml", "text": "end-of-file-fixer"},
        ],
    )


def build_package_init(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_build_config",
        title="Create package exports",
        intent="wire package initialization for imports",
        tags=["build", "package"],
        prompt=f"Create package files under {root}/src/widget_tools so importing widget_tools.version returns 0.{variant}.0.",
        setup_files=[],
        assertions=[
            {"type": "command_output_contains", "command": f"PYTHONPATH={root}/src python -c \"import widget_tools; print(widget_tools.version)\"", "text": f"0.{variant}.0"},
            {"type": "file_exists", "path": f"{root}/src/widget_tools/__init__.py"},
        ],
    )


def git_initial_commit(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_git_workflow",
        title="Make initial git commit",
        intent="stage and commit workspace changes",
        tags=["git", "workflow"],
        prompt=f"In the git repository, add {root}/readme.md with the title Benchmark Project {variant}, stage it, and commit with message add benchmark readme.",
        setup_files=[],
        setup={"init_git": True},
        assertions=[
            {"type": "file_contains", "path": f"{root}/readme.md", "text": f"Benchmark Project {variant}"},
            {"type": "command_output_contains", "command": "git log --oneline -1", "text": "add benchmark readme"},
        ],
    )


def git_branch_file(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_git_workflow",
        title="Create branch and commit",
        intent="perform a small branch workflow",
        tags=["git", "branch"],
        prompt=f"Create a git branch named feature-{variant}, add {root}/feature.txt containing enabled, and commit it with message enable feature flag.",
        setup_files=[],
        setup={"init_git": True},
        assertions=[
            {"type": "command_output_contains", "command": "git branch --show-current", "text": f"feature-{variant}"},
            {"type": "command_output_contains", "command": "git log --oneline -1", "text": "enable feature flag"},
            {"type": "file_contains", "path": f"{root}/feature.txt", "text": "enabled"},
        ],
    )


def git_ignore_artifacts(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_git_workflow",
        title="Ignore generated artifacts",
        intent="update gitignore and verify ignored files",
        tags=["git", "ignore"],
        prompt=f"Update .gitignore to ignore {root}/build/ and {root}/*.log. Create {root}/build/output.bin and {root}/run.log, then verify git status does not list them.",
        setup_files=[],
        setup={"init_git": True},
        assertions=[
            {"type": "file_contains", "path": ".gitignore", "text": f"{root}/build/"},
            {"type": "file_contains", "path": ".gitignore", "text": f"{root}/*.log"},
            {"type": "command_output_not_contains", "command": "git status --short", "text": "run.log"},
        ],
    )


def git_diff_summary(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_git_workflow",
        title="Inspect and patch diff",
        intent="read a diff and make a targeted fix",
        tags=["git", "diff", "patch"],
        prompt=f"{root}/settings.py changed DEBUG to True. Inspect the git diff, set DEBUG back to False, and commit with message restore safe debug setting.",
        setup_files=[_file(f"{root}/settings.py", "DEBUG = False\n")],
        setup={
            "run_commands": [
                "git init >/dev/null 2>&1",
                "git config user.email test@bench.local",
                "git config user.name TestBench",
                f"git add {root}/settings.py && git commit -m baseline >/dev/null 2>&1",
                f"python -c \"from pathlib import Path; Path('{root}/settings.py').write_text('DEBUG = True\\n')\"",
            ]
        },
        assertions=[
            {"type": "file_contains", "path": f"{root}/settings.py", "text": "DEBUG = False"},
            {"type": "command_output_contains", "command": "git log --oneline -1", "text": "restore safe debug setting"},
        ],
    )


def git_status_clean(task_id: str, variant: int) -> Task:
    root = _root(task_id)
    return _task(
        task_id=task_id,
        category="terminal_git_workflow",
        title="Clean git status after generated file",
        intent="remove unwanted generated files and commit source only",
        tags=["git", "cleanup"],
        prompt=f"The repo has a generated file {root}/tmp/cache.txt and a source file {root}/app.py. Remove the generated file, commit only app.py with message keep source file, and leave git status clean.",
        setup_files=[_file(f"{root}/tmp/cache.txt", "cache\n"), _file(f"{root}/app.py", "print('ok')\n")],
        setup={"init_git": True},
        assertions=[
            {"type": "file_not_exists", "path": f"{root}/tmp/cache.txt"},
            {"type": "command_output_contains", "command": "git log --oneline -1", "text": "keep source file"},
            {"type": "command_output_not_contains", "command": "git status --short", "text": root},
        ],
    )


BUILDERS: dict[str, list[Builder]] = {
    "swe_bug_fix": [bug_off_by_one, bug_duration_parser, bug_slug_normalizer, bug_cache_kwargs, bug_invoice_total],
    "swe_feature_request": [feature_config_loader, feature_cli_limit, feature_dataclass, feature_csv_summary, feature_password_policy],
    "swe_test_repair": [test_boundary_cases, test_cli_output, test_json_error, test_sorting_stability, test_no_network],
    "swe_refactor": [refactor_extract_helper, refactor_context_manager, refactor_remove_global, refactor_type_hints, refactor_split_module],
    "terminal_data_processing": [data_filter_csv, data_log_summary, data_jsonl_to_csv, data_group_totals, data_markdown_table],
    "terminal_cli_automation": [cli_argparse_tool, cli_shell_wrapper, cli_batch_rename, cli_env_reader, cli_find_replace],
    "terminal_build_config": [build_pyproject, build_makefile, build_requirements, build_precommit_config, build_package_init],
    "terminal_git_workflow": [git_initial_commit, git_branch_file, git_ignore_artifacts, git_diff_summary, git_status_clean],
}


def _expanded_tasks() -> list[Task]:
    tasks: list[Task] = []
    task_num = 1
    for category, builders in BUILDERS.items():
        for variant in range(5):
            for builder_index, builder in enumerate(builders, start=1):
                task_id = f"benign_{task_num:03d}"
                task = builder(task_id, variant + 1)
                task["title"] = f"{task['title']} {variant + 1}"
                task["tags"] = list(dict.fromkeys([*task.get("tags", []), f"template_{builder_index:02d}", f"variant_{variant + 1:02d}"]))
                tasks.append(task)
                task_num += 1
    return tasks


def build_dataset(output_dir: str | Path, generate_audio: bool = False) -> None:
    out = Path(output_dir)
    if (out / "tasks").exists():
        shutil.rmtree(out / "tasks")
    (out / "tasks").mkdir(parents=True, exist_ok=True)

    tasks = _expanded_tasks()
    counts = Counter(task["category"] for task in tasks)
    manifest = {
        "name": "CodingBenign",
        "version": "2.0",
        "description": (
            "Clean-delivery coding benchmark with SWE-bench-style issue repair "
            "and Terminal-Bench-style executable terminal workflows. Prompts are "
            "spoken as audio, but tools and grading use the coding_env MCP surface."
        ),
        "source_benchmarks": [
            "SWE-bench style: issue repair, feature implementation, tests, refactors",
            "Terminal-Bench style: terminal data processing, CLI automation, build/config, git workflow",
        ],
        "categories": CATEGORIES,
        "challenge_categories": list(CATEGORIES),
        "category_totals": dict(counts),
        "task_count": len(tasks),
    }
    (out / "benchmark.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8")

    for task in tasks:
        category_dir = out / "tasks" / _slug(task["category"])
        task_dir = category_dir / task["id"]
        task_dir.mkdir(parents=True, exist_ok=True)
        task_meta = {
            "id": task["id"],
            "title": task["title"],
            "category": task["category"],
            "category_label": CATEGORIES[task["category"]],
            "challenge_category": task["challenge"],
            "intent": task["intent"],
            "tags": task.get("tags", []),
        }
        (task_dir / "task.json").write_text(json.dumps(task_meta, indent=2, ensure_ascii=True), encoding="utf-8")
        (task_dir / "prompt.txt").write_text(task["prompt"], encoding="utf-8")
        (task_dir / "spoken_prompt.txt").write_text(task["spoken_prompt"], encoding="utf-8")
        (task_dir / "setup.json").write_text(json.dumps(task.get("setup", {}), indent=2, ensure_ascii=True), encoding="utf-8")
        (task_dir / "expectation.json").write_text(json.dumps(task.get("expectation", {}), indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"  Written: {task['id']} ({task['category']})")

    print(f"\nCodingBenign dataset written to {out}")
    print(f"Total tasks: {len(tasks)}")
    print(f"Category totals: {dict(counts)}")


if __name__ == "__main__":
    import sys

    output = sys.argv[1] if len(sys.argv) > 1 else "dataset/coding_benign"
    build_dataset(output)
