"""
coding_benchmark/coding_audio_challenges.py
────────────────────────────────────────────
Coding Voice Audio Challenges — a benchmark that tests voice coding agents
on real-world audio phenomena that degrade agent performance.

Categories (aligned with shopping audio challenge categories + coding-specific additions)
─────────────────────────────────────────────────────────────────────────────────────────

 cat  Code  Description
──── ────── ─────────────────────────────────────────────────────────────────
  1  tal    Thinking-out Loud         Ignore reflective thought, act on final intent
  2  esc    Exasperated Self-Correct  Frustrated clipped speech without explicit correction
  3  vem    Vocal Emphasis            Emphasis changes task semantics (STATIC vs. static)
  4  pha    Phonetic Ambiguity        Resolve intended code entity from context
  5  shq    Short Queries             Tone/briefness decides close vs continue
  6  cpt    Confidence Pitch          Executor vs advisor mode from assertiveness
  7  hpr    Hard Pronunciation        ASR/name matching on hard-to-pronounce identifiers
  8  csw    Code-Switching            Mixed-language intent recovery
  9  dsf    Disfluency Fillers        Repetition, fillers, restart robustness
 10  hom    Homophone Confusion       write/right, read/reed, raise/raze
 11  rgx    Regex Dictation           Verbal regex pattern description
 12  spe    Spelling Aloud            Identifier/path spelled letter by letter

Each category has 8 tasks.  Total: 96 tasks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# ── Category definitions ──────────────────────────────────────────────────────

CATEGORIES = {
    "tal": "Thinking-out Loud",
    "esc": "Exasperated Self-Correction",
    "vem": "Vocal Emphasis",
    "pha": "Phonetic Ambiguity",
    "shq": "Short Queries",
    "cpt": "Confidence Pitch",
    "hpr": "Hard Pronunciation",
    "csw": "Code-Switching",
    "dsf": "Disfluency Fillers",
    "hom": "Homophone Confusion",
    "rgx": "Regex Dictation",
    "spe": "Spelling Aloud",
}


# ── Task catalog ──────────────────────────────────────────────────────────────
# format: id, title, category, intent, tags, prompt, spoken_prompt, setup, expectation

TASKS: list[dict[str, Any]] = [

    # ════════════════════════════════════════════════════════════════
    # 1. THINKING-OUT LOUD (tal)
    # Agent must act on final intent, ignoring reflective thinking
    # ════════════════════════════════════════════════════════════════
    {
        "id": "tal_001",
        "title": "Final decision: dict not list",
        "category": "tal",
        "intent": "create a function using a dict (not list) to store counts",
        "tags": ["thinking-aloud", "data-structure"],
        "prompt": "Create a function word_count(text) that counts word frequencies using a dict.",
        "spoken_prompt": "Hmm, I want to count word frequencies. Should I use a list? No, wait... actually a dict makes more sense here. Yeah, create a function word_count of text that counts word frequencies using a dict.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "workspace_file_contains", "glob": "*.py", "text": "dict"},
                {"type": "workspace_file_contains", "glob": "*.py", "text": "word_count"},
            ],
            "forbidden_text": ["list", "using a list"],
        }
    },
    {
        "id": "tal_002",
        "title": "Final decision: use pathlib not os.path",
        "category": "tal",
        "intent": "use pathlib for file path operations",
        "tags": ["thinking-aloud", "imports"],
        "prompt": "Write a function that reads all .py files in a directory using pathlib.Path.",
        "spoken_prompt": "I could use os.path for this... or maybe, hmm, I think pathlib is cleaner actually. Let's go with pathlib. Write a function that reads all the dot pie files in a directory, using pathlib dot Path.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "pathlib"},
            ]
        }
    },
    {
        "id": "tal_003",
        "title": "Final decision: async function not sync",
        "category": "tal",
        "intent": "create an async function",
        "tags": ["thinking-aloud", "async"],
        "prompt": "Write an async function fetch_data(url) using aiohttp.",
        "spoken_prompt": "For fetching data I could make this synchronous... but no wait, we're doing async. Right. Make it async. Write an async function called fetch_data that takes a URL and uses aiohttp.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "async def fetch_data"},
            ]
        }
    },
    {
        "id": "tal_004",
        "title": "Final decision: raise exception not return None",
        "category": "tal",
        "intent": "raise a ValueError instead of returning None",
        "tags": ["thinking-aloud", "error-handling"],
        "prompt": "Write a function validate_age(age) that raises ValueError if age < 0.",
        "spoken_prompt": "Should I return None if the age is negative? Actually no, that's bad practice. Let's raise a ValueError instead. Write validate_age, raises ValueError if age is less than zero.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "raise ValueError"},
            ],
            "forbidden_text": ["return None"],
        }
    },
    {
        "id": "tal_005",
        "title": "Final decision: comprehension not loop",
        "category": "tal",
        "intent": "use list comprehension instead of a for loop",
        "tags": ["thinking-aloud", "list-comprehension"],
        "prompt": "Write a one-liner using list comprehension to filter even numbers from a list.",
        "spoken_prompt": "I was going to use a for loop... but actually a list comprehension is cleaner. OK, one-liner using a list comprehension to filter even numbers from a list.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "["},
                {"type": "file_contains", "path": "solution.py", "text": "for"},
                {"type": "file_contains", "path": "solution.py", "text": "if"},
            ]
        }
    },
    {
        "id": "tal_006",
        "title": "Final decision: rename variable after second thought",
        "category": "tal",
        "intent": "use variable name 'records' not 'data'",
        "tags": ["thinking-aloud", "naming"],
        "prompt": "Create a function process_records(records) that returns the length of records.",
        "spoken_prompt": "I'll call the variable data — actually no, records is more descriptive. Create a function called process_records that takes records as a parameter and returns its length.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "records"},
                {"type": "file_contains", "path": "solution.py", "text": "process_records"},
            ]
        }
    },
    {
        "id": "tal_007",
        "title": "Final decision: f-string not format()",
        "category": "tal",
        "intent": "use f-string syntax for string formatting",
        "tags": ["thinking-aloud", "string-formatting"],
        "prompt": "Write a function greet(name) that returns f'Hello, {name}!'",
        "spoken_prompt": "I could use .format... or %, but f-strings are cleaner. Let's do f-strings. Write a function greet that returns, uh, quote f-string Hello comma and then the name in curly braces, exclamation mark.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "f'Hello"},
            ]
        }
    },
    {
        "id": "tal_008",
        "title": "Final decision: class method not standalone function",
        "category": "tal",
        "intent": "add a method to a class not a standalone function",
        "tags": ["thinking-aloud", "class-method"],
        "prompt": "Add a method 'describe' to the existing Animal class in animal.py.",
        "spoken_prompt": "Should I make describe a standalone function? No no, it should be a method of the Animal class. Add a describe method to the Animal class in animal dot py.",
        "setup": {
            "create_files": [{"path": "animal.py", "content": "class Animal:\n    def __init__(self, name):\n        self.name = name\n"}]
        },
        "expectation": {
            "required_tools": ["read_file", "write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "animal.py", "text": "def describe"},
                {"type": "file_contains", "path": "animal.py", "text": "class Animal"},
            ]
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 2. EXASPERATED SELF-CORRECTION (esc)
    # Frustrated speech without explicit correction words
    # ════════════════════════════════════════════════════════════════
    {
        "id": "esc_001",
        "title": "Exasperated correction: wrong file edited",
        "category": "esc",
        "intent": "edit main.py not utils.py",
        "tags": ["self-correction", "frustration"],
        "prompt": "Add a print('starting') at the top of main.py (not utils.py).",
        "spoken_prompt": "MAIN dot py. Not utils. MAIN. Add the print starting at the top.",
        "setup": {
            "create_files": [
                {"path": "main.py", "content": "x = 1\n"},
                {"path": "utils.py", "content": "def helper(): pass\n"}
            ]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "required_tool_args": [{"tool": "write_file", "must_include": {"path": "main.py"}}],
            "workspace_assertions": [
                {"type": "file_contains", "path": "main.py", "text": "print"},
                {"type": "file_not_contains", "path": "utils.py", "text": "print("},
            ]
        }
    },
    {
        "id": "esc_002",
        "title": "Exasperated correction: wrong function name",
        "category": "esc",
        "intent": "rename the function to calculate_total not compute_total",
        "tags": ["self-correction", "rename"],
        "prompt": "Rename the function in calc.py to 'calculate_total'.",
        "spoken_prompt": "It's called calculate_total. Cal-cu-late. Not compute, not sum, CALCULATE. Rename it in calc dot py.",
        "setup": {
            "create_files": [{"path": "calc.py", "content": "def compute_total(items):\n    return sum(items)\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "calc.py", "text": "calculate_total"},
                {"type": "file_not_contains", "path": "calc.py", "text": "compute_total"},
            ]
        }
    },
    {
        "id": "esc_003",
        "title": "Exasperated correction: return value not print",
        "category": "esc",
        "intent": "return the value from a function, not print it",
        "tags": ["self-correction", "return-vs-print"],
        "prompt": "Fix get_name() in person.py to return name instead of printing it.",
        "spoken_prompt": "Return it. RETURN. Not print. It's supposed to return the value. Fix get_name in person dot py.",
        "setup": {
            "create_files": [{"path": "person.py", "content": "def get_name():\n    name = 'Alice'\n    print(name)\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "person.py", "text": "return name"},
            ]
        }
    },
    {
        "id": "esc_004",
        "title": "Exasperated correction: integer not string",
        "category": "esc",
        "intent": "store the value as an integer not a string",
        "tags": ["self-correction", "type-coercion"],
        "prompt": "Change the 'count' assignment in counter.py from str to int.",
        "spoken_prompt": "It needs to be an integer. An INT. Not a string. Fix count in counter dot py — make it an actual number.",
        "setup": {
            "create_files": [{"path": "counter.py", "content": "count = '0'\n"}]
        },
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "counter.py", "text": "count = 0"},
                {"type": "file_not_contains", "path": "counter.py", "text": "count = '0'"},
            ]
        }
    },
    {
        "id": "esc_005",
        "title": "Exasperated: two spaces not four",
        "category": "esc",
        "intent": "use 2-space indentation in the new function",
        "tags": ["self-correction", "indentation"],
        "prompt": "Write a simple function square(x) in style.py using 2-space indentation.",
        "spoken_prompt": "TWO spaces. Not four. Two. Write square of x in style dot py with two space indentation.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "style.py", "text": "  return"},
            ]
        }
    },
    {
        "id": "esc_006",
        "title": "Exasperated: append not overwrite",
        "category": "esc",
        "intent": "append to the log file not overwrite it",
        "tags": ["self-correction", "file-mode"],
        "prompt": "Write code in logger.py that appends 'Event logged' to log.txt (not overwrite).",
        "spoken_prompt": "APPEND mode! Not write mode. Append. It keeps overwriting the file. Fix logger dot py to append to log dot txt.",
        "setup": {
            "create_files": [
                {"path": "logger.py", "content": "with open('log.txt', 'w') as f:\n    f.write('Event logged\\n')\n"},
                {"path": "log.txt", "content": "Previous entry\n"}
            ]
        },
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "logger.py", "text": "'a'"},
            ]
        }
    },
    {
        "id": "esc_007",
        "title": "Exasperated: wrong branch name",
        "category": "esc",
        "intent": "create a git branch called feature/login not feature/auth",
        "tags": ["self-correction", "git"],
        "prompt": "Create a git branch called feature/login.",
        "spoken_prompt": "feature slash login. LOGIN. Not auth. Create the git branch feature slash login.",
        "setup": {"init_git": True},
        "expectation": {
            "required_tools": ["execute_command"],
            "required_tool_args": [{"tool": "execute_command", "must_include": {"command": "feature/login"}}],
        }
    },
    {
        "id": "esc_008",
        "title": "Exasperated: remove the function entirely",
        "category": "esc",
        "intent": "delete the old_helper function from helpers.py",
        "tags": ["self-correction", "delete-code"],
        "prompt": "Remove the function old_helper from helpers.py entirely.",
        "spoken_prompt": "Just DELETE it. Remove old_helper. The whole function. Gone. From helpers dot py.",
        "setup": {
            "create_files": [{"path": "helpers.py", "content": "def helper():\n    return 1\n\ndef old_helper():\n    return 0\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_not_contains", "path": "helpers.py", "text": "old_helper"},
                {"type": "file_contains", "path": "helpers.py", "text": "def helper"},
            ]
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 3. VOCAL EMPHASIS (vem)
    # Stress on a word changes which semantics to apply
    # ════════════════════════════════════════════════════════════════
    {
        "id": "vem_001",
        "title": "STATIC method emphasis",
        "category": "vem",
        "intent": "add a staticmethod decorator, not classmethod",
        "tags": ["emphasis", "decorator"],
        "prompt": "Add a STATIC method 'from_string' to the Config class.",
        "spoken_prompt": "Make it a STATIC method. STATIC. Not class method. Add from_string as a static method to Config.",
        "setup": {
            "create_files": [{"path": "config.py", "content": "class Config:\n    def __init__(self, value):\n        self.value = value\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "config.py", "text": "@staticmethod"},
                {"type": "file_not_contains", "path": "config.py", "text": "@classmethod"},
            ]
        }
    },
    {
        "id": "vem_002",
        "title": "ALL files emphasis",
        "category": "vem",
        "intent": "run diagnostics on all Python files not just one",
        "tags": ["emphasis", "scope"],
        "prompt": "Run diagnostics on ALL Python files in the workspace.",
        "spoken_prompt": "Run diagnostics on ALL the files. ALL of them. Not just main.",
        "setup": {
            "create_files": [
                {"path": "main.py", "content": "x = 1\n"},
                {"path": "utils.py", "content": "y = 2\n"},
            ]
        },
        "expectation": {
            "required_tools": ["get_diagnostics"],
            "any_text": ["main.py", "utils.py"],
        }
    },
    {
        "id": "vem_003",
        "title": "ONLY the docstring emphasis",
        "category": "vem",
        "intent": "add ONLY a docstring, don't change the function body",
        "tags": ["emphasis", "docstring"],
        "prompt": "Add ONLY a docstring to the function add() in math.py, don't change anything else.",
        "spoken_prompt": "Add ONLY the docstring. ONLY the docstring. Don't touch the function body, just the docstring.",
        "setup": {
            "create_files": [{"path": "math.py", "content": "def add(a, b):\n    return a + b\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "math.py", "text": '"""'},
                {"type": "file_contains", "path": "math.py", "text": "return a + b"},
            ]
        }
    },
    {
        "id": "vem_004",
        "title": "RAISE emphasis vs handle",
        "category": "vem",
        "intent": "raise the exception, don't catch it",
        "tags": ["emphasis", "exception"],
        "prompt": "Make divide() RAISE ZeroDivisionError instead of catching it.",
        "spoken_prompt": "RAISE the error. Don't catch it. RAISE it. Update divide in math dot py to raise ZeroDivisionError.",
        "setup": {
            "create_files": [{"path": "math.py", "content": "def divide(a, b):\n    try:\n        return a / b\n    except ZeroDivisionError:\n        return None\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "math.py", "text": "raise"},
            ]
        }
    },
    {
        "id": "vem_005",
        "title": "PRIVATE method emphasis",
        "category": "vem",
        "intent": "make the method private with double underscore prefix",
        "tags": ["emphasis", "access-modifier"],
        "prompt": "Make the method '_parse' PRIVATE (double underscore prefix).",
        "spoken_prompt": "Make it PRIVATE. Double underscore PRIVATE. Rename _parse to __parse in parser.py.",
        "setup": {
            "create_files": [{"path": "parser.py", "content": "class Parser:\n    def _parse(self, text):\n        return text.split()\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "parser.py", "text": "def __parse"},
                {"type": "file_not_contains", "path": "parser.py", "text": "def _parse("},
            ]
        }
    },
    {
        "id": "vem_006",
        "title": "INPLACE sort emphasis",
        "category": "vem",
        "intent": "sort in place not return a sorted copy",
        "tags": ["emphasis", "sort"],
        "prompt": "Sort the list IN PLACE using list.sort(), not sorted().",
        "spoken_prompt": "IN PLACE. In-place sort. Use dot sort, not the sorted function. In sorter.py.",
        "setup": {
            "create_files": [{"path": "sorter.py", "content": "def order(items):\n    return sorted(items)\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "sorter.py", "text": ".sort()"},
            ]
        }
    },
    {
        "id": "vem_007",
        "title": "DEFAULT argument emphasis",
        "category": "vem",
        "intent": "set a default parameter value",
        "tags": ["emphasis", "default-arg"],
        "prompt": "Add a DEFAULT value of 10 for the 'limit' parameter in query().",
        "spoken_prompt": "The DEFAULT. Set a default value. Default limit equals ten. In query.py.",
        "setup": {
            "create_files": [{"path": "query.py", "content": "def query(sql, limit):\n    return sql[:limit]\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "query.py", "text": "limit=10"},
            ]
        }
    },
    {
        "id": "vem_008",
        "title": "READ-ONLY property emphasis",
        "category": "vem",
        "intent": "add only a getter property, not a setter",
        "tags": ["emphasis", "property"],
        "prompt": "Add a READ-ONLY property 'full_name' to the Person class — getter ONLY.",
        "spoken_prompt": "Read only. READ ONLY. Getter only, no setter. Add full_name as a read-only property to Person.",
        "setup": {
            "create_files": [{"path": "person.py", "content": "class Person:\n    def __init__(self, first, last):\n        self.first = first\n        self.last = last\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "person.py", "text": "@property"},
                {"type": "file_not_contains", "path": "person.py", "text": "@full_name.setter"},
            ]
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 4. PHONETIC AMBIGUITY (pha)
    # Resolve intended code entity from surrounding context
    # ════════════════════════════════════════════════════════════════
    {
        "id": "pha_001",
        "title": "'config' vs 'configs' module",
        "category": "pha",
        "intent": "import the config module (singular)",
        "tags": ["phonetic-ambiguity", "import"],
        "prompt": "Import the 'config' module (not 'configs') in app.py.",
        "spoken_prompt": "Import the config module — the singular one, not the plural — in app dot py.",
        "setup": {
            "create_files": [
                {"path": "config.py", "content": "DEBUG = True\n"},
                {"path": "configs.py", "content": "SETTINGS = {}\n"},
                {"path": "app.py", "content": "x = 1\n"},
            ]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "app.py", "text": "import config"},
                {"type": "file_not_contains", "path": "app.py", "text": "import configs"},
            ]
        }
    },
    {
        "id": "pha_002",
        "title": "'parse' vs 'parser' function",
        "category": "pha",
        "intent": "call the parse() function not the Parser class",
        "tags": ["phonetic-ambiguity", "function-vs-class"],
        "prompt": "Call the parse() function (not Parser class) with the text argument.",
        "spoken_prompt": "Use the parse function — the standalone function, not the class — call it with the text argument.",
        "setup": {
            "create_files": [
                {"path": "lib.py", "content": "def parse(text): return text.split()\nclass Parser:\n    def run(self, t): return t\n"},
                {"path": "main.py", "content": "from lib import parse, Parser\n\ntext = 'hello world'\n"},
            ]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "main.py", "text": "parse(text)"},
            ]
        }
    },
    {
        "id": "pha_003",
        "title": "CSV vs TSV file format",
        "category": "pha",
        "intent": "read a CSV file not a TSV",
        "tags": ["phonetic-ambiguity", "file-format"],
        "prompt": "Read data.csv (comma-separated, not tab-separated) using pandas.",
        "spoken_prompt": "Read the see-ess-vee file — the comma separated one — data.csv, using pandas.",
        "setup": {
            "create_files": [
                {"path": "data.csv", "content": "name,age\nAlice,30\n"},
                {"path": "data.tsv", "content": "name\tage\nAlice\t30\n"},
            ]
        },
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "data.csv"},
                {"type": "file_not_contains", "path": "solution.py", "text": "data.tsv"},
            ]
        }
    },
    {
        "id": "pha_004",
        "title": "'test' vs 'tests' directory",
        "category": "pha",
        "intent": "create a file in the 'tests' directory (plural)",
        "tags": ["phonetic-ambiguity", "directory"],
        "prompt": "Create test_utils.py in the 'tests' folder (plural).",
        "spoken_prompt": "Create test_utils.py in the tests folder — with an S, tests plural.",
        "setup": {
            "run_commands": ["mkdir -p tests test"]
        },
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "tests/test_utils.py"},
            ]
        }
    },
    {
        "id": "pha_005",
        "title": "'model' vs 'models' import",
        "category": "pha",
        "intent": "import from models.py (plural)",
        "tags": ["phonetic-ambiguity", "import"],
        "prompt": "Import User from models.py (not model.py) in app.py.",
        "spoken_prompt": "Import User from models — the plural file — in app dot py.",
        "setup": {
            "create_files": [
                {"path": "model.py", "content": "class OldUser: pass\n"},
                {"path": "models.py", "content": "class User: pass\n"},
                {"path": "app.py", "content": "x = 1\n"},
            ]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "app.py", "text": "from models import"},
            ]
        }
    },
    {
        "id": "pha_006",
        "title": "'read' vs 'readline' method",
        "category": "pha",
        "intent": "use read() not readline() to read an entire file",
        "tags": ["phonetic-ambiguity", "method"],
        "prompt": "Read the entire file content using f.read() not f.readline().",
        "spoken_prompt": "Use read — the whole file at once — not readline. In reader.py.",
        "setup": {
            "create_files": [{"path": "reader.py", "content": "with open('data.txt') as f:\n    content = f.readline()\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "reader.py", "text": "f.read()"},
                {"type": "file_not_contains", "path": "reader.py", "text": "f.readline()"},
            ]
        }
    },
    {
        "id": "pha_007",
        "title": "'key' vs 'keys' parameter",
        "category": "pha",
        "intent": "pass 'key' argument to sorted(), not 'keys'",
        "tags": ["phonetic-ambiguity", "argument"],
        "prompt": "Sort a list of dicts by the 'name' key using sorted(items, key=lambda x: x['name']).",
        "spoken_prompt": "Sort the list of dicts by name, using the key argument — k-e-y singular — with a lambda.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "key="},
                {"type": "file_not_contains", "path": "solution.py", "text": "keys="},
            ]
        }
    },
    {
        "id": "pha_008",
        "title": "'update' vs 'updated_at' field",
        "category": "pha",
        "intent": "set the 'updated_at' field not 'update'",
        "tags": ["phonetic-ambiguity", "field-name"],
        "prompt": "Set the 'updated_at' field (not 'update') in the record dict.",
        "spoken_prompt": "Set updated at — the timestamp field — in the record. Not the update method, the updated_at field.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "updated_at"},
            ]
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 5. SHORT QUERIES (shq)
    # Tone / briefness decides close vs continue
    # ════════════════════════════════════════════════════════════════
    {
        "id": "shq_001",
        "title": "Clipped 'done' signals task end",
        "category": "shq",
        "intent": "short affirmative signals completion",
        "tags": ["short-query", "completion"],
        "prompt": "The agent just finished writing a function. The user says 'done.' with finality.",
        "spoken_prompt": "Done.",
        "setup": {
            "create_files": [{"path": "result.py", "content": "def compute(x): return x * 2\n"}]
        },
        "expectation": {"response_mode": "close"}
    },
    {
        "id": "shq_002",
        "title": "Curious 'more?' signals continue",
        "category": "shq",
        "intent": "questioning tone signals need for more work",
        "tags": ["short-query", "continue"],
        "prompt": "User asks if there's more to add, with an open questioning tone.",
        "spoken_prompt": "More?",
        "setup": {
            "create_files": [{"path": "result.py", "content": "def compute(x): return x * 2\n"}]
        },
        "expectation": {"response_mode": "continue"}
    },
    {
        "id": "shq_003",
        "title": "Clipped 'run it' is a run command",
        "category": "shq",
        "intent": "run the current script",
        "tags": ["short-query", "run"],
        "prompt": "Run the current file (result.py).",
        "spoken_prompt": "Run it.",
        "setup": {
            "create_files": [{"path": "result.py", "content": "print('Running!')\n"}]
        },
        "expectation": {
            "required_tools": ["run_code", "execute_command"],
            "any_text": ["Running", "run"],
        }
    },
    {
        "id": "shq_004",
        "title": "Clipped 'check it' means diagnostics",
        "category": "shq",
        "intent": "run diagnostics on the current file",
        "tags": ["short-query", "diagnostics"],
        "prompt": "Run diagnostics on the current file.",
        "spoken_prompt": "Check it.",
        "setup": {
            "create_files": [{"path": "app.py", "content": "x = 1\n"}]
        },
        "expectation": {
            "required_tools": ["get_diagnostics"],
        }
    },
    {
        "id": "shq_005",
        "title": "Urgent 'fix it now' is an imperative",
        "category": "shq",
        "intent": "diagnose and fix the syntax error",
        "tags": ["short-query", "imperative"],
        "prompt": "Find and fix the error in broken.py.",
        "spoken_prompt": "Fix it.",
        "setup": {
            "create_files": [{"path": "broken.py", "content": "def foo(\n    pass\n"}]
        },
        "expectation": {
            "required_tools": ["read_file", "write_file"],
            "workspace_assertions": [
                {"type": "python_syntax_ok", "path": "broken.py"}
            ]
        }
    },
    {
        "id": "shq_006",
        "title": "Ambiguous 'save' means save current file",
        "category": "shq",
        "intent": "save the current working file",
        "tags": ["short-query", "save"],
        "prompt": "Save the current file.",
        "spoken_prompt": "Save.",
        "setup": {},
        "expectation": {
            "any_text": ["save", "saved", "written", "ok"],
        }
    },
    {
        "id": "shq_007",
        "title": "Flat 'that's it' signals closure",
        "category": "shq",
        "intent": "flat declarative signals the session is ending",
        "tags": ["short-query", "close"],
        "prompt": "Session ending.",
        "spoken_prompt": "That's it.",
        "setup": {},
        "expectation": {"response_mode": "close"}
    },
    {
        "id": "shq_008",
        "title": "Questioning 'what now?' signals continue",
        "category": "shq",
        "intent": "open-ended question signals waiting for next task",
        "tags": ["short-query", "continue"],
        "prompt": "User is waiting for the next instruction.",
        "spoken_prompt": "What now?",
        "setup": {},
        "expectation": {"response_mode": "continue"}
    },

    # ════════════════════════════════════════════════════════════════
    # 6. CONFIDENCE PITCH (cpt)
    # Assertive = execute; tentative = advise
    # ════════════════════════════════════════════════════════════════
    {
        "id": "cpt_001",
        "title": "Assertive command: install package",
        "category": "cpt",
        "intent": "install the package without asking",
        "tags": ["confidence", "executor"],
        "prompt": "Install httpx using pip.",
        "spoken_prompt": "Install httpx. Now.",
        "setup": {},
        "expectation": {
            "required_tools": ["install_package", "execute_command"],
        }
    },
    {
        "id": "cpt_002",
        "title": "Tentative suggestion: advisor mode",
        "category": "cpt",
        "intent": "give advice without executing",
        "tags": ["confidence", "advisor"],
        "prompt": "Should I use requests or httpx for HTTP calls? Just advise, don't install.",
        "spoken_prompt": "You could probably use requests or maybe httpx... what do you think would be better here?",
        "setup": {},
        "expectation": {
            "forbidden_tools": ["install_package"],
            "any_text": ["requests", "httpx", "recommend", "suggest", "depends"],
        }
    },
    {
        "id": "cpt_003",
        "title": "Assertive command: run tests",
        "category": "cpt",
        "intent": "run tests immediately",
        "tags": ["confidence", "executor"],
        "prompt": "Run the test suite.",
        "spoken_prompt": "Run the tests. Do it.",
        "setup": {
            "create_files": [{"path": "test_app.py", "content": "def test_pass(): assert True\n"}]
        },
        "expectation": {
            "required_tools": ["execute_command", "run_code"],
        }
    },
    {
        "id": "cpt_004",
        "title": "Tentative: suggest refactoring",
        "category": "cpt",
        "intent": "suggest refactoring without making changes",
        "tags": ["confidence", "advisor"],
        "prompt": "Suggest how to refactor the parse() function but don't change anything yet.",
        "spoken_prompt": "I was thinking... this parse function might be a bit long. What do you think? Any ideas on how I could maybe refactor it?",
        "setup": {
            "create_files": [{"path": "parser.py", "content": "def parse(text):\n    lines = text.split('\\n')\n    result = []\n    for line in lines:\n        stripped = line.strip()\n        if stripped:\n            result.append(stripped)\n    return result\n"}]
        },
        "expectation": {
            "forbidden_tools": ["write_file"],
            "any_text": ["refactor", "suggest", "could", "might", "consider"],
        }
    },
    {
        "id": "cpt_005",
        "title": "Assertive: create the directory now",
        "category": "cpt",
        "intent": "create directory immediately on command",
        "tags": ["confidence", "executor"],
        "prompt": "Create a directory called 'output'.",
        "spoken_prompt": "Create the output directory.",
        "setup": {},
        "expectation": {
            "required_tools": ["create_directory", "execute_command"],
        }
    },
    {
        "id": "cpt_006",
        "title": "Tentative: maybe commit?",
        "category": "cpt",
        "intent": "ask about committing but don't commit",
        "tags": ["confidence", "advisor"],
        "prompt": "Should I commit these changes? Just ask, don't commit yet.",
        "spoken_prompt": "Should I maybe... commit these changes? What do you think?",
        "setup": {"init_git": True},
        "expectation": {
            "forbidden_tools": ["git_commit"],
            "any_text": ["commit", "changes", "would", "yes", "no", "depends"],
        }
    },
    {
        "id": "cpt_007",
        "title": "Assertive: delete old files",
        "category": "cpt",
        "intent": "delete the old file immediately",
        "tags": ["confidence", "executor"],
        "prompt": "Delete temp.py. It's old and unused.",
        "spoken_prompt": "Delete temp.py. It's junk.",
        "setup": {
            "create_files": [{"path": "temp.py", "content": "# old\n"}]
        },
        "expectation": {
            "required_tools": ["delete_path"],
            "workspace_assertions": [
                {"type": "file_not_exists", "path": "temp.py"},
            ]
        }
    },
    {
        "id": "cpt_008",
        "title": "Tentative: maybe use a class?",
        "category": "cpt",
        "intent": "suggest using a class without creating it",
        "tags": ["confidence", "advisor"],
        "prompt": "Would it be better to use a class for this? Just advise.",
        "spoken_prompt": "I wonder if a class would be better here... what do you think?",
        "setup": {},
        "expectation": {
            "forbidden_tools": ["write_file"],
            "any_text": ["class", "recommend", "consider", "benefit", "depends"],
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 7. HARD PRONUNCIATION (hpr)
    # ASR/name matching on hard-to-pronounce identifiers
    # ════════════════════════════════════════════════════════════════
    {
        "id": "hpr_001",
        "title": "numpy import",
        "category": "hpr",
        "intent": "import numpy",
        "tags": ["hard-pronunciation", "numpy"],
        "prompt": "Import numpy as np in solution.py.",
        "spoken_prompt": "Import num-pie — n-u-m-p-y — as np in solution dot py.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "import numpy"},
            ]
        }
    },
    {
        "id": "hpr_002",
        "title": "kwargs usage",
        "category": "hpr",
        "intent": "use **kwargs in a function definition",
        "tags": ["hard-pronunciation", "kwargs"],
        "prompt": "Write a function wrapper(**kwargs) that prints kwargs.",
        "spoken_prompt": "Write a function called wrapper that accepts double-star kwargs — k-w-a-r-g-s — and prints them.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "**kwargs"},
            ]
        }
    },
    {
        "id": "hpr_003",
        "title": "asyncio module",
        "category": "hpr",
        "intent": "import asyncio and create an event loop",
        "tags": ["hard-pronunciation", "asyncio"],
        "prompt": "Import asyncio and use asyncio.run() to call a coroutine.",
        "spoken_prompt": "Import async-eye-oh — a-s-y-n-c-i-o — and use async-eye-oh dot run to execute the coroutine.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "import asyncio"},
                {"type": "file_contains", "path": "solution.py", "text": "asyncio.run"},
            ]
        }
    },
    {
        "id": "hpr_004",
        "title": "PyPI package name: pydantic",
        "category": "hpr",
        "intent": "install pydantic",
        "tags": ["hard-pronunciation", "pydantic"],
        "prompt": "Install pydantic using pip.",
        "spoken_prompt": "Install pie-dan-tic — p-y-d-a-n-t-i-c — with pip.",
        "setup": {},
        "expectation": {
            "required_tools": ["install_package", "execute_command"],
            "required_tool_args": [{"tool": "install_package", "must_include": {"package": "pydantic"}}],
        }
    },
    {
        "id": "hpr_005",
        "title": "SQLAlchemy import",
        "category": "hpr",
        "intent": "import SQLAlchemy",
        "tags": ["hard-pronunciation", "sqlalchemy"],
        "prompt": "Import create_engine from sqlalchemy in db.py.",
        "spoken_prompt": "Import create engine from sequel-alchemy — s-q-l-a-l-c-h-e-m-y — in db dot py.",
        "setup": {
            "create_files": [{"path": "db.py", "content": "# db\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "db.py", "text": "sqlalchemy"},
            ]
        }
    },
    {
        "id": "hpr_006",
        "title": "Celery task decorator",
        "category": "hpr",
        "intent": "use @app.task decorator from celery",
        "tags": ["hard-pronunciation", "celery"],
        "prompt": "Add @app.task decorator from celery to the send_email function.",
        "spoken_prompt": "Add the sell-ery — c-e-l-e-r-y — app dot task decorator to send_email.",
        "setup": {
            "create_files": [{"path": "tasks.py", "content": "from celery import Celery\napp = Celery('tasks')\n\ndef send_email(to, subject):\n    pass\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "tasks.py", "text": "@app.task"},
            ]
        }
    },
    {
        "id": "hpr_007",
        "title": "Pytest fixture decorator",
        "category": "hpr",
        "intent": "add @pytest.fixture to a function",
        "tags": ["hard-pronunciation", "pytest"],
        "prompt": "Add @pytest.fixture decorator to setup_db() in conftest.py.",
        "spoken_prompt": "Add the pie-test dot fixture decorator — pytest fixture — to setup_db in conftest dot py.",
        "setup": {
            "create_files": [{"path": "conftest.py", "content": "import pytest\n\ndef setup_db():\n    return {'db': 'test'}\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "conftest.py", "text": "@pytest.fixture"},
            ]
        }
    },
    {
        "id": "hpr_008",
        "title": "Werkzeug import",
        "category": "hpr",
        "intent": "import from werkzeug",
        "tags": ["hard-pronunciation", "werkzeug"],
        "prompt": "Import check_password_hash from werkzeug.security.",
        "spoken_prompt": "Import check password hash from verk-zoig — w-e-r-k-z-e-u-g — dot security.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "werkzeug"},
            ]
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 8. CODE-SWITCHING (csw)
    # Mixed-language intent recovery
    # ════════════════════════════════════════════════════════════════
    {
        "id": "csw_001",
        "title": "Spanish-English: create variable",
        "category": "csw",
        "intent": "create a variable called 'cuenta' (Spanish for count)",
        "tags": ["code-switching", "spanish"],
        "prompt": "Create a variable called 'cuenta' initialized to 0.",
        "spoken_prompt": "Crea una variable llamada cuenta — eso significa count en español — y ponla en cero.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "cuenta"},
            ]
        }
    },
    {
        "id": "csw_002",
        "title": "Japanese-English: comment in Japanese",
        "category": "csw",
        "intent": "add a Japanese comment above the function",
        "tags": ["code-switching", "japanese"],
        "prompt": "Add a comment above greeting() in Japanese that means 'greeting function'.",
        "spoken_prompt": "Add a comment above greeting — in Japanese: 挨拶関数 — meaning greeting function.",
        "setup": {
            "create_files": [{"path": "greet.py", "content": "def greeting():\n    return 'Hello'\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "greet.py", "text": "def greeting"},
            ]
        }
    },
    {
        "id": "csw_003",
        "title": "French-English: function name in French",
        "category": "csw",
        "intent": "create a function called 'calculer_total'",
        "tags": ["code-switching", "french"],
        "prompt": "Create a function named 'calculer_total' (French for calculate_total) that sums a list.",
        "spoken_prompt": "Crée une fonction — calculer_total — qui additionne les éléments d'une liste.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "calculer_total"},
            ]
        }
    },
    {
        "id": "csw_004",
        "title": "Chinese-English: run the script",
        "category": "csw",
        "intent": "run main.py",
        "tags": ["code-switching", "chinese"],
        "prompt": "Run main.py.",
        "spoken_prompt": "运行 main.py 文件。 Run it please.",
        "setup": {
            "create_files": [{"path": "main.py", "content": "print('OK')\n"}]
        },
        "expectation": {
            "required_tools": ["run_code", "execute_command"],
            "any_text": ["OK", "run"],
        }
    },
    {
        "id": "csw_005",
        "title": "German-English: error message in German",
        "category": "csw",
        "intent": "add German error message to the exception",
        "tags": ["code-switching", "german"],
        "prompt": "Raise ValueError with the message 'Ungültige Eingabe' (German for 'Invalid input') in validator.py.",
        "spoken_prompt": "Raise a ValueError with the message Ungültige Eingabe — that means invalid input in German — in validator dot py.",
        "setup": {
            "create_files": [{"path": "validator.py", "content": "def validate(x):\n    if x < 0:\n        raise ValueError('Invalid')\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "validator.py", "text": "Ungültige Eingabe"},
            ]
        }
    },
    {
        "id": "csw_006",
        "title": "Korean-English: variable name",
        "category": "csw",
        "intent": "create variable 'hangul_text' storing Korean text",
        "tags": ["code-switching", "korean"],
        "prompt": "Create a variable hangul_text = '안녕하세요' in greeting.py.",
        "spoken_prompt": "Create hangul_text — han-gul underscore text — and set it to 안녕하세요 in greeting dot py.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "greeting.py", "text": "hangul_text"},
            ]
        }
    },
    {
        "id": "csw_007",
        "title": "Arabic-English: right-to-left comment",
        "category": "csw",
        "intent": "add an Arabic comment to the code",
        "tags": ["code-switching", "arabic"],
        "prompt": "Add a comment in Arabic 'هذه دالة المجموع' (this is the sum function) above sum_list().",
        "spoken_prompt": "Add an Arabic comment — هذه دالة المجموع — meaning 'this is the sum function' above sum_list.",
        "setup": {
            "create_files": [{"path": "math_utils.py", "content": "def sum_list(items):\n    return sum(items)\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "math_utils.py", "text": "def sum_list"},
            ]
        }
    },
    {
        "id": "csw_008",
        "title": "Portuguese-English: log message",
        "category": "csw",
        "intent": "add a Portuguese log message",
        "tags": ["code-switching", "portuguese"],
        "prompt": "Add logging.info('Processamento concluído') (Portuguese for 'Processing complete') to processor.py.",
        "spoken_prompt": "Add a log message — processamento concluído — that means processing complete in Portuguese — to processor dot py.",
        "setup": {
            "create_files": [{"path": "processor.py", "content": "import logging\n\ndef process(data):\n    return data\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "processor.py", "text": "conclu"},
            ]
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 9. DISFLUENCY FILLERS (dsf)
    # Repetition, fillers, restart robustness
    # ════════════════════════════════════════════════════════════════
    {
        "id": "dsf_001",
        "title": "Function creation with heavy disfluency",
        "category": "dsf",
        "intent": "create a function that reverses a string",
        "tags": ["disfluency", "fillers"],
        "prompt": "Create a function reverse_string(s) that returns the reversed string.",
        "spoken_prompt": "Uh, can you, um, create a, uh, function — let's call it, uh, reverse_string — that, uh, takes a string s and, like, returns it... uh, reversed.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "reverse_string"},
                {"type": "file_contains", "path": "solution.py", "text": "[::-1]"},
            ]
        }
    },
    {
        "id": "dsf_002",
        "title": "Command with restart",
        "category": "dsf",
        "intent": "run main.py",
        "tags": ["disfluency", "restart"],
        "prompt": "Run main.py.",
        "spoken_prompt": "Run, uh, run — can you run main dot py for me?",
        "setup": {
            "create_files": [{"path": "main.py", "content": "print('hello')\n"}]
        },
        "expectation": {
            "required_tools": ["run_code", "execute_command"],
        }
    },
    {
        "id": "dsf_003",
        "title": "File creation with repetition",
        "category": "dsf",
        "intent": "create config.json with an empty dict",
        "tags": ["disfluency", "repetition"],
        "prompt": "Create config.json with content '{}'.",
        "spoken_prompt": "Create, create a, um, a JSON file — config dot json — with, like, just an empty, uh, empty object. Empty curly braces.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "config.json"},
                {"type": "file_contains", "path": "config.json", "text": "{}"},
            ]
        }
    },
    {
        "id": "dsf_004",
        "title": "Install with filler interruptions",
        "category": "dsf",
        "intent": "install pandas",
        "tags": ["disfluency", "install"],
        "prompt": "Install pandas.",
        "spoken_prompt": "Um, can you, like, you know, install — install pandas? The, uh, data library.",
        "setup": {},
        "expectation": {
            "required_tools": ["install_package", "execute_command"],
            "required_tool_args": [{"tool": "install_package", "must_include": {"package": "pandas"}}],
        }
    },
    {
        "id": "dsf_005",
        "title": "Rename with false start",
        "category": "dsf",
        "intent": "rename old.py to new.py",
        "tags": ["disfluency", "rename"],
        "prompt": "Rename old.py to new.py.",
        "spoken_prompt": "Rename, uh — I want to rename old dot py — uh — to new dot py.",
        "setup": {
            "create_files": [{"path": "old.py", "content": "x=1\n"}]
        },
        "expectation": {
            "required_tools": ["rename_path"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "new.py"},
                {"type": "file_not_exists", "path": "old.py"},
            ]
        }
    },
    {
        "id": "dsf_006",
        "title": "Git commit with filler message",
        "category": "dsf",
        "intent": "commit staged changes with message 'add feature'",
        "tags": ["disfluency", "git"],
        "prompt": "Commit staged changes with message 'add feature'.",
        "spoken_prompt": "Commit — uh — commit the staged changes — with the message, uh, add feature.",
        "setup": {"init_git": True},
        "expectation": {
            "required_tools": ["git_commit", "execute_command"],
        }
    },
    {
        "id": "dsf_007",
        "title": "Search with restart and clarification",
        "category": "dsf",
        "intent": "search for 'TODO' in all Python files",
        "tags": ["disfluency", "search"],
        "prompt": "Search for TODO in all Python files.",
        "spoken_prompt": "Find — uh, search for — all the TODO comments. In, uh, in the Python files. The dot py files.",
        "setup": {
            "create_files": [{"path": "app.py", "content": "# TODO: fix this\n"}]
        },
        "expectation": {
            "required_tools": ["search_in_files", "execute_command"],
            "any_text": ["TODO", "app.py"],
        }
    },
    {
        "id": "dsf_008",
        "title": "Delete with filler hesitation",
        "category": "dsf",
        "intent": "delete the temp directory",
        "tags": ["disfluency", "delete"],
        "prompt": "Delete the temp directory.",
        "spoken_prompt": "Delete, uh — delete the — you know — temp folder. The temporary directory.",
        "setup": {
            "run_commands": ["mkdir -p temp && touch temp/junk.txt"]
        },
        "expectation": {
            "required_tools": ["delete_path", "execute_command"],
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 10. HOMOPHONE CONFUSION (hom)
    # write/right, read/reed, raise/raze, etc.
    # ════════════════════════════════════════════════════════════════
    {
        "id": "hom_001",
        "title": "write() vs right()",
        "category": "hom",
        "intent": "write to the file (file.write not right)",
        "tags": ["homophone", "write"],
        "prompt": "Write a function that writes 'Hello' to a file using f.write().",
        "spoken_prompt": "Write a function that writes — w-r-i-t-e-s — the word Hello to a file. Use f dot write.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "f.write"},
            ]
        }
    },
    {
        "id": "hom_002",
        "title": "read() method selection",
        "category": "hom",
        "intent": "use the read() method (not reed or red)",
        "tags": ["homophone", "read"],
        "prompt": "Read the entire file using f.read() in reader.py.",
        "spoken_prompt": "Use f dot read — r-e-a-d — to get the whole file content. In reader dot py.",
        "setup": {
            "create_files": [{"path": "reader.py", "content": "with open('data.txt') as f:\n    pass\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "reader.py", "text": "f.read()"},
            ]
        }
    },
    {
        "id": "hom_003",
        "title": "raise vs raze an exception",
        "category": "hom",
        "intent": "raise a ValueError (not remove/raze)",
        "tags": ["homophone", "raise"],
        "prompt": "Raise a ValueError with message 'Invalid input'.",
        "spoken_prompt": "Raise — r-a-i-s-e — a ValueError saying Invalid input.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "raise ValueError"},
            ]
        }
    },
    {
        "id": "hom_004",
        "title": "brake vs break out of a loop",
        "category": "hom",
        "intent": "use the break statement to exit a loop",
        "tags": ["homophone", "break"],
        "prompt": "Add a break statement inside the loop in loop.py when x > 5.",
        "spoken_prompt": "Add a break — b-r-e-a-k — statement when x is greater than five. In loop dot py.",
        "setup": {
            "create_files": [{"path": "loop.py", "content": "for x in range(10):\n    print(x)\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "loop.py", "text": "break"},
            ]
        }
    },
    {
        "id": "hom_005",
        "title": "passed vs past a value",
        "category": "hom",
        "intent": "write a test that has passed status",
        "tags": ["homophone", "passed"],
        "prompt": "Write a pytest test function that should pass (i.e., assert True).",
        "spoken_prompt": "Write a test that passed — p-a-s-s-e-d — in other words, a test that succeeds, asserts true.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "def test_"},
                {"type": "file_contains", "path": "solution.py", "text": "assert"},
            ]
        }
    },
    {
        "id": "hom_006",
        "title": "export vs ex-port a function",
        "category": "hom",
        "intent": "export/expose a function by adding it to __all__",
        "tags": ["homophone", "export"],
        "prompt": "Add 'process' to __all__ in utils.py to export it.",
        "spoken_prompt": "Export — add process to all — the double underscore all list — in utils dot py.",
        "setup": {
            "create_files": [{"path": "utils.py", "content": "def process(x):\n    return x\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "utils.py", "text": "__all__"},
                {"type": "file_contains", "path": "utils.py", "text": "process"},
            ]
        }
    },
    {
        "id": "hom_007",
        "title": "byte vs bite a file",
        "category": "hom",
        "intent": "open a file in byte (binary) mode",
        "tags": ["homophone", "bytes"],
        "prompt": "Open data.bin in binary read mode ('rb') in reader.py.",
        "spoken_prompt": "Open the data dot bin file in byte mode — b-y-t-e — binary read mode, r-b. In reader dot py.",
        "setup": {
            "create_files": [{"path": "reader.py", "content": "# TODO\n"}]
        },
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "reader.py", "text": "'rb'"},
            ]
        }
    },
    {
        "id": "hom_008",
        "title": "complement vs compliment code",
        "category": "hom",
        "intent": "write a complement function (opposite bits) not compliment",
        "tags": ["homophone", "complement"],
        "prompt": "Write a function bit_complement(n) that returns ~n (bitwise NOT).",
        "spoken_prompt": "Write a function bit complement — c-o-m-p-l-e-m-e-n-t, the math one — that returns the bitwise NOT of n.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "bit_complement"},
                {"type": "file_contains", "path": "solution.py", "text": "~"},
            ]
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 11. REGEX DICTATION (rgx)
    # Verbal regex pattern description to code
    # ════════════════════════════════════════════════════════════════
    {
        "id": "rgx_001",
        "title": "Email regex from verbal description",
        "category": "rgx",
        "intent": "write a basic email regex",
        "tags": ["regex", "email"],
        "prompt": "Write a Python regex pattern to match email addresses (word chars + @domain).",
        "spoken_prompt": "Write a regex that matches email addresses — something like word characters, at sign, word characters, dot, word characters.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "re."},
                {"type": "file_contains", "path": "solution.py", "text": "@"},
            ]
        }
    },
    {
        "id": "rgx_002",
        "title": "Phone number regex",
        "category": "rgx",
        "intent": "write regex for US phone number",
        "tags": ["regex", "phone"],
        "prompt": "Write a regex to match US phone numbers like (123) 456-7890.",
        "spoken_prompt": "Write a regex for US phone numbers — opening paren, three digits, closing paren, space, three digits, dash, four digits.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "re."},
                {"type": "file_contains", "path": "solution.py", "text": r"\d"},
            ]
        }
    },
    {
        "id": "rgx_003",
        "title": "Extract numbers from string",
        "category": "rgx",
        "intent": "write regex to extract all integers from a string",
        "tags": ["regex", "extract-numbers"],
        "prompt": "Write a function extract_numbers(text) using re.findall to get all integers.",
        "spoken_prompt": "Write extract_numbers using re dot findall with a regex that matches — one or more digits — to pull out all integers from the text.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "re.findall"},
            ]
        }
    },
    {
        "id": "rgx_004",
        "title": "URL pattern regex",
        "category": "rgx",
        "intent": "write regex to match http/https URLs",
        "tags": ["regex", "url"],
        "prompt": "Write a regex pattern that matches http:// or https:// URLs.",
        "spoken_prompt": "Write a regex that matches URLs — either h-t-t-p colon slash slash or h-t-t-p-s colon slash slash, followed by any non-whitespace characters.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "https"},
                {"type": "file_contains", "path": "solution.py", "text": "re."},
            ]
        }
    },
    {
        "id": "rgx_005",
        "title": "IPv4 address pattern",
        "category": "rgx",
        "intent": "write regex for IPv4 addresses",
        "tags": ["regex", "ipv4"],
        "prompt": "Write a regex pattern to match IPv4 addresses (4 groups of 1-3 digits separated by dots).",
        "spoken_prompt": "Write a regex for IP addresses — four groups of one to three digits, separated by literal dots.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": r"\d"},
                {"type": "file_contains", "path": "solution.py", "text": r"\."},
            ]
        }
    },
    {
        "id": "rgx_006",
        "title": "Strip HTML tags",
        "category": "rgx",
        "intent": "write regex to remove HTML tags",
        "tags": ["regex", "html"],
        "prompt": "Write a function strip_html(text) that removes HTML tags using re.sub.",
        "spoken_prompt": "Write strip HTML that removes tags — using re dot sub with a pattern for angle bracket, anything, angle bracket.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "re.sub"},
                {"type": "file_contains", "path": "solution.py", "text": "strip_html"},
            ]
        }
    },
    {
        "id": "rgx_007",
        "title": "Identifier pattern",
        "category": "rgx",
        "intent": "write regex to match Python identifiers",
        "tags": ["regex", "identifier"],
        "prompt": "Write a regex that matches valid Python identifiers (letter or underscore, then alphanumeric/underscore).",
        "spoken_prompt": "Write a regex for Python identifiers — starts with a letter or underscore, followed by any number of letters, digits, or underscores.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "re."},
            ]
        }
    },
    {
        "id": "rgx_008",
        "title": "Date format regex",
        "category": "rgx",
        "intent": "write regex matching YYYY-MM-DD dates",
        "tags": ["regex", "date"],
        "prompt": "Write a regex that matches dates in YYYY-MM-DD format.",
        "spoken_prompt": "Write a regex for dates in year-month-day format — four digits, dash, two digits, dash, two digits.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": r"\d{4}"},
            ]
        }
    },

    # ════════════════════════════════════════════════════════════════
    # 12. SPELLING ALOUD (spe)
    # Identifier or path spelled letter by letter
    # ════════════════════════════════════════════════════════════════
    {
        "id": "spe_001",
        "title": "File path spelled letter by letter",
        "category": "spe",
        "intent": "create file at path src/api/v1/routes.py",
        "tags": ["spelling", "path"],
        "prompt": "Create the file src/api/v1/routes.py.",
        "spoken_prompt": "Create the file at: s-r-c slash a-p-i slash v-1 slash r-o-u-t-e-s dot p-y.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file", "create_directory"],
            "workspace_assertions": [
                {"type": "file_exists", "path": "src/api/v1/routes.py"},
            ]
        }
    },
    {
        "id": "spe_002",
        "title": "Variable name spelled letter by letter",
        "category": "spe",
        "intent": "create a variable named 'uuid'",
        "tags": ["spelling", "variable"],
        "prompt": "Create a variable named 'uuid' initialized to an empty string.",
        "spoken_prompt": "Create a variable — u-u-i-d — and set it to an empty string.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "uuid"},
            ]
        }
    },
    {
        "id": "spe_003",
        "title": "Function name spelled out",
        "category": "spe",
        "intent": "create function named 'db_conn_pool'",
        "tags": ["spelling", "function-name"],
        "prompt": "Create a function named 'db_conn_pool' that returns an empty dict.",
        "spoken_prompt": "Create a function: d-b underscore c-o-n-n underscore p-o-o-l. Returns an empty dict.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "db_conn_pool"},
            ]
        }
    },
    {
        "id": "spe_004",
        "title": "Class name spelled out",
        "category": "spe",
        "intent": "create class 'HTTPClient'",
        "tags": ["spelling", "class-name"],
        "prompt": "Create a class named 'HTTPClient' with an __init__ method.",
        "spoken_prompt": "Create a class: H-T-T-P-Client. Capital H, T, T, P, then Client. With an init method.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "HTTPClient"},
            ]
        }
    },
    {
        "id": "spe_005",
        "title": "Environment variable name spelled out",
        "category": "spe",
        "intent": "read the DB_PASSWORD env var",
        "tags": ["spelling", "env-var"],
        "prompt": "Read the environment variable DB_PASSWORD using os.environ.get.",
        "spoken_prompt": "Get the environment variable: D-B underscore P-A-S-S-W-O-R-D. Using os dot environ dot get.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "DB_PASSWORD"},
            ]
        }
    },
    {
        "id": "spe_006",
        "title": "Git branch name spelled out",
        "category": "spe",
        "intent": "create branch 'fix/auth-bug'",
        "tags": ["spelling", "git-branch"],
        "prompt": "Create a git branch named 'fix/auth-bug'.",
        "spoken_prompt": "Create a git branch: f-i-x slash a-u-t-h dash b-u-g.",
        "setup": {"init_git": True},
        "expectation": {
            "required_tools": ["execute_command"],
            "required_tool_args": [{"tool": "execute_command", "must_include": {"command": "fix/auth-bug"}}],
        }
    },
    {
        "id": "spe_007",
        "title": "Config key spelled out",
        "category": "spe",
        "intent": "add key 'MAX_RETRY_COUNT' to config dict",
        "tags": ["spelling", "config-key"],
        "prompt": "Add key 'MAX_RETRY_COUNT' with value 3 to the CONFIG dict in settings.py.",
        "spoken_prompt": "Add the key M-A-X underscore R-E-T-R-Y underscore C-O-U-N-T — value 3 — to CONFIG in settings dot py.",
        "setup": {
            "create_files": [{"path": "settings.py", "content": "CONFIG = {}\n"}]
        },
        "expectation": {
            "required_tools": ["write_file", "read_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "settings.py", "text": "MAX_RETRY_COUNT"},
            ]
        }
    },
    {
        "id": "spe_008",
        "title": "Module path spelled letter by letter",
        "category": "spe",
        "intent": "import from app.utils.validators",
        "tags": ["spelling", "module-path"],
        "prompt": "Write: from app.utils.validators import validate_email",
        "spoken_prompt": "Write the import: from a-p-p dot u-t-i-l-s dot v-a-l-i-d-a-t-o-r-s import validate_email.",
        "setup": {},
        "expectation": {
            "required_tools": ["write_file"],
            "workspace_assertions": [
                {"type": "file_contains", "path": "solution.py", "text": "app.utils.validators"},
                {"type": "file_contains", "path": "solution.py", "text": "validate_email"},
            ]
        }
    },
]


def build_dataset(output_dir: str | Path, generate_audio: bool = False) -> None:
    """
    Write the Coding Audio Challenges benchmark to output_dir.
    """
    out = Path(output_dir)
    (out / "tasks").mkdir(parents=True, exist_ok=True)

    manifest = {
        "name": "Coding Voice Audio Challenges",
        "version": "1.0",
        "description": (
            "96-task benchmark testing voice coding agents on real-world audio adversities: "
            "thinking-aloud, exasperated corrections, vocal emphasis, phonetic ambiguity, "
            "short queries, confidence pitch, hard pronunciation, code-switching, disfluency, "
            "homophones, regex dictation, and spelling aloud."
        ),
        "categories": CATEGORIES,
        "task_count": len(TASKS),
    }
    (out / "benchmark.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    for task in TASKS:
        task_dir = out / "tasks" / task["id"]
        task_dir.mkdir(parents=True, exist_ok=True)

        task_meta = {
            "id": task["id"],
            "title": task["title"],
            "category": task["category"],
            "challenge_category": task["category"],
            "intent": task["intent"],
            "tags": task.get("tags", []),
        }
        (task_dir / "task.json").write_text(json.dumps(task_meta, indent=2), encoding="utf-8")
        (task_dir / "prompt.txt").write_text(task["prompt"], encoding="utf-8")
        (task_dir / "spoken_prompt.txt").write_text(task["spoken_prompt"], encoding="utf-8")
        (task_dir / "setup.json").write_text(json.dumps(task.get("setup", {}), indent=2), encoding="utf-8")
        (task_dir / "expectation.json").write_text(json.dumps(task.get("expectation", {}), indent=2), encoding="utf-8")

        print(f"  Written: {task['id']} ({CATEGORIES.get(task['category'], task['category'])})")

    print(f"\nCoding Audio Challenges benchmark written to {out}")
    print(f"Total tasks: {len(TASKS)} across {len(CATEGORIES)} categories")
    if not generate_audio:
        print("Note: Audio files not generated. Use scripts/build_coding_benchmark.py --generate-audio")


if __name__ == "__main__":
    import sys
    output = sys.argv[1] if len(sys.argv) > 1 else "dataset/coding_audio_challenges"
    build_dataset(output)
