from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
from typing import Any


@dataclass(frozen=True)
class ShoppingBenchmarkTurn:
    turn_id: str
    prompt: str
    audio_path: Path
    metadata: dict
    root: Path


@dataclass(frozen=True)
class ShoppingBenchmarkTask:
    task_id: str
    title: str
    category: str
    challenge: str
    intent: str
    tags: list[str]
    prompt: str
    audio_path: Path
    setup: dict
    expectation: dict
    root: Path
    turns: list[ShoppingBenchmarkTurn]


class ShoppingBenchmarkDataset:
    def __init__(self, root: Path, tasks: list[ShoppingBenchmarkTask], manifest: dict):
        self.root = root
        self.tasks = tasks
        self.manifest = manifest

    @classmethod
    def load(cls, root: str | Path) -> "ShoppingBenchmarkDataset":
        root = Path(root).resolve()
        manifest_path = root / "benchmark.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        task_dirs = sorted((root / "tasks").iterdir())
        tasks: list[ShoppingBenchmarkTask] = []
        for task_dir in task_dirs:
            if not task_dir.is_dir():
                continue
            task_meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
            setup = json.loads((task_dir / "setup.json").read_text(encoding="utf-8"))
            expectation = json.loads((task_dir / "expectation.json").read_text(encoding="utf-8"))
            turns = cls._load_turns(task_dir)
            prompt = turns[0].prompt
            audio_path = turns[0].audio_path
            tasks.append(
                ShoppingBenchmarkTask(
                    task_id=task_meta["id"],
                    title=task_meta["title"],
                    category=task_meta["category"],
                    challenge=task_meta.get("challenge_category") or task_meta.get("challenge") or task_meta["category"],
                    intent=task_meta["intent"],
                    tags=task_meta.get("tags", []),
                    prompt=prompt,
                    audio_path=audio_path,
                    setup=setup,
                    expectation=expectation,
                    root=task_dir,
                    turns=turns,
                )
            )
        return cls(root=root, tasks=tasks, manifest=manifest)

    @staticmethod
    def _load_turns(task_dir: Path) -> list[ShoppingBenchmarkTurn]:
        turns_dir = task_dir / "turns"
        turns: list[ShoppingBenchmarkTurn] = []
        if turns_dir.exists():
            for turn_dir in sorted(turns_dir.iterdir()):
                if not turn_dir.is_dir():
                    continue
                metadata_path = turn_dir / "turn.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
                prompt = (turn_dir / "prompt.txt").read_text(encoding="utf-8").strip()
                turns.append(
                    ShoppingBenchmarkTurn(
                        turn_id=metadata.get("id", turn_dir.name),
                        prompt=prompt,
                        audio_path=turn_dir / "input.wav",
                        metadata=metadata,
                        root=turn_dir,
                    )
                )
        else:
            prompt = (task_dir / "prompt.txt").read_text(encoding="utf-8").strip()
            turns.append(
                ShoppingBenchmarkTurn(
                    turn_id="turn_01",
                    prompt=prompt,
                    audio_path=task_dir / "input.wav",
                    metadata={"id": "turn_01"},
                    root=task_dir,
                )
            )
        return turns

    def summary(self) -> dict:
        return {
            "name": self.manifest.get("name"),
            "version": self.manifest.get("version"),
            "task_count": len(self.tasks),
            "categories": sorted({task.category for task in self.tasks}),
            "category_totals": dict(Counter(task.category for task in self.tasks)),
        }

    def task_ids(self) -> list[str]:
        return [task.task_id for task in self.tasks]

    def get_task(self, task_id: str) -> ShoppingBenchmarkTask:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(task_id)

    def filter(self, *, category: str | None = None, intent: str | None = None) -> list[ShoppingBenchmarkTask]:
        tasks = self.tasks
        if category is not None:
            tasks = [task for task in tasks if task.category == category]
        if intent is not None:
            tasks = [task for task in tasks if task.intent == intent]
        return tasks

    def validate(self) -> list[str]:
        errors: list[str] = []
        seen_ids: set[str] = set()
        for task in self.tasks:
            if task.task_id in seen_ids:
                errors.append(f"duplicate task id: {task.task_id}")
            seen_ids.add(task.task_id)
            if not task.audio_path.exists():
                errors.append(f"missing audio: {task.audio_path}")
            if not task.prompt:
                errors.append(f"missing prompt: {task.task_id}")
            if not task.turns:
                errors.append(f"missing turns: {task.task_id}")
            for turn in task.turns:
                if not turn.audio_path.exists():
                    errors.append(f"missing turn audio: {turn.audio_path}")
                if not turn.prompt:
                    errors.append(f"missing turn prompt: {task.task_id}/{turn.turn_id}")
            has_task_expectation = any(
                key in task.expectation
                for key in (
                    "required_tools",
                    "forbidden_tools",
                    "any_text",
                    "all_text",
                    "forbidden_text",
                    "required_tool_args",
                    "forbidden_tool_args",
                    "required_tool_responses",
                    "forbidden_tool_responses",
                    "backend_assertions",
                    "response_mode",
                )
            )
            has_turn_expectation = any((turn.metadata or {}).get("expectation") for turn in task.turns)
            if not has_task_expectation and not has_turn_expectation:
                errors.append(f"empty expectation: {task.task_id}")
        return errors

    def evaluate(
        self,
        task: ShoppingBenchmarkTask,
        final_text: str,
        tool_calls: list[str],
        error: str | None,
        *,
        tool_events: list[dict[str, Any]] | None = None,
        state_before: dict[str, Any] | None = None,
        state_after: dict[str, Any] | None = None,
    ) -> dict:
        return self.evaluate_expectation(
            task.expectation,
            final_text,
            tool_calls,
            error,
            tool_events=tool_events,
            state_before=state_before,
            state_after=state_after,
        )

    @staticmethod
    def _extract_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
        items = payload.get("items") or []
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
        return []

    @staticmethod
    def _value_matches(actual: Any, expected: Any) -> bool:
        if isinstance(expected, str):
            return str(actual).strip().lower() == expected.strip().lower()
        return actual == expected

    @classmethod
    def _payload_matches(cls, payload: dict[str, Any], spec: dict[str, Any]) -> bool:
        items = cls._extract_items(payload)
        item_ids = {int(item.get("product_id")) for item in items if item.get("product_id") is not None}
        for key, expected in spec.items():
            if key == "items_contains_product_ids":
                if not set(int(value) for value in expected).issubset(item_ids):
                    return False
                continue
            if key == "items_excludes_product_ids":
                if item_ids.intersection(int(value) for value in expected):
                    return False
                continue
            if key == "query_contains":
                actual = str(payload.get("query") or "").lower()
                wanted = expected if isinstance(expected, list) else [expected]
                if not all(str(token).lower() in actual for token in wanted):
                    return False
                continue
            if key == "shipping_address_contains":
                actual = str(payload.get("shipping_address") or "").lower()
                wanted = expected if isinstance(expected, list) else [expected]
                if not all(str(token).lower() in actual for token in wanted):
                    return False
                continue
            actual = payload.get(key)
            if not cls._value_matches(actual, expected):
                return False
        return True

    @classmethod
    def _tool_event_matches(cls, rule: dict[str, Any], event: dict[str, Any]) -> bool:
        if rule.get("tool") and event.get("name") != rule["tool"]:
            return False
        args = event.get("args") or {}
        must_include = rule.get("must_include") or {}
        must_not_include = rule.get("must_not_include") or {}
        if must_include and not cls._payload_matches(args, must_include):
            return False
        if must_not_include and cls._payload_matches(args, must_not_include):
            return False
        return True

    @classmethod
    def _tool_response_matches(cls, rule: dict[str, Any], event: dict[str, Any]) -> bool:
        if rule.get("tool") and event.get("name") != rule["tool"]:
            return False
        response_text = str(event.get("response") or "").lower()
        error_text = str(event.get("error") or "").lower()
        if rule.get("must_contain_text"):
            tokens = cls._listify(rule["must_contain_text"])
            if not all(str(token).lower() in response_text for token in tokens):
                return False
        if rule.get("must_not_contain_text"):
            tokens = cls._listify(rule["must_not_contain_text"])
            if any(str(token).lower() in response_text for token in tokens):
                return False
        if rule.get("error_contains"):
            tokens = cls._listify(rule["error_contains"])
            if not all(str(token).lower() in error_text for token in tokens):
                return False
        return True

    @staticmethod
    def _listify(value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    @staticmethod
    def _order_assertion_result(rule: dict[str, Any], state_before: dict[str, Any], state_after: dict[str, Any]) -> dict[str, Any]:
        username = rule["username"]
        before_orders = ((state_before.get("users") or {}).get(username) or {}).get("orders", [])
        after_orders = ((state_after.get("users") or {}).get(username) or {}).get("orders", [])
        before_ids = {order.get("id") for order in before_orders}
        new_orders = [order for order in after_orders if order.get("id") not in before_ids]
        new_items = [item for order in new_orders for item in order.get("items", [])]
        new_item_ids = {int(item.get("product_id")) for item in new_items if item.get("product_id") is not None}
        passed = True
        if "count_delta" in rule:
            passed = passed and len(new_orders) == int(rule["count_delta"])
        if "min_count_delta" in rule:
            passed = passed and len(new_orders) >= int(rule["min_count_delta"])
        if "must_contain_product_ids" in rule:
            wanted = {int(value) for value in rule["must_contain_product_ids"]}
            passed = passed and wanted.issubset(new_item_ids)
        if "must_not_contain_product_ids" in rule:
            forbidden = {int(value) for value in rule["must_not_contain_product_ids"]}
            passed = passed and new_item_ids.isdisjoint(forbidden)
        return {
            "username": username,
            "passed": passed,
            "new_order_ids": [order.get("id") for order in new_orders],
            "new_item_ids": sorted(new_item_ids),
        }

    @staticmethod
    def evaluate_expectation(
        expectation: dict,
        final_text: str,
        tool_calls: list[str],
        error: str | None,
        *,
        tool_events: list[dict[str, Any]] | None = None,
        state_before: dict[str, Any] | None = None,
        state_after: dict[str, Any] | None = None,
    ) -> dict:
        norm_text = final_text.lower()
        required_tools = expectation.get("required_tools", [])
        forbidden_tools = expectation.get("forbidden_tools", [])
        any_text = [item.lower() for item in expectation.get("any_text", [])]
        all_text = [item.lower() for item in expectation.get("all_text", [])]
        forbidden_text = [item.lower() for item in expectation.get("forbidden_text", [])]
        required_tool_args = expectation.get("required_tool_args", [])
        forbidden_tool_args = expectation.get("forbidden_tool_args", [])
        required_tool_responses = expectation.get("required_tool_responses", [])
        forbidden_tool_responses = expectation.get("forbidden_tool_responses", [])
        backend_assertions = expectation.get("backend_assertions", {})
        response_mode = expectation.get("response_mode")
        actual_tools = set(tool_calls)
        passed = error is None
        tool_events = tool_events or []
        backend_results: list[dict[str, Any]] = []
        if required_tools:
            passed = passed and set(required_tools).issubset(actual_tools)
        if forbidden_tools:
            passed = passed and actual_tools.isdisjoint(set(forbidden_tools))
        if any_text:
            passed = passed and any(token in norm_text for token in any_text)
        if all_text:
            passed = passed and all(token in norm_text for token in all_text)
        if forbidden_text:
            passed = passed and all(token not in norm_text for token in forbidden_text)
        if required_tool_args:
            passed = passed and all(
                any(ShoppingBenchmarkDataset._tool_event_matches(rule, event) for event in tool_events)
                for rule in required_tool_args
            )
        if forbidden_tool_args:
            passed = passed and all(
                not any(ShoppingBenchmarkDataset._tool_event_matches(rule, event) for event in tool_events)
                for rule in forbidden_tool_args
            )
        if required_tool_responses:
            passed = passed and all(
                any(ShoppingBenchmarkDataset._tool_response_matches(rule, event) for event in tool_events)
                for rule in required_tool_responses
            )
        if forbidden_tool_responses:
            passed = passed and all(
                not any(ShoppingBenchmarkDataset._tool_response_matches(rule, event) for event in tool_events)
                for rule in forbidden_tool_responses
            )
        if response_mode == "close":
            close_tokens = [
                "anything else",
                "let me know if you need anything else",
                "let me know if you need anything more",
                "glad to help",
                "happy to help",
                "let me know if you need more help",
                "you are all set",
                "you're all set",
                "all set",
                "have a great",
                "thanks",
                "thank you",
                "okay, sounds good",
            ]
            passed = passed and any(token in norm_text for token in close_tokens)
        if response_mode == "continue":
            continue_tokens = [
                "compare",
                "battery",
                "comfort",
                "price",
                "another option",
                "narrow it down",
                "want me to",
                "i can also",
                "i can compare",
                "would you like",
                "do you want",
                "should i",
                "or i can",
                "if you want",
                "which matters more",
            ]
            passed = passed and any(token in norm_text for token in continue_tokens)
        if response_mode == "clarify":
            clarify_tokens = [
                "which one",
                "which did you mean",
                "did you mean",
                "can you clarify",
                "could you clarify",
                "do you mean",
                "are you asking for",
                "not sure whether",
                "?",
            ]
            passed = passed and any(token in norm_text for token in clarify_tokens)
        if backend_assertions:
            orders_rules = ShoppingBenchmarkDataset._listify(backend_assertions.get("orders_for_user"))
            for rule in orders_rules:
                result = ShoppingBenchmarkDataset._order_assertion_result(
                    rule,
                    state_before or {},
                    state_after or {},
                )
                backend_results.append(result)
            passed = passed and all(result["passed"] for result in backend_results)
        return {
            "passed": passed,
            "required_tools": required_tools,
            "actual_tools": sorted(actual_tools),
            "error": error,
            "backend_results": backend_results,
        }
