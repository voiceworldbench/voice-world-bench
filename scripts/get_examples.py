import json

with open("dataset/evaluation_log_core.json", "r") as f:
    data = json.load(f)

print("=== CATEGORY RESULTS ===")
for cat, stats in data["category_scores"].items():
    pct = (stats['pass'] / stats['total']) * 100 if stats['total'] > 0 else 0
    print(f"{cat}: {stats['pass']}/{stats['total']} ({pct:.2f}%)")

print("\n=== SUCCESS EXAMPLES ===")
seen = set()
for t in data["task_logs"]:
    cat = t["category"]
    if t["passed"] and cat not in seen:
        seen.add(cat)
        print(f"[{cat}] {t['task_id']}")
        print(f"Agent: {t['agent_texts'][0] if t['agent_texts'] else ''}")
        print("-" * 20)

print("\n=== FAILURE EXAMPLES ===")
seen_fail = set()
for t in data["task_logs"]:
    cat = t["category"]
    if not t["passed"] and cat not in seen_fail:
        seen_fail.add(cat)
        print(f"[{cat}] {t['task_id']}")
        print(f"Judge Output:\n{t['judge_output']}")
        print("-" * 20)
