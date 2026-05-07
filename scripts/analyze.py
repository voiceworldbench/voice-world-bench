import json
import os
import glob

def analyze_results():
    pattern = "dataset/evaluation_log_*.json"
    files = glob.glob(pattern)
    
    if not files:
        print("No evaluation logs found yet! They are still generating...")
        return
        
    for log_file in files:
        with open(log_file, 'r') as f:
            data = json.load(f)
            
        print(f"\n==========================================")
        print(f"       ANALYSIS FOR: {data['pipeline'].upper()}       ")
        print(f"==========================================")
        print(f"Overall Score: {data['overall_score']} ({data['percentage']})")
        print("\nCategory Breakdown:")
        
        for cat, stats in data['category_scores'].items():
            pct = (stats['pass'] / stats['total']) * 100 if stats['total'] > 0 else 0
            print(f" -> {cat}: {stats['pass']}/{stats['total']} ({pct:.1f}%)")
            
        # Error Analysis
        failed_tasks = [t for t in data['task_logs'] if not t['passed']]
        if failed_tasks:
            print("\nCommon Failure Patterns Analysis:")
            # Just grab the first couple as examples
            for i, fail in enumerate(failed_tasks[:3]):
                print(f"  [Failure {i+1}] Task: {fail['task_id']} ({fail['category']})")
                print(f"    Expected Tools: {fail['expected_tools']}")
                print(f"    Actual Tools: {fail['actual_tools']}")
                # Limit judge output to save screen space
                judge_snippet = fail['judge_output'].split('\n')[0][:100] + "..."
                print(f"    Judge Note: {judge_snippet}\n")
        else:
            print("\n🎉 PERFECT SCORE! No failures to analyze.")

if __name__ == "__main__":
    analyze_results()
