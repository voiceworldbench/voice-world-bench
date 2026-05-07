import json
import os
import asyncio
from google.genai import types
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService

from voice_agent.agent import VoiceAgent
from voice_agent.main import instructions, mcp_tools
from voice_agent.asr import GoogleCloudASR
from voice_agent.tts import GoogleCloudTTS
from eval import evaluate_task

async def run_eval_for_agent(agent_instance, tasks, label, model_name):
    runner = Runner(
        app_name=f"EvalApp_{label}",
        agent=agent_instance,
        session_service=InMemorySessionService(),
        auto_create_session=True
    )
    
    pass_count = 0
    total = len(tasks)
    results_by_cat = {}
    task_logs = []
    error_count = 0
    
    for task in tasks:
        try:
            task_result = await evaluate_task(task, runner)
            task_result['category'] = task.get('category', 'Uncategorized')
            cat = task_result['category']
            
            task_logs.append(task_result)
            
            if cat not in results_by_cat:
                results_by_cat[cat] = {'pass': 0, 'total': 0}
            results_by_cat[cat]['total'] += 1
            
            if task_result['passed']: 
                pass_count += 1
                results_by_cat[cat]['pass'] += 1
                
        except Exception as e:
            print(f"Error evaluating task {task['id']} with {label}: {e}")
            error_count += 1
            if error_count >= 2:
                print(f"[{label}] Model elicited consecutive errors. Skipping evaluation for this model.")
                return None
            
            # Still record failure in case it wasn't a fatal model error
            cat = task.get('category', 'Uncategorized')
            if cat not in results_by_cat:
                results_by_cat[cat] = {'pass': 0, 'total': 0}
            results_by_cat[cat]['total'] += 1

    # Save individual model evaluation log containing task logs
    log_file = f"dataset/evaluation_log_{label}.json"
    with open(log_file, 'w') as f:
        json.dump({
            "model_name": model_name,
            "pipeline": label,
            "overall_score": f"{pass_count}/{total}",
            "percentage": f"{(pass_count/total)*100:.2f}%" if total > 0 else "0.0%",
            "category_scores": results_by_cat,
            "task_logs": task_logs
        }, f, indent=4)
        
    print(f"Individual log mapped to: {log_file}")
            
    return {
        'pass': pass_count,
        'total': total,
        'category_scores': results_by_cat
    }

async def main():
    metadata_path = "dataset/metadata.json"
    with open(metadata_path, 'r') as f:
        tasks = json.load(f)
        
    core_models = [
        "gemini-2.5-flash"
    ]
    
    cascaded_models = []
    
    results_summary = {}
    
    # 1. Evaluate Core Models
    for model_name in core_models:
        print(f"\n==========================================")
        print(f"  CORE AGENT - MODEL: {model_name}")
        print(f"==========================================")
        agent_instance = VoiceAgent(
            name=f"core_{model_name.replace('-','_')}".replace(".","_"),
            model=model_name,
            instructions=instructions,
            tools=[mcp_tools],
            agent_type="core"
        ).build_agent()
        
        label = f"core_{model_name}"
        res = await run_eval_for_agent(agent_instance, tasks, label, model_name)
        if res is not None:
            results_summary[f"Core ({model_name})"] = res

    # 2. Evaluate Cascaded Models
    asr_module = GoogleCloudASR()
    tts_module = GoogleCloudTTS()
    for model_name in cascaded_models:
        print(f"\n==========================================")
        print(f"  CASCADED AGENT - MODEL: {model_name}")
        print(f"==========================================")
        agent_instance = VoiceAgent(
            name=f"cascaded_{model_name.replace('-','_')}".replace(".","_"),
            model=model_name,
            instructions=instructions,
            tools=[mcp_tools],
            agent_type="cascaded",
            asr_module=asr_module,
            tts_module=tts_module
        ).build_agent()
        
        label = f"cascaded_{model_name}"
        res = await run_eval_for_agent(agent_instance, tasks, label, model_name)
        if res is not None:
            results_summary[f"Cascaded ({model_name})"] = res

    # Print final comparison table
    print("\n\n" + "="*80)
    print("FINAL BENCHMARK COMPARISON")
    print("="*80)
    
    all_categories = set()
    for res in results_summary.values():
        all_categories.update(res['category_scores'].keys())
    all_categories = sorted(list(all_categories))
    
    header = f"{'Configuration':<45} | {'Overall ACC':<15}"
    for cat in all_categories:
        header += f" | {cat[:10]:<10}"
    print(header)
    print("-" * len(header))
    
    for config_name, res in results_summary.items():
        if res['total'] == 0:
            print(f"{config_name:<45} | FAILED / NO DATA")
            continue
            
        overall_acc = f"{res['pass']}/{res['total']} ({(res['pass']/res['total'])*100:.1f}%)"
        row = f"{config_name:<45} | {overall_acc:<15}"
        
        for cat in all_categories:
            if cat in res['category_scores']:
                cat_stats = res['category_scores'][cat]
                cat_acc = f"{cat_stats['pass']}/{cat_stats['total']}"
            else:
                cat_acc = "  N/A  "
            row += f" | {cat_acc:<10}"
        print(row)
        
    output_json_path = "dataset/benchmark_category_summary.json"
    with open(output_json_path, 'w') as f:
        json.dump(results_summary, f, indent=4)
    print(f"\nDetailed category-wise summary mapped correctly and saved to: {output_json_path}")

if __name__ == "__main__":
    asyncio.run(main())
