import json
import os
import asyncio
from google.genai import types
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.agents.live_request_queue import LiveRequestQueue

from voice_agent.agent import VoiceAgent
from voice_agent.main import instructions, mcp_tools
import google.genai as genai

async def evaluate_task_live(task, runner):
    print(f"\n--- Evaluating {task['id']} (Live API) ---")
    audio_path = task['audio_file']
    
    with open(audio_path, 'rb') as f:
        audio_bytes = f.read()

    mock_audio_blob = types.Blob(
        data=audio_bytes,
        mime_type="audio/wav"
    )

    session_id = f"eval_session_live_{task['id']}"
    
    live_queue = LiveRequestQueue()
    live_queue.send_realtime(mock_audio_blob)

    all_events = []
    function_calls = []
    agent_texts = []
    audio_counter = 0

    try:
        agen = runner.run_live(
            user_id="evaluator",
            session_id=session_id,
            live_request_queue=live_queue
        )
        
        while True:
            try:
                event = await asyncio.wait_for(anext(agen), timeout=5.0)
                all_events.append(event)
                if getattr(event, 'content', None):
                    for part in event.content.parts:
                        if getattr(part, 'function_call', None):
                            function_calls.append(part.function_call.name)
                        if getattr(part, 'text', None):
                            agent_texts.append(part.text)
                        if getattr(part, 'inline_data', None) and part.inline_data.mime_type.startswith("audio/"):
                            audio_counter += 1
                if getattr(event, 'function_calls', None):
                    for call in event.function_calls:
                        function_calls.append(call.name)
            except asyncio.TimeoutError:
                break
    except Exception as e:
        print(f"Agent error: {e}")
    finally:
        try:
            live_queue.close()
        except:
            pass

    actual_tools = set(function_calls)
    expected_tools = set(task['ground_truth'].get('expected_tools', []))
    
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    evaluation_prompt = f"""
    You are an AI judge evaluating a voice shopping assistant.
    Intent: {task['intent']}
    Expected Actions: {task['ground_truth']['expected_actions']}
    Observation of Agent Output Texts/Audio Count: {len(agent_texts)} texts, {audio_counter} audio segments
    Observation of Tools Called by Agent: {actual_tools}
    Did the agent successfully achieve the user's request based on the expected actions and tools? 
    Analyze and output PASS or FAIL on the last line.
    """
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=evaluation_prompt
    )
    result = response.text
    passed = "FAIL" not in result.split("\n")[-1].upper() and "PASS" in result.split("\n")[-1].upper()
    return {
        "task_id": task['id'],
        "passed": passed,
        "category": task.get('category', 'Uncategorized'),
        "actual_tools": list(actual_tools),
        "expected_tools": list(expected_tools)
    }

async def run_eval_for_agent(agent_instance, tasks, label):
    runner = Runner(
        app_name=f"EvalApp_{label}",
        agent=agent_instance,
        session_service=InMemorySessionService(),
        auto_create_session=True
    )
    
    pass_count = 0
    total = len(tasks)
    results_by_cat = {}
    
    for task in tasks:
        try:
            task_result = await evaluate_task_live(task, runner)
            cat = task_result['category']
            
            if cat not in results_by_cat:
                results_by_cat[cat] = {'pass': 0, 'total': 0}
            results_by_cat[cat]['total'] += 1
            
            if task_result['passed']: 
                pass_count += 1
                results_by_cat[cat]['pass'] += 1
        except Exception as e:
            print(f"Failed task: {e}")
            cat = task.get('category', 'Uncategorized')
            if cat not in results_by_cat:
                results_by_cat[cat] = {'pass': 0, 'total': 0}
            results_by_cat[cat]['total'] += 1
            
    return {
        'pass': pass_count,
        'total': total,
        'category_scores': results_by_cat
    }

async def main():
    metadata_path = "dataset/metadata.json"
    with open(metadata_path, 'r') as f:
        tasks = json.load(f)
        
    model_name = "gemini-2.5-flash-native-audio-latest"
    
    agent_instance = VoiceAgent(
        name="core_live_audio",
        model=model_name,
        instructions=instructions,
        tools=[mcp_tools],
        agent_type="core"
    ).build_agent()
    
    print(f"DEBUG: agent_instance.model = {agent_instance.model}")
    res = await run_eval_for_agent(agent_instance, tasks, "live_audio_agent")
    
    print("\n\n" + "="*80)
    print("FINAL BENCHMARK COMPARISON (LIVE API)")
    print("="*80)
    
    all_categories = sorted(list(res['category_scores'].keys()))
    header = f"{'Configuration':<45} | {'Overall ACC':<15}"
    for cat in all_categories:
        header += f" | {cat[:10]:<10}"
    print(header)
    print("-" * len(header))
    
    overall_acc = f"{res['pass']}/{res['total']} ({(res['pass']/res['total'])*100:.1f}%)"
    row = f"{'Core (' + model_name + ' Live)':<45} | {overall_acc:<15}"
    
    for cat in all_categories:
        cat_stats = res['category_scores'][cat]
        cat_acc = f"{cat_stats['pass']}/{cat_stats['total']}"
        row += f" | {cat_acc:<10}"
    print(row)
    
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    asyncio.run(main())
