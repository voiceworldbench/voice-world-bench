import json
import os
import asyncio
from google.genai import types
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from voice_agent import main as agent
from dotenv import load_dotenv
import google.genai as genai

load_dotenv()

async def evaluate_task(task, runner, as_judge=True):
    print(f"\n--- Evaluating {task['id']} ---")
    audio_path = task['audio_file']
    
    if not os.path.exists(audio_path):
        print(f"Error: {audio_path} not found.")
        return False
        
    with open(audio_path, 'rb') as f:
        audio_bytes = f.write() if False else f.read()

    mock_audio_input = types.Part.from_bytes(
        data=audio_bytes,
        mime_type="audio/wav"
    )
    
    # Run the voice agent
    session_id = f"eval_session_{task['id']}"
    
    all_events = []
    function_calls = []
    agent_texts = []
    audio_counter = 0
    
    try:
        async for event in runner.run_async(
            user_id="evaluator",
            session_id=session_id,
            new_message=types.Content(parts=[mock_audio_input], role="user")
        ):
            all_events.append(event)
            # Parse function calls and responses from event details
            if hasattr(event, 'content') and event.content:
                for part in event.content.parts:
                    if hasattr(part, 'function_call') and part.function_call:
                        function_calls.append(part.function_call.name)
                    if hasattr(part, 'text') and part.text:
                        agent_texts.append(part.text)
                    if getattr(part, 'inline_data', None) and part.inline_data.mime_type.startswith("audio/"):
                        audio_out_path = f"dataset/temp_outputs/eval_output_{task['id']}_{audio_counter}.wav"
                        os.makedirs(os.path.dirname(audio_out_path), exist_ok=True)
                        with open(audio_out_path, "wb") as af:
                            af.write(part.inline_data.data)
                        print(f"Saved agent audio output to {audio_out_path}")
                        audio_counter += 1
    except Exception as e:
        print(f"Agent error: {e}")
        
    actual_tools = set(function_calls)
    expected_tools = set(task['ground_truth'].get('expected_tools', []))
    
    # Fallback to function calls extracted from logs if we couldn't parse the event stream directly
    # Sometimes ADK events wrap the function calls in specific structures.
    # To be very robust, let's use the LLM to judge based on the agent tool usage.

    # Fast check: did it call the expected tools?
    has_tools = expected_tools.issubset(actual_tools)
    
    print(f"Expected tools: {expected_tools}, Actual tools called: {actual_tools}")
    
    # Let's run the LLM judge
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    evaluation_prompt = f"""
    You are an AI judge evaluating a voice shopping assistant.
    
    User Query: {task['text']}
    Intent: {task['intent']}
    Expected Actions: {task['ground_truth']['expected_actions']}
    
    Observation of Agent Output Texts: 
    {agent_texts}
    Observation of Tools Called by Agent:
    {actual_tools}
    
    Did the agent successfully achieve the user's request based on the expected actions and tools? 
    It is okay if it asked follow up questions if it needed more auth/info (like login for checkout).
    
    Analyze the agent's behavior and then provide a final evaluation of PASS or FAIL on the last line.
    """
    
    judge_model = "gemini-2.5-flash"
    response = client.models.generate_content(
        model=judge_model,
        contents=evaluation_prompt
    )
    
    result = response.text
    print("\n[Judge Output]:", result)
    
    passed = "FAIL" not in result.split("\n")[-1].upper() and "PASS" in result.split("\n")[-1].upper()
    return {
        "task_id": task['id'],
        "passed": passed,
        "judge_output": result,
        "agent_texts": agent_texts,
        "actual_tools": list(actual_tools),
        "expected_tools": list(expected_tools)
    }

async def main():
    metadata_path = "dataset/metadata.json"
    with open(metadata_path, 'r') as f:
        tasks = json.load(f)
        
    agents_to_test = {
        "core": agent.core_voice_agent,
        "cascaded": agent.cascaded_voice_agent
    }
    
    for agent_name, agent_instance in agents_to_test.items():
        print(f"\n==========================================")
        print(f"      TESTING PIPELINE: {agent_name.upper()}      ")
        print(f"==========================================")
        
        runner = Runner(
            app_name=f"EvalApp_{agent_name}",
            agent=agent_instance,
            session_service=InMemorySessionService(),
            auto_create_session=True
        )
        
        results = {}
        pass_count = 0
        total = len(tasks)
        full_log = []
        results_by_cat = {}
        
        for task in tasks:
            task_result = await evaluate_task(task, runner)
            task_result['category'] = task.get('category', 'Uncategorized')
            full_log.append(task_result)
            results[task['id']] = task_result['passed']
            
            cat = task_result['category']
            if cat not in results_by_cat:
                results_by_cat[cat] = {'pass': 0, 'total': 0}
            results_by_cat[cat]['total'] += 1
            
            if task_result['passed']: 
                pass_count += 1
                results_by_cat[cat]['pass'] += 1
                
            # Stream the intermediate results to the log file inside the loop!
            log_file = f"dataset/evaluation_log_{agent_name}.json"
            with open(log_file, 'w') as f:
                json.dump({
                    "pipeline": agent_name,
                    "overall_score": f"{pass_count}/{total}",
                    "percentage": f"{(pass_count/total)*100:.2f}%" if total > 0 else "0.0%",
                    "category_scores": results_by_cat,
                    "task_logs": full_log
                }, f, indent=4)
            
        print(f"\n[{agent_name.upper()}] Evaluation log stored in: {log_file}")

        print(f"\n========== {agent_name.upper()} FINAL RESULTS ==========")
        print(f"Overall Score: {pass_count}/{total} ({(pass_count/total)*100:.2f}%)")
        print(f"========== {agent_name.upper()} CATEGORY RESULTS ==========")
        for cat, stats in results_by_cat.items():
            percentage = (stats['pass'] / stats['total']) * 100 if stats['total'] > 0 else 0
            print(f"{cat}: {stats['pass']}/{stats['total']} ({percentage:.2f}%)")

if __name__ == "__main__":
    asyncio.run(main())
