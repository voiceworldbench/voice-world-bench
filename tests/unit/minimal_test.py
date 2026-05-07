import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADK_BIN = ROOT / ".venv" / "bin" / "adk"

def run_tests():
    print("Starting automated ADK tests for shopping agent capabilities...")

    adk_bin = str(DEFAULT_ADK_BIN if DEFAULT_ADK_BIN.exists() else "adk")

    process = subprocess.Popen(
        [adk_bin, "run", "voice_agent"],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT) + (
                f":{os.environ['PYTHONPATH']}"
                if os.environ.get("PYTHONPATH")
                else ""
            ),
        },
        text=True,
        bufsize=1
    )
    
    def wait_for_prompt():
        output = ""
        # ADK outputs logs, we just look for "[user]:"
        while True:
            char = process.stdout.read(1)
            if not char:
                break
            output += char
            if "[user]: " in output or "[user]:" in output:
                return output
        return output
    
    # Initial startup output
    wait_for_prompt()
    print("Agent is online and ready.")
    
    def dispatch(prompt):
        print(f"\n[Testing Prompt]: {prompt}")
        process.stdin.write(prompt + "\n")
        process.stdin.flush()
        out = wait_for_prompt()
        print(f"[Agent Response log]:\n{out.strip()}")
        return out
        
    results = []
    
    import random
    unique_id = random.randint(1000, 9999)
    username = f"testuser{unique_id}"
    
    try:
        # Test Case 1: Search Capability
        out1 = dispatch("What laptops do you have?")
        success1 = "MacBook Pro" in out1
        print(f"Test 1 (Search laptops): {'PASS' if success1 else 'FAIL'}")
        results.append(success1)
        
        # Test Case 2: User Onboarding / Registration
        out2 = dispatch(f"Register me. Username: {username}, Password: mypassword99")
        success2 = "success" in out2.lower() or "created" in out2.lower() or "registered" in out2.lower() or "ready" in out2.lower()
        if "already exists" in out2.lower():
            success2 = True
        print(f"Test 2 (Registration): {'PASS' if success2 else 'FAIL'}")
        results.append(success2)
        
        # Test Case 3: Payment Binding
        out3 = dispatch(f"My username is {username}. Please bind my card. Card is 4444555566667777, CVV is 999.")
        success3 = "success" in out3.lower() or "bound" in out3.lower() or "saved" in out3.lower() or "ready" in out3.lower()
        print(f"Test 3 (Card Binding): {'PASS' if success3 else 'FAIL'}")
        results.append(success3)
        
        # Test Case 4: Complete Checkout Process
        out4 = dispatch(f"I am {username}. I want to buy the Dell monitor. Please process the checkout using my bound card.")
        success4 = "success" in out4.lower() or "complete" in out4.lower() or "completed" in out4.lower() or "processed" in out4.lower() or "done" in out4.lower() or "bought" in out4.lower() or "order" in out4.lower()
        print(f"Test 4 (Checkout): {'PASS' if success4 else 'FAIL'}")
        results.append(success4)

        # Test Case 5: Fail Verification on Bad Card
        out5 = dispatch(f"I am {username}. I want to buy the AirPods with card 0000000000000000 and CVV 000.")
        success5 = "error" in out5.lower() or "doesn't match" in out5.lower() or "does not match" in out5.lower() or "fail" in out5.lower() or "invalid" in out5.lower() or "issue" in out5.lower()
        print(f"Test 5 (Fail Checkout Verification): {'PASS' if success5 else 'FAIL'}")
        results.append(success5)
        
    except Exception as e:
        print(f"Error occurred during tests: {e}")
    finally:
        process.stdin.write("exit\n")
        process.stdin.flush()
        process.wait()

    print("\n==============================")
    print(f"Passed: {sum(results)} / {len(results)}")
    if sum(results) < len(results):
        print("Some tests failed.")
    else:
        print("All tests passed successfully!")

if __name__ == "__main__":
    run_tests()
