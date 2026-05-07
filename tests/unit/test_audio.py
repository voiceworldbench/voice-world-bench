import asyncio
import base64
from google.adk import Agent
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.agents.context import Context
from google.genai import types

def mock_asr(ctx: Context, request: LlmRequest):
    print("Mock ASR called")
    return None

def mock_tts(ctx: Context, response: LlmResponse):
    print("Mock TTS called")
    return None

agent = Agent(
    name="test",
    model="gemini-2.5-pro",
    before_model_callback=mock_asr,
    after_model_callback=mock_tts
)

async def main():
    try:
        req = types.Part.from_bytes(data=b"hello", mime_type="audio/wav")
        async for r in agent.run(req):
            print(r)
    except Exception as e:
        print("Error:", e)
        

asyncio.run(main())
