import asyncio
import os
import sys
from dotenv import load_dotenv
from voice_agent.asr import GoogleCloudASR

load_dotenv()

async def debug_asr():
    asr = GoogleCloudASR()
    with open("dataset/audio/task_001.wav", "rb") as f:
        audio = f.read()
        
    try:
        res = await asr.recognize(audio)
        print("Transcript:", res)
    except Exception as e:
        print("Exception:", e)

if __name__ == "__main__":
    asyncio.run(debug_asr())
