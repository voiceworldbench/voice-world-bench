import asyncio
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

async def test_live(model_name):
    try:
        async with client.aio.live.connect(model=model_name) as session:
            print(f"{model_name}: SUCCESS for bidiGenerateContent")
    except Exception as e:
        print(f"{model_name}: FAILED - {e}")

async def main():
    await test_live("gemini-2.0-flash-exp")
    await test_live("gemini-2.5-flash-native-audio-latest")
    await test_live("gemini-3.1-flash")

asyncio.run(main())
