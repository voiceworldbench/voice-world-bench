import asyncio
from google.cloud import speech

async def main():
    client = speech.SpeechAsyncClient()
    print("client initialized")

asyncio.run(main())
