import asyncio
from google.cloud import speech
from google.cloud import texttospeech

async def main():
    s_client = speech.SpeechClient()
    t_client = texttospeech.TextToSpeechClient()
    print("clients initialized")
    
    try:
        audio = speech.RecognitionAudio(content=b"hello")
        config = speech.RecognitionConfig(language_code="en-US")
        response = s_client.recognize(config=config, audio=audio)
        print("recognition ok")
    except Exception as e:
        print("speech error:", e)

asyncio.run(main())
