import os
from google.cloud import speech
from google.cloud import texttospeech
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

async def test_api_key():
    print(f"Using API key: {api_key[:5]}...")
    s_client = speech.SpeechAsyncClient(client_options={"api_key": api_key})
    t_client = texttospeech.TextToSpeechAsyncClient(client_options={"api_key": api_key})
    
    try:
        audio = speech.RecognitionAudio(content=b"empty")
        config = speech.RecognitionConfig(language_code="en-US")
        await s_client.recognize(config=config, audio=audio, timeout=2.0, retry=None)
        print("ASR call completed")
    except Exception as e:
        print("ASR failed:", e)

    try:
        synthesis_input = texttospeech.SynthesisInput(text="hello")
        voice = texttospeech.VoiceSelectionParams(language_code="en-US")
        audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.LINEAR16)
        await t_client.synthesize_speech(request={"input": synthesis_input, "voice": voice, "audio_config": audio_config}, timeout=2.0)
        print("TTS call completed")
    except Exception as e:
        print("TTS failed:", e)

import asyncio
asyncio.run(test_api_key())
