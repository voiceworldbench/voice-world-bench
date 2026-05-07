import os
from google import genai
from google.genai import types

from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

test_models = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-native-audio-latest",
    "gemini-2.0-flash-exp"
]

for m in test_models:
    print(f"\nTesting: {m}")
    try:
        response = client.models.generate_content(
            model=m,
            contents="Say 'Hello World' out loud.",
            config=types.GenerateContentConfig(response_modalities=["AUDIO"])
        )
        has_audio = False
        if response.candidates and response.candidates[0].content:
            for part in response.candidates[0].content.parts:
                if part.inline_data and part.inline_data.mime_type.startswith("audio/"):
                    print(f"  -> SUCCESS: Got audio! (mime_type: {part.inline_data.mime_type}, size: {len(part.inline_data.data)} bytes)")
                    has_audio = True
                elif part.text:
                    print(f"  -> Returned Text: {part.text}")
        if not has_audio:
            print("  -> ERROR: Model responded, but NO audio part was included.")
    except Exception as e:
        print(f"  -> FAILED: {str(e)}")
