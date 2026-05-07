import os
import asyncio
from google import genai
from google.genai import types

class BaseASR:
    async def recognize(self, audio_bytes: bytes) -> str:
        raise NotImplementedError

class GoogleCloudASR(BaseASR):
    """
    (Patched Drop-In Replacement)
    Previously used standard Google Cloud Speech-to-Text, but suffered from 403 API blocking. 
    Now leverages Gemini 2.5 Flash directly to transcribe audio perfectly using our existing API Key!
    """
    def __init__(self, language_code="en-US"):
        self.language_code = language_code
        self.api_key = os.environ.get("GEMINI_API_KEY")

    async def recognize(self, audio_bytes: bytes) -> str:
        client = genai.Client(api_key=self.api_key)
        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
        prompt = (
            "Dictation mode. Transcribe everything spoken in this audio precisely word for word. "
            "Do not summarize. Do not add any extra commentary. Just the exact text of what is said."
        )

        last_error = None
        for attempt in range(4):
            try:
                response = await asyncio.to_thread(
                    client.models.generate_content,
                    model="gemini-2.5-flash",
                    contents=[prompt, audio_part],
                )
                if response and response.text:
                    return response.text.strip()
                last_error = RuntimeError("No speech detected.")
            except Exception as e:
                last_error = e
                message = str(e)
                if attempt < 3 and any(token in message for token in ["503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"]):
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                break

        print(f"Gemini ASR transcription error: {last_error}")
        return "No speech detected."
