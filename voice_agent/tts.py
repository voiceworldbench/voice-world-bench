import os
from google import genai
from google.genai import types

class BaseTTS:
    async def synthesize(self, text: str) -> bytes:
        raise NotImplementedError

class GoogleCloudTTS(BaseTTS):
    """
    (Patched Drop-In Replacement)
    Previously used standard Google Cloud Text-to-Speech, but suffered from API blocking. 
    Now leverages Gemini 2.5 Pro TTS directly to synthesize audio perfectly using our existing API Key!
    """
    def __init__(self, language_code="en-US"):
        self.language_code = language_code
        self.api_key = os.environ.get("GEMINI_API_KEY")
        self.model = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")

    async def synthesize(self, text: str) -> bytes:
        try:
            client = genai.Client(api_key=self.api_key)
            
            prompt = f"Please generate an audio response containing the following text in language {self.language_code}.\nText: \"{text}\"\nSpeak with a clear, professional tone.\nEnsure the final audio accurately reflects the styled text."

            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name="Aoede"
                            )
                        )
                    )
                )
            )
            
            for candidate in response.candidates:
                if not candidate.content or not candidate.content.parts:
                    continue
                for part in candidate.content.parts:
                    if getattr(part, 'inline_data', None) and part.inline_data.mime_type.startswith("audio/"):
                        # Extract the raw WAV bytes
                        return part.inline_data.data
                        
            print("No audio returned in generation.")
            return b""
        except Exception as e:
            print(f"Gemini TTS synthesis error: {e}")
            return b""
