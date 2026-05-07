import asyncio
from google.cloud import speech
from google.cloud import texttospeech
import time

s_client = speech.SpeechClient()
print("Speech initialized")
t_client = texttospeech.TextToSpeechClient()
print("TTS initialized")
