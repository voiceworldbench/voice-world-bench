import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client()
for p in client.models.list():
    if "flash" in p.name or "audio" in p.name or "live" in p.name or "2.0" in p.name:
        print(p.name)
