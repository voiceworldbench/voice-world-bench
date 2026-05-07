"""coding_agent/tts.py — re-exports from voice_agent for consistency."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from voice_agent.tts import BaseTTS, GoogleCloudTTS  # noqa: F401
