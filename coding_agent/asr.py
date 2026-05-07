"""coding_agent/asr.py — re-exports from voice_agent for consistency."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from voice_agent.asr import BaseASR, GoogleCloudASR  # noqa: F401
