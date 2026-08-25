from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

from agent.research_assistant import research_assistant

__all__ = [
    "research_assistant"
]
