"""Where the provider, model and key are defined. Switching model = changing config, not code.

Keys are read from .env on your computer, and from the platform's Secrets in the live demo.
Never write a key in this file.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# All three providers accept the OpenAI-compatible chat API, so one client works for all.
PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "google": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": "GEMINI_API_KEY"},
}

# TODO (role B): fill in after testing tool calling on each model (stage 2).
# The app's sidebar shows exactly this list. Example entry:
#   {"label": "Llama on Groq", "provider": "groq", "model": "<model id from the provider's page>"},
MODELS: list[dict] = []

MAX_STEPS = 8  # hard stop for the agent loop


def api_key(provider: str) -> str | None:
    return os.environ.get(PROVIDERS[provider]["key_env"])
