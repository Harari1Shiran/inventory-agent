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

# The app's sidebar shows exactly this list, and the evaluation runs on every entry.
# The first entry is the default model in the app.
# First tool-calling check (21.12.2026, 3 questions each, temperature 0): all three called
# the right tool with the right sku on 3/3.
# Chosen by the team on 27.12.2026 from the official evaluation (evaluation/results/RESULTS.md):
# Qwen is the default: highest c/R (36/37) and weighted score, refused every no-answer question
# and answers fully in Hebrew. The Wilson intervals of all three overlap.
# Qwen is a Preview model on Groq (checked 27.12.2026: "may be discontinued at short notice"),
# so GPT-OSS 20B, a Production model, comes second as the backup: if Qwen is gone, pick it in
# the sidebar, or move it to the top here.
MODELS: list[dict] = [
    {"label": "Qwen 3.8 27B (Groq)", "provider": "groq", "model": "qwen/qwen3.8-27b"},
    {"label": "GPT-OSS 20B (Groq)", "provider": "groq", "model": "openai/gpt-oss-20b"},
    {"label": "GPT-OSS 120B (Groq)", "provider": "groq", "model": "openai/gpt-oss-120b"},
]

MAX_STEPS = 8  # hard stop for the agent loop


def api_key(provider: str) -> str | None:
    return os.environ.get(PROVIDERS[provider]["key_env"])
