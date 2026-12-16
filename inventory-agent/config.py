"""Model configuration. Switching model = changing this file (or the sidebar), never the agent code.

IMPORTANT: free-tier models and limits change all the time. Before using a model,
check on the provider's site that it still exists, supports tool calling, and what
its rate limits are. Write the check date in the report.
"""
import os

from dotenv import load_dotenv

load_dotenv()  # reads .env locally; on Streamlit Cloud the values come from Secrets

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "google": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GOOGLE_API_KEY"},
}

# Display name -> (provider, model id). Suggested 16.12.2026; re-check on the provider site before use.
MODELS = {
    "GPT-OSS 120B (Groq)": ("groq", "openai/gpt-oss-120b"),
    "Gemini Flash (Google)": ("google", "gemini-3.8-flash"),
}
DEFAULT_MODEL = next(iter(MODELS))

MAX_STEPS = 8  # max model calls in one run, so the loop always stops


def get_api_key(provider):
    key_env = PROVIDERS[provider]["key_env"]
    key = os.getenv(key_env)
    if not key:
        try:  # Streamlit Cloud secrets
            import streamlit as st
            key = st.secrets.get(key_env)
        except Exception:
            key = None
    return key
