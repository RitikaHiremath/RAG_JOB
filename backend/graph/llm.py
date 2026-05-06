"""
LLM abstraction: supports Groq (default) and Google Gemini (free tiers).
Switch via LLM_PROVIDER env variable.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
load_dotenv()


@lru_cache(maxsize=1)
def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("GOOGLE_MODEL", "gemini-1.5-flash"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.2,
        )
    else:  # groq (default)
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama3-8b-8192"),
            groq_api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.2,
        )
