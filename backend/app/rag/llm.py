from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL


def call_gemini(prompt: str, system_instruction: str = "") -> str:
    """Send one prompt to Gemini and return the text reply."""
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in the .env file.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction or None,
            temperature=0,
        ),
    )
    return (response.text or "").strip()