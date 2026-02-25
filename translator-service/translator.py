import os

import httpx

SUPPORTED_LANGUAGES = {"en", "es", "fr", "it"}

_TRANSLATE_URL = "https://translation.googleapis.com/language/translate/v2"


def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """Translate text from source_lang to target_lang.

    Returns the original text unchanged if source == target.
    Raises ValueError for unsupported language codes.
    """
    source_lang = source_lang.lower().strip()
    target_lang = target_lang.lower().strip()

    if source_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported source language: '{source_lang}'. "
            f"Supported: {sorted(SUPPORTED_LANGUAGES)}"
        )
    if target_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported target language: '{target_lang}'. "
            f"Supported: {sorted(SUPPORTED_LANGUAGES)}"
        )

    if source_lang == target_lang:
        return text

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY environment variable is not set")

    response = httpx.post(
        _TRANSLATE_URL,
        params={"key": api_key},
        json={
            "q": text,
            "source": source_lang,
            "target": target_lang,
            "format": "text",
        },
        timeout=10.0,
    )
    response.raise_for_status()
    return response.json()["data"]["translations"][0]["translatedText"]
