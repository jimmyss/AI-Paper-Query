from __future__ import annotations
import os

import requests as _requests
from google.cloud import translate_v2 as translate

from typing import Any, Dict

from fastmcp import FastMCP

mcp = FastMCP("Translator Tool (FastMCP)")

SUPPORTED_LANGUAGES = {"en", "es", "fr", "it"}

_client = None
_api_key: str | None = None


def _init():
    global _client, _api_key
    _api_key = os.environ.get("GOOGLE_API_KEY")
    if not _api_key:
        # Fall back to GOOGLE_APPLICATION_CREDENTIALS service account
        _client = translate.Client()


_init()


def _translate_with_api_key(text: str, source_lang: str, target_lang: str) -> str:
    """Call Translation v2 REST endpoint directly with API key in query string."""
    resp = _requests.post(
        "https://translation.googleapis.com/language/translate/v2",
        params={"key": _api_key},
        json={"q": text, "source": source_lang, "target": target_lang, "format": "text"},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()["data"]["translations"][0]["translatedText"]


@mcp.tool(
    meta={"supported_languages": sorted(SUPPORTED_LANGUAGES)}
)
def translate_tool(text: str, source_lang: str, target_lang: str) -> str:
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

    if _api_key:
        return _translate_with_api_key(text, source_lang, target_lang)

    result = _client.translate(
        text, source_language=source_lang, target_language=target_lang)
    return result["translatedText"]


if __name__ == "__main__":
    # We'll run with the fastmcp CLI in Docker (recommended).
    # You can still run directly for local debugging:
    #   python mcp_tool_server.py
    mcp.run(transport="http", host="0.0.0.0", port=9000)
