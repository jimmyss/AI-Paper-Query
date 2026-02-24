"""
API client for backend services (AI Agent, paper indexing, etc.).
"""
import json
import os
from typing import TypedDict

import requests


AGENT_URL = os.environ.get("AGENT_URL", "http://localhost:8001").rstrip("/")


class Citation(TypedDict):
    title: str
    url: str


class QueryResponse(TypedDict):
    response: str
    citations: list[Citation]


def upload_papers(
    items: list[tuple[bytes, str, str]],
) -> bool:
    """
    Send multiple papers to the backend for indexing in a single request.

    Args:
        items: List of (file_bytes, filename, domain) tuples.

    Returns:
        True if the upload request succeeded, False otherwise.
    """
    if not items:
        return True
    try:
        files = [
            ("files", (filename, file_bytes, "application/pdf"))
            for file_bytes, filename, _ in items
        ]
        domains = json.dumps([domain for _, _, domain in items])
        r = requests.post(
            f"{AGENT_URL}/upload",
            files=files,
            data={"domains": domains},
            timeout=120,
        )
        r.raise_for_status()
        return True
    except requests.RequestException:
        return False


def upload_paper(file_bytes: bytes, filename: str, domain: str) -> bool:
    """
    Send a single paper to the backend for indexing.

    Args:
        file_bytes: Raw PDF bytes.
        filename: Original filename.
        domain: Research domain (AI, Security, Other).

    Returns:
        True if the upload request succeeded, False otherwise.
    """
    return upload_papers([(file_bytes, filename, domain)])


def submit_query(query: str) -> QueryResponse:
    """
    Send a user query to the backend and return the answer with paper references.
    The HTTP call sends only the query, nothing else.

    Args:
        query: The user's question.

    Returns:
        QueryResponse with "answer" (str) and "papers" (list of paper title strings).
    """
    try:
        r = requests.post(
            f"{AGENT_URL}/query",
            json={"query": query},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        query_response = data.get("query_response") or {}
        if not isinstance(query_response, dict):
            query_response = {}
        response = query_response.get(
            "response") or "No matching documents found."
        raw_citations = query_response.get("citations") or []
        citations = [
            {"title": (c.get("title") if isinstance(c, dict) else None) or "Unknown",
             "url": (c.get("url") if isinstance(c, dict) else None) or "Unknown"}
            for c in raw_citations
        ]
        return {"response": response, "citations": citations}
    except requests.RequestException:
        return {
            "response": "Unable to reach the agent. Is it running?",
            "citations": [],
        }
