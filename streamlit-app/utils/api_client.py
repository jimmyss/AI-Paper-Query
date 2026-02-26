"""
API client for backend services (AI Agent, paper indexing, etc.).
"""
import json
import os
from typing import TypedDict

import requests


BASE_URL = os.environ.get("AGENT_BASE_URL", "http://localhost:8001").rstrip("/")


class Citation(TypedDict):
    title: str
    url: str


class QueryResponse(TypedDict):
    response: str
    citations: list[Citation]


class UploadResult(TypedDict, total=False):
    ok: bool
    index_time_s: float


INDEX_ALGO_OPTIONS = ("HNSW", "IVF_PQ")


def upload_papers(
    items: list[tuple[bytes, str, str, str]],
    index_algo: str = "HNSW",
) -> UploadResult:
    """
    Send multiple papers to the backend for indexing in a single request.

    Args:
        items: List of (file_bytes, filename, domain, url) tuples.
        index_algo: Index algorithm: HNSW or IVF_PQ (default HNSW).

    Returns:
        UploadResult with ok=True and optional index_time_s on success,
        or ok=False on failure.
    """
    if not items:
        return {"ok": True}
    algo = (index_algo or "HNSW").strip().upper()
    if algo not in INDEX_ALGO_OPTIONS:
        algo = "HNSW"
    try:
        files = [
            ("files", (filename, file_bytes, "application/pdf"))
            for file_bytes, filename, _, _ in items
        ]
        domains = json.dumps([domain for _, _, domain, _ in items])
        urls = json.dumps([url for _, _, _, url in items])
        r = requests.post(
            f"{BASE_URL}/upload",
            files=files,
            data={"domains": domains, "urls": urls, "index_algo": algo},
            timeout=120,
        )
        r.raise_for_status()
        data = r.json()
        result: UploadResult = {"ok": True}
        if "index_time_s" in data:
            result["index_time_s"] = float(data["index_time_s"])
        return result
    except requests.RequestException:
        return {"ok": False}


def upload_paper(
    file_bytes: bytes,
    filename: str,
    domain: str,
    url: str,
    index_algo: str = "HNSW",
) -> UploadResult:
    """
    Send a single paper to the backend for indexing.

    Args:
        file_bytes: Raw PDF bytes.
        filename: Original filename.
        domain: Research domain (AI, Security, Other).
        url: Source URL for the document.

    Returns:
        UploadResult with ok and optional index_time_s.
    """
    return upload_papers([(file_bytes, filename, domain, url)], index_algo=index_algo)


def submit_query(query: str, language: str = "en", index_algo: str = "HNSW") -> QueryResponse:
    """
    Send a user query to the backend and return the answer with paper references.

    Args:
        query: The user's question.
        language: Language code for translation (en, es, fr, it).
        index_algo: Index algorithm to query (HNSW or IVF_PQ).

    Returns:
        QueryResponse with "response" (str) and "citations" (list).
    """
    algo = (index_algo or "HNSW").strip().upper()
    if algo not in INDEX_ALGO_OPTIONS:
        algo = "HNSW"
    try:
        r = requests.post(
            f"{BASE_URL}/query",
            json={"query": query, "language": language, "index_algo": algo},
            timeout=120,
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
