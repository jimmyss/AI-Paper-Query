"""
API client for backend services (AI Agent, paper indexing, etc.).
"""
from typing import Any, TypedDict


class QueryResponse(TypedDict):
    answer: str
    papers: list[str]  # paper titles only


def upload_paper(file_bytes: bytes, filename: str, domain: str) -> bool:
    """
    Send an uploaded paper to the backend for indexing.

    Args:
        file_bytes: Raw PDF bytes.
        filename: Original filename.
        domain: Research domain (AI, Security, Other).

    Returns:
        True if the upload request succeeded, False otherwise.
    """
    # TODO: Implement HTTP request to backend (e.g. POST /papers/index).
    # Example: POST multipart/form-data or JSON with base64-encoded file to the AI Agent
    # or indexing service; handle response and errors.
    return True


def submit_query(query: str) -> QueryResponse:
    """
    Send a user query to the backend and return the answer with paper references.
    The HTTP call sends only the query, nothing else.

    Args:
        query: The user's question.

    Returns:
        QueryResponse with "answer" (str) and "papers" (list of paper title strings).
    """
    # TODO: Implement HTTP request to backend (e.g. POST /query to AI Agent).
    # Send only the query in the request body (e.g. {"query": query}). Nothing else.
    # Response: {"answer": "...", "references": [...]}; map references to "papers" format.
    # On success return that; on failure or until implemented, return mock below.
    return {
        "answer": "The answer to the question is bla bla bla",
        "papers": [
            "Advanced Techniques in Machine Learning: A Comprehensive Survey",
            "Neural Network Architectures for Natural Language Processing",
            "Cybersecurity Threats in Modern Cloud Infrastructure",
            "Zero-Day Vulnerability Detection Using Machine Learning",
            "Distributed Systems: Challenges and Solutions",
            "Scalable Database Architectures for Big Data Applications",
        ]
    }
