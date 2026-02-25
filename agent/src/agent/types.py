from typing import TypedDict, List, Literal


Domain = Literal["AI", "Security", "Other"]

ALLOWED_DOMAINS: tuple[Domain, ...] = ("AI", "Security", "Other")


Language = Literal["en", "es", "fr", "it"]

ALLOWED_LANGUAGES: tuple[Language, ...] = (
    "en", "es", "fr", "it")

Type = Literal["upload", "query"]

ALLOWED_TYPES: tuple[Type, ...] = ("upload", "query")


IndexAlgo = Literal["HNSW", "IVF_PQ"]

ALLOWED_INDEX_ALGOS: tuple[IndexAlgo, ...] = ("HNSW", "IVF_PQ")


class Citation(TypedDict):
    title: str
    url: str


class QueryResponse(TypedDict):
    response: str
    citations: List[Citation]


class UploadItem(TypedDict):
    """Single file item for upload."""

    name: str
    content: bytes
    domain: Domain
    url: str
