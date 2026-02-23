"""LangGraph single-node graph template and upload indexing workflow."""

from __future__ import annotations

import os
import re
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Literal

import httpx

from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_milvus import Milvus
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, END, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

logger = logging.getLogger(__name__)


class Context(TypedDict):
    """Context parameters for the agent.

    Set these when creating assistants OR when invoking the graph.
    See: https://langchain-ai.github.io/langgraph/cloud/how-tos/configuration_cloud/
    """

    my_configurable_param: str


@dataclass
class State:
    """Input state for the agent.

    Defines the initial structure of incoming data.
    See: https://langchain-ai.github.io/langgraph/concepts/low_level/#state
    """

    changeme: str = "example"


async def call_model(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Process input and returns output.

    Can use runtime context to alter behavior.
    """
    return {
        "changeme": "output from call_model. "
        f"Configured with {(runtime.context or {}).get('my_configurable_param')}"
    }


# Define the graph
graph = (
    StateGraph(State, context_schema=Context)
    .add_node(call_model)
    .add_edge("__start__", "call_model")
    .compile(name="New Graph")
)


# --- Upload indexing workflow ---

Domain = Literal["AI", "Security", "Other"]

ALLOWED_DOMAINS: tuple[str, ...] = ("AI", "Security", "Other")
QUERY_TOP_K = 2

CHUNK_SIZE = 600
CHUNK_OVERLAP = 20

TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
)


class UploadItem(TypedDict):
    """Single file item for upload."""

    name: str
    content: bytes
    domain: str


class Citation(TypedDict):
    title: str
    url: str


class QueryResponse(TypedDict):
    response: str
    citations: List[Citation]


class AgentState(TypedDict, total=False):
    """Unified state for upload (index) and query pipelines."""

    # dispatch: "upload" | "query"
    type: str
    # upload path
    items: List[UploadItem]
    routed: List[Dict[str, Any]]
    chunks: List[Dict[str, Any]]
    documents: List[Dict[str, Any]]
    # query path
    query: str
    # user's requested language, e.g. "es" (defaults to "en")
    language: str
    translated_query: str  # query translated to English for vector search
    top_k: int
    raw_docs: List[Dict[str, Any]]
    query_response: QueryResponse


def _route_path(state: AgentState) -> Literal["chunk", "retrieve"]:
    """After route node: go to chunk (upload) or retrieve (query)."""
    if state.get("routed") is not None:
        return "chunk"
    return "retrieve"


async def route_node(state: AgentState) -> Dict[str, Any]:
    """Dispatch: normalize upload items into routed, or query into query+k and retrieve."""
    operation_type = state.get("type", "").strip().lower()

    # operation type checking
    if operation_type not in ["query", "upload"]:
        logger.error(f"Invalid operation type: {operation_type}")
        raise ValueError(
            f"Invalid type '{operation_type}'. Must be 'query' or 'upload'."
        )

    if operation_type == "query":
        query = (state.get("query") or "").strip()
        top_k = state.get("top_k")
        if top_k is None or top_k < 1:
            top_k = QUERY_TOP_K
        top_k = min(top_k, 20)

        return {"query": query, "top_k": top_k}
    # upload
    elif operation_type == "upload":
        items = state.get("items") or []
        routed = []
        for item in items:
            domain = item.get("domain", "Other")
            if domain not in ALLOWED_DOMAINS:
                domain = "Other"
            routed.append({
                "name": item["name"],
                "content": item["content"],
                "domain": domain,
                "path": domain,
            })
        return {"routed": routed}


def _get_milvus_connection_args() -> Dict[str, Any]:
    """Milvus connection: uri for Lite, or host/port for server."""
    uri = os.environ.get("MILVUS_URI", "")
    if uri:
        return {"uri": uri}
    return {
        "host": os.environ.get("MILVUS_HOST", "127.0.0.1"),
        "port": int(os.environ.get("MILVUS_PORT", "19530")),
    }


async def chunk_node(state: AgentState) -> Dict[str, Any]:
    """Chunk document content using LangChain RecursiveCharacterTextSplitter (600/20)."""
    routed = state.get("routed") or []
    chunks = []
    for doc in routed:
        text = doc.get("content", b"")
        if not text.strip():
            continue
        doc_name = doc.get("name", "")
        domain = doc.get("domain", "Other")
        split_texts = TEXT_SPLITTER.split_text(text)
        for i, piece in enumerate(split_texts):
            chunks.append({
                "doc_name": doc_name,
                "domain": domain,
                "chunk_index": i,
                "text": piece,
            })
    return {"chunks": chunks}


async def embed_node(state: AgentState) -> Dict[str, Any]:
    """Build LangChain Documents from chunks (embedding is done in Milvus via Gemini)."""
    chunks = state.get("chunks") or []
    documents = []
    for c in chunks:
        doc = {
            "page_content": c["text"],
            "metadata": {
                "doc_name": c.get("doc_name", ""),
                "domain": c.get("domain", "Other"),
                "doc_url": "https://www.google.com",
                "chunk_index": c.get("chunk_index", 0),
            },
        }
        documents.append(doc)
    return {"documents": documents}


async def insert_and_index_node(state: AgentState) -> Dict[str, Any]:
    """Embed with Gemini and insert into Milvus via LangChain."""
    doc_dicts = state.get("documents") or []
    if not doc_dicts:
        return {}

    docs = [
        Document(page_content=d["page_content"],
                 metadata=d.get("metadata", {}))
        for d in doc_dicts
    ]

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=os.environ.get(
            "GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"),
    )

    collection_name = os.environ.get("MILVUS_COLLECTION_NAME", "research_docs")
    connection_args = _get_milvus_connection_args()
    index_params = (
        {"index_type": "FLAT", "metric_type": "L2"}
        if connection_args.get("uri")
        else None
    )
    kwargs = {
        "embedding_function": embeddings,
        "collection_name": collection_name,
        "connection_args": connection_args,
        "drop_old": False,
    }
    if index_params:
        kwargs["index_params"] = index_params

    vector_store = Milvus(**kwargs)
    vector_store.add_documents(docs)
    return {}


async def identify_language_node(state: AgentState) -> Dict[str, Any]:
    """Identify the user's query language and store it in state.language.

    Uses an LLM call to classify the query as one of: en, es, fr, it.
    Defaults to en on any error or ambiguity.
    """
    query = (state.get("query") or "").strip()
    if not query:
        return {"language": "en"}

    api_key = os.environ.get(
        "GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    model_name = os.environ.get("LANGUAGE_ID_MODEL", "gemini-2.5-flash")

    if not api_key:
        # Keep the pipeline working even if key is missing.
        return {"language": "en"}

    model = ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
        temperature=0,
    )

    try:
        resp = await model.ainvoke(
            [
                (
                    "system",
                    "You identify the language of the user's text. "
                    "Reply with exactly one language code from: en, es, fr, it. "
                    "If unsure or the text is mixed, reply with en.",
                ),
                ("human", query),
            ]
        )
        raw = (getattr(resp, "content", "") or "").strip().lower()
    except Exception:
        return {"language": "en"}

    m = re.search(r"\b(en|es|fr|it)\b", raw)
    if m:
        return {"language": m.group(1)}

    # Some models may return language names instead of codes.
    name_map = {
        "english": "en",
        "spanish": "es",
        "español": "es",
        "french": "fr",
        "français": "fr",
        "italian": "it",
        "italiano": "it",
    }
    for name, code in name_map.items():
        if name in raw:
            return {"language": code}

    return {"language": "en"}


async def translate_before_node(state: AgentState) -> Dict[str, Any]:
    """Translate user query to English before vector search.

    If the query is already in English, passes it through unchanged.
    Stores the result in translated_query so search_node uses English text.
    """
    query = state.get("query") or ""
    language = (state.get("language") or "en").lower()

    if language == "en":
        return {"translated_query": query}

    translator_url = os.environ.get("TRANSLATOR_URL", "http://localhost:8080")
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{translator_url}/translate",
            json={"text": query, "source_lang": language, "target_lang": "en"},
        )
        resp.raise_for_status()
        translated = resp.json()["translated_text"]

    return {"translated_query": translated}


async def translate_after_node(state: AgentState) -> Dict[str, Any]:
    """Translate search results back to the user's language.

    If the user's language is English, moves raw_docs to results unchanged.
    Otherwise calls the Translator Service for each result's page_content.
    """
    query_response = state.get("query_response") or {}
    language = (state.get("language") or "en").lower()

    if language == "en":
        return {"query_response": query_response}

    translator_url = os.environ.get("TRANSLATOR_URL", "http://localhost:8080")
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{translator_url}/translate",
            json={
                "text": query_response.get("response") or "",
                "source_lang": "en",
                "target_lang": language,
            },
        )
        resp.raise_for_status()
        translated_content = resp.json()["translated_text"]
        query_response["response"] = translated_content

    return {"query_response": query_response}


async def retrieve_node(state: AgentState) -> AgentState:
    """Build vector store and run similarity search."""
    query = state.get("translated_query") or state.get("query") or ""
    top_k = state.get("top_k") or QUERY_TOP_K

    if not query:
        return {"raw_docs": []}

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GEMINI_API_KEY"),
    )
    collection_name = os.environ.get("MILVUS_COLLECTION_NAME", "research_docs")
    connection_args = _get_milvus_connection_args()
    index_params = (
        {"index_type": "FLAT", "metric_type": "L2"}
        if connection_args.get("uri")
        else None
    )
    kwargs: Dict[str, Any] = {
        "embedding_function": embeddings,
        "collection_name": collection_name,
        "connection_args": connection_args,
        "drop_old": False,
    }
    if index_params:
        kwargs["index_params"] = index_params
    vector_store = Milvus(**kwargs)
    docs = vector_store.similarity_search(query, k=top_k)

    raw_docs = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in docs
    ]

    return {"raw_docs": raw_docs}


async def augment_node(state: AgentState) -> AgentState:
    """Augment the query response with additional information."""
    raw_docs = state.get("raw_docs") or []
    query = state.get("query") or ""
    citations = [{"title": d["metadata"]["doc_name"],
                  "url": d["metadata"]["doc_url"]} for d in raw_docs]

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.environ.get(
            "GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"),
        temperature=0,
    )
    resp = await model.ainvoke(
        [
            ("system", "You are a professional research assistant."),
            ("human", f"""
             ### ROLE ###
You are a professional research assistant. Your task is to answer the user's question using ONLY the provided context.

### CONTEXT ###
{raw_docs}

### INSTRUCTIONS ###
1. Use the provided context to answer the question as accurately as possible.
2. If the answer is not contained within the context, state: "I do not have enough information to answer this question."
3. Do not use any outside knowledge or provide information not found in the context.

### QUESTION ###
{query}

### ANSWER ###
""")],
    )
    response = resp.content

    return {"query_response": QueryResponse(response=response, citations=citations)}


def build_agent_graph() -> Any:
    """Single graph: route -> [upload: chunk->embed->insert | query: identify_language->translate_before->search->translate_after] -> END."""
    g = (
        StateGraph(AgentState)
        .add_node("route", route_node)
        .add_node("chunk", chunk_node)
        .add_node("embed", embed_node)
        .add_node("insert_and_index", insert_and_index_node)
        .add_node("identify_language", identify_language_node)
        .add_node("translate_before", translate_before_node)
        .add_node("retrieve", retrieve_node)
        .add_node("augment", augment_node)
        .add_node("translate_after", translate_after_node)
        .add_edge(START, "route")
        .add_conditional_edges("route", _route_path, {"chunk": "chunk", "retrieve": "identify_language"})
        .add_edge("chunk", "embed")
        .add_edge("embed", "insert_and_index")
        .add_edge("insert_and_index", END)
        .add_edge("identify_language", "translate_before")
        .add_edge("translate_before", "retrieve")
        .add_edge("retrieve", "augment")
        .add_edge("augment", "translate_after")
        .add_edge("translate_after", END)
    )
    return g.compile(name="agent")


agent_graph = build_agent_graph()
