"""LangGraph single-node graph template and upload indexing workflow."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Literal

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_milvus import Milvus
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, END, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict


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
QUERY_TOP_K = 5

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
    k: int
    raw_docs: List[Dict[str, Any]]
    results: List[Dict[str, Any]]


def _route_path(state: AgentState) -> Literal["chunk", "search"]:
    """After route node: go to chunk (upload) or search (query)."""
    if state.get("routed") is not None:
        return "chunk"
    return "search"


async def route_node(state: AgentState) -> Dict[str, Any]:
    """Dispatch: normalize upload items into routed, or query into query+k."""
    if state.get("type") == "query":
        query = (state.get("query") or "").strip()
        k = state.get("k")
        if k is None or k < 1:
            k = QUERY_TOP_K
        k = min(k, 20)
        return {"query": query, "k": k}
    # upload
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
        content = doc.get("content", b"")
        text = content.decode("utf-8", errors="replace")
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


async def translate_node(state: AgentState) -> Dict[str, Any]:
    """Placeholder translate node: prints and passes state through."""
    print("Translation")
    return {}


async def search_node(state: AgentState) -> Dict[str, Any]:
    """Build vector store and run similarity search."""
    query = state.get("query") or ""
    k = state.get("k") or QUERY_TOP_K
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
    docs = vector_store.similarity_search(query, k=k)
    raw_docs = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in docs
    ]
    return {"raw_docs": raw_docs}


def build_agent_graph() -> Any:
    """Single graph: route -> [upload: chunk->embed->insert | query: translate_before->search->translate_after] -> END."""
    g = (
        StateGraph(AgentState)
        .add_node("route", route_node)
        .add_node("chunk", chunk_node)
        .add_node("embed", embed_node)
        .add_node("insert_and_index", insert_and_index_node)
        .add_node("translate_before", translate_node)
        .add_node("search", search_node)
        .add_node("translate_after", translate_node)
        .add_edge(START, "route")
        .add_conditional_edges("route", _route_path, {"chunk": "chunk", "search": "translate_before"})
        .add_edge("chunk", "embed")
        .add_edge("embed", "insert_and_index")
        .add_edge("insert_and_index", END)
        .add_edge("translate_before", "search")
        .add_edge("search", "translate_after")
        .add_edge("translate_after", END)
    )
    return g.compile(name="agent")


agent_graph = build_agent_graph()
