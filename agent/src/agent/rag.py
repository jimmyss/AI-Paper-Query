"""RAG workflow: indexing subgraph (chunk → embed → insert)."""

from __future__ import annotations

import os
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_milvus import Milvus
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, END, StateGraph
from typing_extensions import TypedDict

from agent.types import UploadItem

CHUNK_SIZE = 600
CHUNK_OVERLAP = 20

TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
)


class IndexingState(TypedDict, total=False):
    """State for indexing subgraph. Shares documents/chunks with AgentState."""
    documents: List[Any]
    chunks: List[Dict[str, Any]]


def _get_milvus_connection_args() -> Dict[str, Any]:
    """Milvus connection: uri for Lite, or host/port for server."""
    uri = os.environ.get("MILVUS_URI", "")
    if uri:
        return {"uri": uri}
    return {
        "host": os.environ.get("MILVUS_HOST", "127.0.0.1"),
        "port": int(os.environ.get("MILVUS_PORT", "19530")),
    }


async def chunk_node(state: IndexingState) -> Dict[str, Any]:
    """Chunk document content using LangChain RecursiveCharacterTextSplitter (600/20)."""
    documents = state.get("documents") or []
    chunks = []
    for doc in documents:
        content = doc.get("content", "")
        text = content.decode("utf-8") if isinstance(content, bytes) else (content or "")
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


async def embed_node(state: IndexingState) -> Dict[str, Any]:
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


async def insert_and_index_node(state: IndexingState) -> Dict[str, Any]:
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


def build_index_subgraph():
    """Build and compile the index subgraph (chunk → embed → insert_and_index)."""
    g = (
        StateGraph(IndexingState)
        .add_node("chunk", chunk_node)
        .add_node("embed", embed_node)
        .add_node("insert_and_index", insert_and_index_node)
        .add_edge(START, "chunk")
        .add_edge("chunk", "embed")
        .add_edge("embed", "insert_and_index")
        .add_edge("insert_and_index", END)
    )
    return g.compile()
