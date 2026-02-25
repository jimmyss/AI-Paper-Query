"""RAG workflow: indexing subgraph (chunk → embed → insert)."""

from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Any, Dict, List

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, END, StateGraph
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)
from typing_extensions import TypedDict


CHUNK_SIZE = 600
CHUNK_OVERLAP = 20
# gemini-embedding-001 outputs 3072-dim vectors by default
EMBEDDING_DIM = 3072
_MILVUS_ALIAS = "default"

TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
)


@lru_cache(maxsize=1)
def _get_embeddings_model() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=os.environ.get(
            "GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"),
    )


def _ensure_milvus_connection() -> None:
    """Connect to Milvus only if not already connected."""
    if not connections.has_connection(_MILVUS_ALIAS):
        connections.connect(
            alias=_MILVUS_ALIAS,
            host=os.environ.get("MILVUS_HOST"),
            port=os.environ.get("MILVUS_PORT"),
        )


COLLECTION_BASE = "research_docs"


def _collection_name(index_algo: str) -> str:
    """Table name: research_docs + '_' + algo name (lowercase)."""
    algo = (index_algo or "HNSW").strip().upper()
    suffix = "hnsw" if algo == "HNSW" else "ivf_pq"
    return f"{COLLECTION_BASE}_{suffix}"


class IndexingState(TypedDict, total=False):
    """State for indexing subgraph. Shares documents/chunks with AgentState."""
    documents: List[Any]
    chunks: List[Dict[str, Any]]
    embeddings: List[List[float]]
    collection: Collection
    index_time_s: float
    index_algo: str


def _create_collection_schema() -> CollectionSchema:
    """Create schema compatible with pymilvus (pk, vector, text + metadata)."""
    fields = [
        FieldSchema(
            name="id",
            dtype=DataType.INT64,
            is_primary=True,
            max_length=255,
            auto_id=True,
        ),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR,
                    dim=EMBEDDING_DIM),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="doc_name", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="domain", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="doc_url", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
    ]
    return CollectionSchema(fields=fields, description="Research docs chunks")


def chunk_node(state: IndexingState) -> Dict[str, Any]:
    """Chunk document content using LangChain RecursiveCharacterTextSplitter (600/20)."""
    documents = state.get("documents") or []
    chunks = []
    for doc in documents:
        text = doc.get("content", "")
        doc_name = doc.get("name", "")
        domain = doc.get("domain", "Other")
        doc_url = (doc.get("url") or "").strip()
        split_texts = TEXT_SPLITTER.split_text(text)
        for i, piece in enumerate(split_texts):
            chunks.append({
                "doc_name": doc_name,
                "domain": domain,
                "chunk_index": i,
                "text": piece,
                "doc_url": doc_url,
            })

    return {"chunks": chunks}


async def embed_node(state: IndexingState) -> Dict[str, Any]:
    """Embed chunks using the cached Gemini embeddings model."""
    chunks = state.get("chunks") or []
    texts = [d["text"] for d in chunks]
    embeddings_list = _get_embeddings_model().embed_documents(texts)
    return {"embeddings": embeddings_list}


async def insert_node(state: IndexingState) -> Dict[str, Any]:
    """Insert chunks into Milvus via pymilvus."""

    _ensure_milvus_connection()

    index_algo = state.get("index_algo") or "HNSW"
    collection_name = _collection_name(index_algo)

    if not utility.has_collection(collection_name):
        collection = Collection(
            collection_name, schema=_create_collection_schema())
    else:
        collection = Collection(collection_name)

    chunks = state.get("chunks") or []
    embeddings = state.get("embeddings") or []

    texts = [d["text"] for d in chunks]
    doc_names = [d["doc_name"] for d in chunks]
    domains = [d["domain"] for d in chunks]
    doc_urls = [d["doc_url"] for d in chunks]
    chunk_indices = [d["chunk_index"] for d in chunks]

    # Schema order (id auto_id): embedding, text, doc_name, domain, doc_url, chunk_index
    vectors = [list(emb) for emb in embeddings]
    collection.insert([vectors, texts, doc_names,
                      domains, doc_urls, chunk_indices])
    collection.flush()

    return {"collection": collection}


def _index_params_for_algo(index_algo: str) -> dict:
    """Index params for HNSW or IVF_PQ."""
    algo = (index_algo or "HNSW").strip().upper()
    if algo == "IVF_PQ":
        return {
            "index_type": "IVF_PQ",
            "metric_type": "COSINE",
            "params": {"nlist": 256, "m": 8, "nbits": 8},
        }
    return {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 200},
    }


async def index_node(state: IndexingState) -> Dict[str, Any]:
    """Index the collection."""
    collection = state.get("collection") or []
    index_algo = state.get("index_algo") or "HNSW"
    index_params = _index_params_for_algo(index_algo)

    t0 = time.perf_counter()
    existing_indexes = collection.indexes
    already_indexed = any(
        idx.field_name == "embedding" for idx in existing_indexes
    )
    if not already_indexed:
        collection.create_index(field_name="embedding",
                                index_params=index_params)
        collection_name = _collection_name(index_algo)
        utility.wait_for_index_building_complete(collection_name)

    index_time_s = time.perf_counter() - t0
    print(f"Indexing time: {index_time_s} seconds")

    try:
        collection.load()
        results = collection.query(
            expr="chunk_index >= 0",
            output_fields=["doc_name", "chunk_index", "text"],
            limit=1,
            offset=max(0, collection.num_entities - 1),
        )
        if results:
            last = results[0]
            print(f"[DEBUG] Last chunk: doc={last['doc_name']} chunk_index={last['chunk_index']} text_preview={last['text'][:120]!r}")
        else:
            print("[DEBUG] collection.load() succeeded but query returned no rows")
    except Exception as e:
        print(f"[DEBUG] load/query failed: {e}")

    return {"index_time_s": index_time_s}


def build_index_subgraph():
    """Build and compile the index subgraph (chunk → embed → insert → index)."""
    g = (
        StateGraph(IndexingState)
        .add_node("chunk", chunk_node)
        .add_node("embed", embed_node)
        .add_node("insert", insert_node)
        .add_node("index", index_node)
        .add_edge(START, "chunk")
        .add_edge("chunk", "embed")
        .add_edge("embed", "insert")
        .add_edge("insert", "index")
        .add_edge("index", END)
    )
    return g.compile()
