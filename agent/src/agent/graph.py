"""Main agent graph: route → index subgraph (upload) | retrieve subgraph (query)."""

from __future__ import annotations

import os
import asyncio
import logging
from typing import Annotated, Any, Dict, List, Literal

from langgraph.graph import START, END, StateGraph, add_messages
from typing_extensions import TypedDict, Optional
from langchain_mcp_adapters.client import MultiServerMCPClient

from agent.rag import build_index_subgraph
from agent.retrieve import build_retrieve_subgraph
from agent.types import QueryResponse, UploadItem, ALLOWED_DOMAINS
from agent.types import Language, ALLOWED_LANGUAGES
from agent.types import Type
from agent.types import IndexAlgo

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    """Unified state for upload (index) and query pipelines."""

    # dispatch: "upload" or "query"
    type: Type

    # message history for query path (used by translate_node, ToolNode, and final response)
    messages: Annotated[list, add_messages]

    # upload path
    documents: List[UploadItem]

    chunks: List[Dict[str, Any]]

    # upload path result (set by index subgraph)
    index_time_s: float

    # query path
    query: str

    # index algorithm: HNSW or IVF_PQ (used for upload and query)
    index_algo: IndexAlgo

    # user's requested language, e.g. "es" (defaults to "en")
    language: Language
    translated_query: str  # query translated to English for vector search
    raw_docs: List[Dict[str, Any]]
    query_response: QueryResponse
    tools: List[Dict[str, Any]]


def _route_path(state: AgentState) -> Literal["upload", "retrieve"]:
    """After route node: go to upload subgraph or retrieve (query)."""
    if state.get("type") == "upload":
        return "upload"

    elif state.get("type") == "query":
        return "retrieve"

    raise ValueError(f"Invalid operation type: {state.get('type')}")


async def route_node(state: AgentState) -> Dict[str, Any]:
    """Dispatch: normalize upload items into documents, or query into query."""
    operation_type = state.get("type")

    # query
    if operation_type == "query":
        query = state.get("query")
        if not query:
            raise ValueError("Query is required")
        index_algo = state.get("index_algo") or "HNSW"
        return {"query": query, "index_algo": index_algo}

    # upload
    elif operation_type == "upload":
        documents = state.get("documents")
        if not documents:
            raise ValueError("Documents are required")

        for document in documents:
            domain = document.get("domain")
            if not domain or domain not in ALLOWED_DOMAINS:
                raise ValueError(f"Invalid domain: {domain}")
            url = document.get("url")
            if not url or not (isinstance(url, str) and url.strip()):
                raise ValueError("Each document must have a non-empty url")

        index_algo = state.get("index_algo") or "HNSW"
        return {"documents": documents, "index_algo": index_algo}

    raise ValueError(f"Invalid operation type: {operation_type}")


async def build_agent_graph() -> Any:
    """Build main graph: route → index subgraph (upload) | retrieve subgraph (query)."""
    mcp_url = os.getenv("MCP_TOOL_URL", "http://localhost:9000/mcp")

    client = MultiServerMCPClient(
        {
            "translator_tools": {
                "transport": "http",
                "url": mcp_url,
            }
        }
    )

    tools = await client.get_tools()

    # Derive supported languages from MCP tool metadata, falling back to static defaults.
    supported_languages: List[str] = list(ALLOWED_LANGUAGES)
    for t in tools:
        name = (getattr(t, "name", "") or "").lower()
        if "translate" not in name:
            continue
        meta: Dict[str, Any] = getattr(t, "metadata", {}) or {}
        langs = meta.get("supported_languages") or meta.get(
            "supportedLanguages") or []
        if isinstance(langs, (list, tuple, set)):
            norm = sorted(
                {
                    str(code).lower().strip()
                    for code in langs
                    if str(code).strip()
                }
            )
            if norm:
                supported_languages = norm
        break
    index_subgraph = build_index_subgraph()
    retrieve_subgraph = build_retrieve_subgraph(tools, supported_languages)

    g = (
        StateGraph(AgentState)
        .add_node("route", route_node)
        .add_node("index", index_subgraph)
        .add_node("retrieve", retrieve_subgraph)
        .add_edge(START, "route")
        .add_conditional_edges("route", _route_path, {"upload": "index", "retrieve": "retrieve"})
        .add_edge("index", END)
        .add_edge("retrieve", END)
    )
    return g.compile()


# ----------------------------
# Cached graph instance; build at import when no event loop (langgraph dev).
# When uvicorn imports us, loop is already running so we build lazily in get_graph().
# ----------------------------

def _build_graph_sync() -> Optional[Any]:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(build_agent_graph())
    return None


_GRAPH: Optional[Any] = _build_graph_sync()
graph = _GRAPH  # Export for langgraph.json


async def get_graph() -> Any:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = await build_agent_graph()
    return _GRAPH


async def run_agent_async(state: AgentState) -> Dict[str, Any]:
    graph = await get_graph()

    out = await graph.ainvoke(state)

    return out


def run_agent(user_query: str) -> str:
    """Sync wrapper (handy for scripts)."""
    return asyncio.run(run_agent_async({"query": user_query, "type": "query"}))


if __name__ == "__main__":
    q = "Rewrite this resume bullet for a Data Engineer role: 'worked on pipelines and data stuff for the team'"
    print(run_agent(q))
