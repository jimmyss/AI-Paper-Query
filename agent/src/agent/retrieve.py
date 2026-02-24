"""Retrieve subgraph: LLM+MCP translate → tools (optional) → retrieve → augment."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Literal

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_milvus import Milvus
from langgraph.graph import START, END, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict, Annotated

from agent.rag import _get_milvus_connection_args
from agent.types import QueryResponse, Language

TOP_K = 2


class RetrieveState(TypedDict, total=False):
    """State for retrieve subgraph. Shares keys with AgentState."""
    messages: Annotated[list, add_messages]
    query: str
    language: Language
    translated_query: str
    raw_docs: List[Dict[str, Any]]
    query_response: QueryResponse
    tools: List[Dict[str, Any]]


def _make_inject_tools_node(tools_list: list) -> Any:
    """Returns a node that injects the MCP tools list into state."""

    def inject_tools_node(state: RetrieveState) -> Dict[str, Any]:
        return {"tools": tools_list}

    return inject_tools_node


async def translate_node(state: RetrieveState) -> Dict[str, Any]:
    """Run LLM with MCP tools to translate query to English.

    If the model returns tool_calls we route to tools; otherwise set translated_query
    and go to retrieve.
    """
    tools = state.get("tools") or []
    query = (state.get("query") or "").strip()

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.environ.get(
            "GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"),
        temperature=0,
    ).bind_tools(tools)

    resp = await model.ainvoke(
        [
            ("system", "You are a professional language expert. Your job is to identify the language of the query and if the language is not English, use the following tools to translate the query to English."),
            ("human", query),
        ]
    )
    out_messages = [HumanMessage(content=query), resp]
    if getattr(resp, "tool_calls", None):
        translated = state.get("query") or ""
    else:
        raw = getattr(resp, "content", "") or ""
        translated = raw.strip() if isinstance(raw, str) else (query or "")
    return {"messages": out_messages, "translated_query": translated or query}


def _translate_tools_condition(state: RetrieveState) -> Literal["tools", "retrieve"]:
    """Route to tools if last message has tool_calls, else to retrieve."""
    messages = state.get("messages") or []
    if not messages:
        return "retrieve"
    last = messages[-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "retrieve"


async def after_tools_node(state: RetrieveState) -> Dict[str, Any]:
    """Pass-through after tool execution."""
    return {}


async def retrieve_node(state: RetrieveState) -> Dict[str, Any]:
    """Build vector store and run similarity search."""
    query = state.get("translated_query") or state.get("query") or ""
    if not query:
        return {"raw_docs": []}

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
    kwargs: Dict[str, Any] = {
        "embedding_function": embeddings,
        "collection_name": collection_name,
        "connection_args": connection_args,
        "drop_old": False,
    }
    if index_params:
        kwargs["index_params"] = index_params
    vector_store = Milvus(**kwargs)
    docs = vector_store.similarity_search(query, k=TOP_K)
    raw_docs = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in docs
    ]
    return {"raw_docs": raw_docs}


async def augment_node(state: RetrieveState) -> Dict[str, Any]:
    """Augment the query response with LLM-generated answer from context."""
    raw_docs = state.get("raw_docs") or []
    query = state.get("query") or ""
    citations = [
        {"title": d["metadata"]["doc_name"], "url": d["metadata"]["doc_url"]}
        for d in raw_docs
    ]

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
"""),
        ],
    )
    response = resp.content
    return {"query_response": QueryResponse(response=response, citations=citations)}


def _find_translate_tool(tools: list):
    """Return the MCP translate tool, or None."""
    for t in tools:
        if "translate" in (getattr(t, "name", "") or "").lower():
            return t
    return None


def _make_translate_after_node(translate_tool) -> Any:
    """Node that translates the response back to the user's language via MCP."""

    async def translate_after_node(state: RetrieveState) -> Dict[str, Any]:
        query_response = state.get("query_response") or {}
        response_text = query_response.get("response", "")
        language = (state.get("language") or "en").lower().strip()

        if language == "en" or not response_text or not translate_tool:
            return {}

        translated = await translate_tool.ainvoke({
            "text": response_text,
            "source_lang": "en",
            "target_lang": language,
        })
        return {"query_response": {**query_response, "response": translated}}

    return translate_after_node


def build_retrieve_subgraph(tools: list) -> Any:
    """Build and compile the retrieve subgraph.

    Flow: inject_tools → translate (LLM+MCP) → [tools | retrieve] → after_tools → retrieve → augment → translate_after.
    """
    tool_node = ToolNode(tools)
    inject_tools = _make_inject_tools_node(tools)
    translate_after = _make_translate_after_node(_find_translate_tool(tools))

    g = (
        StateGraph(RetrieveState)
        .add_node("inject_tools", inject_tools)
        .add_node("translate", translate_node)
        .add_node("tools", tool_node)
        .add_node("after_tools", after_tools_node)
        .add_node("retrieve", retrieve_node)
        .add_node("augment", augment_node)
        .add_node("translate_after", translate_after)
        .add_edge(START, "inject_tools")
        .add_edge("inject_tools", "translate")
        .add_conditional_edges("translate", _translate_tools_condition, {"tools": "tools", "retrieve": "retrieve"})
        .add_edge("tools", "after_tools")
        .add_edge("after_tools", "retrieve")
        .add_edge("retrieve", "augment")
        .add_edge("augment", "translate_after")
        .add_edge("translate_after", END)
    )
    return g.compile()
