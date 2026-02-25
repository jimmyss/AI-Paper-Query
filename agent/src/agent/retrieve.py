"""Retrieve subgraph: LLM+MCP translate → tools (optional) → retrieve → augment."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Literal

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langgraph.graph import START, END, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict, Annotated
from pymilvus import Collection
from pymilvus.exceptions import MilvusException

from agent.rag import _collection_name, _ensure_milvus_connection
from agent.types import QueryResponse, Language, ALLOWED_LANGUAGES

TOP_K = 2
MAX_REFLECTION_ITERS = 3

_HNSW_INDEX_PARAMS = {"index_type": "HNSW", "metric_type": "COSINE",
                      "params": {"M": 16, "efConstruction": 200}}
_HNSW_SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"ef": 64}}
_IVF_PQ_INDEX_PARAMS = {"index_type": "IVF_PQ", "metric_type": "COSINE",
                        "params": {"nlist": 256, "m": 8, "nbits": 8}}
_IVF_PQ_SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"nprobe": 32}}


@lru_cache(maxsize=1)
def _get_embeddings_model() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=os.environ.get(
            "GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"),
    )


@lru_cache(maxsize=1)
def _get_chat_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.environ.get(
            "GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"),
        temperature=0,
    )


def _index_and_search_params(index_algo: str) -> tuple[dict, dict]:
    """Return (index_params, search_params) for the given algorithm."""
    algo = (index_algo or "HNSW").strip().upper()
    if algo == "IVF_PQ":
        return _IVF_PQ_INDEX_PARAMS, _IVF_PQ_SEARCH_PARAMS
    return _HNSW_INDEX_PARAMS, _HNSW_SEARCH_PARAMS


class RetrieveState(TypedDict, total=False):
    """State for retrieve subgraph. Shares keys with AgentState."""
    messages: Annotated[list, add_messages]
    query: str
    index_algo: str
    language: Language
    languages: List[str]
    translated_query: str
    raw_docs: List[Dict[str, Any]]
    query_response: QueryResponse
    tools: List[Dict[str, Any]]
    top_k: int
    reflection_attempts: int
    fact_check_verdict: str
    fact_check_reason: str


async def translate_node(state: RetrieveState) -> Dict[str, Any]:
    """Run LLM with MCP tools to translate query to English.

    If the model returns tool_calls we route to tools; otherwise set translated_query
    and go to retrieve.
    """
    tools = state.get("tools") or []
    languages = state.get("languages") or list(ALLOWED_LANGUAGES)
    languages_norm = sorted(
        {str(code).lower().strip() for code in languages if str(code).strip()}
    )
    if not languages_norm:
        languages_norm = list(ALLOWED_LANGUAGES)

    query = (state.get("query") or "").strip()

    model = _get_chat_model().bind_tools(tools)

    # Build dynamic constraints section from MCP-advertised languages.
    langs_str = ", ".join(languages_norm)
    non_english = [code for code in languages_norm if code != "en"]
    non_english_str = ", ".join(non_english) if non_english else ""

    system_prompt = (
        "### ROLE ###\n"
        "You are a language routing assistant for a research QA system.\n"
        "\n"
        "### SUPPORTED LANGUAGES ###\n"
        f"- Use ONLY these languages: {langs_str}.\n"
        "\n"
        "### TASKS ###\n"
        "1. Detect the language of the user's query.\n"
        "2. If the query is already in English (language code 'en'):\n"
        "   - DO NOT call any tools.\n"
        "   - Treat the query language as 'en'.\n"
        "3. If the query is NOT in English:\n"
        "   - You MUST call the translate tool EXACTLY ONCE.\n"
        f"   - Set source_lang to ONE of: {non_english_str or 'the non-\"en\" supported languages'}.\n"
        "   - Set target_lang to 'en'.\n"
        "4. If the language is ambiguous or unsupported:\n"
        "   - Default to 'en'.\n"
        "   - DO NOT call the translate tool.\n"
        "\n"
        "### CONSTRAINTS ###\n"
        "- Never invent new language codes.\n"
        f"- Never use source_lang or target_lang outside {{{langs_str}}}.\n"
    )

    resp = await model.ainvoke(
        [
            ("system", system_prompt),
            ("human", query),
        ]
    )
    out_messages = [HumanMessage(content=query), resp]

    language = "en"
    if getattr(resp, "tool_calls", None):
        translated = state.get("query") or query
        tool_calls = getattr(resp, "tool_calls", []) or []
        first_call = tool_calls[0] if tool_calls else {}
        args = first_call.get("args", {}) if isinstance(
            first_call, dict) else {}
        detected = (args.get("source_lang") or "en").lower().strip()
        language = detected if detected in languages_norm else "en"
    else:
        translated = query

    return {"messages": out_messages, "translated_query": translated, "language": language}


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
    """Extract translated query from ToolMessage produced by ToolNode."""
    messages = state.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.content:
            content = msg.content
            translated = content.strip() if isinstance(
                content, str) else str(content).strip()
            if translated:
                return {"translated_query": translated}
    return {}


async def retrieve_node(state: RetrieveState) -> Dict[str, Any]:
    """Run similarity search directly against Milvus via pymilvus."""
    query = state.get("translated_query") or state.get("query") or ""
    if not query:
        return {"raw_docs": []}

    k = state.get("top_k") or TOP_K
    index_algo = (state.get("index_algo") or "HNSW").strip().upper()
    collection_name = _collection_name(index_algo)

    try:
        # Ensure Milvus connection and open collection
        _ensure_milvus_connection()
        collection = Collection(collection_name)

        # Embed query to a single vector
        embedding_model = _get_embeddings_model()
        query_embedding = embedding_model.embed_query(query)

        # Choose search params for the current index algorithm
        _, search_params = _index_and_search_params(index_algo)

        results = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=k,
            output_fields=["text", "doc_name",
                           "doc_url", "domain", "chunk_index"],
        )
    except MilvusException as e:
        # Surface a clear log and return empty results instead of crashing the graph.
        print(f"[ERROR] Milvus similarity_search failed: {e}")
        return {"raw_docs": []}

    hits = results[0] if results else []
    raw_docs: list[dict[str, Any]] = []
    for hit in hits:
        entity = hit.entity
        text = entity.get("text") or ""
        metadata = {
            "doc_name": entity.get("doc_name"),
            "doc_url": entity.get("doc_url"),
            "domain": entity.get("domain"),
            "chunk_index": entity.get("chunk_index"),
        }
        raw_docs.append({"page_content": text, "metadata": metadata})

    return {"raw_docs": raw_docs}


async def augment_node(state: RetrieveState) -> Dict[str, Any]:
    """Augment the query response with LLM-generated answer from context."""
    raw_docs = state.get("raw_docs") or []
    query = state.get("translated_query") or state.get("query") or ""
    citations: list[dict[str, str]] = []
    for d in raw_docs:
        citations.append(
            {"title": d["metadata"]["doc_name"], "url": d["metadata"]["doc_url"]})

    resp = await _get_chat_model().ainvoke(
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

    # Normalise model output to a plain string to keep QueryResponse.response typed as str.
    content = resp.content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text") or ""
                if text:
                    parts.append(str(text))
            elif part:
                parts.append(str(part))
        response = "\n".join(parts) if parts else ""
    else:
        response = str(content) if content is not None else ""

    return {"query_response": QueryResponse(response=response, citations=citations)}


async def reflection_node(state: RetrieveState) -> Dict[str, Any]:
    """Fact-check the LLM answer against retrieved context using an LLM critic.

    Behaviour:
    - Always call a secondary LLM to judge whether the answer is supported
      by the retrieved context only (even if the context is empty).
    - If the critic says the answer is not supported and we still have retries
      left (up to MAX_REFLECTION_ITERS), signal a retry with the same top_k.
    - If we are out of retries and the answer is not supported, replace the
      answer with an explicit "not enough information" message.
    """
    query_response = state.get("query_response") or {}
    response_text = (query_response.get("response") or "").strip()
    raw_docs = state.get("raw_docs") or []
    attempts = state.get("reflection_attempts") or 0
    query = (state.get("translated_query") or state.get("query") or "").strip()

    # Build a compact representation of the retrieved context for the critic.
    context_snippets: list[str] = []
    for i, d in enumerate(raw_docs, start=1):
        meta = d.get("metadata") or {}
        title = meta.get("doc_name") or ""
        url = meta.get("doc_url") or ""
        snippet = d.get("page_content") or ""
        context_snippets.append(
            f"[{i}] Title: {title}\nURL: {url}\nSnippet: {snippet}"
        )
    context_block = "\n\n".join(context_snippets)

    critic_prompt = (
        "### ROLE ###\n"
        "You are a fact-checking assistant for a retrieval-augmented QA system.\n"
        "\n"
        "### INPUTS ###\n"
        "You will be given:\n"
        "1) The user's question.\n"
        "2) The assistant's draft answer.\n"
        "3) A set of context snippets retrieved from documents.\n"
        "\n"
        "### TASK ###\n"
        "Decide whether the draft answer is fully supported by the context snippets.\n"
        "\n"
        "### RULES ###\n"
        "- Use ONLY the provided context snippets as evidence.\n"
        "- If any part of the answer relies on information that is not clearly present in the context, treat it as NOT SUPPORTED.\n"
        "- If the answer contradicts the context, treat it as NOT SUPPORTED.\n"
        "- If the answer is mostly guesswork or speculation, treat it as NOT SUPPORTED.\n"
        "- If the answer is well-grounded in the context, treat it as SUPPORTED.\n"
        "\n"
        "### OUTPUT FORMAT (STRICT JSON) ###\n"
        'Respond with a single JSON object of the form:\n'
        '  {\"verdict\": \"supported\" | \"not_supported\", \"reason\": \"<short explanation>\"}\n',
        "- Do not include any surrounding text, markdown, or commentary.\n"
    )

    # Call the LLM critic to fact-check the answer.
    try:
        critic_resp = await _get_chat_model().ainvoke(
            [
                ("system", critic_prompt),
                (
                    "human",
                    f"Question:\n{query}\n\nDraft Answer:\n{response_text}\n\nContext Snippets:\n{context_block}",
                ),
            ]
        )
        content = critic_resp.content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text") or ""
                    if text:
                        parts.append(str(text))
                elif part:
                    parts.append(str(part))
            text_output = "\n".join(parts) if parts else ""
        else:
            text_output = str(content) if content is not None else ""

        try:
            data = json.loads(text_output)
            verdict_raw = str(data.get("verdict", "")).strip()
            reason = str(data.get("reason", "")).strip()
        except json.JSONDecodeError:
            verdict_raw = text_output
            reason = ""

        verdict_norm = verdict_raw.lower().replace("-", "_")
    except Exception:
        # If the critic fails, fall back to treating the answer as supported to
        # avoid infinite loops or hard failures.
        verdict_norm = "supported"
        reason = ""

    if verdict_norm not in {"supported", "not_supported"}:
        verdict_norm = "supported"

    needs_retry = verdict_norm == "not_supported"

    if needs_retry and attempts < MAX_REFLECTION_ITERS - 1:
        return {
            "reflection_attempts": attempts + 1,
            "fact_check_verdict": verdict_norm,
            "fact_check_reason": reason,
        }

    # Either the answer looks good enough or we exhausted retries.
    # If we are out of retries and the critic says the answer is not supported,
    # replace the answer with an explicit "not enough information" message.
    if needs_retry and attempts >= MAX_REFLECTION_ITERS - 1:
        fallback_text = "I do not have enough information to answer this question."
        return {
            "reflection_attempts": attempts,
            "fact_check_verdict": verdict_norm,
            "fact_check_reason": reason,
            "query_response": {
                **query_response,
                "response": fallback_text,
            },
        }

    return {
        "reflection_attempts": attempts,
        "fact_check_verdict": verdict_norm,
        "fact_check_reason": reason,
    }


def _reflection_condition(state: RetrieveState) -> Literal["retry", "ok"]:
    """Route back to retrieve if reflection suggests retrying, else to translate_after."""
    attempts = state.get("reflection_attempts") or 0
    verdict = (state.get("fact_check_verdict")
               or "").strip().lower().replace("-", "_")

    # Primary signal: LLM-based fact-check verdict.
    if verdict in {"supported", "not_supported"}:
        needs_retry = verdict == "not_supported"
    else:
        # Fallback heuristic if verdict is missing: do not retry.
        needs_retry = False

    if needs_retry and attempts < MAX_REFLECTION_ITERS - 1:
        return "retry"
    return "ok"


async def translate_after_node(state: RetrieveState) -> Dict[str, Any]:
    """Translate the response back to the user's language via MCP, if needed."""
    query_response = state.get("query_response") or {}
    response_text = query_response.get("response", "")
    languages = state.get("languages") or list(ALLOWED_LANGUAGES)
    languages_norm = sorted(
        {str(code).lower().strip() for code in languages if str(code).strip()}
    )
    if not languages_norm:
        languages_norm = list(ALLOWED_LANGUAGES)

    language = (state.get("language") or "en").lower().strip()

    if language == "en" or not response_text or language not in languages_norm:
        return {}

    tools = state.get("tools") or []
    translate_tool = next(
        (t for t in tools if getattr(t, "name", None) == "translate_tool"),
        None,
    )
    if not translate_tool:
        return {}

    translated = await translate_tool.ainvoke({
        "text": response_text,
        "source_lang": "en",
        "target_lang": language,
    })
    # Normalise translate tool output into a plain text string.
    if isinstance(translated, list):
        parts: list[str] = []
        for part in translated:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text") or ""
                if text:
                    parts.append(str(text))
            elif part:
                parts.append(str(part))
        translated_text = "\n".join(parts) if parts else ""
    else:
        translated_text = str(translated) if translated is not None else ""

    return {"query_response": {**query_response, "response": translated_text}}


def build_retrieve_subgraph(tools: list, languages: List[str]) -> Any:
    """Build and compile the retrieve subgraph.

    Flow: inject_tools → translate (LLM+MCP) → [tools | retrieve] → after_tools → retrieve → augment → translate_after.
    """
    tool_node = ToolNode(tools)

    def inject_tools(state: RetrieveState) -> Dict[str, Any]:
        # Initialise tools, supported languages, and reflection bookkeeping.
        # If top_k / reflection_attempts are already in state (e.g. from a prior run),
        # do not overwrite them.
        out: Dict[str, Any] = {"tools": tools, "languages": languages}
        if "top_k" not in state:
            out["top_k"] = TOP_K
        if "reflection_attempts" not in state:
            out["reflection_attempts"] = 0
        return out

    g = (
        StateGraph(RetrieveState)
        .add_node("inject_tools", inject_tools)
        .add_node("translate", translate_node)
        .add_node("tools", tool_node)
        .add_node("after_tools", after_tools_node)
        .add_node("retrieve", retrieve_node)
        .add_node("augment", augment_node)
        .add_node("reflection", reflection_node)
        .add_node("translate_after", translate_after_node)
        .add_edge(START, "inject_tools")
        .add_edge("inject_tools", "translate")
        .add_conditional_edges("translate", _translate_tools_condition, {"tools": "tools", "retrieve": "retrieve"})
        .add_edge("tools", "after_tools")
        .add_edge("after_tools", "retrieve")
        .add_edge("retrieve", "augment")
        .add_edge("augment", "reflection")
        .add_conditional_edges("reflection", _reflection_condition, {"retry": "retrieve", "ok": "translate_after"})
        .add_edge("translate_after", END)
    )
    return g.compile()
