# Agent Architecture

This document describes the LangGraph-based research assistant agent: what it does, how it is structured, what environment variables it requires, and what external services it calls.

---

## Overview

The agent is a **FastAPI + LangGraph** service (port **8001**) that handles two operations:

- **Upload**: Chunk, embed, and index documents into a Milvus vector database
- **Query**: Translate, retrieve, augment, fact-check, and translate back a user's question

A single `StateGraph` routes between these two subgraphs based on the `type` field of incoming requests.

---

## Graph Structure

### Main Graph (`src/agent/graph.py`)

```
START → route_node → upload_subgraph | retrieve_subgraph → END
```

`route_node` reads `state.type`:
- `"upload"` → indexing subgraph
- `"query"` → retrieval subgraph

It also sets `index_algo = "HNSW"` as default if not provided.

---

### Upload / Indexing Subgraph (`src/agent/rag.py`)

```
START → chunk_node → embed_node → insert_node → index_node → END
```

| Node | Description |
|------|-------------|
| `chunk_node` | Splits documents with `RecursiveCharacterTextSplitter` (600 chars, 20 overlap) |
| `embed_node` | Generates 3072-dim embeddings using `gemini-embedding-001` |
| `insert_node` | Inserts chunks into Milvus; creates collection if it does not exist |
| `index_node` | Builds a vector index (HNSW or IVF_PQ) and loads the collection |

**Collection naming**: `research_docs_hnsw` or `research_docs_ivf_pq` depending on `index_algo`.

**Milvus schema fields**: `id` (auto), `embedding` (3072-dim), `text`, `doc_name`, `domain`, `doc_url`, `chunk_index`.

---

### Retrieve / Query Subgraph (`src/agent/retrieve.py`)

```
START → inject_tools → translate → [tool_calls?] → tools → after_tools
      → retrieve → augment → reflection → [pass?] → translate_after → END
                                         [fail?] → retrieve (retry, max 3)
```

| Node | Description |
|------|-------------|
| `inject_tools` | Loads MCP tools, resolves supported languages, resets reflection counter |
| `translate` | LLM detects query language; calls MCP `translate_tool` if not English |
| `tools` | `ToolNode` that executes the MCP tool call |
| `after_tools` | Extracts translated query from the `ToolMessage` |
| `retrieve` | Embeds translated query; similarity-searches Milvus (top-k=2) |
| `augment` | Sends retrieved context + query to `gemini-2.5-flash`; builds citations |
| `reflection` | Secondary LLM critic validates answer against context; retries up to 3× |
| `translate_after` | Translates final answer back to user's language via MCP if needed |

---

## API Endpoints

All endpoints are served by FastAPI via `uvicorn` on **port 8001**.

### `GET /health`

Liveness / readiness probe.

**Response 200:**
```json
{ "status": "ok" }
```

---

### `POST /upload`

Index one or more documents.

**Request**: `multipart/form-data`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `files` | file[] | yes | PDF or UTF-8 text files |
| `domains` | string (JSON array) | yes | One domain per file: `"AI"`, `"Security"`, or `"Other"` |
| `urls` | string (JSON array) | yes | One source URL per file |
| `index_algo` | string | no | `"HNSW"` (default) or `"IVF_PQ"` |

**Response 201:**
```json
{
  "uploaded": [
    { "file": "paper.pdf", "domain": "AI", "url": "https://..." }
  ],
  "index_time_s": 3.14
}
```

**Error 400**: invalid/missing domains, urls, or index_algo.

---

### `POST /query`

Query the indexed documents.

**Request**: `application/json`

```json
{
  "query": "What is AI safety?",
  "language": "en",
  "index_algo": "HNSW"
}
```

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `query` | yes | — | User question (any supported language) |
| `language` | no | `"en"` | `"en"`, `"es"`, `"fr"`, or `"it"` |
| `index_algo` | no | `"HNSW"` | `"HNSW"` or `"IVF_PQ"` |

**Response 200:**
```json
{
  "query": "What is AI safety?",
  "query_response": {
    "response": "AI safety is ...",
    "citations": [
      { "title": "paper.pdf", "url": "https://..." }
    ]
  }
}
```

**Error 400**: empty query or invalid index_algo.

---

## Environment Variables

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `GOOGLE_API_KEY` | yes | — | Google API key for Gemini embeddings and chat |
| `GEMINI_API_KEY` | alt | — | Accepted as alias for `GOOGLE_API_KEY` |
| `MILVUS_HOST` | yes | — | Hostname of the Milvus vector DB |
| `MILVUS_PORT` | yes | — | Port of the Milvus vector DB |
| `MCP_TOOL_URL` | yes | `http://localhost:9000/mcp` | Full URL of the MCP translation tool server |

These are loaded from the `.env` file (referenced by `langgraph.json`).

---

## External Services

| Service | Address | Protocol | Purpose |
|---------|---------|---------|---------|
| **MCP Tool Server** | `$MCP_TOOL_URL` | HTTP (MCP/SSE) | `translate_tool` — detects language and translates text |
| **Gemini API** | `generativelanguage.googleapis.com` | HTTPS (SDK) | `gemini-embedding-001` for embeddings; `gemini-2.5-flash` for chat and reflection |
| **Milvus** | `$MILVUS_HOST:$MILVUS_PORT` | Native TCP | Vector storage, indexing (HNSW / IVF_PQ), similarity search |

In the Kubernetes cluster the defaults are:
- Agent: `http://agent.research-assistant.svc.cluster.local:8001`
- MCP server: `http://mcp-server.research-assistant.svc.cluster.local:9000/mcp`

---

## Indexing Algorithms

### HNSW (default)

| Parameter | Value |
|-----------|-------|
| Index `M` | 16 |
| Index `efConstruction` | 200 |
| Search `ef` | 64 |
| Metric | COSINE |
| Collection | `research_docs_hnsw` |

### IVF_PQ

| Parameter | Value |
|-----------|-------|
| Index `nlist` | 256 |
| Index `m` | 8 |
| Index `nbits` | 8 |
| Search `nprobe` | 32 |
| Metric | COSINE |
| Collection | `research_docs_ivf_pq` |

---

## Models

| Model | Usage |
|-------|-------|
| `gemini-embedding-001` | Embeds document chunks and query text (3072-dim) |
| `gemini-2.5-flash` (temp=0) | Generates answers from retrieved context |
| `gemini-2.5-flash` (temp=0) | Reflection / fact-check critic |

---

## Reflection / Fact-Checking

After answer generation, a secondary LLM critic checks whether the answer is supported by the retrieved context. If not, the subgraph retries from `retrieve`. Maximum **3 retries**; after that the agent returns:

> "I do not have enough information to answer this question."

---

## Supported Languages

Dynamically resolved from MCP tool metadata at query time. Defaults:

- `en` — English
- `es` — Spanish
- `fr` — French
- `it` — Italian

If a query arrives in a non-English language the agent translates it to English before retrieval, then translates the answer back to the original language.

---

## Supported Domains

Documents must be tagged with one of:

- `AI`
- `Security`
- `Other`

---

## LangGraph Configuration (`langgraph.json`)

```json
{
  "graphs": { "agent": "./src/agent/graph.py:graph" },
  "env": ".env",
  "image_distro": "wolfi"
}
```

The exported `graph` variable is the compiled `StateGraph` used both for the LangGraph runtime and for the FastAPI server.

---

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `fastapi` + `uvicorn` | HTTP API server |
| `langgraph` | Graph orchestration |
| `langchain-google-genai` | Gemini embeddings and chat |
| `pymilvus` | Milvus client |
| `langchain-mcp-adapters` | MCP tool integration |
| `langchain-text-splitters` | Document chunking |
| `pypdf` / `pymupdf` | PDF text extraction |
| `pydantic` | Request / response validation |
| `python-multipart` | Multipart file upload parsing |
