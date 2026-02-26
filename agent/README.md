# Research Assistant Agent

LangGraph-based agent that indexes PDF papers and answers questions over them. It exposes an HTTP API used by the Streamlit app and supports two flows: **upload** (chunk, embed, store in Milvus) and **query** (optional translation via MCP, retrieval, LLM answer with citations and fact-check).

## Features

- **Upload:** PDFs with domain (AI, Security, Other) and URL per file; chunking, Gemini embeddings, and indexing into Milvus with **HNSW** or **IVF_PQ**.
- **Query:** Natural-language questions in **English, Spanish, French, or Italian**; optional translation via MCP; retrieval from Milvus; Gemini-generated answer with citations and a reflection/fact-check step.

## Dependencies

- **Gemini:** Embeddings and chat (`GOOGLE_API_KEY` or `GEMINI_API_KEY`).
- **Milvus:** Vector store. Unset → Milvus Lite (local `./milvus.db`). For a server, set `MILVUS_HOST` and `MILVUS_PORT`.
- **MCP translator (optional):** For non-English queries, the agent calls an MCP translation tool. Default URL: `http://localhost:9000/mcp` (`MCP_TOOL_URL`).

## Setup

1. From the `agent` directory, create a virtual environment and install the package in editable mode (and the LangGraph CLI if you use Studio):

   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -e .
   pip install "langgraph-cli[inmem]"   # optional, for langgraph dev / Studio
   ```

2. Copy `.env.example` to `.env` and set at least:
   - `GOOGLE_API_KEY` or `GEMINI_API_KEY` for Gemini.
   - Optionally `MCP_TOOL_URL` if the translator MCP server is not at `http://localhost:9000/mcp`.
   - Optionally `MILVUS_URI` / `MILVUS_HOST` / `MILVUS_PORT` if not using Milvus Lite.
   - Optionally LangSmith keys for tracing.

## Run

**HTTP API (FastAPI)** – from the `agent` directory:

```bash
uvicorn server.server:app --host 0.0.0.0 --port 8001
```

The API listens on port **8001**: `GET /health`, `POST /upload`, `POST /query`. The Streamlit app uses `AGENT_BASE_URL=http://localhost:8001` by default.

**LangGraph Studio (optional)** – for local graph debugging:

```bash
langgraph dev
```

See [LangGraph Server](https://langchain-ai.github.io/langgraph/tutorials/langgraph-platform/local-server/) for details.

## Project layout

- `src/agent/graph.py` – Main LangGraph: route → **index** subgraph (upload) or **retrieve** subgraph (query).
- `src/agent/rag.py` – Index subgraph: chunk → embed (Gemini) → insert into Milvus.
- `src/agent/retrieve.py` – Retrieve subgraph: translate (MCP) → retrieve → LLM answer + reflection/citations.
- `src/agent/types.py` – Shared types (domains, languages, index algos, `QueryResponse`, etc.).
- `src/server/server.py` – FastAPI app: `/health`, `/upload`, `/query`.
- `langgraph.json` – LangGraph Server config (graph entrypoint).
