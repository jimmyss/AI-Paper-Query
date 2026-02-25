# Streamlit Frontend

This document describes the Streamlit web application (`streamlit-app/`) that provides the user interface for the Research Assistant Agent.

---

## Overview

The app lets users:

1. **Upload** PDF papers and tag them with a domain and source URL for indexing
2. **Query** the indexed papers in natural language (English, Spanish, French, or Italian)
3. **View** generated answers with clickable citations

All backend work is delegated to the LangGraph agent service via REST.

---

## File Structure

```
streamlit-app/
├── app.py                   # Entry point, page layout, session state init
├── components/
│   ├── upload_section.py    # File upload UI
│   ├── query_section.py     # Query input UI
│   └── results_section.py   # Answer + citations display
└── utils/
    └── api_client.py        # HTTP client wrapper for the agent API
```

---

## Components

### `app.py` — Main Entry Point

- Sets page title to "Research Assistant Agent" (centered layout, sidebar collapsed)
- Renders a global **index algorithm selector** (`HNSW` / `IVF_PQ`) stored in `st.session_state.index_algo`
- Initialises session state and orchestrates the three section renders
- When `query_submitted=True`, calls `submit_query()` and passes results to the results section

### `components/upload_section.py` — `render_upload_section()`

- Multi-file PDF uploader
- Per-file dropdowns: domain (`AI`, `Security`, `Other`)
- Per-file text inputs: source URL
- **Upload all** button (disabled until all URLs are filled)
- After a successful upload, appends metadata to `st.session_state.uploaded_papers` and shows last index time

### `components/query_section.py` — `render_query_section()`

- Textarea (height=100) with placeholder "Type your question here…"
- Help text: "You can ask questions in English, Spanish, French, or Italian."
- **Submit Query** button — sets `current_query`, `query_submitted=True`, clears prior result, reruns

### `components/results_section.py` — `render_results_section(response)`

- Renders `response["response"]` under an "Answer" subheading
- Renders `response["citations"]` under a "Citations" subheading as a numbered list of markdown links
- Handles missing or malformed citations gracefully

---

## API Calls

All calls are made by `utils/api_client.py` using the `requests` library.

**Base URL**: read from `AGENT_BASE_URL` env var (default `http://localhost:8001`).

### `POST /upload`

Called by `upload_papers()`.

**Request**: `multipart/form-data`

| Field | Type | Description |
|-------|------|-------------|
| `files` | file[] | PDF files (`application/pdf`) |
| `domains` | string (JSON array) | One domain per file |
| `urls` | string (JSON array) | One source URL per file |
| `index_algo` | string | `"HNSW"` or `"IVF_PQ"` |

**Timeout**: 120 s

**Return**:
```python
{"ok": True, "index_time_s": float}   # success
{"ok": False}                          # failure
```

### `POST /query`

Called by `submit_query()`.

**Request**: `application/json`
```json
{
  "query": "What is AI safety?",
  "language": "en",
  "index_algo": "HNSW"
}
```

**Timeout**: 30 s

**Return** (`QueryResponse` TypedDict):
```python
{
    "response": "AI safety is ...",
    "citations": [
        {"title": "paper.pdf", "url": "https://..."}
    ]
}
```

On connection failure, returns an error response with text "Unable to reach the agent. Is it running?"

---

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `AGENT_BASE_URL` | `http://localhost:8001` | Base URL of the agent REST API |

In Kubernetes: `http://agent.research-assistant.svc.cluster.local:8001`

---

## Session State

| Key | Type | Purpose |
|-----|------|---------|
| `index_algo` | str | Selected indexing algorithm (`"HNSW"` / `"IVF_PQ"`) |
| `uploaded_papers` | list[dict] | Metadata for successfully uploaded papers |
| `current_query` | str | Active query text |
| `query_submitted` | bool | Triggers query execution on rerun |
| `query_result` | dict\|None | Last query result |
| `last_index_time_s` | float\|None | Index time from last upload response |
| `domain_{name}_{idx}` | str | Per-file domain selection |
| `url_{name}_{idx}` | str | Per-file URL input |

**Uploaded paper dict:**
```python
{
    "filename": str,
    "domain": str,
    "url": str,
    "upload_time": datetime,
    "file_bytes": bytes
}
```

---

## Data Types (`utils/api_client.py`)

```python
class Citation(TypedDict):
    title: str
    url: str

class QueryResponse(TypedDict):
    response: str
    citations: list[Citation]

class UploadResult(TypedDict, total=False):
    ok: bool
    index_time_s: float
```

---

## Docker

- **Base image**: `python:3.11-slim`
- **Port exposed**: `8501`
- **Healthcheck**: `curl --fail http://localhost:8501/_stcore/health || exit 1`
- **Start command**: `streamlit run app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true`

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit >=1.28.0` | Web UI framework |
| `requests >=2.28.0` | HTTP client for agent API calls |
| `httpx >=0.27.0` | HTTP client (imported; available as alternative) |
