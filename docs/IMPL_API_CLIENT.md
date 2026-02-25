# Implementation Spec: `streamlit-app/utils/api_client.py`

## Context

This file is the sole HTTP layer between the Streamlit frontend and the LangGraph agent backend.
Both public functions (`upload_paper`, `submit_query`) are currently stubs that return hardcoded
values. They must be replaced with real synchronous `httpx` calls.

The agent backend is a FastAPI server. Its relevant endpoints are documented below.

---

## 1. Environment variable

The base URL of the agent backend is injected at runtime via the environment variable
`AGENT_BASE_URL`. In GKE this is set by the `streamlit-config` ConfigMap to:

```
http://agent.research-assistant.svc.cluster.local:8000
```

For local development it defaults to `http://localhost:8000`.

The module must read this variable once at import time:

```python
import os
BASE_URL = os.environ.get("AGENT_BASE_URL", "http://localhost:8000")
```

---

## 2. Upload feature — UX and API contract

### 2.1 UI layout

The upload section renders two controls before the upload button:

1. **File uploader** — accepts PDF files only (`type=["pdf"]`). Label: `"Choose the paper"`.
2. **Domain dropdown** — `st.selectbox` with label `"Choose the research domain"` and options
   `["AI", "Security", "Other"]`. Shown only after a file is selected.

Both controls are already implemented in `components/upload_section.py`. No changes to layout
are needed.

### 2.2 Upload states

The upload button triggers three distinct UI states. These states are managed in
`components/upload_section.py` using the return value of `upload_paper()`.

#### State 1 — Pending (in progress)

While `upload_paper()` is executing, show a Streamlit spinner:

```python
with st.spinner("Uploading and indexing paper..."):
    success = upload_paper(
        file_bytes=file_bytes,
        filename=uploaded_file.name,
        domain=domain,
    )
```

The spinner is displayed using `st.spinner` as a context manager wrapping the `upload_paper()`
call. It automatically disappears when the call returns.

#### State 2 — Completed (success)

Triggered when `upload_paper()` returns `True`.

Display:
- `st.success(f"✅ '{filename}' uploaded and indexed successfully.")` — green banner with
  checkmark icon.
- Append the paper to `st.session_state.uploaded_papers`.
- Call `st.rerun()` to refresh the uploaded papers list.

#### State 3 — Failed (error)

Triggered when `upload_paper()` returns `False`.

Display:
- `st.error(f"❌ Failed to upload '{filename}'. Check the backend and try again.")` — red
  banner with X icon.
- Do NOT append to `st.session_state.uploaded_papers`.
- Do NOT call `st.rerun()`.

### 2.3 Uploaded papers list

After a successful upload, the list below the upload controls shows each uploaded paper with:
- Filename (bold)
- Domain badge
- Upload timestamp

This list is already implemented in `upload_section.py`. It reads from
`st.session_state.uploaded_papers` and requires no changes.

---

## 3. Backend endpoint: POST /upload

### Request format

- Method: `POST`
- Path: `/upload`
- Content-Type: `multipart/form-data`
- Fields:
  - `files`: one file part. Field name must be `files`. The tuple format for httpx is
    `("files", (filename, file_bytes, "application/octet-stream"))`.
  - `domain`: a plain string form field. One of: `"AI"`, `"Security"`, `"Other"`.

### httpx call

```python
httpx.post(
    f"{BASE_URL}/upload",
    files=[("files", (filename, file_bytes, "application/octet-stream"))],
    data={"domain": domain},
    timeout=60.0,
)
```

The timeout is 60 seconds. PDF chunking, embedding, and Milvus insertion happen synchronously
on the backend before the response is returned. The upload is complete (indexed in Milvus) when
the `201` status is received.

### Success response

HTTP status `201`. No response body is required.

### Return value of `upload_paper()`

- Return `True` if the HTTP status code is `201`. This means the file has been fully chunked,
  embedded, and stored in Milvus. The pending state ends and the completed state begins.
- Return `False` for any other status code or if an `httpx.HTTPError` is raised.
- Do not re-raise exceptions; return `False` instead.

### Signature (unchanged)

```python
def upload_paper(file_bytes: bytes, filename: str, domain: str) -> bool:
```

---

## 4. Backend endpoint: POST /query

### Request format

- Method: `POST`
- Path: `/query`
- Content-Type: `application/json`
- Body fields:
  - `query` (str, required): the search query text.
  - `language` (str, required): the user's language code. One of: `"en"`, `"es"`, `"fr"`, `"it"`.

### httpx call

```python
httpx.post(
    f"{BASE_URL}/query",
    json={"query": query, "language": language},
    timeout=30.0,
)
```

### Success response

HTTP status `200`. JSON body:

```json
{
  "query": "original query string",
  "results": [
    {
      "page_content": "chunk text...",
      "metadata": {
        "doc_name": "paper.pdf",
        "domain": "AI",
        "chunk_index": 0
      }
    }
  ]
}
```

### Mapping to `QueryResponse`

The `QueryResponse` TypedDict must be updated. The current definition has the wrong shape.
Replace it with:

```python
class QueryResponse(TypedDict):
    query: str
    results: list[dict]  # each dict has "page_content" (str) and "metadata" (dict)
```

`submit_query()` must return a `QueryResponse` populated from the actual HTTP response:

```python
body = response.json()
return {"query": body["query"], "results": body.get("results", [])}
```

### On error

If the HTTP call fails (non-2xx status or `httpx.HTTPError`), return:

```python
{"query": query, "results": []}
```

Do not re-raise exceptions.

### Signature (add `language` parameter)

```python
def submit_query(query: str, language: str = "en") -> QueryResponse:
```

---

## 5. Complete rewritten file

The final `api_client.py` must contain exactly:

1. `import os` and `import httpx`
2. `BASE_URL = os.environ.get("AGENT_BASE_URL", "http://localhost:8000")`
3. Updated `QueryResponse` TypedDict with `query: str` and `results: list[dict]`
4. `upload_paper(file_bytes, filename, domain) -> bool` — real httpx POST to `/upload`
5. `submit_query(query, language="en") -> QueryResponse` — real httpx POST to `/query`

No other functions, no mock data, no fallback hardcoded responses.

---

## 6. Dependency

`httpx` is already listed in `streamlit-app/requirements.txt`. No new dependencies needed.
