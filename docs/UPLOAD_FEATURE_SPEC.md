# Upload Feature Spec — Agent Backend

## Status Assessment

The upload feature is **partially implemented but broken**. The server endpoint and LangGraph routing are wired correctly. The bugs are inside the graph nodes themselves: PDF text is never extracted (so only garbage bytes get chunked), the Milvus insert is called synchronously inside an async function, and the query path's results are never surfaced to the server.

The Translator Service is now a separate deployed microservice (see `docs/TRANSLATOR_SERVICE_SPEC.md`). The `translate_before` and `translate_after` node implementations are covered in that spec (Section 8), not here.

---

## Files to Modify

All changes are confined to one file:

```
agent/src/agent/graph.py
```

---

## Bug 1 — CRITICAL: `chunk_node` does not extract PDF text

### Location

`graph.py`, function `chunk_node`, lines 156–175.

### Problem

```python
content = doc.get("content", b"")
text = content.decode("utf-8", errors="replace")   # BUG: raw PDF bytes ≠ UTF-8 text
```

`content` is the raw bytes of an uploaded PDF file. PDFs are a binary format; calling `.decode("utf-8")` on them produces garbage (replacement characters and binary noise), not readable text. The text splitter then chunks this garbage and Milvus indexes meaningless vectors.

`pymupdf` (the `fitz` package) is already listed in `requirements.txt` line 8 but is never imported or used anywhere in `graph.py`.

### Fix

Replace the `.decode()` call with PyMuPDF text extraction. The correct approach:

1. Add `import fitz` at the top of `graph.py` (alongside the other imports).
2. Inside `chunk_node`, detect whether the content is a PDF (check the magic bytes `b"%PDF"`) and branch:
   - If PDF: open with `fitz.open(stream=content, filetype="pdf")`, iterate pages, call `page.get_text()`, join all pages into one string.
   - If not PDF (plain text file): fall back to `content.decode("utf-8", errors="replace")`.

Pseudocode for the replacement logic inside the `for doc in routed:` loop:

```
content = doc["content"]  # bytes
if content[:4] == b"%PDF":
    pdf_doc = fitz.open(stream=content, filetype="pdf")
    text = "\n".join(page.get_text() for page in pdf_doc)
    pdf_doc.close()
else:
    text = content.decode("utf-8", errors="replace")
```

Everything after (the `TEXT_SPLITTER.split_text(text)` call and chunk assembly) stays the same.

---

## Bug 2 — MINOR: `insert_and_index_node` calls synchronous `add_documents` in an async function

### Location

`graph.py`, function `insert_and_index_node`, line 230.

### Problem

```python
vector_store.add_documents(docs)   # synchronous call inside async def
```

`insert_and_index_node` is declared `async def`. Calling a synchronous, potentially long-running I/O method directly blocks the event loop during the embedding + Milvus insert operation, degrading server responsiveness under concurrent requests.

`langchain-milvus` exposes `aadd_documents` (the async variant).

### Fix

Change line 230 from:

```python
vector_store.add_documents(docs)
```

to:

```python
await vector_store.aadd_documents(docs)
```

No other changes needed in this function.

---

## Bug 3 — CRITICAL: Query results never returned to the server

### Location

`graph.py`, function `search_node` (lines 240–272) and `translate_after` / `translate_node` (lines 234–237).

### Problem

`search_node` writes its output to the `raw_docs` key:

```python
return {"raw_docs": raw_docs}
```

But `server.py` line 100 reads the `results` key:

```python
results = out.get("results") or []
```

`translate_after` (the node that runs after `search_node`) is the no-op placeholder:

```python
async def translate_node(state: AgentState) -> Dict[str, Any]:
    print("Translation")
    return {}   # returns nothing — raw_docs is never moved to results
```

Because nothing ever writes to `results`, every `/query` call returns `{"query": "...", "results": []}` regardless of what Milvus finds.

### Fix

Two acceptable approaches — pick one:

**Option A (minimal, no translation yet):** Rename `raw_docs` → `results` directly inside `search_node`. Change the final `return` of `search_node` from:

```python
return {"raw_docs": raw_docs}
```

to:

```python
return {"results": raw_docs}
```

This makes the graph immediately correct without touching translation.

**Option B (use this — Translator Service is being built):** Keep `raw_docs` in `search_node`. Replace the `translate_after` no-op with a real node that calls the Translator Service and moves results into the `results` key. The full implementation pattern is specified in `docs/TRANSLATOR_SERVICE_SPEC.md` Section 8.3.

At minimum, `translate_after_node` must:
1. Read `raw_docs` from state
2. If `language == "en"`, return `{"results": raw_docs}` immediately (no-op)
3. Otherwise, call `POST http://translator.../translate` for each doc's `page_content` with `source_lang="en"` and `target_lang=language`
4. Return `{"results": translated_docs}`

Then update `build_agent_graph()` to register this function as the `"translate_after"` node instead of the shared `translate_node`.

---

## Summary Table

| # | Severity | Node | Root Cause | Fix |
|---|---|---|---|---|
| 1 | Critical | `chunk_node` | Raw PDF bytes decoded as UTF-8 instead of extracted with PyMuPDF | Add `fitz.open(stream=..., filetype="pdf")` extraction before chunking |
| 2 | Minor | `insert_and_index_node` | Sync `add_documents()` blocks async event loop | Change to `await vector_store.aadd_documents(docs)` |
| 3 | Critical | `search_node` / `translate_after` | `search_node` writes `raw_docs`; server reads `results`; nothing bridges them | Implement `translate_after_node` per `docs/TRANSLATOR_SERVICE_SPEC.md` §8.3 to call Translator Service and populate `results` |

---

## What is Already Correct (Do Not Change)

- `server.py` `/upload` endpoint: reads files, validates domain, calls `agent_graph.ainvoke` correctly.
- `server.py` `/query` endpoint: structure is correct once Bug 3 is fixed.
- `route_node`: dispatch logic between upload and query paths is correct.
- `embed_node`: building `Document` dicts from chunk dicts is correct.
- `insert_and_index_node`: Milvus connection args, collection name, Gemini embeddings setup — all correct (only the sync/async call needs changing).
- `search_node`: Milvus similarity search logic is correct. Only the return key name is wrong.
- `build_agent_graph()`: graph topology and edge wiring are correct.

## Related Specs

- **Translation node implementation**: `docs/TRANSLATOR_SERVICE_SPEC.md` Section 8 — covers `translate_before_node` and `translate_after_node` patterns, `httpx` calls to the Translator Service, and the `TRANSLATOR_URL` env var.
- **GKE deployment**: `GKE_DEPLOYMENT.md` Section 8 — covers deploying the Translator Service to the cluster.

---

## Import Change Required

Add this import at the top of `graph.py`, alongside the existing imports:

```python
import fitz  # pymupdf
```
