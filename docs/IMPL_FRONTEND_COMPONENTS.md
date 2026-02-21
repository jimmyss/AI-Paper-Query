# Implementation Spec: Streamlit Frontend Component Fixes

## Context

Four files need changes after `api_client.py` is implemented:

| File | Problem |
|---|---|
| `components/query_section.py` | No language selector; language never passed to backend |
| `app.py` | `submit_query()` called on every re-render instead of once per submission |
| `components/results_section.py` | Renders `response["answer"]` and `response["papers"]` — keys that no longer exist |
| `components/upload_section.py` | Upload success shown unconditionally; does not check return value |

All files are in `streamlit-app/`.

---

## 1. `components/query_section.py`

### Problem

The query section has no language selector. The `submit_query()` function (after being
implemented) requires a `language` argument. The selected language must be stored in session
state so `app.py` can pass it when calling `submit_query()`.

### Required changes

1. Add a `st.selectbox` for language selection below the text area and above the submit button.

2. The selectbox options and their display labels:

   | Display label | Value to store |
   |---|---|
   | English | `"en"` |
   | Spanish | `"es"` |
   | French | `"fr"` |
   | Italian | `"it"` |

3. Use `st.selectbox` with `label="Language"`. Map the selected display label to its code
   before storing.

4. On submit, store the selected language code in `st.session_state.query_language`.

5. Initialize `st.session_state.query_language` to `"en"` at the top of `render_query_section()`
   if not already set (same pattern used for `current_query`):

   ```python
   if "query_language" not in st.session_state:
       st.session_state.query_language = "en"
   ```

6. On submit button click, set both:
   - `st.session_state.current_query = query.strip()`
   - `st.session_state.query_language = <selected language code>`

### No other changes to this file.

---

## 2. `app.py`

### Problem

`submit_query()` is called on every Streamlit re-render (every button click, every widget
interaction) because the call is at the top level of the script body inside a simple `if`.
This causes redundant API calls and UI flickering.

### Required changes

1. Add `query_result` to session state initialization at the top of the file:

   ```python
   if "query_result" not in st.session_state:
       st.session_state.query_result = None
   ```

2. The `submit_query()` call must only happen once when `query_submitted` transitions to `True`.
   Move the call inside the block where `query_submitted` is set. Since `query_submitted` is set
   in `query_section.py`, `app.py` must detect the transition differently.

   Replace the current results block:

   ```python
   # CURRENT (wrong — runs every render):
   if st.session_state.get("query_submitted") and st.session_state.get("current_query"):
       response = submit_query(st.session_state.current_query)
       render_results_section(response)
   ```

   With:

   ```python
   # CORRECT — call API only when submitted and result not yet cached:
   if st.session_state.get("query_submitted") and st.session_state.get("current_query"):
       if st.session_state.query_result is None:
           st.session_state.query_result = submit_query(
               st.session_state.current_query,
               st.session_state.get("query_language", "en"),
           )
       render_results_section(st.session_state.query_result)
   ```

3. When a new query is submitted, `query_result` must be reset to `None` so the next submission
   triggers a fresh API call. Add this reset inside `query_section.py` at the submit button
   handler, immediately before `st.rerun()`:

   ```python
   st.session_state.query_result = None
   ```

4. Update the import at the top of `app.py`. The `submit_query` import must remain:

   ```python
   from utils.api_client import submit_query
   ```

### No other changes to `app.py`.

---

## 3. `components/results_section.py`

### Problem

The component calls `response["answer"]` and `response.get("papers", [])`. After the API
client is implemented, the response shape is:

```python
{"query": str, "results": [{"page_content": str, "metadata": dict}, ...]}
```

Neither `"answer"` nor `"papers"` exist. The display logic must be updated to match.

### Required changes

1. Replace the "Answer" subheader and `st.write(response["answer"])` block. There is no single
   answer string — the backend returns document chunks. Display the `page_content` of each
   result as the answer content.

2. Replace the "Relevant Papers" section. Paper titles come from
   `result["metadata"]["doc_name"]` on each result dict.

3. The updated render logic (replace everything after the `return` guards):

   ```python
   results = response.get("results", [])

   if not results:
       st.info("No relevant results found.")
       return

   st.subheader(f"Top {len(results)} Result(s)")
   for idx, result in enumerate(results, 1):
       with st.expander(f"Result {idx} — {result['metadata'].get('doc_name', 'unknown')}"):
           st.caption(
               f"Domain: {result['metadata'].get('domain', '')} | "
               f"Chunk: {result['metadata'].get('chunk_index', '')}"
           )
           st.write(result["page_content"])
   ```

4. Remove the `st.subheader("Answer")` and `st.divider()` and `st.subheader("Relevant Papers")`
   blocks entirely. They are replaced by the expander loop above.

5. The `QueryResponse` import at the top of the file:

   ```python
   from utils.api_client import QueryResponse
   ```

   This import remains valid — `QueryResponse` still exists in `api_client.py`, just with an
   updated shape. No change needed to this import line.

### No other changes to `results_section.py`.

---

## 4. `components/upload_section.py`

### Problem

The upload button handler always shows `st.success(...)` regardless of whether `upload_paper()`
returned `True` or `False`. Upload failures are silently ignored.

### Required change

Replace the unconditional `st.success(...)` with a conditional:

```python
# CURRENT (wrong):
upload_paper(file_bytes=file_bytes, filename=uploaded_file.name, domain=domain)
...
st.success(f"Successfully uploaded '{uploaded_file.name}' in the {domain} domain!")
st.rerun()

# CORRECT:
success = upload_paper(file_bytes=file_bytes, filename=uploaded_file.name, domain=domain)
if success:
    paper_metadata = { ... }  # keep existing metadata dict unchanged
    st.session_state.uploaded_papers.append(paper_metadata)
    st.success(f"Successfully uploaded '{uploaded_file.name}' in the {domain} domain!")
    st.rerun()
else:
    st.error(f"Failed to upload '{uploaded_file.name}'. Please check the backend and try again.")
```

The `paper_metadata` dict and `st.session_state.uploaded_papers.append(...)` must only execute
on success. Move them inside the `if success:` block.

### No other changes to `upload_section.py`.

---

## 5. Order of implementation

Implement in this order to avoid import errors:

1. `utils/api_client.py` (per `IMPL_API_CLIENT.md`)
2. `components/query_section.py` (adds language selector and resets `query_result`)
3. `app.py` (uses new `query_language` session state, caches result)
4. `components/results_section.py` (renders new response shape)
5. `components/upload_section.py` (checks return value)
