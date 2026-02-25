# MCP Tool Server

This document describes the FastMCP translation server (`mcp-server/`) that provides the `translate_tool` used by the Research Assistant Agent.

---

## Overview

The MCP server is a **FastMCP HTTP transport** service (port **9000**) that wraps the **Google Cloud Translate API v2** and exposes a single MCP tool: `translate_tool`. The agent calls this tool via MCP protocol to:

1. Detect and translate user queries from their original language into English before retrieval
2. Translate generated answers back into the user's original language

---

## File Structure

```
mcp-server/
├── mcp_tool_server.py   # FastMCP server + translate_tool definition
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container build instructions
└── ReadMe.md            # Usage notes
```

---

## MCP Tool: `translate_tool`

**Signature:**
```python
def translate_tool(text: str, source_lang: str, target_lang: str) -> str
```

**Inputs:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `text` | str | Text to translate |
| `source_lang` | str | Source language code (case-insensitive) |
| `target_lang` | str | Target language code (case-insensitive) |

**Supported language codes:** `en`, `es`, `fr`, `it`

**Output:** Translated text as a plain string.

**Logic:**
1. Normalises language codes (lowercase, strip whitespace)
2. Raises `ValueError` if either code is not in the supported set
3. Returns `text` unchanged if `source_lang == target_lang` (no-op optimisation)
4. Calls `google.cloud.translate_v2.Client.translate(text, source_language, target_language)`
5. Returns `result["translatedText"]`

**Tool metadata** (discoverable by the agent):
```python
{"supported_languages": ["en", "es", "fr", "it"]}
```

---

## Transport

| Property | Value |
|----------|-------|
| Protocol | HTTP (FastMCP HTTP transport) |
| Host | `0.0.0.0` |
| Port | **9000** |
| Endpoint | `/mcp` |

The agent connects to `http://<host>:9000/mcp` via `langchain-mcp-adapters` (`MultiServerMCPClient`).

In Kubernetes: `http://mcp-server.research-assistant.svc.cluster.local:9000/mcp`

---

## Environment Variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `GOOGLE_API_KEY` | no* | API key for Google Cloud Translate v2. If not set, the Google SDK falls back to `GOOGLE_APPLICATION_CREDENTIALS` service account credentials. |

*One of `GOOGLE_API_KEY` or `GOOGLE_APPLICATION_CREDENTIALS` must be present at runtime.

**Authentication logic:**
```python
if os.getenv("GOOGLE_API_KEY"):
    client = translate_v2.Client(client_options={"api_key": api_key})
else:
    client = translate_v2.Client()   # uses GOOGLE_APPLICATION_CREDENTIALS
```

---

## External Services

| Service | SDK | Method | Purpose |
|---------|-----|--------|---------|
| Google Cloud Translate API v2 | `google-cloud-translate==3.15.0` | `Client.translate()` | Performs text translation |

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `fastmcp` | latest | MCP framework (HTTP transport) |
| `uvicorn` | 0.30.6 | ASGI server underlying FastMCP |
| `google-cloud-translate` | 3.15.0 | Google Translate API v2 client |
| `pydantic` | >=2.0.0 | Data validation (FastMCP dependency) |

---

## Docker

- **Base image**: `python:3.11-slim`
- **Port exposed**: `9000`
- **Environment**: `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`
- **Start command**: `fastmcp run mcp_tool_server.py:mcp --transport http --host 0.0.0.0 --port 9000`

Alternatively, run directly with: `python mcp_tool_server.py`

---

## Integration with the Agent

The agent (`agent/src/agent/graph.py`) initialises the MCP client at startup:

```python
async with MultiServerMCPClient({"translator": {"url": MCP_TOOL_URL}}) as client:
    tools = client.get_tools()
```

The `MCP_TOOL_URL` environment variable on the agent side must point to this server's `/mcp` endpoint. The `inject_tools` node in the retrieval subgraph loads the tool list from state, and the `translate` node binds `translate_tool` to the LLM before invoking it.
