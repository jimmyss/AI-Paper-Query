# MCP Server Using FastMCP

This directory contains a **Translator** MCP server built with FastMCP. It exposes a `translate_tool` that translates text between supported languages using Google Cloud Translation.

## Supported languages

- English (`en`)
- Spanish (`es`)
- French (`fr`)
- Italian (`it`)

## Setup

1. From the project root or this directory, create and activate a virtual environment (optional but recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure Google Translation:
   - **Option A:** Set `GOOGLE_API_KEY` to your Google Cloud API key.
   - **Option B:** Set `GOOGLE_APPLICATION_CREDENTIALS` to the path of a service account JSON key file.

## Run locally

From the `mcp-server` folder:

```bash
python mcp_tool_server.py
```

The server listens on **HTTP** at `http://0.0.0.0:9000`. For local debugging you can also run it via the FastMCP CLI (e.g. in Docker) as noted in the script.
