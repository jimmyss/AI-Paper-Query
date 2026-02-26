# Research Assistant Agent (Streamlit)

Web UI for the Research Assistant Agent. Upload PDF papers, choose an index algorithm, and ask questions in natural language. Answers are backed by the agent API with citations.

## Features

- **Upload papers:** PDF upload with domain (AI, Security, Other) and source URL per file.
- **Index algorithm:** Choose HNSW or IVF_PQ for the vector index.
- **Query:** Ask questions in English, Spanish, French, or Italian; responses include cited papers.

## Setup

1. Create and activate a virtual environment (optional but recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure the backend URL (optional). The app talks to the agent API; default is `http://localhost:8001`. Override with:
   - **Environment variable:** `AGENT_BASE_URL` (e.g. `export AGENT_BASE_URL=http://your-agent:8001`)
   - **Or** copy `.env.example` to `.env` and set the URL there (use `AGENT_BASE_URL` if your app loads from `.env`).

   Ensure the agent/backend service is running and reachable at that URL.

## Run locally

From the `streamlit-app` folder:

```bash
streamlit run app.py
```

The app opens in your browser (default: `http://localhost:8501`). Use the sidebar or URL to change port/host if needed.

## Project layout

- `app.py` – Main Streamlit entry; page config, index-algo selector, and section layout.
- `components/` – Upload, query, and results UI components.
- `utils/api_client.py` – Client for `/upload` and `/query` on the agent API.
