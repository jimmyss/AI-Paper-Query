[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/H1My89Vo)

# Research Assistant Agent

A multilingual research assistant that indexes academic papers (PDF) and answers questions using RAG. Supports English, French, Spanish, and Italian via an MCP translation server.

## Architecture

| Component | Description | Port |
|---|---|---|
| **Agent** | LangGraph + FastAPI backend (RAG, reflection, MCP client) | 8001 |
| **MCP Server** | FastMCP translation service (Google Translate v2) | 9000 |
| **Streamlit** | Web frontend | 8501 |
| **Milvus** | Vector database | 19530 |

## Prerequisites

- Python 3.11+
- Docker
- A `GOOGLE_API_KEY` with the **Cloud Translation API** and **Gemini API** enabled

---

## Running Locally

### 1. Start Milvus

```bash
docker run -d --name milvus \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:v2.4.0 milvus run standalone
```

### 2. Start the MCP Translation Server

```bash
cd mcp-server/
pip install -r requirements.txt
GOOGLE_API_KEY=your_key_here fastmcp run mcp_tool_server.py:mcp \
  --transport http --host 0.0.0.0 --port 9000
```

### 3. Start the Agent

```bash
cd agent/
cp .env.example .env
# Fill in GOOGLE_API_KEY, MILVUS_HOST, MILVUS_PORT in .env

pip install -r requirements.txt
uvicorn server.server:app --host 0.0.0.0 --port 8001
```

Required `.env` values:

```env
GOOGLE_API_KEY=your_key_here
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
MCP_TOOL_URL=http://localhost:9000/mcp
```

### 4. Start the Streamlit Frontend

```bash
cd streamlit-app/
pip install -r requirements.txt
AGENT_BASE_URL=http://localhost:8001 streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Running on GKE

See [docs/GKE_DEPLOYMENT.md](docs/GKE_DEPLOYMENT.md) for the full deployment guide.

---

## Verifying Services (HTTP Requests)

### Setup — port-forward agent and MCP server

```bash
kubectl port-forward svc/agent 8001:8001 -n research-assistant &
kubectl port-forward svc/mcp-server 9000:9000 -n research-assistant &
```

### Agent health check

```bash
curl http://localhost:8001/health
# Expected: {"status":"ok"}
```

### Upload a paper

```bash
curl -X POST http://localhost:8001/upload \
  -F "files=@/path/to/paper.pdf;type=application/pdf" \
  -F 'domains=["AI"]' \
  -F 'urls=["https://example.com/paper"]' \
  --max-time 300
# Expected: HTTP 201 {"uploaded": [...], "index_time_s": ...}
```

### Query — English

```bash
cat > /tmp/query_en.json << 'EOF'
{"query": "Explain what is the main idea of paper Attention is all you need", "language": "en"}
EOF

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_en.json --max-time 120
```

### Query — French

```bash
cat > /tmp/query_fr.json << 'EOF'
{"query": "Expliquez l'idée principale du document L'attention est tout ce dont vous avez besoin", "language": "fr"}
EOF

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_fr.json --max-time 120
```

### Query — Spanish

```bash
cat > /tmp/query_es.json << 'EOF'
{"query": "Explique cual es la idea principal del articulo La atencion es todo lo que necesitas", "language": "es"}
EOF

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_es.json --max-time 120
```

### Query — Italian

```bash
cat > /tmp/query_it.json << 'EOF'
{"query": "Spiega qual e l'idea principale del documento L'attenzione e tutto cio di cui hai bisogno", "language": "it"}
EOF

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_it.json --max-time 120
```

### MCP server — list tools

```bash
# Step 1: initialize session
SESSION_ID=$(curl -s -D - -X POST http://localhost:9000/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}},"id":1}' \
  | grep -i 'mcp-session-id' | awk '{print $2}' | tr -d '\r')

# Step 2: list tools
curl -s -X POST http://localhost:9000/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -H "Mcp-Session-Id: $SESSION_ID" \
  -d '{"jsonrpc":"2.0","method":"tools/list","id":2}'
# Expected: JSON response listing "translate_tool"
```

### Streamlit frontend

```bash
EXTERNAL_IP=$(kubectl get svc streamlit -n research-assistant \
  -o jsonpath='{.status.loadBalancer.ingress[0].ip}')

curl -s -o /dev/null -w "%{http_code}" http://$EXTERNAL_IP/_stcore/health
# Expected: 200
```
