# GKE Connection Testing Guide

Verify that all services deployed on GKE are reachable and functioning correctly.

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Check Pod & Service Status](#2-check-pod--service-status)
3. [Test Milvus](#3-test-milvus)
4. [Test MCP Server](#4-test-mcp-server)
5. [Test Agent](#5-test-agent)
6. [Test Streamlit Frontend](#6-test-streamlit-frontend)
7. [End-to-End Flow](#7-end-to-end-flow)

---

## 1. Prerequisites

All tests below use `kubectl port-forward` to expose cluster-internal services to your local machine. Keep port-forwards running in the background across all steps.

```bash
# Forward all services at once (run each in a separate terminal or background)
kubectl port-forward svc/milvus    19530:19530 9091:9091 -n research-assistant &
kubectl port-forward svc/mcp-server 9000:9000  -n research-assistant &
kubectl port-forward svc/agent      8001:8001  -n research-assistant &
```

---

## 2. Check Pod & Service Status

Before testing individual services, verify everything is running.

```bash
# All pods should show 1/1 Running, 0 restarts
kubectl get pods -n research-assistant

# All services should show a ClusterIP (and LoadBalancer IP for streamlit)
kubectl get svc -n research-assistant
```

Expected pods:

```
NAME                         READY   STATUS    RESTARTS
agent-xxxx                   1/1     Running   0
mcp-server-xxxx              1/1     Running   0
milvus-standalone-xxxx       1/1     Running   0
milvus-etcd-xxxx             1/1     Running   0
milvus-minio-xxxx            1/1     Running   0
streamlit-xxxx               1/1     Running   0
```

---

## 3. Test Milvus

### 3.1 HTTP health check (port 9091)

```bash
curl -s http://localhost:9091/healthz
# Expected: {"status":"ok"} or HTTP 200
```

### 3.2 gRPC connectivity check via Python (port 19530)

Exec into the agent pod (pymilvus is already installed):

```bash
kubectl exec -it deployment/agent-langgraph -n research-assistant -- python3 -c "
from pymilvus import connections, utility
connections.connect(host='milvus.research-assistant.svc.cluster.local', port=19530)
print('Connected:', connections.has_connection('default'))
print('Collections:', utility.list_collections())
"
# Expected: Connected: True
#           Collections: ['research_docs_hnsw'] or ['research_docs_ivf_pq']
```

### 3.3 Inspect uploaded documents

```bash
kubectl exec -it deployment/agent-langgraph -n research-assistant -- python3 -c "
import os
from pymilvus import connections, Collection, utility

connections.connect(
    host=os.environ['MILVUS_HOST'],
    port=os.environ['MILVUS_PORT'],
)
print('Collections:', utility.list_collections())

for cname in ['research_docs_hnsw', 'research_docs_ivf_pq']:
    if not utility.has_collection(cname):
        print(f'{cname}: does not exist')
        continue
    col = Collection(cname)
    col.load()
    print(f'\n=== {cname} ===')
    print(f'Total chunks: {col.num_entities}')
    rows = col.query(
        expr='chunk_index == 0',
        output_fields=['doc_name', 'domain', 'doc_url'],
        limit=100,
    )
    print(f'Documents ({len(rows)}):')
    for r in rows:
        print(f'  - {r[\"doc_name\"]}  [{r[\"domain\"]}]  {r[\"doc_url\"]}')
"
```

---

## 4. Test MCP Server

The MCP streamable HTTP protocol requires a session handshake before sending requests.

### 4.1 Initialize session and list tools

```bash
# Step 1: initialize session, capture session ID from response headers
SESSION_ID=$(curl -s -D - -X POST http://localhost:9000/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{
    "jsonrpc": "2.0",
    "method": "initialize",
    "params": {
      "protocolVersion": "2024-11-05",
      "capabilities": {},
      "clientInfo": {"name": "test", "version": "1.0"}
    },
    "id": 1
  }' | grep -i 'mcp-session-id' | awk '{print $2}' | tr -d '\r')

echo "Session ID: $SESSION_ID"

# Step 2: list available tools
curl -s -X POST http://localhost:9000/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -H "Mcp-Session-Id: $SESSION_ID" \
  -d '{"jsonrpc": "2.0", "method": "tools/list", "id": 2}'
```

Expected: JSON response listing `translate_tool`.

### 4.2 Call translate_tool directly

```bash
curl -s -X POST http://localhost:9000/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -H "Mcp-Session-Id: $SESSION_ID" \
  -d '{
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
      "name": "translate_tool",
      "arguments": {
        "text": "Hello, how are you?",
        "source_lang": "en",
        "target_lang": "fr"
      }
    },
    "id": 3
  }'
# Expected: result containing "Bonjour, comment allez-vous ?"
```

---

## 5. Test Agent

### 5.1 Health check

```bash
curl http://localhost:8001/health
# Expected: {"status":"ok"}
```

### 5.2 Upload a paper

```bash
curl -X POST http://localhost:8001/upload \
  -F "files=@/path/to/paper.pdf;type=application/pdf" \
  -F 'domains=["AI"]' \
  -F 'urls=["https://example.com/paper"]' \
  --max-time 300
# Expected: HTTP 201 {"uploaded": [...], "index_time_s": ...}
```

### 5.3 Query — English

```bash
cat > /tmp/query_en.json << 'EOF'
{"query": "Explain what is the main idea of paper Attention is all you need", "language": "en"}
EOF

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_en.json \
  --max-time 120
# Expected: {"query": "...", "query_response": {"response": "...", "citations": [...]}}
```

### 5.4 Query — French (exercises MCP translation)

```bash
cat > /tmp/query_fr.json << 'EOF'
{"query": "Expliquez l'idée principale du document L'attention est tout ce dont vous avez besoin", "language": "fr"}
EOF

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_fr.json \
  --max-time 120
# Expected: response in French with citations
```

### 5.5 Query — Spanish

```bash
cat > /tmp/query_es.json << 'EOF'
{"query": "Explique cual es la idea principal del articulo La atencion es todo lo que necesitas", "language": "es"}
EOF

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_es.json \
  --max-time 120
```

### 5.6 Query — Italian

```bash
cat > /tmp/query_it.json << 'EOF'
{"query": "Spiega qual e l'idea principale del documento L'attenzione e tutto cio di cui hai bisogno", "language": "it"}
EOF

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_it.json \
  --max-time 120
```

---

## 6. Test Streamlit Frontend

```bash
# Get the external LoadBalancer IP
EXTERNAL_IP=$(kubectl get svc streamlit -n research-assistant \
  -o jsonpath='{.status.loadBalancer.ingress[0].ip}')

echo "Streamlit URL: http://$EXTERNAL_IP"

# Health check
curl -s -o /dev/null -w "%{http_code}" http://$EXTERNAL_IP/_stcore/health
# Expected: 200
```

Open `http://$EXTERNAL_IP` in a browser to use the full UI.

---

## 7. End-to-End Flow

This sequence tests the full path: upload → index → query → translate.

```bash
# 1. Upload a paper
curl -X POST http://localhost:8001/upload \
  -F "files=@/path/to/paper.pdf;type=application/pdf" \
  -F 'domains=["AI"]' \
  -F 'urls=["https://arxiv.org/abs/1706.03762"]' \
  --max-time 300

# 2. Confirm it was indexed in Milvus
kubectl exec -it deployment/agent-langgraph -n research-assistant -- python3 -c "
import os
from pymilvus import connections, Collection, utility
connections.connect(host=os.environ['MILVUS_HOST'], port=os.environ['MILVUS_PORT'])
col = Collection('research_docs_hnsw')
col.load()
print('Total chunks:', col.num_entities)
"

# 3. Query in English
cat > /tmp/query_en.json << 'EOF'
{"query": "Explain what is the main idea of paper Attention is all you need", "language": "en"}
EOF
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_en.json --max-time 120

# 4. Query in French (triggers MCP translation both ways)
cat > /tmp/query_fr.json << 'EOF'
{"query": "Expliquez l'idée principale du document L'attention est tout ce dont vous avez besoin", "language": "fr"}
EOF
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d @/tmp/query_fr.json --max-time 120
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Pod not `Running` | Image pull error or insufficient resources | `kubectl describe pod <name> -n research-assistant` |
| Agent `CrashLoopBackOff` on startup | MCP server not ready when agent started | Ensure MCP pod is `Running`, then `kubectl rollout restart deployment/agent-langgraph -n research-assistant` |
| Milvus health returns non-200 | Milvus not ready | Wait and retry; check `kubectl logs -l app.kubernetes.io/name=milvus -n research-assistant` |
| Translation returns 403 | `GOOGLE_API_KEY` not set in MCP pod | `kubectl exec deployment/mcp-server -n research-assistant -- env \| grep GOOGLE` |
| Query times out (non-English) | 30s client timeout too short | Use `--max-time 120` in curl; Streamlit timeout was increased to 120s |
| `NAME_OR_SERVICE_NOT_KNOWN` in agent | MCP service DNS not resolving | Verify `kubectl get svc mcp-server -n research-assistant` and check `MCP_TOOL_URL` in ConfigMap |
