# GKE Connection Testing Guide

This guide verifies the three critical inter-service connections in the `research-assistant`
namespace. Run these tests after all pods are in `Running` state.

## Prerequisites

```bash
# Confirm all pods are Running before starting
kubectl get pods -n research-assistant
```

Expected output:
```
NAME                              READY   STATUS    RESTARTS
agent-langgraph-xxxx              1/1     Running   0
streamlit-xxxx                    1/1     Running   0
translator-xxxx                   1/1     Running   0
milvus-standalone-xxxx            1/1     Running   0
milvus-etcd-xxxx                  1/1     Running   0
milvus-minio-xxxx                 1/1     Running   0
```

---

## 1. Streamlit → Agent

**What is tested:** The Streamlit pod can reach the agent Service on port 8000 and the
agent returns a healthy response. This is the path taken on every `/upload` and `/query` call.

**Internal DNS name:** `agent.research-assistant.svc.cluster.local:8000`

### Step 1 — Verify the agent Service exists

```bash
kubectl get svc agent -n research-assistant
```

Expected output:
```
NAME    TYPE        CLUSTER-IP     EXTERNAL-IP   PORT(S)    AGE
agent   ClusterIP   10.x.x.x       <none>        8000/TCP   Xm
```

### Step 2 — Test the agent health endpoint from inside the Streamlit pod

The Streamlit image (`python:3.11-slim`) does not include `curl`. Use Python's standard library instead:

```bash
STREAMLIT_POD=$(kubectl get pods -n research-assistant \
  -l app.kubernetes.io/name=streamlit \
  -o jsonpath="{.items[0].metadata.name}")

kubectl exec -it $STREAMLIT_POD -n research-assistant -- \
  python -c "
import urllib.request
r = urllib.request.urlopen('http://agent.research-assistant.svc.cluster.local:8000/health')
print(r.read().decode())
"
```

Expected response:
```json
{"status":"ok"}
```

### Step 3 — Verify the AGENT_BASE_URL env var is set in the Streamlit pod

```bash
kubectl exec -it $STREAMLIT_POD -n research-assistant -- \
  env | grep AGENT_BASE_URL
```

Expected output:
```
AGENT_BASE_URL=http://agent.research-assistant.svc.cluster.local:8000
```

### Step 4 — Send a test query end-to-end from the Streamlit pod

```bash
kubectl exec -it $STREAMLIT_POD -n research-assistant -- \
  python -c "
import urllib.request, json
data = json.dumps({'query': 'test connection', 'language': 'en'}).encode()
req = urllib.request.Request(
    'http://agent.research-assistant.svc.cluster.local:8000/query',
    data=data,
    headers={'Content-Type': 'application/json'},
)
r = urllib.request.urlopen(req)
print(r.read().decode())
"
```

Expected response (empty results is fine if no papers are indexed yet):
```json
{"query":"test connection","results":[]}
```

A `{"detail": ...}` error or connection refused means the agent is unreachable or unhealthy.

---

## 2. Agent → Translator Service

**What is tested:** The agent pod can reach the translator Service on port 8080. This path
is taken by `translate_before_node` and `translate_after_node` for any non-English query.

**Internal DNS name:** `translator.research-assistant.svc.cluster.local:8080`

### Step 1 — Verify the translator Service exists

```bash
kubectl get svc translator -n research-assistant
```

Expected output:
```
NAME         TYPE        CLUSTER-IP     EXTERNAL-IP   PORT(S)    AGE
translator   ClusterIP   10.x.x.x       <none>        8080/TCP   Xm
```

### Step 2 — Verify TRANSLATOR_URL is set in the agent pod

```bash
AGENT_POD=$(kubectl get pods -n research-assistant \
  -l app.kubernetes.io/name=langgraph \
  -o jsonpath="{.items[0].metadata.name}")

kubectl exec -it $AGENT_POD -n research-assistant -- \
  env | grep TRANSLATOR_URL
```

Expected output:
```
TRANSLATOR_URL=http://translator.research-assistant.svc.cluster.local:8080
```

### Step 3 — Test the translator health endpoint from inside the agent pod

The agent image does not include `curl`. Use Python's standard library instead:

```bash
kubectl exec -it $AGENT_POD -n research-assistant -- \
  python -c "
import urllib.request
r = urllib.request.urlopen('http://translator.research-assistant.svc.cluster.local:8080/health')
print(r.read().decode())
"
```

Expected response:
```json
{"status":"ok"}
```

### Step 4 — Test a real translation from inside the agent pod

```bash
kubectl exec -it $AGENT_POD -n research-assistant -- \
  python -c "
import urllib.request, json
data = json.dumps({'text': 'Hello', 'source_lang': 'en', 'target_lang': 'es'}).encode()
req = urllib.request.Request(
    'http://translator.research-assistant.svc.cluster.local:8080/translate',
    data=data,
    headers={'Content-Type': 'application/json'},
)
r = urllib.request.urlopen(req)
print(r.read().decode())
"
```

Expected response:
```json
{"translated_text":"Hola","source_lang":"en","target_lang":"es"}
```

### Step 5 — Verify supported languages endpoint

```bash
kubectl exec -it $AGENT_POD -n research-assistant -- \
  python -c "
import urllib.request
r = urllib.request.urlopen('http://translator.research-assistant.svc.cluster.local:8080/languages')
print(r.read().decode())
"
```

Expected response:
```json
{"supported_languages":["en","es","fr","it"]}
```

---

## 3. Agent → Milvus

**What is tested:** The agent pod can reach Milvus on port 19530 (gRPC) and establish a
pymilvus connection. This path is taken by `insert_and_index_node` (upload) and
`search_node` (query).

**Internal DNS name:** `milvus.research-assistant.svc.cluster.local:19530`

### Step 1 — Verify the Milvus Service exists and exposes port 19530

```bash
kubectl get svc -n research-assistant | grep milvus
```

Expected output (service name may vary based on Helm release name):
```
milvus             ClusterIP   10.x.x.x   <none>   19530/TCP,9091/TCP   Xm
```

### Step 2 — Verify Milvus env vars are set in the agent pod

```bash
kubectl exec -it $AGENT_POD -n research-assistant -- \
  env | grep MILVUS
```

Expected output:
```
MILVUS_HOST=milvus.research-assistant.svc.cluster.local
MILVUS_PORT=19530
MILVUS_COLLECTION_NAME=research_docs
MILVUS_URI=http://milvus.research-assistant.svc.cluster.local:9091
```

### Step 3 — Test TCP reachability on port 19530 from inside the agent pod

```bash
kubectl exec -it $AGENT_POD -n research-assistant -- \
  python -c "
import socket
s = socket.create_connection(('milvus.research-assistant.svc.cluster.local', 19530), timeout=5)
s.close()
print('TCP port 19530 reachable OK')
"
```

Expected output:
```
TCP port 19530 reachable OK
```

### Step 4 — Test a full pymilvus connection from inside the agent pod

```bash
kubectl exec -it $AGENT_POD -n research-assistant -- \
  python -c "
from pymilvus import connections
connections.connect(
    host='milvus.research-assistant.svc.cluster.local',
    port=19530
)
print('Milvus connected OK')
connections.disconnect('default')
"
```

Expected output:
```
Milvus connected OK
```

### Step 5 — Verify the Milvus HTTP health endpoint

```bash
kubectl exec -it $AGENT_POD -n research-assistant -- \
  python -c "
import urllib.request
r = urllib.request.urlopen('http://milvus.research-assistant.svc.cluster.local:9091/healthz')
print(r.read().decode())
"
```

Expected response:
```
OK
```

---

## Quick all-at-once check

Run all three connection tests in sequence with clear pass/fail output:

```bash
AGENT_POD=$(kubectl get pods -n research-assistant \
  -l app.kubernetes.io/name=langgraph \
  -o jsonpath="{.items[0].metadata.name}")

STREAMLIT_POD=$(kubectl get pods -n research-assistant \
  -l app.kubernetes.io/name=streamlit \
  -o jsonpath="{.items[0].metadata.name}")

echo "=== 1. Streamlit -> Agent ==="
kubectl exec -it $STREAMLIT_POD -n research-assistant -- \
  python -c "
import urllib.request
r = urllib.request.urlopen('http://agent.research-assistant.svc.cluster.local:8000/health')
print(r.read().decode())
"

echo ""
echo "=== 2. Agent -> Translator ==="
kubectl exec -it $AGENT_POD -n research-assistant -- \
  python -c "
import urllib.request
r = urllib.request.urlopen('http://translator.research-assistant.svc.cluster.local:8080/health')
print(r.read().decode())
"

echo ""
echo "=== 3. Agent -> Milvus ==="
kubectl exec -it $AGENT_POD -n research-assistant -- \
  python -c "
from pymilvus import connections
connections.connect(host='milvus.research-assistant.svc.cluster.local', port=19530)
print('Milvus connected OK')
connections.disconnect('default')
"
```

All three should return `{"status":"ok"}`, `{"status":"ok"}`, and `Milvus connected OK` respectively.

---

## Troubleshooting

### Connection refused or `curl: (6) Could not resolve host`

DNS resolution failed. The Service either does not exist or was created in a different namespace.

```bash
# List all services to find the correct name
kubectl get svc -n research-assistant
```

Use the exact Service name from the output in place of the DNS hostname.

### `curl: (7) Failed to connect`

The Service exists but no pod is backing it (selector mismatch or pod is not Running).

```bash
# Check pod labels match the Service selector
kubectl describe svc <service-name> -n research-assistant
kubectl get pods -n research-assistant --show-labels
```

### pymilvus `MilvusException: connection timeout`

Port 19530 is not reachable. Verify the Milvus standalone pod is Running and the Service
exposes port 19530.

```bash
kubectl get pods -n research-assistant -l app.kubernetes.io/name=milvus
kubectl describe svc milvus -n research-assistant
```

### Neither agent nor Streamlit pods have `curl`

Both images (`python:3.11-slim`, `python:3.13-slim`) ship without `curl`. All connection
tests in this guide use Python's `urllib.request` instead, which is always available.

If you need `curl` for a one-off test, use a temporary debug pod:

```bash
kubectl run curl-test --image=curlimages/curl --restart=Never -n research-assistant \
  --rm -it -- curl http://translator.research-assistant.svc.cluster.local:8080/health
```
