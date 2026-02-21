# Translator Service — Implementation & GKE Deployment Spec

## Overview

A standalone FastAPI microservice that translates text between English, Spanish, French, and Italian. It is a **passive service**: it only receives requests from the AI Agent and never initiates communication with any other service.

**Supported languages:**

| Code | Language |
|---|---|
| `en` | English |
| `es` | Spanish |
| `fr` | French |
| `it` | Italian |

**Translation backend:** Google Cloud Translation API (v2 Basic). The project already uses `GOOGLE_API_KEY` for Gemini embeddings — the same key works for Cloud Translation if the API is enabled.

---

## Directory Structure to Create

```
translator-service/
├── app.py               # FastAPI application
├── translator.py        # Translation logic (wraps Google Cloud Translation)
├── Dockerfile
└── requirements.txt
```

---

## 1. `requirements.txt`

```
fastapi==0.115.0
uvicorn==0.30.6
google-cloud-translate==3.15.0
pydantic>=2.0.0
```

---

## 2. `translator.py` — Translation Logic

This module wraps the Google Cloud Translation v2 client. It handles:
- Language code validation (only `en`, `es`, `fr`, `it` are accepted)
- No-op passthrough when source and target are the same language
- Single function `translate(text, source_lang, target_lang) -> str`

```python
import os
from google.cloud import translate_v2 as translate

SUPPORTED_LANGUAGES = {"en", "es", "fr", "it"}

_client = None


def _get_client() -> translate.Client:
    global _client
    if _client is None:
        _client = translate.Client()  # uses GOOGLE_APPLICATION_CREDENTIALS or API key
    return _client


def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """
    Translate text from source_lang to target_lang.
    Returns the original text unchanged if source == target.
    Raises ValueError for unsupported language codes.
    """
    source_lang = source_lang.lower().strip()
    target_lang = target_lang.lower().strip()

    if source_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported source language: '{source_lang}'. "
                         f"Supported: {sorted(SUPPORTED_LANGUAGES)}")
    if target_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported target language: '{target_lang}'. "
                         f"Supported: {sorted(SUPPORTED_LANGUAGES)}")

    if source_lang == target_lang:
        return text

    client = _get_client()
    result = client.translate(text, source_language=source_lang, target_language=target_lang)
    return result["translatedText"]
```

**Note on authentication:** Google Cloud Translation v2 accepts either:
- An API key via `GOOGLE_API_KEY` environment variable (same key used by Gemini), OR
- A service account JSON via `GOOGLE_APPLICATION_CREDENTIALS`

The `google-cloud-translate` client automatically picks up `GOOGLE_APPLICATION_CREDENTIALS`. To use an API key instead, pass it explicitly:

```python
_client = translate.Client(client_options={"api_key": os.environ["GOOGLE_API_KEY"]})
```

Choose one approach and stay consistent with the rest of the project (API key is simpler for GKE secrets).

---

## 3. `app.py` — FastAPI Application

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness/readiness probe |
| `GET` | `/languages` | Returns list of supported language codes |
| `POST` | `/translate` | Translate text |

### Request / Response contract

**`POST /translate` request body:**

```json
{
  "text": "Hello, how are you?",
  "source_lang": "en",
  "target_lang": "es"
}
```

**`POST /translate` response body:**

```json
{
  "translated_text": "Hola, ¿cómo estás?",
  "source_lang": "en",
  "target_lang": "es"
}
```

**Error response (400):**

```json
{
  "detail": "Unsupported source language: 'de'. Supported: ['en', 'es', 'fr', 'it']"
}
```

### Full `app.py`

```python
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from translator import SUPPORTED_LANGUAGES, translate_text


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to translate")
    source_lang: str = Field(..., description="Source language code (en/es/fr/it)")
    target_lang: str = Field(..., description="Target language code (en/es/fr/it)")


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str


app = FastAPI(
    title="Translator Service",
    description="Translates text between English, Spanish, French, and Italian.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/languages")
def languages():
    return {"supported_languages": sorted(SUPPORTED_LANGUAGES)}


@app.post("/translate", response_model=TranslateResponse)
def translate(body: TranslateRequest):
    try:
        result = translate_text(body.text, body.source_lang, body.target_lang)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")

    return TranslateResponse(
        translated_text=result,
        source_lang=body.source_lang.lower(),
        target_lang=body.target_lang.lower(),
    )
```

---

## 4. `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py translator.py ./

EXPOSE 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
```

---

## 5. Enable Google Cloud Translation API

Before building, ensure the API is enabled in your GCP project:

```bash
gcloud services enable translate.googleapis.com
```

---

## 6. Build & Push to Artifact Registry

```bash
export REGISTRY=us-central1-docker.pkg.dev/YOUR_GCP_PROJECT_ID/research-assistant

docker build -t ${REGISTRY}/translator:latest ./translator-service/

# For GKE (linux/amd64 if building on Apple Silicon):
docker buildx build --platform linux/amd64 \
  -t ${REGISTRY}/translator:latest \
  --push ./translator-service/
```

---

## 7. GKE Deployment

### 7.1 Kubernetes Secret (reuse existing `agent-secrets`)

`GOOGLE_API_KEY` is already stored in the `agent-secrets` Secret (created in `GKE_DEPLOYMENT.md`). The translator pod will reference the same secret.

If the secret does not exist yet:

```bash
kubectl create secret generic agent-secrets \
  --namespace research-assistant \
  --from-literal=GOOGLE_API_KEY=your_google_api_key_here
```

### 7.2 Deployment manifest

Create `k8s/translator/deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: translator
  namespace: research-assistant
  labels:
    app: translator
spec:
  replicas: 1
  selector:
    matchLabels:
      app: translator
  template:
    metadata:
      labels:
        app: translator
    spec:
      containers:
        - name: translator
          image: us-central1-docker.pkg.dev/YOUR_GCP_PROJECT_ID/research-assistant/translator:latest
          imagePullPolicy: Always
          ports:
            - containerPort: 8080
          env:
            - name: GOOGLE_API_KEY
              valueFrom:
                secretKeyRef:
                  name: agent-secrets
                  key: GOOGLE_API_KEY
          resources:
            requests:
              cpu: "100m"
              memory: "128Mi"
            limits:
              cpu: "250m"
              memory: "256Mi"
          livenessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 10
            periodSeconds: 15
          readinessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 5
            periodSeconds: 10
```

### 7.3 Service manifest

Create `k8s/translator/service.yaml`:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: translator
  namespace: research-assistant
spec:
  type: ClusterIP
  selector:
    app: translator
  ports:
    - port: 8080
      targetPort: 8080
      protocol: TCP
      name: http
```

`ClusterIP` ensures the translator is only reachable from inside the cluster (i.e., from the agent pod), never from the public internet.

### 7.4 Apply the manifests

```bash
kubectl apply -f k8s/translator/deployment.yaml
kubectl apply -f k8s/translator/service.yaml

# Verify
kubectl get pods -n research-assistant -l app=translator
kubectl get svc translator -n research-assistant
```

### 7.5 Internal DNS name

Inside the cluster the translator is reachable at:

```
http://translator.research-assistant.svc.cluster.local:8080
```

Add this to the agent's ConfigMap (`GKE_DEPLOYMENT.md` Section 6.2):

```bash
kubectl patch configmap agent-config \
  --namespace research-assistant \
  --type merge \
  -p '{"data": {"TRANSLATOR_URL": "http://translator.research-assistant.svc.cluster.local:8080"}}'
```

---

## 8. Wire the Translator Into the Agent

The agent's `translate_before` and `translate_after` nodes in `agent/src/agent/graph.py` are currently no-ops. Once the translator service is deployed, replace both with real HTTP calls.

### 8.1 Add `TRANSLATOR_URL` to `AgentState`

Add `language` and `translator_url` to `AgentState` in `graph.py` if not already present:

```python
class AgentState(TypedDict, total=False):
    ...
    language: str          # user's requested language, e.g. "es"
    translated_query: str  # query translated to English for search
```

### 8.2 `translate_before` implementation pattern

```python
import httpx

async def translate_before_node(state: AgentState) -> Dict[str, Any]:
    """Translate user query to English before vector search."""
    query = state.get("query") or ""
    language = (state.get("language") or "en").lower()

    if language == "en":
        return {"translated_query": query}

    translator_url = os.environ.get("TRANSLATOR_URL", "http://localhost:8080")
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{translator_url}/translate",
            json={"text": query, "source_lang": language, "target_lang": "en"},
        )
        resp.raise_for_status()
        translated = resp.json()["translated_text"]

    return {"translated_query": translated}
```

`search_node` should then use `state.get("translated_query") or state.get("query")` as its search input.

### 8.3 `translate_after` implementation pattern

```python
async def translate_after_node(state: AgentState) -> Dict[str, Any]:
    """Translate search results back to the user's language."""
    raw_docs = state.get("raw_docs") or []
    language = (state.get("language") or "en").lower()

    if language == "en":
        return {"results": raw_docs}

    translator_url = os.environ.get("TRANSLATOR_URL", "http://localhost:8080")
    results = []
    async with httpx.AsyncClient(timeout=30.0) as client:
        for doc in raw_docs:
            resp = await client.post(
                f"{translator_url}/translate",
                json={
                    "text": doc["page_content"],
                    "source_lang": "en",
                    "target_lang": language,
                },
            )
            resp.raise_for_status()
            translated_content = resp.json()["translated_text"]
            results.append({**doc, "page_content": translated_content})

    return {"results": results}
```

### 8.4 Add `httpx` to the agent's `requirements.txt`

```
httpx>=0.27.0
```

---

## 9. Local Testing (Before GKE)

```bash
cd translator-service/

# Run locally (requires GOOGLE_API_KEY in environment)
export GOOGLE_API_KEY=your_key_here
uvicorn app:app --port 8080

# Test health
curl http://localhost:8080/health

# Test translation EN -> ES
curl -X POST http://localhost:8080/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "What is machine learning?", "source_lang": "en", "target_lang": "es"}'

# Test all 4 language pairs
for lang in es fr it; do
  echo "--- en -> $lang ---"
  curl -s -X POST http://localhost:8080/translate \
    -H "Content-Type: application/json" \
    -d "{\"text\": \"Hello world\", \"source_lang\": \"en\", \"target_lang\": \"$lang\"}" | python3 -m json.tool
done
```

---

## 10. Verification Checklist

```
[ ] translator-service/ directory created with app.py, translator.py, Dockerfile, requirements.txt
[ ] google-cloud-translate API enabled in GCP project
[ ] Docker image built for linux/amd64 and pushed to Artifact Registry
[ ] k8s/translator/deployment.yaml and service.yaml created
[ ] Manifests applied to research-assistant namespace
[ ] translator pod is Running: kubectl get pods -n research-assistant -l app=translator
[ ] /health endpoint responds 200
[ ] /translate endpoint tested for all 4 language codes
[ ] TRANSLATOR_URL added to agent-config ConfigMap
[ ] agent/requirements.txt updated with httpx
[ ] translate_before_node and translate_after_node implemented in graph.py
[ ] Agent redeployed after code changes
```
