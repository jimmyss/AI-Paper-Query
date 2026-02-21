# GKE Deployment Guide — Research Assistant Agent

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [GCP & GKE Cluster Setup](#2-gcp--gke-cluster-setup)
3. [Artifact Registry Setup](#3-artifact-registry-setup)
4. [Prepare Docker Images](#4-prepare-docker-images)
5. [Deploy Milvus (Vector Database)](#5-deploy-milvus-vector-database)
6. [Configure Kubernetes Secrets & ConfigMaps](#6-configure-kubernetes-secrets--configmaps)
7. [Deploy LangGraph Agent (Backend)](#7-deploy-langgraph-agent-backend)
8. [Deploy Translator Service](#8-deploy-translator-service)
9. [Deploy Streamlit Frontend](#9-deploy-streamlit-frontend)
10. [Networking & Service Discovery](#10-networking--service-discovery)
11. [HPA Auto-Scaling](#11-hpa-auto-scaling)
12. [Verify the Deployment](#12-verify-the-deployment)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Prerequisites

### Local tools required

| Tool | Install |
|---|---|
| `gcloud` CLI | https://cloud.google.com/sdk/docs/install |
| `kubectl` | `gcloud components install kubectl` |
| `helm` v3+ | https://helm.sh/docs/intro/install/ |
| `docker` | https://docs.docker.com/get-docker/ |

### Code prerequisites (finish before deploying)

The following items in the codebase are stubs and **must be completed** before the system will function on GKE:

- **`streamlit-app/utils/api_client.py`** — `upload_paper()` and `submit_query()` are hardcoded mocks. Implement them as real `httpx`/`requests` calls to the agent's `/upload` and `/query` endpoints.
- **`agent/src/agent/graph.py`** — `translate_before` and `translate_after` nodes are no-ops. Implement them as `httpx` calls to the Translator Service per `docs/TRANSLATOR_SERVICE_SPEC.md` Section 8.
- **`translator-service/`** — Create this directory with `app.py`, `translator.py`, `Dockerfile`, and `requirements.txt` per `docs/TRANSLATOR_SERVICE_SPEC.md`.
- **`streamlit-app/`** — There is no `Dockerfile`. Create one (shown in [Section 4](#4-prepare-docker-images)).

---

## 2. GCP & GKE Cluster Setup

### 2.1 Authenticate and set project

```bash
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID
gcloud config set compute/region us-central1
gcloud config set compute/zone us-central1-a
```

### 2.2 Enable required APIs

```bash
gcloud services enable \
  container.googleapis.com \
  artifactregistry.googleapis.com \
  translate.googleapis.com \
  cloudresourcemanager.googleapis.com
```

### 2.3 Create the GKE cluster

```bash
gcloud container clusters create research-assistant \
  --zone us-central1-a \
  --machine-type e2-standard-4 \
  --num-nodes 2 \
  --min-nodes 2 \
  --max-nodes 5 \
  --enable-autoscaling \
  --disk-size 50GB \
  --release-channel regular
```

> **Cost note:** `e2-standard-4` (4 vCPU / 16 GB) is recommended. Milvus standalone requires at least 8 GB RAM on its node.

### 2.4 Get cluster credentials

```bash
gcloud container clusters get-credentials research-assistant \
  --zone us-central1-a

# Verify kubectl is connected
kubectl get nodes
```

### 2.5 Create the application namespace

```bash
kubectl create namespace research-assistant
```

---

## 3. Artifact Registry Setup

### 3.1 Create a repository

```bash
gcloud artifacts repositories create research-assistant \
  --repository-format docker \
  --location us-central1 \
  --description "Research Assistant container images"
```

### 3.2 Configure Docker authentication

```bash
gcloud auth configure-docker us-central1-docker.pkg.dev
```

Define a reusable prefix for image tags:

```bash
export REGISTRY=us-central1-docker.pkg.dev/YOUR_GCP_PROJECT_ID/research-assistant
```

---

## 4. Prepare Docker Images

### 4.1 Agent (LangGraph + FastAPI)

The `Dockerfile` already exists at `agent/Dockerfile`. Build and push:

```bash
cd agent/

docker build -t ${REGISTRY}/agent:latest .
docker push ${REGISTRY}/agent:latest

docker buildx build --platform linux/amd64 -t ${REGISTRY}/agent:v1 --push .
```

### 4.2 Streamlit Frontend

There is no `Dockerfile` yet. Create `streamlit-app/Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
```

Also update `streamlit-app/requirements.txt` to include the HTTP client:

```
streamlit>=1.28.0
httpx>=0.27.0
```

Build and push:

```bash
cd streamlit-app/

docker build -t ${REGISTRY}/streamlit:latest .
docker push ${REGISTRY}/streamlit:latest
```

### 4.3 Translator Service

The `translator-service/` directory and its `Dockerfile` must be created first (see `docs/TRANSLATOR_SERVICE_SPEC.md` Sections 1–4). Once created, build and push:

```bash
docker buildx build --platform linux/amd64 \
  -t ${REGISTRY}/translator:latest \
  --push ./translator-service/
```

### 4.4 Milvus

Milvus uses the official image — no custom build needed. It will be pulled directly during Helm deployment.

---

## 5. Deploy Milvus (Vector Database)

Use the official Milvus Helm chart. Milvus standalone bundles etcd and MinIO as dependencies.

### 5.1 Add the Milvus Helm repo

```bash
helm repo add milvus https://zilliz.github.io/milvus-helm
helm repo update
```

### 5.2 Deploy Milvus standalone

For 30 papers (~1,200 chunks at 768 dimensions ≈ 15 MB of vectors), a single standalone pod with modest resources is sufficient. No clustering or scaling is needed at this stage.

```bash
helm install milvus milvus/milvus \
  --namespace research-assistant \
  --set cluster.enabled=false \
  --set etcd.replicaCount=1 \
  --set minio.mode=standalone \
  --set minio.persistence.size=20Gi \
  --set pulsar.enabled=false \
  --set pulsarv3.enabled=false \
  --set milvus.image.all.tag=v2.4.0 \
  --set service.type=ClusterIP \
  --set standalone.resources.requests.memory=2Gi \
  --set standalone.resources.requests.cpu=500m \
  --set standalone.resources.limits.memory=4Gi \
  --set standalone.resources.limits.cpu=1 \
  --set persistence.enabled=true \
  --set persistence.size=10Gi \
  --wait --timeout 10m
```

### 5.3 Verify Milvus is running

```bash
kubectl get pods -n research-assistant -l app.kubernetes.io/name=milvus

# Expected: milvus-standalone-xxx  Running
# Port 19530 (gRPC) and 9091 (HTTP/health) should be bound
```

### 5.4 Note the internal service hostname

Inside the cluster, Milvus is reachable at:

```
milvus.research-assistant.svc.cluster.local:19530
```

This value will be used in the agent's environment variables.

### 5.5 Verify connectivity from the agent

After Milvus is running, confirm the agent pod can reach it on port 19530. This is the only connection the backend needs.

```bash
# Once the agent pod is deployed (Section 7), test from inside it:
kubectl exec -it <agent-pod> -n research-assistant -- \
  python -c "
from pymilvus import connections
connections.connect(host='milvus.research-assistant.svc.cluster.local', port=19530)
print('Milvus connected OK')
"
```

Expected output: `Milvus connected OK`

---

## 6. Configure Kubernetes Secrets & ConfigMaps

### 6.1 Create the agent secret

All sensitive values go into a single Kubernetes Secret. Replace the placeholders with real values.

```bash
kubectl create secret generic agent-secrets \
  --namespace research-assistant \
  --from-literal=GOOGLE_API_KEY=your_google_api_key_here \
  --from-literal=LANGSMITH_API_KEY=your_langsmith_api_key_here \
  --from-literal=LANGSMITH_PROJECT=your_project_name
```

### 6.2 Create the agent ConfigMap (non-sensitive config)

```bash
kubectl apply -f - <<EOF
apiVersion: v1
kind: ConfigMap
metadata:
  name: agent-config
  namespace: research-assistant
data:
  MILVUS_URI: "http://milvus.research-assistant.svc.cluster.local:9091"
  MILVUS_HOST: "milvus.research-assistant.svc.cluster.local"
  MILVUS_PORT: "19530"
  MILVUS_COLLECTION_NAME: "research_docs"
  LANGSMITH_TRACING: "true"
  LANGSMITH_ENDPOINT: "https://api.smith.langchain.com"
  TRANSLATOR_URL: "http://translator.research-assistant.svc.cluster.local:8080"
EOF
```

### 6.3 Create the Streamlit ConfigMap

```bash
kubectl apply -f - <<EOF
apiVersion: v1
kind: ConfigMap
metadata:
  name: streamlit-config
  namespace: research-assistant
data:
  AGENT_BASE_URL: "http://agent.research-assistant.svc.cluster.local:8000"
EOF
```

> The Streamlit `api_client.py` must read `AGENT_BASE_URL` from the environment and use it as the base URL for all API calls.

---

## 7. Deploy LangGraph Agent (Backend)

Update the existing Helm chart at `helm/langgraph/` with the correct image and environment bindings.

### 7.1 Update `helm/langgraph/values.yaml`

```yaml
replicaCount: 1

image:
  repository: us-central1-docker.pkg.dev/YOUR_GCP_PROJECT_ID/research-assistant/agent
  tag: latest
  pullPolicy: Always

service:
  type: ClusterIP
  port: 8000

containerPort: 8000

envFrom:
  - configMapRef:
      name: agent-config
  - secretRef:
      name: agent-secrets

resources:
  requests:
    cpu: "500m"
    memory: "512Mi"
  limits:
    cpu: "1"
    memory: "1Gi"

livenessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 15
  periodSeconds: 20

readinessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 10
  periodSeconds: 10
```

### 7.2 Update `helm/langgraph/templates/deployment.yaml`

Ensure the template exposes `containerPort` and injects env vars from `envFrom`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "langgraph.fullname" . }}
  namespace: {{ .Release.Namespace }}
  labels:
    {{- include "langgraph.labels" . | nindent 4 }}
spec:
  replicas: {{ .Values.replicaCount }}
  selector:
    matchLabels:
      {{- include "langgraph.selectorLabels" . | nindent 6 }}
  template:
    metadata:
      labels:
        {{- include "langgraph.selectorLabels" . | nindent 8 }}
    spec:
      containers:
        - name: {{ .Chart.Name }}
          image: "{{ .Values.image.repository }}:{{ .Values.image.tag }}"
          imagePullPolicy: {{ .Values.image.pullPolicy }}
          ports:
            - containerPort: {{ .Values.containerPort }}
          envFrom:
            {{- toYaml .Values.envFrom | nindent 12 }}
          livenessProbe:
            {{- toYaml .Values.livenessProbe | nindent 12 }}
          readinessProbe:
            {{- toYaml .Values.readinessProbe | nindent 12 }}
          resources:
            {{- toYaml .Values.resources | nindent 12 }}
```

### 7.3 Update `helm/langgraph/templates/service.yaml`

```yaml
apiVersion: v1
kind: Service
metadata:
  name: agent
  namespace: {{ .Release.Namespace }}
  labels:
    {{- include "langgraph.labels" . | nindent 4 }}
spec:
  type: {{ .Values.service.type }}
  selector:
    {{- include "langgraph.selectorLabels" . | nindent 4 }}
  ports:
    - port: {{ .Values.service.port }}
      targetPort: {{ .Values.containerPort }}
      protocol: TCP
      name: http
```

### 7.4 Install the agent Helm chart

```bash
helm install agent ./helm/langgraph \
  --namespace research-assistant \
  --wait

kubectl get pods -n research-assistant -l app.kubernetes.io/name=langgraph
```

---

## 8. Deploy Translator Service

Deploy the Translator Service using raw Kubernetes manifests (the project does not have a Helm chart for it). Create the manifest files under `k8s/translator/` as specified in `docs/TRANSLATOR_SERVICE_SPEC.md` Sections 7.2–7.3, then apply them.

### 8.1 Apply the manifests

```bash
kubectl apply -f k8s/translator/deployment.yaml
kubectl apply -f k8s/translator/service.yaml
```

### 8.2 Verify the translator is running

```bash
kubectl get pods -n research-assistant -l app=translator
# Expected: translator-xxxx   1/1   Running

# Quick health check via port-forward
kubectl port-forward svc/translator 8080:8080 -n research-assistant &
curl http://localhost:8080/health
# Expected: {"status":"ok"}

curl -X POST http://localhost:8080/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello", "source_lang": "en", "target_lang": "es"}'
# Expected: {"translated_text":"Hola","source_lang":"en","target_lang":"es"}
```

### 8.3 Note the internal service hostname

Inside the cluster the translator is reachable at:

```
http://translator.research-assistant.svc.cluster.local:8080
```

This is already included in the `agent-config` ConfigMap as `TRANSLATOR_URL` (added in Section 6.2).

---

## 9. Deploy Streamlit Frontend

### 9.1 Update `helm/streamlit/values.yaml`

```yaml
replicaCount: 1

image:
  repository: us-central1-docker.pkg.dev/YOUR_GCP_PROJECT_ID/research-assistant/streamlit
  tag: latest
  pullPolicy: Always

service:
  type: LoadBalancer    # Exposes externally via GCP Load Balancer
  port: 80
  targetPort: 8501

containerPort: 8501

envFrom:
  - configMapRef:
      name: streamlit-config

resources:
  requests:
    cpu: "250m"
    memory: "256Mi"
  limits:
    cpu: "500m"
    memory: "512Mi"

livenessProbe:
  httpGet:
    path: /_stcore/health
    port: 8501
  initialDelaySeconds: 20
  periodSeconds: 20

readinessProbe:
  httpGet:
    path: /_stcore/health
    port: 8501
  initialDelaySeconds: 10
  periodSeconds: 10
```

### 9.2 Update `helm/streamlit/templates/deployment.yaml`

Apply the same pattern as the agent deployment template above, substituting `streamlit` names.

### 9.3 Fix the service type typo

The existing `values.yaml` has `service.type: PortNode`. Change it to `NodePort` or `LoadBalancer` (recommended for GKE external access).

### 9.4 Install the Streamlit Helm chart

```bash
helm install streamlit ./helm/streamlit \
  --namespace research-assistant \
  --wait

# Wait for the external IP to be assigned
kubectl get service streamlit -n research-assistant --watch
```

Once `EXTERNAL-IP` is populated, the app is accessible at `http://<EXTERNAL-IP>/`.

---

## 10. Networking & Service Discovery

### Internal DNS (ClusterIP services)

All inter-service communication uses Kubernetes DNS:

| Service | DNS Name | Port |
|---|---|---|
| LangGraph Agent | `agent.research-assistant.svc.cluster.local` | `8000` |
| Translator Service | `translator.research-assistant.svc.cluster.local` | `8080` |
| Milvus | `milvus.research-assistant.svc.cluster.local` | `19530` (gRPC), `9091` (HTTP) |
| Streamlit | External only | `80` (LoadBalancer) |

### Communication flow in cluster

```
User Browser
    │  HTTP (Public IP)
    ▼
LoadBalancer (Streamlit :80)
    │  HTTP (ClusterIP)
    ▼
Streamlit Pod (:8501)
    │  HTTP (ClusterIP) → agent.research-assistant:8000
    ▼
Agent Pod (:8000)
    ├── HTTP (ClusterIP) → translator.research-assistant:8080  [translate query]
    │       ▼
    │   Translator Pod (:8080)
    │       │  HTTPS (egress) → Cloud Translation API
    │       ▼
    │   Google Cloud Translation API
    │
    ├── gRPC (ClusterIP) → milvus.research-assistant:19530     [vector search]
    │       ▼
    │   Milvus Pod (:19530)
    │
    └── HTTP (ClusterIP) → translator.research-assistant:8080  [translate results]
```

### Google Cloud Translation API access

The **Translator Service** pods call the Google Cloud Translation API. GKE nodes have outbound internet access by default. `GOOGLE_API_KEY` is injected into the translator pod from `agent-secrets` (see `docs/TRANSLATOR_SERVICE_SPEC.md` Section 7.2).

---

## 11. HPA Auto-Scaling

### Milvus HPA

Not configured at this stage. A single Milvus standalone pod is sufficient for 30 papers. HPA can be added later if load testing reveals a bottleneck.

### Agent HPA (optional)

```bash
kubectl apply -f - <<EOF
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: agent-hpa
  namespace: research-assistant
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: agent
  minReplicas: 1
  maxReplicas: 3
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
EOF
```

### Verify HPA

```bash
kubectl get hpa -n research-assistant
```

---

## 12. Verify the Deployment

### 12.1 Check all pods are running

```bash
kubectl get pods -n research-assistant
```

Expected output:

```
NAME                         READY   STATUS    RESTARTS
agent-xxxx                   1/1     Running   0
translator-xxxx              1/1     Running   0
milvus-standalone-xxxx       1/1     Running   0
milvus-etcd-xxxx             1/1     Running   0
milvus-minio-xxxx            1/1     Running   0
streamlit-xxxx               1/1     Running   0
```

### 12.2 Check services

```bash
kubectl get svc -n research-assistant
```

### 12.3 Test translator health endpoint

```bash
kubectl port-forward svc/translator 8080:8080 -n research-assistant &

curl http://localhost:8080/health
# Expected: {"status":"ok"}

curl http://localhost:8080/languages
# Expected: {"supported_languages":["en","es","fr","it"]}
```

### 12.4 Test agent health endpoint

```bash
# Port-forward to the agent locally
kubectl port-forward svc/agent 8000:8000 -n research-assistant &

curl http://localhost:8000/health
# Expected: {"status":"ok"}
```

### 12.5 Test a full query through the agent

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval augmented generation?"}'
```

### 12.6 Test the Streamlit frontend

Get the external IP:

```bash
kubectl get svc streamlit -n research-assistant -o jsonpath='{.status.loadBalancer.ingress[0].ip}'
```

Open `http://<EXTERNAL-IP>/` in a browser.

### 12.7 Test paper upload via agent

```bash
curl -X POST http://localhost:8000/upload \
  -F "files[]=@/path/to/paper.pdf" \
  -F "domain=AI"
```

---

## 13. Troubleshooting

### Pod stuck in `Pending`

```bash
kubectl describe pod <pod-name> -n research-assistant
```

Common causes:
- **Insufficient resources**: Scale the node pool or reduce resource requests
- **Image pull error**: Verify the Artifact Registry path and that `gcloud auth configure-docker` was run

### Agent cannot connect to Milvus

```bash
kubectl logs <agent-pod> -n research-assistant
```

- Confirm `MILVUS_HOST` is `milvus.research-assistant.svc.cluster.local`
- Check Milvus pod is `Running`: `kubectl get pods -n research-assistant -l app.kubernetes.io/name=milvus`
- Verify Milvus service exists: `kubectl get svc milvus -n research-assistant`

### Streamlit shows blank page or connection refused

- The `AGENT_BASE_URL` env var must be set correctly in `streamlit-config`
- The `api_client.py` TODO stubs must be fully implemented
- Check Streamlit logs: `kubectl logs <streamlit-pod> -n research-assistant`

### Translator pod crashes or CrashLoopBackOff

```bash
kubectl logs -l app=translator -n research-assistant --tail=50
```

- Verify `GOOGLE_API_KEY` is injected: `kubectl describe pod <translator-pod> -n research-assistant`
- Ensure `translate.googleapis.com` is enabled: `gcloud services list --enabled | grep translate`
- Confirm the image was built for `linux/amd64` (required on GKE from Apple Silicon)

### Agent cannot reach the translator

- Verify the translator Service exists: `kubectl get svc translator -n research-assistant`
- Check `TRANSLATOR_URL` is in the agent ConfigMap: `kubectl get configmap agent-config -n research-assistant -o yaml`
- Test DNS resolution from inside the agent pod:

```bash
kubectl exec -it <agent-pod> -n research-assistant -- \
  curl http://translator.research-assistant.svc.cluster.local:8080/health
```

### Google Cloud Translation API errors

- Verify `GOOGLE_API_KEY` secret is set: `kubectl get secret agent-secrets -n research-assistant -o yaml`
- Ensure the `Cloud Translation API` is enabled: `gcloud services list --enabled | grep translate`

### View all logs at once

```bash
# Agent logs
kubectl logs -l app.kubernetes.io/name=langgraph -n research-assistant --tail=50

# Streamlit logs
kubectl logs -l app.kubernetes.io/name=streamlit -n research-assistant --tail=50

# Translator logs
kubectl logs -l app=translator -n research-assistant --tail=50

# Milvus logs
kubectl logs -l app.kubernetes.io/name=milvus -n research-assistant --tail=50
```

### Delete and redeploy a chart

```bash
helm uninstall agent -n research-assistant
helm install agent ./helm/langgraph --namespace research-assistant
```

---

## Summary: Deployment Checklist

```
[ ] 1.  gcloud auth + project configured
[ ] 2.  GKE cluster created (research-assistant)
[ ] 3.  Artifact Registry repository created
[ ] 4.  streamlit-app/Dockerfile created
[ ] 5.  streamlit-app/utils/api_client.py stubs implemented
[ ] 6.  translator-service/ directory created (app.py, translator.py, Dockerfile, requirements.txt)
[ ] 7.  translate_before_node and translate_after_node implemented in graph.py
[ ] 8.  agent image built and pushed to Artifact Registry
[ ] 9.  translator image built and pushed to Artifact Registry (linux/amd64)
[ ] 10. streamlit image built and pushed to Artifact Registry
[ ] 11. Milvus deployed via Helm (milvus/milvus chart, standalone, single pod)
[ ] 12. Milvus pod Running and reachable on port 19530
[ ] 13. Kubernetes Secret created (GOOGLE_API_KEY, LANGSMITH_API_KEY)
[ ] 14. ConfigMaps created (agent-config with TRANSLATOR_URL, streamlit-config)
[ ] 15. k8s/translator/deployment.yaml and service.yaml created and applied
[ ] 16. Translator /health endpoint verified
[ ] 17. helm/langgraph/values.yaml updated with real image + env vars
[ ] 18. helm/streamlit/values.yaml updated with real image + LoadBalancer
[ ] 19. Agent deployed via helm install
[ ] 20. Streamlit deployed via helm install
[ ] 21. All pods verified Running (agent, translator, milvus-*, streamlit)
[ ] 22. Agent /health endpoint verified
[ ] 23. Streamlit external IP accessible in browser
[ ] 24. End-to-end upload + query flow tested (all 4 languages)
```

---

_Generated: February 2026_
