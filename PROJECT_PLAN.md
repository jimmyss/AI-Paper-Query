# Research Assistant Agent - Project Plan

## Concern

Papers must be indexed and embedded in their original language
Will RAG work?

## Table of Contents

1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Technology Stack](#technology-stack)
4. [Component Breakdown](#component-breakdown)
5. [Implementation Phases](#implementation-phases)
6. [Deployment Strategy](#deployment-strategy)
7. [Testing Strategy](#testing-strategy)
8. [Documentation Requirements](#documentation-requirements)
9. [Timeline & Milestones](#timeline--milestones)

---

## Project Overview

### Objective

Build an AI-powered research assistant that combines:

- **AI Agent** (LangGraph) for orchestration
- **RAG Pipeline** for domain-specific paper retrieval
- **Multilingual Translation Service** (English, Spanish, French, Italian)
- **Vector Database** with auto-scaling capabilities
- **Web Interface** (Streamlit) for user interaction

### Key Requirements

- Index 30 academic papers (10 AI, 10 Security, 10 Other domains)
- Support 4 languages: English, Spanish, French, Italian
- Deploy all services on Google Kubernetes Engine (GKE)
- Enable auto-scaling for vector database (1-5 pods, CPU ≥70%)
- Compare indexing algorithms: IVF_PQ, DiskANN, HNSW

---

## System Architecture

### High-Level Architecture

**Critical Design Principle: The AI Agent acts as the CENTRAL ORCHESTRATOR**

All communication MUST flow through the AI Agent. No direct communication between:

- Streamlit ↔ Translator Service
- Streamlit ↔ Vector Database
- Translator Service ↔ Vector Database

```
┌─────────────────┐
│  Streamlit Web  │
│    Application  │
└────────┬────────┘
         │ HTTP/REST
         │ (ONLY communication)
         ▼
┌────────────────────────────────────┐
│         AI Agent                   │
│      (LangGraph)                   │
│   CENTRAL ORCHESTRATOR             │
│                                    │
│  ┌──────────────────────────────┐  │
│  │  Orchestrates all workflows  │  │
│  │  - Translation coordination  │  │
│  │  - Vector DB queries         │  │
│  │  - Response generation       │  │
│  │  - Paper retrieval           │  │
│  └──────────────────────────────┘  │
└─────┬──────────────────┬───────────┘
      │                  │
      │ HTTP/REST        │ HTTP/REST
      │ (Standardized)   │ (Standardized)
      ▼                  ▼
┌──────────┐        ┌──────────┐
│Translator│        │  Vector  │
│ Service  │        │Database  │
│          │        │          │
│(Passive) │        │(Passive) │
└──────────┘        └──────────┘

NO DIRECT COMMUNICATION BETWEEN SERVICES
```

### Component Interactions

**All interactions MUST go through the AI Agent:**

1. **User → Streamlit**: Upload papers, submit queries
2. **Streamlit → AI Agent**: Forward user requests (ONLY entry point)
3. **AI Agent → Translator**: Orchestrate translation requests
4. **AI Agent → Vector DB**: Orchestrate paper retrieval queries
5. **AI Agent → Streamlit**: Return formatted responses (ONLY exit point)

**Why Central Orchestration?**

- Single point of control for workflow logic
- Consistent error handling and retry logic
- Easier to maintain and debug
- Enables complex multi-step reasoning
- Ensures proper state management across services

---

## Technology Stack

### Core Technologies

- **AI Agent Framework**: LangGraph
- **LLM**: OpenAI GPT-4 or Anthropic Claude (via API)
- **Vector Database**:
  - Primary: Milvus or Qdrant (for GKE deployment)
  - Alternative: Weaviate, Pinecone
- **Embedding Model**:
  - OpenAI `text-embedding-3-large` or
  - Sentence Transformers (`all-MiniLM-L6-v2` multilingual)
- **Translation Service**:
  - Option 1: Google Cloud Translation API (containerized)
  - Option 2: Hugging Face Transformers (MarianMT models)
  - Option 3: Custom Docker container with `transformers` library
- **Web Framework**: Streamlit
- **Container Orchestration**: Google Kubernetes Engine (GKE)
- **Container Registry**: Google Container Registry (GCR) or Artifact Registry

### Supporting Technologies

- **Python**: 3.10+
- **Docker**: For containerization
- **Kubernetes**: For orchestration
- **Helm**: Optional, for K8s deployments
- **gRPC/REST**: For service communication
- **Monitoring**: Prometheus/Grafana (optional)

---

## Component Breakdown

### 1. Web Application (Streamlit) - 20%

#### Features

- **Paper Upload Interface**
  - File upload widget (PDF support)
  - Domain selection dropdown (AI, Security, Other)
  - Upload progress indicator
  - Paper metadata display

- **Query Interface**
  - Text input for user queries
  - Language selection (EN, ES, FR, IT)
  - Domain filter (optional)
  - Submit button

- **Response Display**
  - Answer section (formatted text)
  - Reference list (2 papers with links/metadata)
  - Loading indicators
  - Error handling

#### File Structure

```
streamlit-app/
├── app.py                 # Main Streamlit application
├── components/
│   ├── upload.py          # Paper upload component
│   ├── query.py           # Query input component
│   └── results.py         # Results display component
├── utils/
│   ├── api_client.py      # Client for AI Agent API
│   └── file_handler.py    # PDF processing utilities
└── requirements.txt
```

---

### 2. AI Agent (LangGraph) - 30%

#### Central Orchestrator Role

**The AI Agent is the SINGLE point of orchestration for the entire system.**

**Responsibilities:**

- **Orchestrates** all communication between Streamlit, Translator Service, and Vector Database
- **Manages** the complete workflow from query receipt to response delivery
- **Coordinates** translation requests (query → English, response → user language)
- **Orchestrates** vector database queries for paper retrieval
- **Generates** context-aware answers using retrieved papers
- **Ensures** consistent output format and error handling
- **Maintains** state throughout the multi-step process

**Architectural Pattern:**

- **Hub-and-Spoke Model**: AI Agent is the hub, all services are spokes
- **Request-Response Pattern**: Services are passive, only respond to agent requests
- **Stateful Orchestration**: Agent maintains conversation state and context

#### Agent Workflow Design

**LangGraph State Graph - Complete Orchestration Flow:**

```
┌─────────────────────────────────────────────────────────┐
│              AI Agent Orchestration Flow                 │
└─────────────────────────────────────────────────────────┘

1. [Receive Query]
   └─> Accept user query from Streamlit (ONLY entry point)
   └─> Validate input, extract metadata (language, domain)

2. [Detect Language] (if not provided)
   └─> Use language detection (or trust Streamlit input)
   └─> Store in agent state

3. [Orchestrate Translation] → Translator Service
   └─> IF query language ≠ English:
       └─> Call Translator Service: translate(query, source_lang, "en")
       └─> Store translated query in state
   └─> ELSE: Use original query

4. [Orchestrate Paper Retrieval] → Vector Database
   └─> Generate query embedding
   └─> Call Vector Database: search(embedding, domain, top_k=10)
   └─> Receive relevant paper chunks with metadata
   └─> Store retrieved context in state

5. [Generate Answer]
   └─> Use LLM with retrieved context
   └─> Enforce citation requirements (must reference papers)
   └─> Generate answer grounded in retrieved papers

6. [Select Top Papers]
   └─> Analyze retrieved papers and citations
   └─> Identify 2 most relevant papers
   └─> Extract paper metadata (title, authors, etc.)

7. [Orchestrate Response Translation] → Translator Service
   └─> IF user language ≠ English:
       └─> Call Translator Service: translate(answer, "en", target_lang)
       └─> Translate paper titles/metadata if needed
   └─> ELSE: Use original English response

8. [Format Output]
   └─> Structure response with:
       - Answer (in user's language)
       - 2 paper references (with metadata)
   └─> Validate output format

9. [Return Response]
   └─> Send formatted response to Streamlit (ONLY exit point)
   └─> Handle errors gracefully
```

**Key Orchestration Points:**

- **Translation Orchestration**: Agent decides when/if translation is needed
- **Retrieval Orchestration**: Agent formulates queries, filters by domain, manages retrieval
- **Response Orchestration**: Agent combines LLM output with retrieved papers
- **Error Handling**: Agent handles failures from any service gracefully

#### Design Patterns to Minimize Hallucinations

- **Structured Output**: Use Pydantic models for response validation
- **Citation Requirements**: Force LLM to cite specific papers
- **Context Window Management**: Limit retrieved chunks, prioritize relevance
- **Temperature Control**: Lower temperature (0.1-0.3) for factual responses
- **Prompt Engineering**: Explicit instructions to only use provided context

#### Communication Interface

**AI Agent as Central API Gateway:**

- **Protocol**: REST API (JSON)
- **Endpoints**:
  - `POST /query` - Process user query (ONLY entry point for Streamlit)
    - Request: `{"query": "...", "language": "es", "domain": "AI"}`
    - Response: `{"answer": "...", "references": [{"title": "...", "authors": "...", "paper_id": "..."}, ...]}`
  - `GET /health` - Health check
  - `POST /papers/index` - Index new paper (optional, for paper uploads)

**Agent's Internal Service Clients:**

The agent maintains clients to communicate with downstream services:

- **Translator Client**:
  - `translate(text, source_lang, target_lang)` → Translator Service
  - Handles retries, error handling, timeout management
- **Vector DB Client**:
  - `search(query_embedding, domain, top_k)` → Vector Database
  - `get_paper_metadata(paper_ids)` → Vector Database
  - Manages connection pooling, query optimization

**Standardized Communication Protocol:**

All service-to-service communication uses a consistent interface:

- **Request Format**: JSON with standardized fields
- **Response Format**: JSON with standardized structure
- **Error Handling**: Consistent error codes and messages
- **Timeout Management**: Configurable timeouts per service
- **Retry Logic**: Exponential backoff for transient failures

#### Standardized Communication Interface/System

**Purpose:** Ensure consistent, reliable communication between AI Agent and all services.

**Interface Specification:**

**1. Request Format (Agent → Services)**

```json
{
  "request_id": "uuid",
  "timestamp": "ISO-8601",
  "service": "translator|vector_db",
  "operation": "translate|search|get_metadata",
  "parameters": {
    // Service-specific parameters
  },
  "metadata": {
    "user_language": "es",
    "domain": "AI",
    "retry_count": 0
  }
}
```

**2. Response Format (Services → Agent)**

```json
{
  "request_id": "uuid",
  "status": "success|error",
  "data": {
    // Service-specific response data
  },
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable message",
    "details": {}
  },
  "metadata": {
    "processing_time_ms": 150,
    "service_version": "1.0.0"
  }
}
```

**3. Error Codes (Standardized)**

- `SERVICE_UNAVAILABLE`: Service is down or unreachable
- `TIMEOUT`: Request exceeded timeout threshold
- `INVALID_REQUEST`: Malformed request
- `RATE_LIMIT`: Too many requests
- `INTERNAL_ERROR`: Service internal error

**4. Implementation**

- **Translator Service**: Must implement this interface for all endpoints
- **Vector Database**: Must implement this interface for all endpoints
- **AI Agent**: Uses this interface when calling any service

**Benefits:**

- Consistent error handling across all services
- Easier debugging and monitoring
- Simplified retry logic
- Better observability (request_id tracking)

#### File Structure

```
ai-agent/
├── main.py                    # FastAPI server (API gateway)
│                              # ONLY entry/exit point for Streamlit
├── agent/
│   ├── graph.py              # LangGraph state graph definition
│   ├── nodes.py              # Individual node implementations
│   │   ├── receive_query.py      # Entry node
│   │   ├── translate_node.py     # Orchestrates translation
│   │   ├── retrieve_node.py      # Orchestrates vector DB query
│   │   ├── generate_node.py      # LLM answer generation
│   │   ├── select_papers_node.py # Paper selection logic
│   │   └── format_response_node.py # Response formatting
│   ├── state.py              # State schema definition
│   └── prompts.py            # Prompt templates
├── services/                 # Service clients (orchestration layer)
│   ├── translator_client.py  # Client for Translator Service
│   │   └── translate(text, src, tgt) → calls Translator API
│   ├── vector_db_client.py   # Client for Vector Database
│   │   ├── search(embedding, domain, top_k) → calls Vector DB API
│   │   └── get_metadata(paper_ids) → calls Vector DB API
│   └── communication.py      # Standardized communication protocol
│       ├── RequestBuilder    # Builds standardized requests
│       ├── ResponseParser    # Parses standardized responses
│       └── ErrorHandler      # Handles service errors
├── models/
│   ├── schemas.py            # Pydantic models for I/O
│   │   ├── QueryRequest      # Input from Streamlit
│   │   ├── QueryResponse     # Output to Streamlit
│   │   └── InternalState     # LangGraph state model
│   └── service_models.py     # Models for service communication
├── utils/
│   ├── error_handler.py      # Centralized error handling
│   └── logging.py            # Orchestration logging
├── Dockerfile
└── requirements.txt
```

**Key Implementation Notes:**

- `main.py` exposes ONLY the `/query` endpoint to Streamlit
- All service communication happens through `services/` clients
- Nodes in `agent/nodes.py` use service clients, never direct HTTP calls
- Standardized communication protocol ensures consistency

---

### 3. Translator Service - 15%

#### Service Design

**Role: Passive Service (Responds Only to AI Agent Requests)**

- **Supported Languages**: English, Spanish, French, Italian
- **Communication Pattern**: Only receives requests from AI Agent, never initiates communication
- **API Endpoints**:
  - `POST /translate` - Translate text (called by AI Agent only)
    - Body: Standardized request format (see Communication Interface)
    - Response: Standardized response format
  - `GET /health` - Health check (for monitoring)
  - `GET /languages` - List supported languages (optional, for debugging)

**Important:** This service does NOT communicate directly with:

- ❌ Streamlit (forbidden)
- ❌ Vector Database (forbidden)
- ✅ Only AI Agent (allowed)

#### Implementation Options

**Option 1: Hugging Face Transformers (Recommended)**

- Use MarianMT models for each language pair
- Containerize with Docker
- Lightweight, no external API dependencies

**Option 2: Google Cloud Translation API**

- Use official Google Cloud SDK
- Requires API key
- Higher quality, but external dependency

**Option 3: Custom Container**

- Build Docker image with `transformers` library
- Pre-load models at startup
- Expose REST API

#### File Structure

```
translator-service/
├── app.py                 # FastAPI/Flask server
├── models/
│   └── translator.py      # Translation logic
├── Dockerfile
└── requirements.txt
```

---

### 4. Vector Database & RAG Pipeline - 20%

#### Vector Database Selection

**Role: Passive Service (Responds Only to AI Agent Requests)**

The Vector Database is accessed ONLY through the AI Agent. It does NOT communicate directly with:

- ❌ Streamlit (forbidden)
- ❌ Translator Service (forbidden)
- ✅ Only AI Agent (allowed)

**Recommended: Milvus**

- Native Kubernetes support
- Supports IVF_PQ, HNSW indexing
- Good performance for academic papers
- Auto-scaling capabilities
- REST API for agent queries

**Alternative: Qdrant**

- Kubernetes operator available
- Good performance
- Simpler setup
- REST API for agent queries

**API Access Pattern:**

- AI Agent generates query embeddings
- AI Agent calls Vector DB search API (standardized interface)
- Vector DB returns relevant paper chunks
- AI Agent processes results and generates answer

#### Paper Processing Pipeline

1. **PDF Extraction**
   - Extract text from PDFs
   - Handle multi-column layouts
   - Preserve structure (sections, citations)

2. **Chunking Strategy**
   - Chunk size: 512-1024 tokens
   - Overlap: 100-200 tokens
   - Preserve metadata (title, authors, domain, section)

3. **Embedding Generation**
   - Generate embeddings for each chunk
   - Store original language embeddings
   - Use multilingual embedding model

4. **Indexing**
   - Create collections per domain (AI, Security, Other)
   - Store metadata: title, authors, domain, language, paper_id
   - Implement three indexing algorithms:
     - IVF_PQ (Product Quantization)
     - DiskANN (Disk-based ANN)
     - HNSW (Hierarchical Navigable Small World)

#### Evaluation Metrics

- **Indexing Time**: Time to index all 30 papers
- **Storage Size**: Total disk space used
- **Query Latency**: Time to retrieve top-k results
- **Recall@10**: Accuracy of retrieval

#### File Structure

```
rag-pipeline/
├── indexing/
│   ├── pdf_processor.py   # PDF text extraction
│   ├── chunker.py         # Text chunking logic
│   ├── embedder.py        # Embedding generation
│   └── indexer.py         # Vector DB indexing
├── retrieval/
│   ├── retriever.py       # Query retrieval logic
│   └── reranker.py        # Optional: reranking
├── evaluation/
│   ├── benchmark.py       # Algorithm comparison
│   └── metrics.py         # Evaluation metrics
├── Dockerfile
└── requirements.txt
```

#### Vector Database Deployment

- **Deployment**: StatefulSet or Deployment with PersistentVolume
- **Auto-scaling**: HorizontalPodAutoscaler (HPA)
  - Min replicas: 1
  - Max replicas: 5
  - CPU threshold: 70%
- **Storage**: PersistentVolumeClaim for data persistence

---

### 5. System Architecture Diagram - 10%

#### Diagram Components

- **User Interface Layer**: Streamlit app
- **Application Layer**: AI Agent (LangGraph)
- **Service Layer**: Translator Service
- **Data Layer**: Vector Database
- **Infrastructure**: GKE cluster, networking

#### Tools for Diagram

- Draw.io / Lucidchart
- Mermaid (for markdown)
- PlantUML
- Excalidraw

---

### 6. Limitations & Assumptions - 5%

#### Assumptions

- Papers are in PDF format
- Users have basic understanding of research domains
- Network latency between services is acceptable
- GKE cluster has sufficient resources
- Papers are primarily in English (with some multilingual support)

#### Limitations

- Translation quality depends on model selection
- RAG quality limited by chunking strategy
- Vector DB performance depends on indexing algorithm
- Limited to 4 languages
- No real-time collaboration features
- No user authentication/authorization
- Paper upload limited by file size

#### Trade-offs

- **Speed vs. Accuracy**: Faster indexing may reduce retrieval quality
- **Storage vs. Performance**: More indices = better performance, more storage
- **Cost vs. Quality**: Better models = higher API costs
- **Simplicity vs. Features**: Keeping system simple vs. adding features

---

## Implementation Phases (4-Week Timeline)

### Week 1: Foundation & Core Components

**Goal**: Get all components working locally with basic functionality

**Days 1-2: Setup & Streamlit**

- [ ] Set up Python virtual environments
- [ ] Create project structure
- [ ] Set up local development environment
- [ ] Implement basic Streamlit app (UI components)
- [ ] Implement PDF upload functionality
- [ ] Set up local vector database (Docker - Milvus/Qdrant)

**Days 3-4: Translator Service**

- [ ] Implement translator service (FastAPI/Flask)
- [ ] Integrate translation models (Hugging Face Transformers)
- [ ] Test all 4 language pairs (EN↔ES, EN↔FR, EN↔IT)
- [ ] Create Dockerfile for translator service
- [ ] Test translator service locally

**Days 5-7: AI Agent & RAG Pipeline**

- [ ] Implement basic RAG pipeline (PDF processing, chunking, embedding)
- [ ] Set up embedding generation (OpenAI or Sentence Transformers)
- [ ] Implement AI Agent with LangGraph (basic workflow)
- [ ] Create service clients (translator_client, vector_db_client)
- [ ] Implement standardized communication interface
- [ ] Test end-to-end flow locally (Streamlit → Agent → Services)

**Week 1 Milestone**: ✅ All components working locally, basic end-to-end flow functional

---

### Week 2: Vector Database & Indexing Algorithms

**Goal**: Index 30 papers and compare indexing algorithms

**Days 1-2: Paper Collection & Processing**

- [ ] Download/collect 30 papers (10 AI, 10 Security, 10 Other)
- [ ] Process all PDFs (extract text, chunk, generate embeddings)
- [ ] Set up vector database collections per domain
- [ ] Implement basic indexing (start with default/HNSW)

**Days 3-4: Indexing Algorithm Implementation**

- [ ] Implement IVF_PQ indexing algorithm
- [ ] Implement DiskANN indexing algorithm
- [ ] Implement HNSW indexing algorithm
- [ ] Create benchmarking script for comparison

**Days 5-7: Evaluation & Containerization**

- [ ] Index papers with all three algorithms
- [ ] Measure indexing time for each algorithm
- [ ] Measure storage size for each algorithm
- [ ] Document comparison results
- [ ] Create Dockerfiles for all remaining services (AI Agent, Streamlit)
- [ ] Test all containers locally
- [ ] Set up Kubernetes manifests (basic structure)

**Week 2 Milestone**: ✅ 30 papers indexed, algorithm comparison complete, all services containerized

---

### Week 3: GKE Deployment & Testing

**Goal**: Deploy everything on GKE and ensure it works

**Days 1-2: GKE Setup & Initial Deployment**

- [ ] Set up GKE cluster
- [ ] Configure container registry (GCR/Artifact Registry)
- [ ] Push all Docker images to registry
- [ ] Deploy vector database (StatefulSet with PersistentVolume)
- [ ] Configure vector database auto-scaling (HPA: 1-5 pods, CPU ≥70%)
- [ ] Verify vector database is accessible

**Days 3-4: Service Deployment**

- [ ] Deploy translator service
- [ ] Deploy AI agent
- [ ] Deploy Streamlit app
- [ ] Configure Kubernetes Services (ClusterIP for internal, LoadBalancer for Streamlit)
- [ ] Set up service discovery (DNS)
- [ ] Configure environment variables and secrets
- [ ] Test service-to-service communication

**Days 5-7: Testing & Optimization**

- [ ] End-to-end testing (all 4 languages)
- [ ] Test error handling (service failures, timeouts)
- [ ] Verify orchestrator pattern (no direct service communication)
- [ ] Load testing (concurrent users)
- [ ] Performance optimization (query latency, response time)
- [ ] Fix bugs and edge cases
- [ ] Create system architecture diagram

**Week 3 Milestone**: ✅ All services deployed on GKE, system tested and working

---

### Week 4: Documentation & Final Polish

**Goal**: Complete documentation and create required videos

**Days 1-2: Documentation**

- [ ] Complete README.md with:
  - Project overview and architecture
  - Prerequisites and setup instructions
  - Deployment guide (GKE)
  - Environment variables and configuration
  - API documentation
  - Indexing algorithm comparison results
  - Limitations and assumptions
  - Troubleshooting guide
- [ ] Document standardized communication interface
- [ ] Add code comments and docstrings
- [ ] Create architecture diagram (final version)

**Days 3-4: Video Preparation & Recording**

- [ ] Prepare demo script for functionality video
- [ ] Record functionality demo video:
  - Show Streamlit app
  - Upload papers
  - Test queries in all 4 languages
  - Show responses with references
  - Test each service independently on GKE (HTTP requests)
  - Demonstrate auto-scaling
- [ ] Prepare code walkthrough script
- [ ] Record code walkthrough video:
  - Explain project structure
  - Walk through AI Agent orchestration
  - Explain LangGraph workflow
  - Show service communication patterns
  - Explain key design decisions

**Days 5-7: Final Review & Submission**

- [ ] Review all code for quality
- [ ] Verify all requirements are met
- [ ] Test deployment one more time
- [ ] Finalize README.md
- [ ] Upload videos and verify links
- [ ] Create submission checklist
- [ ] Final review and polish

**Week 4 Milestone**: ✅ Complete documentation, videos recorded, ready for submission

---

### Critical Path Items (Must Complete On Time)

1. **Week 1**: AI Agent orchestration working locally
2. **Week 2**: 30 papers indexed, algorithm comparison done
3. **Week 3**: GKE deployment successful, all services communicating
4. **Week 4**: Documentation and videos complete

### Parallel Work Opportunities

- **Week 1**: Translator service and RAG pipeline can be developed in parallel
- **Week 2**: Indexing algorithm implementation can be parallelized
- **Week 3**: Service deployments can be done incrementally (don't wait for all)
- **Week 4**: Documentation can be written while testing continues

---

## Deployment Strategy

### GKE Cluster Setup

#### Cluster Configuration

- **Node Pool**:
  - Machine type: `e2-standard-4` (4 vCPU, 16GB RAM)
  - Auto-scaling: 2-5 nodes
  - OS: Container-Optimized OS

#### Namespace Structure

```
research-assistant/
├── streamlit/          # Web application
├── ai-agent/           # LangGraph agent
├── translator/         # Translation service
└── vector-db/          # Vector database
```

#### Service Communication

- **Internal**: ClusterIP services for inter-service communication
- **External**: LoadBalancer for Streamlit app
- **Service Discovery**: Kubernetes DNS (`service-name.namespace.svc.cluster.local`)

#### Configuration Management

- **Secrets**: Kubernetes Secrets for API keys
- **ConfigMaps**: Application configuration
- **Environment Variables**: Service-specific settings

### Deployment Manifests Structure

```
k8s/
├── namespace.yaml
├── streamlit/
│   ├── deployment.yaml
│   ├── service.yaml
│   └── configmap.yaml
├── ai-agent/
│   ├── deployment.yaml
│   ├── service.yaml
│   └── configmap.yaml
├── translator/
│   ├── deployment.yaml
│   └── service.yaml
└── vector-db/
    ├── statefulset.yaml
    ├── service.yaml
    ├── hpa.yaml
    └── pvc.yaml
```

---

## Testing Strategy

### Unit Tests

- Translator service: Test each language pair
- PDF processor: Test extraction accuracy
- Chunking: Test chunk boundaries and overlap
- Embedding: Test embedding generation
- Agent nodes: Test each LangGraph node independently

### Integration Tests

**Orchestration Pattern Tests:**

- ✅ Streamlit → AI Agent communication (ONLY allowed path)
- ✅ AI Agent → Translator communication (orchestrated)
- ✅ AI Agent → Vector DB communication (orchestrated)
- ✅ End-to-end query flow through agent
- ❌ Verify NO direct Streamlit → Translator communication
- ❌ Verify NO direct Streamlit → Vector DB communication
- ❌ Verify NO direct Translator → Vector DB communication

**Orchestration Flow Tests:**

- Test complete workflow: Query → Translation → Retrieval → Generation → Translation → Response
- Test error handling when Translator Service fails
- Test error handling when Vector DB fails
- Test agent's retry logic for service failures
- Test agent's state management across workflow steps

### Performance Tests

- Vector DB indexing time
- Query latency
- Concurrent user handling
- Auto-scaling triggers

### Manual Testing Checklist

**Functional Tests:**

- [ ] Upload paper (all domains)
- [ ] Query in each language (4 languages)
- [ ] Verify response language matches query
- [ ] Verify 2 paper references in response
- [ ] Test error handling (invalid queries, network failures)
- [ ] Test auto-scaling (load test vector DB)

**Orchestration Pattern Verification:**

- [ ] Test each service independently on GKE (via AI Agent only)
- [ ] Verify Translator Service responds ONLY to AI Agent requests
- [ ] Verify Vector DB responds ONLY to AI Agent requests
- [ ] Verify Streamlit communicates ONLY with AI Agent
- [ ] Test standardized communication interface format
- [ ] Verify request_id tracking across services
- [ ] Test error propagation through orchestrator

**GKE Deployment Verification:**

- [ ] Send HTTP request to Translator Service directly (should work but only via standardized interface)
- [ ] Send HTTP request to Vector DB directly (should work but only via standardized interface)
- [ ] Verify AI Agent can reach all services via Kubernetes DNS
- [ ] Test service health checks

---

## Documentation Requirements

### README.md Structure

1. **Project Overview**
   - Description
   - Features
   - Architecture diagram

2. **Prerequisites**
   - GCP account setup
   - GKE cluster requirements
   - Local development setup

3. **Installation & Setup**
   - Local development
   - GKE deployment steps
   - Environment variables
   - Configuration files

4. **Usage**
   - How to upload papers
   - How to query the system
   - Example queries

5. **System Architecture**
   - Component descriptions
   - Data flow
   - Communication protocols

6. **Indexing Algorithm Comparison**
   - Methodology
   - Results (indexing time, storage size)
   - Recommendations

7. **Limitations & Assumptions**
   - Known limitations
   - Design assumptions
   - Trade-offs

8. **API Documentation**
   - AI Agent endpoints
   - Translator endpoints
   - Request/response formats

9. **Troubleshooting**
   - Common issues
   - Solutions

10. **Contributors**
    - Team members
    - Acknowledgments

---

## Timeline & Milestones (4-Week Schedule)

### Week 1: Foundation & Core Components

- **Milestone**: All components working locally, basic end-to-end flow functional
- **Deliverables**:
  - Project structure
  - Streamlit UI with upload functionality
  - Translator service (local)
  - Basic AI Agent with LangGraph
  - RAG pipeline (basic)
  - End-to-end local testing working

### Week 2: Vector Database & Indexing

- **Milestone**: 30 papers indexed, algorithm comparison complete, all services containerized
- **Deliverables**:
  - 30 papers processed and indexed
  - Algorithm comparison results (IVF_PQ, DiskANN, HNSW)
  - Indexing time and storage size metrics
  - All Dockerfiles created
  - Kubernetes manifests (basic)

### Week 3: GKE Deployment & Testing

- **Milestone**: All services deployed on GKE, system tested and working
- **Deliverables**:
  - GKE cluster configured
  - All services deployed (Vector DB, Translator, AI Agent, Streamlit)
  - Auto-scaling configured and tested
  - End-to-end testing complete
  - System architecture diagram
  - Performance optimizations applied

### Week 4: Documentation & Final Polish

- **Milestone**: Complete documentation and videos, ready for submission
- **Deliverables**:
  - Comprehensive README.md
  - Functionality demo video
  - Code walkthrough video
  - All code documented
  - Final testing and bug fixes

---

## Risk Mitigation

### Technical Risks

1. **Vector DB Performance**: Test early, have backup options
2. **Translation Quality**: Compare multiple models, choose best
3. **GKE Complexity**: Start with simple deployments, iterate
4. **Indexing Time**: Optimize early, consider parallel processing

### Timeline Risks (4-Week Constraint)

1. **Scope Creep**: Stick to requirements, avoid feature additions - CRITICAL with 4 weeks
2. **Integration Issues**: Test integration early and often - Start Week 1, don't wait
3. **Deployment Delays**: Deploy incrementally, don't wait until end - Begin GKE setup early Week 3
4. **Time Management**:
   - Prioritize core functionality over perfection
   - Use existing solutions (pre-built containers) when possible
   - Don't over-engineer - MVP first, polish later
5. **Parallel Work**: Maximize parallel development (translator + RAG pipeline simultaneously)
6. **Early Deployment**: Start GKE deployment as soon as containers are ready (end of Week 2)
7. **Documentation**: Write documentation incrementally, don't leave until Week 4

### Resource Risks

1. **GCP Costs**: Monitor usage, set budget alerts
2. **API Costs**: Cache translations, optimize LLM calls
3. **Storage**: Monitor vector DB storage growth

---

## Success Criteria

### Functional Requirements

- ✅ All 30 papers indexed
- ✅ 4 languages supported
- ✅ 2 paper references in responses
- ✅ Response language matches query language
- ✅ All services deployed on GKE
- ✅ Auto-scaling working (1-5 pods, CPU ≥70%)

### Quality Requirements

- ✅ System responds within reasonable time (<10s)
- ✅ Answers are grounded in retrieved papers
- ✅ Minimal hallucinations
- ✅ Clear error messages
- ✅ Comprehensive documentation

### Deliverables

- ✅ Source code
- ✅ README with setup instructions
- ✅ System architecture diagram
- ✅ Functionality demo video
- ✅ Code walkthrough video

---

## Next Steps (4-Week Sprint)

1. **Immediate (Day 1)**:
   - Review this plan with team members
   - Set up development environment
   - Create project structure
   - Set up GitHub Issues/Projects for tracking

2. **Week 1 Priority**:
   - Get Streamlit UI working (even if basic)
   - Get translator service running locally
   - Start AI Agent implementation early (critical path)

3. **Week 2 Priority**:
   - Begin paper collection immediately (don't wait)
   - Start indexing algorithms in parallel
   - Create Dockerfiles as you go (don't batch)

4. **Week 3 Priority**:
   - Set up GKE cluster on Day 1 of Week 3
   - Deploy services incrementally (don't wait for all)
   - Test as you deploy

5. **Week 4 Priority**:
   - Start documentation early (don't wait until end)
   - Record videos mid-week (allows time for re-recording if needed)
   - Final testing and polish

**Daily Standups**: Check progress daily, adjust plan if falling behind

---

## Additional Resources

### LangGraph Documentation

- https://langchain-ai.github.io/langgraph/

### GKE Documentation

- https://cloud.google.com/kubernetes-engine/docs

### Vector Database Options

- Milvus: https://milvus.io/docs
- Qdrant: https://qdrant.tech/documentation/

### Translation Models

- Hugging Face: https://huggingface.co/models?pipeline_tag=translation
- Google Cloud Translation: https://cloud.google.com/translate/docs

### Streamlit

- https://docs.streamlit.io/

---

_Last Updated: January 28, 2026_
