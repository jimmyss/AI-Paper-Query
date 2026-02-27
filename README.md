# Research Assistant Agent

_by aloiferm and shimaod_

---

A multilingual research assistant that indexes academic papers (PDF) and answers questions using RAG. Supports English, French, Spanish, and Italian via an MCP translation server.

## Videos

- **Demo:** https://drive.google.com/file/d/1ZLCEDu38yfQZsA1-vNsgQg2NpA4-AtwJ/view?usp=sharing
- **Code walkthrough:** https://drive.google.com/file/d/10ztR3X_1d9OFYnyDqJrKu7bs9Ri1j7W3/view?usp=sharing

## Architecture

| Component      | Description                                               | Port  |
| -------------- | --------------------------------------------------------- | ----- |
| **Agent**      | LangGraph + FastAPI backend (RAG, reflection, MCP client) | 8001  |
| **MCP Server** | FastMCP translation service (Google Translate v2)         | 9000  |
| **Streamlit**  | Web frontend                                              | 8501  |
| **Milvus**     | Vector database                                           | 19530 |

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

---

## System Architecture Diagram

This section describes how the Research Assistant’s components connect and how data moves through the system for uploads and queries.

### Component Interactions

The high-level view: the user talks only to Streamlit. Streamlit calls the Agent’s HTTP API. The Agent runs the LangGraph pipeline (upload or query), uses an internal RAG subgraph for indexing and retrieval, and uses a “translate agent” (LLM + MCP tools) for non-English input and output. RAG talks to Milvus for vector storage; the translate path talks to the MCP server for the actual translation calls.

```mermaid
flowchart TB
    User((User))
    Streamlit["Streamlit"]
    Agent["Agent"]
    RAG["RAG"]
    TranslateAgent["Translate Agent"]
    Milvus[("Milvus")]
    MCPServer["MCP Server"]

    User <-->|"1. Upload and ask questions"| Streamlit
    Streamlit -->|"2a. POST /upload"| Agent
    Streamlit -->|"2b. POST /query"| Agent
    Agent -->|"3. index & retrieve"| RAG
    Agent -->|"4. translate query/response"| TranslateAgent
    RAG -->|"5. insert/search vectors"| Milvus
    TranslateAgent -->|"6. translate_tool"| MCPServer
```

| #   | Action                           | Explanation                                                                                                                                                                         |
| --- | -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | User ↔ Streamlit                 | The user uploads PDFs (with domain and URL) and asks questions in the Streamlit UI. All interaction with the system goes through this frontend.                                     |
| 2a  | Streamlit → Agent (POST /upload) | When the user uploads files, Streamlit sends them to the Agent as multipart form data with domains, URLs, and the chosen index algorithm (HNSW or IVF_PQ).                          |
| 2b  | Streamlit → Agent (POST /query)  | When the user submits a question, Streamlit sends the query text, language, and index algorithm to the Agent in JSON.                                                               |
| 3   | Agent → RAG                      | The Agent invokes the RAG subgraph to index documents (upload path) or to search the vector store (query path). RAG handles chunking, embedding, and Milvus access.                 |
| 4   | Agent → Translate Agent          | For non-English queries or responses, the Agent uses an LLM plus MCP tools to translate the user query to English (for retrieval) and the final answer back to the user’s language. |
| 5   | RAG → Milvus                     | RAG inserts new vectors into Milvus on upload and runs similarity search on query. Index type (HNSW or IVF_PQ) is chosen at upload time and reused for that collection.             |
| 6   | Translate Agent → MCP Server     | The translate agent calls the MCP server’s `translate_tool` to perform the actual translation (Google Translate v2).                                                                |

### Data flow

These diagrams zoom in on what happens inside the Agent for each operation.

**1. Upload**

```mermaid
flowchart LR
    U((User))
    S[Streamlit]
    A[Agent]
    R[RAG]
    G[Gemini Embedding Model]
    M[("Milvus")]

    U -->|"1. Upload PDF, domain, URL, index_algo"| S
    S -->|"2. POST /upload"| A
    A -->|"3. Pass documents, index_algo to RAG"| R
    R -->|"4. Chunk text, send to embed"| G
    G -->|"5. Return vectors"| R
    R -->|"6. Insert + build index in Milvus"| M
```

| #   | Action            | Explanation                                                                                                                                                                                     |
| --- | ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | User → Streamlit  | User selects one or more PDFs and, for each file, chooses a domain (AI, Security, Other) and enters a source URL. The user also selects the index algorithm (HNSW or IVF_PQ).                   |
| 2   | Streamlit → Agent | Streamlit sends a single POST request to `/upload` with the files as multipart form data and JSON arrays for domains and URLs.                                                                  |
| 3   | Agent → RAG       | The Agent routes to the index subgraph and passes the extracted document text, metadata (domain, URL per file), and the chosen index algorithm.                                                 |
| 4   | RAG → Gemini      | RAG chunks each document with a text splitter, then sends each chunk to the Gemini embedding model (`gemini-embedding-001`) to produce a 3072-dimensional vector.                               |
| 5   | Gemini → RAG      | The embedding model returns the vectors to RAG. RAG collects them with document IDs and metadata for insertion.                                                                                 |
| 6   | RAG → Milvus      | RAG creates or uses the collection for the chosen algorithm, inserts the vectors and metadata, and builds the index (HNSW or IVF_PQ). Index time is returned to the Agent and then to the user. |

**2. Query**

```mermaid
flowchart TB
    User((User))
    Streamlit[Streamlit]
    START([START])
    Translate[translate]
    Cond1{Is foreign language?}
    ToolNode[ToolNode]
    Retrieve[retrieve]
    Augment[augment]
    Reflection[reflection]
    Cond2{Is Correct?}
    TranslateAfter[translate_after]
    END1([END])
    MCPServer[MCP Server]

    User -->|"1. Submit query, language"| Streamlit
    Streamlit -->|"2. POST /query"| START
    START -->|"3. Enter Retrieve subgraph"| Translate
    Translate -->|"4. LLM decides language"| Cond1
    Cond1 -->|yes| ToolNode
    Cond1 -->|no| Retrieve
    ToolNode -->|"6. Continue with EN query"| Retrieve
    ToolNode -->|"5. Translate to English"| MCPServer
    Retrieve -->|"7. Embed query, search Milvus"| Augment
    Augment -->|"8. LLM answer from context"| Reflection
    Reflection -->|"9. Fact-check vs context"| Cond2
    Cond2 -->|no| Retrieve
    Cond2 -->|yes| TranslateAfter
    TranslateAfter -->|"11. Return response"| END1
    TranslateAfter -->|"10. Translate to user language"| MCPServer
```

| #   | Action                         | Explanation                                                                                                                                                                                                   |
| --- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | User → Streamlit               | User types a question. Streamlit sends this with the chosen index algorithm.                                                                                                                                  |
| 2   | Streamlit → Agent (START)      | Streamlit sends POST `/query` with JSON body: query, index_algo. The Agent routes to the Retrieve subgraph.                                                                                                   |
| 3   | START → Translate              | The Retrieve subgraph begins at the translate node. The node has access to the user query.                                                                                                                    |
| 4   | Translate → Cond1              | The LLM in the translate node may call the MCP translate tool. Cond1 represents the branch: is the query in a foreign language (non-English) and thus needs translation for retrieval?                        |
| 5   | ToolNode → MCP Server          | If translation is needed, the LLM issues a tool call; ToolNode executes it by calling the MCP server’s `translate_tool`, which returns the query in English.                                                  |
| 6   | (ToolNode or Cond1) → Retrieve | The query used for retrieval is now in English (either originally or after MCP translation).                                                                                                                  |
| 7   | Retrieve → Augment             | The query (English) is embedded with Gemini, and Milvus is searched for the top-k similar chunks. Those chunks (and metadata) are passed to the augment node.                                                 |
| 8   | Augment → Reflection           | The augment node uses the LLM to generate an answer from the retrieved context. The draft answer and context are passed to the reflection node.                                                               |
| 9   | Reflection → Cond2             | The reflection node runs a second LLM call to judge whether the answer is fully supported by the context. Cond2: if not supported and retries remain, the flow goes back to Retrieve; otherwise it continues. |
| 10  | TranslateAfter → MCP Server    | If the user’s language is not English, the final answer is translated back via the MCP `translate_tool` before returning.                                                                                     |
| 11  | TranslateAfter → END           | The Agent returns the response (and optional translation) plus citations to Streamlit.                                                                                                                        |

### User Request Lifecycle

These flowcharts show the same flows from a user’s perspective: from action in the UI to the final result.

**1. Upload**

```mermaid
flowchart TB
    Start([User request])
    Init[1. User initiates action]
    UI[2. Streamlit captures input]
    Send[3. HTTP request to Agent]
    Route[4. Agent routes request]
    Process[5. Processing]
    Back[6. Response to Streamlit]
    Display[7. Streamlit displays result]
    End([8. User receives result])

    Start --> Init
    Init -->|"Select PDFs, domain, URL, index_algo"| UI
    UI --> Send
    Send -->|"POST /upload"| Route
    Route --> Process
    Process -->|"RAG index → Milvus"| Back
    Back -->|"201, uploaded + index_time_s"| Display
    Display --> End
```

| #   | Step                      | Explanation                                                                                                                                                  |
| --- | ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | User initiates action     | The user decides to upload papers and opens the upload section in Streamlit.                                                                                 |
| 2   | Streamlit captures input  | The user selects PDF files and, for each file, picks a domain (AI, Security, Other) and enters a URL. The index algorithm (HNSW or IVF_PQ) is also selected. |
| 3   | HTTP request to Agent     | Streamlit builds a multipart POST request to the Agent’s `/upload` endpoint with files, domains, urls, and index_algo.                                       |
| 4   | Agent routes request      | The Agent receives the request and routes to the upload (index) path of the LangGraph pipeline.                                                              |
| 5   | Processing                | The index subgraph runs: chunk documents, embed with Gemini, insert into Milvus, and build the index.                                                        |
| 6   | Response to Streamlit     | The Agent returns HTTP 201 with the list of uploaded files and, if available, index_time_s.                                                                  |
| 7   | Streamlit displays result | The UI shows success and any indexing time or error message.                                                                                                 |
| 8   | User receives result      | The user sees the outcome and can upload more files or switch to asking questions.                                                                           |

**2. Query**

```mermaid
flowchart TB
    Start([User request])
    Init[1. User enters question]
    UI[2. Streamlit captures query]
    Send[3. POST /query to Agent]
    Route[4. Agent routes to Retrieve subgraph]
    Translate[5. Translate: query to EN if needed]
    Retrieve[6. Retrieve: embed, search Milvus]
    Augment[7. Augment: LLM answer from context]
    Reflection[8. Reflection: fact-check; retry if needed]
    TranslateAfter[9. Translate after: response to user language if needed]
    Back[10. Agent returns query_response]
    Display[11. Streamlit displays answer and citations]
    End([12. User receives result])

    Start --> Init
    Init --> UI
    UI --> Send
    Send --> Route
    Route --> Translate
    Translate --> Retrieve
    Retrieve --> Augment
    Augment --> Reflection
    Reflection --> Retrieve
    Reflection --> TranslateAfter
    TranslateAfter --> Back
    Back --> Display
    Display --> End
```

| #   | Step                                    | Explanation                                                                                                                                          |
| --- | --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | User enters question                    | The user types a question in the query box.                                                                                                          |
| 2   | Streamlit captures query                | Streamlit reads the query text and index algorithm when the user clicks Submit.                                                                      |
| 3   | POST /query to Agent                    | Streamlit sends a JSON body to the Agent’s `/query` endpoint: query, language, index_algo.                                                           |
| 4   | Agent routes to Retrieve subgraph       | The Agent invokes the LangGraph pipeline with type=query and enters the Retrieve subgraph.                                                           |
| 5   | Translate (query to EN if needed)       | If the query is not in English, the LLM may call the MCP translate tool to produce an English version for vector search.                             |
| 6   | Retrieve                                | The (English) query is embedded, and Milvus is searched for the top-k chunks. Retrieved chunks and metadata are passed forward.                      |
| 7   | Augment                                 | The LLM generates an answer from the retrieved context.                                                                                              |
| 8   | Reflection                              | A critic LLM checks whether the answer is supported by the context; if not and retries remain, the flow returns to Retrieve; otherwise it continues. |
| 9   | Translate after                         | If the user’s language is not English, the final answer is translated back via MCP before the Agent responds.                                        |
| 10  | Agent returns query_response            | The Agent returns HTTP 200 with the answer text and a list of citations (title, url).                                                                |
| 11  | Streamlit displays answer and citations | The UI shows the response and clickable citation links.                                                                                              |
| 12  | User receives result                    | The user reads the answer and can follow citations or ask another question.                                                                          |

### LangGraph pipeline

The following diagram is the agent graph as generated by LangGraph (route → index subgraph for uploads, retrieve subgraph for queries).

![LangGraph agent pipeline](images/langgraph.jpg)

---

## Experiments

We ran indexing experiments to compare **HNSW** and **IVF_PQ** in Milvus using the same document set.

### Setup

- **Corpus:** 30 PDF papers
- **Total size:** 27.2 MB
- **Citations:** The list of papers and their citations can be found in [docs/PAPERS.md](docs/PAPERS.md).

### Results

| Index type | Indexing time | Index size |
| ---------- | ------------- | ---------- |
| HNSW       | 56.2 s        | 48.9 MB    |
| IVF_PQ     | 76.7 s        | 4.1 MB     |

**Observations**

- **HNSW** indexed faster (56.2 s vs 76.7 s) but used much more disk (48.9 MB vs 4.1 MB).
- **IVF_PQ** took about 36% longer to build but produced an index about 12× smaller, which can matter for memory and storage at scale.

So the trade-off is speed vs footprint: HNSW for faster indexing and likely lower latency search; IVF_PQ for smaller index size when storage or memory is constrained.

---

## System limitations

- **No rate limiting or request quotas:** The app does not enforce per-client or global rate limits. Throughput is limited by Gemini/Milvus/MCP and deployment resources.
- **Prompt injection:** User-supplied queries and uploaded text are passed to the LLM without sanitization, so the system can suffer prompt injection. You can add input scanning (e.g. [LLM Guard](https://github.com/protectai/llm-guard)) to help prevent such attacks.
- **Languages:** Only English, Spanish, French, and Italian are supported for translation. The MCP translate tool rejects other language codes. Language detection and tool use are done by the LLM; ambiguous or wrong detection can lead to no translation or wrong language.
- **Stateless agent, single MCP at startup:** The agent loads MCP tools once at startup. If the MCP server is unavailable at that moment, the agent fails to start (e.g. CrashLoopBackOff on GKE). There is no lazy connection or fallback when MCP is down.
- **Single LLM and embedding stack:** All embeddings use `gemini-embedding-001` and all chat/reflection use `gemini-2.5-flash`. There is no configuration to switch models or use fallbacks.
- **Fixed chunking:** Chunk size (600 characters) and overlap (20) are fixed. Long documents are split with this strategy only; there is no semantic or configurable chunking.
- **Scalablility:** Current services including agent, streamlit, milvus, and mcp server are not scalable. HPA or VPA might need to be considered in the future.
- **RAG output:** After each query, rag will search for the top 2 papers that are hightly correlated with user's question. In real practice, users' query may corresponds to multiple papers and we can not handle this right now.


---

## Design assumptions

- **Use case:** Research/academic: index PDF papers and answer questions. Domains and URLs are for citations, not access control.
- **Trusted environment:** No auth or multi-tenant isolation. One shared corpus per index algorithm. For lab, internal, or locked-down deployment.
- **Google Cloud:** Translation and Gemini are available (API key or service account). MCP and Milvus are up at startup and stay reachable.
- **User-driven:** Users upload documents and ask in en/es/fr/it. No automated ingestion.

---

## Known trade-offs

- **HNSW vs IVF_PQ:** HNSW indexes faster and gives lower-latency search; IVF_PQ yields a much smaller index (see [Experiments](#experiments)). Choose by whether you care more about speed or storage.
- **Fixed chunking (600/20):** Simple and fast, no extra model calls. You give up semantic or configurable chunking and may split sentences or topics awkwardly.
- **Small top-k and few reflection passes:** Default 2 retrieved chunks and at most 3 reflection attempts keep latency down. More context or retries could improve answers at higher cost.
- **No auth:** Easier to run and integrate; not suitable for untrusted or multi-tenant use.
- **Add-only indexing:** No delete or update logic; re-uploading adds duplicates. Simpler implementation, no consistency or versioning to manage.
