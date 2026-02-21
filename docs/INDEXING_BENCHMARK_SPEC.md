# Indexing Algorithm Benchmark — Implementation Spec

## Overview

Compare three Milvus vector index types — **HNSW**, **IVF_PQ**, and **DiskANN** — by inserting the same 30 paper embeddings into separate collections and measuring indexing time, storage size, query latency, and Recall@10. A **FLAT** (brute-force exact search) collection serves as the ground-truth oracle for Recall@10.

---

## Directory Structure to Create

```
rag-pipeline/
├── requirements.txt
├── embed.py          # Extract PDF text, chunk, generate + cache embeddings
├── benchmark.py      # Create collections, insert, build indexes, run queries, print results
└── metrics.py        # Recall@10 calculation
```

---

## Prerequisites

### Connect to Milvus on GKE via port-forward

All benchmark scripts run locally against Milvus on GKE through `kubectl port-forward`. Start this in a dedicated terminal before running any script:

```bash
kubectl port-forward svc/milvus -n research-assistant 19530:19530
```

Leave it running. Scripts connect to `localhost:19530`.

### Environment variable required

```bash
export GOOGLE_API_KEY=your_key_here
```

---

## 1. `requirements.txt`

```
pymilvus>=2.4.0
google-generativeai>=0.8.0
pymupdf>=1.24.0
tqdm
```

---

## 2. `embed.py` — PDF Extraction and Embedding Generation

### Responsibilities

1. Accept a directory of PDF files (30 papers across AI, Security, Other domains)
2. Extract text from each PDF using PyMuPDF
3. Split into chunks (size: 512 tokens, overlap: 100 tokens)
4. Generate embeddings via Gemini `gemini-embedding-001` (produces 768-dim vectors)
5. Save the result to `embeddings_cache.json` so the benchmark does not re-embed on every run

### Chunk structure (each element in the output list)

```python
{
    "doc_name":    str,   # filename without extension
    "domain":      str,   # "AI" | "Security" | "Other"
    "chunk_index": int,   # position within the document
    "text":        str,   # raw chunk text
    "embedding":   list[float],  # 768-dimensional vector
}
```

### Implementation

```python
import os
import json
import fitz                          # pymupdf
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE    = 512
CHUNK_OVERLAP = 100
EMBED_MODEL   = "models/gemini-embedding-001"
CACHE_FILE    = "embeddings_cache.json"

DOMAIN_MAP = {
    "ai":       "AI",
    "security": "Security",
    "other":    "Other",
}

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])


def extract_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Call Gemini embedding API. Batches of up to 100 texts."""
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=texts,
        task_type="RETRIEVAL_DOCUMENT",
    )
    return result["embedding"]


def process_papers(papers_dir: str) -> list[dict]:
    """
    papers_dir layout expected:
        papers_dir/
            AI/         <- 10 PDFs
            Security/   <- 10 PDFs
            Other/      <- 10 PDFs
    """
    chunks = []
    for domain_folder, domain_label in DOMAIN_MAP.items():
        folder = os.path.join(papers_dir, domain_folder)
        if not os.path.isdir(folder):
            continue
        for filename in sorted(os.listdir(folder)):
            if not filename.endswith(".pdf"):
                continue
            path = os.path.join(folder, filename)
            text = extract_text(path)
            doc_name = filename.replace(".pdf", "")
            for i, chunk_text in enumerate(splitter.split_text(text)):
                chunks.append({
                    "doc_name":    doc_name,
                    "domain":      domain_label,
                    "chunk_index": i,
                    "text":        chunk_text,
                    "embedding":   None,   # filled below
                })

    # Generate embeddings in batches of 100
    texts = [c["text"] for c in chunks]
    batch_size = 100
    embeddings = []
    for i in range(0, len(texts), batch_size):
        embeddings.extend(embed_batch(texts[i : i + batch_size]))

    for chunk, vec in zip(chunks, embeddings):
        chunk["embedding"] = vec

    return chunks


if __name__ == "__main__":
    import sys
    papers_dir = sys.argv[1] if len(sys.argv) > 1 else "./papers"
    print(f"Processing papers in {papers_dir} ...")
    chunks = process_papers(papers_dir)
    with open(CACHE_FILE, "w") as f:
        json.dump(chunks, f)
    print(f"Saved {len(chunks)} chunks to {CACHE_FILE}")
```

Run before benchmarking:

```bash
python embed.py ./papers
```

---

## 3. `metrics.py` — Recall@10

```python
def recall_at_k(
    ann_ids: list[list[int]],
    gt_ids:  list[list[int]],
    k: int = 10,
) -> float:
    """
    ann_ids: top-k IDs returned by the ANN index, one list per query.
    gt_ids:  top-k IDs returned by FLAT (ground truth), one list per query.
    Returns mean Recall@k across all queries.
    """
    scores = []
    for ann, gt in zip(ann_ids, gt_ids):
        gt_set  = set(gt[:k])
        ann_set = set(ann[:k])
        scores.append(len(ann_set & gt_set) / k)
    return round(sum(scores) / len(scores), 4)
```

---

## 4. `benchmark.py` — Main Benchmark Script

### Constants

```python
DIM   = 768   # gemini-embedding-001 output dimension
TOP_K = 10
```

### Index configurations

```python
INDEXES = {
    "flat": {
        "index_params":  {"index_type": "FLAT",    "metric_type": "COSINE", "params": {}},
        "search_params": {"metric_type": "COSINE", "params": {}},
    },
    "hnsw": {
        "index_params":  {"index_type": "HNSW",    "metric_type": "COSINE",
                          "params": {"M": 16, "efConstruction": 200}},
        "search_params": {"metric_type": "COSINE", "params": {"ef": 64}},
    },
    "ivf_pq": {
        # nlist=128 clusters; m=8 sub-vectors (768/8=96, valid); nbits=8
        "index_params":  {"index_type": "IVF_PQ",  "metric_type": "COSINE",
                          "params": {"nlist": 128, "m": 8, "nbits": 8}},
        "search_params": {"metric_type": "COSINE", "params": {"nprobe": 16}},
    },
    "diskann": {
        "index_params":  {"index_type": "DISKANN", "metric_type": "COSINE", "params": {}},
        "search_params": {"metric_type": "COSINE", "params": {"search_list": 30}},
    },
}
```

**IVF_PQ constraint:** `m` must divide the embedding dimension evenly. For 768-dim vectors: `m=8` (768/8=96) and `m=16` (768/16=48) are both valid.

### Collection schema

Each benchmark collection has identical schema. A separate collection is created per index type with name `bench_<index_name>` to avoid interference:

```python
from pymilvus import Collection, CollectionSchema, FieldSchema, DataType, utility

def make_collection(name: str) -> Collection:
    if utility.has_collection(name):
        utility.drop_collection(name)

    fields = [
        FieldSchema(name="id",          dtype=DataType.INT64,        is_primary=True, auto_id=True),
        FieldSchema(name="embedding",   dtype=DataType.FLOAT_VECTOR, dim=DIM),
        FieldSchema(name="doc_name",    dtype=DataType.VARCHAR,      max_length=256),
        FieldSchema(name="domain",      dtype=DataType.VARCHAR,      max_length=32),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
        FieldSchema(name="text",        dtype=DataType.VARCHAR,      max_length=4096),
    ]
    return Collection(name=name, schema=CollectionSchema(fields))
```

### Insert, index, and measure

```python
import time
from pymilvus import connections

connections.connect(host="localhost", port=19530)


def run_one(index_name: str, cfg: dict, embeddings: list, chunks: list,
            query_vecs: list) -> dict:
    col = make_collection(f"bench_{index_name}")

    # Insert
    col.insert([
        embeddings,
        [c["doc_name"]    for c in chunks],
        [c["domain"]      for c in chunks],
        [c["chunk_index"] for c in chunks],
        [c["text"]        for c in chunks],
    ])
    col.flush()

    # Build index and time it
    t0 = time.perf_counter()
    col.create_index(field_name="embedding", index_params=cfg["index_params"])
    col.load()
    index_time = time.perf_counter() - t0

    # Storage: Milvus reports row count; disk bytes require checking the PV
    row_count = col.num_entities

    # Query latency + collect result IDs for Recall@10
    latencies    = []
    all_hit_ids  = []
    for qvec in query_vecs:
        t0  = time.perf_counter()
        res = col.search(
            data=[qvec],
            anns_field="embedding",
            param=cfg["search_params"],
            limit=TOP_K,
            output_fields=["id"],
        )
        latencies.append(time.perf_counter() - t0)
        all_hit_ids.append([hit.id for hit in res[0]])

    return {
        "index_time_s":   round(index_time, 3),
        "row_count":      row_count,
        "avg_latency_ms": round(sum(latencies) / len(latencies) * 1000, 2),
        "p99_latency_ms": round(sorted(latencies)[int(len(latencies) * 0.99)] * 1000, 2),
        "result_ids":     all_hit_ids,
    }
```

### Compute Recall@10 and print table

```python
from metrics import recall_at_k

def run_all(chunks: list, query_vecs: list):
    embeddings = [c["embedding"] for c in chunks]
    results    = {}

    for name, cfg in INDEXES.items():
        print(f"  [{name}] inserting + indexing ...")
        results[name] = run_one(name, cfg, embeddings, chunks, query_vecs)

    gt_ids = results["flat"]["result_ids"]
    for name in ("hnsw", "ivf_pq", "diskann"):
        results[name]["recall_at_10"] = recall_at_k(results[name]["result_ids"], gt_ids)
    results["flat"]["recall_at_10"] = 1.0

    # Print table
    header = f"{'Index':<10} {'Build(s)':>10} {'Rows':>8} {'Avg(ms)':>10} {'P99(ms)':>10} {'Recall@10':>10}"
    print("\n" + header)
    print("-" * len(header))
    for name in ("flat", "hnsw", "ivf_pq", "diskann"):
        r = results[name]
        print(
            f"{name:<10} {r['index_time_s']:>10} {r['row_count']:>8} "
            f"{r['avg_latency_ms']:>10} {r['p99_latency_ms']:>10} "
            f"{r['recall_at_10']:>10}"
        )

    return results
```

### Entry point

```python
import json, sys

if __name__ == "__main__":
    cache = sys.argv[1] if len(sys.argv) > 1 else "embeddings_cache.json"
    with open(cache) as f:
        chunks = json.load(f)

    # Use the first chunk of every 5th document as test queries (~6 queries per domain)
    step = max(1, len(chunks) // 20)
    query_vecs = [chunks[i]["embedding"] for i in range(0, len(chunks), step)][:20]

    print(f"Loaded {len(chunks)} chunks. Running {len(query_vecs)} test queries.")
    run_all(chunks, query_vecs)
```

Run end-to-end:

```bash
# Step 1 — generate and cache embeddings (run once)
python embed.py ./papers

# Step 2 — run benchmark (port-forward must be active)
python benchmark.py embeddings_cache.json
```

---

## 5. Selecting Test Queries

Good test queries have known relevant documents, which makes Recall@10 meaningful. Three practical options:

**Option A — First chunk of each paper (simplest)**
Take the first chunk of each of the 30 papers. These are self-referential queries guaranteed to retrieve their own document, giving a realistic lower bound on recall.

**Option B — Abstract sentences**
Manually extract one sentence from each paper's abstract and use those as queries. Higher quality, requires a small amount of manual work.

**Option C — Cross-document queries**
Write 10–20 domain-specific questions (e.g., "What are the limitations of transformer architectures?") and manually label which papers are relevant. Measures real-world retrieval quality but requires the most effort.

For a class project, **Option A** is sufficient.

---

## 6. Measuring Storage Size

Milvus does not expose per-collection byte size via the Python SDK directly. Two approaches:

**Approach A — Kubectl exec (recommended for GKE)**

```bash
# Get a shell in the Milvus pod
kubectl exec -it <milvus-pod> -n research-assistant -- du -sh /var/lib/milvus/data/
```

Measure before and after each collection is created to isolate per-index storage.

**Approach B — Row count as a proxy**

`col.num_entities` gives the number of vectors. For a rough comparison:
- FLAT: `num_entities × DIM × 4` bytes (32-bit floats, no compression)
- HNSW: FLAT size + graph overhead (~2–4×)
- IVF_PQ: much smaller due to quantization (`m × nbits / 8` bytes per vector)
- DiskANN: stored on disk, typically similar to FLAT but on the PV rather than in RAM

---

## 7. DiskANN Availability Check

DiskANN requires `queryNode.enableDisk=true` in Milvus. Verify before running:

```python
from pymilvus import utility
server_info = utility.get_server_version()
print(server_info)
```

If the benchmark raises `index type DISKANN not supported`, redeploy Milvus with:

```bash
helm upgrade milvus milvus/milvus \
  --namespace research-assistant \
  --set queryNode.enableDisk=true \
  --reuse-values
```

If DiskANN remains unavailable on the cluster, substitute **IVF_FLAT** as the third algorithm and note the substitution in the README.

---

## 8. Expected Output

```
Loaded 1240 chunks. Running 20 test queries.
  [flat]    inserting + indexing ...
  [hnsw]    inserting + indexing ...
  [ivf_pq]  inserting + indexing ...
  [diskann] inserting + indexing ...

Index      Build(s)     Rows    Avg(ms)    P99(ms)  Recall@10
--------------------------------------------------------------
flat            0.1     1240       48.3       61.2      1.000
hnsw            9.4     1240        3.1        5.8      0.940
ivf_pq          3.2     1240        2.0        3.4      0.870
diskann        18.7     1240        5.2        9.1      0.910
```

*(Illustrative numbers — actual values depend on cluster hardware and paper count.)*

---

## 9. What to Report in the README

Per project requirements, include a comparison table and a brief analysis:

```markdown
## Indexing Algorithm Comparison

| Algorithm | Build time | Avg query latency | Recall@10 | Notes                          |
|-----------|------------|-------------------|-----------|-------------------------------|
| FLAT      | 0.1s       | 48 ms             | 1.000     | Exact search, oracle baseline |
| HNSW      | 9.4s       | 3 ms              | 0.94      | Best recall, high memory       |
| IVF_PQ    | 3.2s       | 2 ms              | 0.87      | Lowest memory, fastest build   |
| DiskANN   | 18.7s      | 5 ms              | 0.91      | Lowest RAM, slowest build      |

**Recommendation:** HNSW for this dataset size (30 papers, ~1200 chunks).
Rationale: the dataset fits comfortably in memory and HNSW's higher recall
outweighs its build-time cost given the small data volume.
```

---

## 10. Integration with the Main Agent

The benchmark is a **standalone script** — it runs against the same Milvus instance used by the agent but does not modify the agent's `research_docs` collection. The `bench_*` collections created by the benchmark are separate.

After the benchmark, the agent's production collection (`research_docs`) should use the winning index type. Update `insert_and_index_node` in `agent/src/agent/graph.py`:

```python
# Replace the FLAT fallback with the chosen algorithm, e.g. HNSW:
index_params = {"index_type": "HNSW", "metric_type": "COSINE",
                "params": {"M": 16, "efConstruction": 200}}
```

---

## Summary Checklist

```
[ ] rag-pipeline/requirements.txt created
[ ] rag-pipeline/embed.py created
[ ] rag-pipeline/metrics.py created
[ ] rag-pipeline/benchmark.py created
[ ] 30 PDFs collected and placed in papers/AI/, papers/Security/, papers/Other/
[ ] kubectl port-forward active on 19530
[ ] python embed.py ./papers  — embeddings_cache.json generated
[ ] python benchmark.py       — benchmark table printed
[ ] Storage sizes measured via kubectl exec du
[ ] Results table added to README.md
[ ] Production agent index type updated to winning algorithm
```
