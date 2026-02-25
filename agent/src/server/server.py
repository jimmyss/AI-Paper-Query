import io
import json
from contextlib import asynccontextmanager
from typing import Any

import pypdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agent.graph import ALLOWED_DOMAINS, get_graph, run_agent_async
from agent.types import ALLOWED_INDEX_ALGOS


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the graph on startup (loads MCP tools once)
    await get_graph()
    yield


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query text")
    language: str = Field(
        default="en", description="User's language code (en/es/fr/it)")
    index_algo: str = Field(
        default="HNSW", description="Index algorithm: HNSW or IVF_PQ")

    def normalized_query(self) -> str:
        return self.query.strip()

    def normalized_language(self) -> str:
        return self.language.lower().strip()

    def normalized_index_algo(self) -> str:
        return (self.index_algo or "HNSW").strip().upper()


app = FastAPI(
    title="Research Assistant Agent",
    description="HTTP API for the research assistant: health checks and document upload for indexing.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(
    "/health",
    summary="Health check",
    description="Returns service health status. Use for liveness/readiness probes.",
    responses={200: {"description": "Service is healthy"}},
)
def health():
    return {"status": "ok"}


@app.post(
    "/upload",
    summary="Upload documents for indexing",
    description="Upload one or more files for indexing. Send as multipart/form-data. "
    "Each file is chunked, embedded (Gemini), and stored in Milvus. "
    "Requires 'domains' and 'urls' as JSON arrays with one element per file.",
    responses={
        201: {"description": "Files accepted and indexing started"},
        400: {"description": "Invalid domain, url, or no files provided"},
    },
)
async def upload(
    files: list[UploadFile] = File(
        ..., description="Files to index (filename used as document name)"),
    domains: str = Form(
        ...,
        description="JSON array of domains, one per file, e.g. [\"AI\",\"Security\"]",
    ),
    urls: str = Form(
        ...,
        description="JSON array of URLs, one per file, e.g. [\"https://example.com/paper1\"]",
    ),
    index_algo: str = Form(
        default="HNSW",
        description="Index algorithm: HNSW or IVF_PQ",
    ),
):
    if not files:
        raise HTTPException(
            status_code=400,
            detail="At least one file is required",
        )

    try:
        domain_list = json.loads(domains)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="domains must be a valid JSON array of strings",
        )
    if not isinstance(domain_list, list) or len(domain_list) != len(files):
        raise HTTPException(
            status_code=400,
            detail=f"domains must be an array with {len(files)} elements (one per file)",
        )
    for d in domain_list:
        if d not in ALLOWED_DOMAINS:
            raise HTTPException(
                status_code=400,
                detail=f"Each domain must be one of: {', '.join(ALLOWED_DOMAINS)}",
            )

    try:
        url_list = json.loads(urls)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="urls must be a valid JSON array of strings",
        )
    if not isinstance(url_list, list) or len(url_list) != len(files):
        raise HTTPException(
            status_code=400,
            detail=f"urls must be an array with {len(files)} elements (one per file)",
        )
    for i, u in enumerate(url_list):
        if not isinstance(u, str) or not u.strip():
            raise HTTPException(
                status_code=400,
                detail=f"Each URL must be a non-empty string (file index {i})",
            )
    url_list = [u.strip() for u in url_list]

    algo = (index_algo or "HNSW").strip().upper()
    if algo not in ALLOWED_INDEX_ALGOS:
        raise HTTPException(
            status_code=400,
            detail=f"index_algo must be one of: {', '.join(ALLOWED_INDEX_ALGOS)}",
        )

    items = []
    uploaded: list[dict[str, str]] = []
    for f, dom, url in zip(files, domain_list, url_list):
        contents = await f.read()
        if f.filename and f.filename.endswith(".pdf"):
            pdf_file = io.BytesIO(contents)
            reader = pypdf.PdfReader(pdf_file)
            text_content = ""
            for page in reader.pages:
                text_content += page.extract_text() or ""
            content = text_content
        else:
            content = contents.decode("utf-8", errors="replace")
        filename = f.filename or "unnamed"
        items.append({
            "name": filename,
            "content": content,
            "domain": dom,
            "url": url,
        })
        uploaded.append({"file": filename, "domain": dom, "url": url})

    out = await run_agent_async({
        "documents": items,
        "type": "upload",
        "index_algo": algo,
    })

    response_body: dict[str, Any] = {"uploaded": uploaded}
    if (index_time := out.get("index_time_s")) is not None:
        response_body["index_time_s"] = round(index_time, 3)

    return JSONResponse(status_code=201, content=response_body)


@app.post(
    "/query",
    summary="Query the vector store",
    description="Run retrieval over indexed documents. Returns the top-k chunks most similar to the query.",
    responses={
        200: {"description": "Retrieved chunks returned"},
        400: {"description": "Invalid request (e.g. empty query)"},
    },
)
async def query_endpoint(body: QueryRequest):
    q = body.normalized_query()
    lang = body.normalized_language()
    algo = body.normalized_index_algo()
    if not q:
        raise HTTPException(
            status_code=400,
            detail="query is required and cannot be empty or whitespace",
        )
    if algo not in ALLOWED_INDEX_ALGOS:
        raise HTTPException(
            status_code=400,
            detail=f"index_algo must be one of: {', '.join(ALLOWED_INDEX_ALGOS)}",
        )
    out = await run_agent_async({
        "query": q,
        "language": lang,
        "type": "query",
        "index_algo": algo,
    })

    results = out.get("query_response") or []

    return {"query": q, "query_response": results}
