from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
import pypdf
import io
from contextlib import asynccontextmanager
from agent.graph import get_graph, run_agent_async, ALLOWED_DOMAINS


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the graph on startup (loads MCP tools once)
    await get_graph()
    yield


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query text")
    language: str = Field(
        default="en", description="User's language code (en/es/fr/it)")

    def normalized_query(self) -> str:
        return self.query.strip()

    def normalized_language(self) -> str:
        return self.language.lower().strip()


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
    "Each file is chunked, embedded (Gemini), and stored in Milvus under the given domain.",
    responses={
        201: {"description": "Files accepted and indexing started"},
        400: {"description": "Invalid domain or no files provided"},
    },
)
async def upload(
    files: list[UploadFile] = File(
        ..., description="Files to index (filename used as document name)"),
    domain: str = Form(
        ...,
        description="Domain for all files. One of: AI, Security, Other",
    ),
):
    if domain not in ALLOWED_DOMAINS:
        raise HTTPException(
            status_code=400,
            detail=f"domain must be one of: {', '.join(ALLOWED_DOMAINS)}",
        )
    if not files:
        raise HTTPException(
            status_code=400,
            detail="At least one file is required",
        )

    items = []
    for f in files:
        contents = await f.read()
        if f.filename.endswith('.pdf'):
            pdf_file = io.BytesIO(contents)
            reader = pypdf.PdfReader(pdf_file)
            text_content = ""
            for page in reader.pages:
                text_content += page.extract_text() or ""
            content = text_content
        items.append({
            "name": f.filename or "unnamed",
            "content": content,
            "domain": domain,
        })

    await run_agent_async({"documents": items, "type": "upload"})

    return Response(status_code=201)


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
    if not q:
        raise HTTPException(
            status_code=400,
            detail="query is required and cannot be empty or whitespace",
        )
    out = await run_agent_async({"query": q, "language": lang, "type": "query"})

    results = out.get("query_response") or []

    return {"query": q, "query_response": results}
