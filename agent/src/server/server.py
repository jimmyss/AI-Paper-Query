from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from agent.graph import ALLOWED_DOMAINS, indexing_graph

app = FastAPI(
    title="Research Assistant Agent",
    description="HTTP API for the research assistant: health checks and document upload for indexing.",
    version="0.1.0",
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
        content = await f.read()
        items.append({
            "name": f.filename or "unnamed",
            "content": content,
            "domain": domain,
        })

    await indexing_graph.ainvoke({"items": items})

    return Response(status_code=201)
