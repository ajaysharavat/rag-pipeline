from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from rag.engine import RAGEngine
from rag.langchain_engine import LangChainRAGEngine


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DOCS_DIR = ROOT / "data" / "docs"
INDEX_DIR = ROOT / "data" / "index"
WEB_DIR = ROOT / "web"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)


class EngineControl(BaseModel):
    engine: Literal["native", "langchain"] = "native"


class StoreControl(BaseModel):
    store: Literal["numpy", "pinecone"] = "numpy"


def create_engine() -> RAGEngine:
    kwargs = {
        "docs_dir": str(DOCS_DIR),
        "index_dir": str(INDEX_DIR),
        "include_pdf": os.getenv("ENABLE_PDF", "false").lower() == "true",
        "api_key": os.getenv("GEMINI_API_KEY"),
    }
    if os.getenv("ENGINE", "native").lower() == "langchain":
        return LangChainRAGEngine(**kwargs)
    return RAGEngine(**kwargs)


app = FastAPI(title="Grounded AI Knowledge Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
engine = create_engine()


@app.exception_handler(RequestValidationError)
def validation_exception_handler(request, exc: RequestValidationError) -> object:
    return JSONResponse(
        status_code=400,
        content={"detail": "Invalid request"},
    )


@app.on_event("startup")
def startup() -> None:
    engine.reindex()


@app.get("/")
def root() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/app.js")
def app_script() -> FileResponse:
    return FileResponse(WEB_DIR / "app.js", headers={"Cache-Control": "no-store"})


@app.get("/api/status")
def status() -> dict[str, object]:
    return engine.status()


@app.post("/api/ask")
def ask(request: AskRequest) -> dict[str, object]:
    try:
        return engine.ask(request.question, request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/reindex")
def reindex() -> dict[str, object]:
    return {"engine": engine.status(), "index": engine.reindex()}


@app.post("/api/store")
def set_store(control: StoreControl) -> dict[str, object]:
    global engine
    os.environ["VECTOR_STORE"] = control.store
    try:
        engine = create_engine()
        engine.reindex()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"store": control.store, "active": engine.store_name}


@app.post("/api/engine")
def set_engine(control: EngineControl) -> dict[str, object]:
    global engine
    os.environ["ENGINE"] = control.engine
    engine = create_engine()
    engine.reindex()
    return engine.status()


@app.get("/api/pdf")
def pdf_status() -> dict[str, bool]:
    return {"enabled": engine.include_pdf}


@app.post("/api/pdf")
async def set_pdf(enabled: bool) -> dict[str, bool]:
    if enabled and os.getenv("ENABLE_PDF", "false").lower() != "true":
        os.environ["ENABLE_PDF"] = "true"
    elif not enabled:
        os.environ["ENABLE_PDF"] = "false"
    global engine
    engine = create_engine()
    engine.reindex()
    return {"enabled": engine.include_pdf}


@app.get("/api/docs")
def list_docs() -> dict[str, list[str]]:
    names = [
        path.relative_to(DOCS_DIR).as_posix()
        for path in sorted(DOCS_DIR.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".json", ".md", ".pdf"}
    ]
    return {"documents": names}


def _resolve_document_path(name: str) -> Path:
    relative_path = Path(name)
    if not name or relative_path.is_absolute() or ".." in relative_path.parts:
        raise HTTPException(status_code=400, detail="Invalid document path")

    docs_root = DOCS_DIR.resolve()
    target = (docs_root / relative_path).resolve()
    try:
        target.relative_to(docs_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid document path") from exc
    return target


@app.get("/api/pdf-view/{name:path}")
def view_pdf(name: str) -> FileResponse:
    if Path(name).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF documents can be viewed")
    target = _resolve_document_path(name)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Document not found")
    return FileResponse(
        target,
        media_type="application/pdf",
        filename=target.name,
        content_disposition_type="inline",
    )


@app.delete("/api/docs/{name:path}")
def delete_doc(name: str) -> dict[str, str]:
    relative_path = Path(name)
    if relative_path.suffix.lower() not in {".json", ".md", ".pdf"}:
        raise HTTPException(status_code=400, detail="Invalid document path")

    target = _resolve_document_path(name)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Document not found")

    target.unlink()
    result = engine.reindex()
    return {"document": relative_path.as_posix(), "index": str(result)}


@app.post("/api/docs")
async def upload_doc(file: UploadFile) -> dict[str, str]:
    name = Path(file.filename or "").name
    if not name or name != (file.filename or ""):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if Path(name).suffix.lower() not in {".json", ".md", ".pdf"}:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    if name.lower().endswith(".json"):
        content = await file.read(1024 * 1024 + 1)
        if len(content) > 1024 * 1024:
            raise HTTPException(status_code=400, detail="File is too large")
        try:
            import json
            json.loads(content.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    else:
        content = await file.read(1024 * 1024 + 1)
        if len(content) > 1024 * 1024:
            raise HTTPException(status_code=400, detail="File is too large")

    target = DOCS_DIR / name
    target.write_bytes(content)
    result = engine.reindex()
    return {"document": name, "index": str(result)}
