from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from rag import DATA_DIR, _safe_filename, ask_question, process_document


app = FastAPI(title="RAG Admin Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    query: str


@app.get("/", response_class=HTMLResponse)
def index() -> Any:
    admin_path = Path(__file__).resolve().parent / "admin.html"
    if admin_path.exists():
        return FileResponse(str(admin_path))
    return HTMLResponse("<h3>admin.html not found</h3>", status_code=404)


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    filename = _safe_filename(file.filename)
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".docx", ".txt"}:
        raise HTTPException(status_code=400, detail="Only PDF, DOCX, and TXT files are supported.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = DATA_DIR / filename

    try:
        with dest_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}") from e
    finally:
        try:
            file.file.close()
        except Exception:
            pass

    try:
        result = process_document(str(dest_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}") from e

    return {"status": "ok", **result}


@app.post("/ask")
def ask(payload: AskRequest) -> Dict[str, Any]:
    try:
        return ask_question(payload.query)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/documents")
def list_documents() -> Dict[str, List[str]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted([p.name for p in DATA_DIR.iterdir() if p.is_file()])
    return {"documents": files}


@app.delete("/delete/{filename}")
def delete_document(filename: str) -> Dict[str, Any]:
    from rag import _get_vectorstore

    safe = _safe_filename(filename)
    path = DATA_DIR / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")

    try:
        path.unlink()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete file: {e}") from e

    # Remove vectors for that file (no full reindex).
    try:
        vs = _get_vectorstore()
        vs._collection.delete(where={"source": safe})  # type: ignore[attr-defined]
        vs.persist()
    except Exception:
        pass

    return {"status": "ok", "deleted": safe}

