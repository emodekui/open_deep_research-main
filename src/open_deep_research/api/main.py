"""FastAPI application for the资料研究助手."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated

import uvicorn
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Load the project configuration before modules such as storage read environment values.
load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from src.open_deep_research.api import retrieval, storage  # noqa: E402
from src.open_deep_research.api.documents import DocumentError, MAX_FILE_BYTES, extract_document  # noqa: E402
from src.open_deep_research.api.research import (  # noqa: E402
    ATTACHMENT_INDEX_STAGE,
    approve_task_budget, budget_is_active, finish_task_research, model_status, run_research_task,
)


STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_COUNT = 10
MAX_REQUEST_BYTES = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    storage.initialize()
    worker = None
    if retrieval.hybrid_enabled():
        storage.enqueue_existing_documents()
        worker = asyncio.create_task(retrieval.run_index_worker())
    try:
        yield
    finally:
        if worker is not None:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker


app = FastAPI(title="技术方案选型助手", version="1.0.0", lifespan=lifespan)


class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    document_ids: list[int] = Field(default_factory=list, max_length=100)


class BudgetApprovalRequest(BaseModel):
    approval_id: str = Field(min_length=1, max_length=64)


async def _read_uploads(files: list[UploadFile]) -> list[dict]:
    if len(files) > MAX_UPLOAD_COUNT:
        raise HTTPException(status_code=413, detail=f"一次最多上传 {MAX_UPLOAD_COUNT} 个文件。")
    parsed = []
    total_size = 0
    for file in files:
        content = await file.read(MAX_FILE_BYTES + 1)
        total_size += len(content)
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"{file.filename or '文件'}超过 20 MB。")
        if total_size > MAX_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="单次上传总大小不能超过 50 MB。")
        try:
            parsed.append(extract_document(file.filename or "uploaded-document", content))
        except DocumentError as error:
            raise HTTPException(status_code=422, detail=f"{file.filename or '文件'}：{error}") from error
    return parsed


def _save_documents(parsed: list[dict]) -> list[dict]:
    return [
        storage.index_document(
            item["filename"], item["media_type"], item["size_bytes"], item["chunks"]
        )
        for item in parsed
    ]


def _parse_document_ids(raw: str) -> list[int]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=422, detail="资料库选择格式无效。") from error
    if not isinstance(value, list) or len(value) > 100 or any(type(item) is not int or item <= 0 for item in value):
        raise HTTPException(status_code=422, detail="资料库选择无效。")
    return list(dict.fromkeys(value))


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        **model_status(),
        "web_search_configured": bool(os.environ.get("TAVILY_API_KEY")),
        "storage": "sqlite-fts5",
    }


@app.get("/api/documents")
async def list_documents() -> dict:
    return {"documents": storage.list_documents(), "vector_index_enabled": retrieval.hybrid_enabled()}


@app.post("/api/documents")
async def upload_documents(files: Annotated[list[UploadFile], File()]) -> dict:
    parsed = await _read_uploads(files)
    return {"documents": _save_documents(parsed)}


@app.delete("/api/documents/{document_id}")
async def remove_document(document_id: int) -> dict:
    if not storage.delete_document(document_id):
        raise HTTPException(status_code=404, detail="资料不存在或已删除。")
    return {"deleted": True}


@app.get("/api/research")
async def list_research() -> dict:
    return {"tasks": storage.list_tasks()}


@app.post("/api/research", status_code=202)
async def create_research(
    background_tasks: BackgroundTasks,
    query: Annotated[str, Form(min_length=3, max_length=4000)],
    document_ids: Annotated[str, Form()] = "[]",
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> dict:
    clean_query = query.strip()
    if len(clean_query) < 3:
        raise HTTPException(status_code=422, detail="研究主题至少需要 3 个字符。")
    selected_ids = _parse_document_ids(document_ids)
    if not storage.documents_exist(selected_ids):
        raise HTTPException(status_code=422, detail="所选资料中包含已删除或不存在的文件。")
    parsed = await _read_uploads(files or [])
    indexed = _save_documents(parsed)
    all_document_ids = list(dict.fromkeys([*selected_ids, *(item["id"] for item in indexed)]))
    task_id = storage.create_task(clean_query, all_document_ids)
    background_tasks.add_task(run_research_task, task_id)
    return {"id": task_id, "status": "queued", "document_ids": all_document_ids}


@app.get("/api/research/{task_id}")
async def get_research(task_id: str, include_event_details: bool = True) -> dict:
    task = storage.get_task(task_id, include_event_details=include_event_details)
    if not task:
        raise HTTPException(status_code=404, detail="研究任务不存在。")
    if task["status"] == "awaiting_approval":
        task["can_resume"] = budget_is_active(task_id)
    if task["status"] == "running" and task["stage"] == ATTACHMENT_INDEX_STAGE and task["document_ids"]:
        statuses = storage.vector_index_statuses(task["document_ids"])
        task["attachment_index_statuses"] = {
            document_id: statuses.get(document_id, "missing") for document_id in task["document_ids"]
        }
    return task


@app.post("/api/research/{task_id}/budget/approve")
async def approve_research_budget(task_id: str, request: BudgetApprovalRequest) -> dict:
    if not storage.get_task(task_id, include_event_details=False):
        raise HTTPException(status_code=404, detail="研究任务不存在。")
    try:
        budget = approve_task_budget(task_id, request.approval_id)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"status": "running", "budget": budget}


@app.post("/api/research/{task_id}/budget/finish")
async def finish_research_budget(task_id: str, request: BudgetApprovalRequest) -> dict:
    if not storage.get_task(task_id, include_event_details=False):
        raise HTTPException(status_code=404, detail="研究任务不存在。")
    try:
        budget = finish_task_research(task_id, request.approval_id)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"status": "running", "budget": budget}


@app.get("/api/research/{task_id}/events/{event_id}")
async def get_research_event(task_id: str, event_id: int) -> dict:
    event = storage.get_task_event(task_id, event_id)
    if not event:
        raise HTTPException(status_code=404, detail="研究事件不存在。")
    return event


def main() -> None:
    uvicorn.run(
        "src.open_deep_research.api.main:app",
        host=os.environ.get("ASSISTANT_HOST", "127.0.0.1"),
        port=int(os.environ.get("ASSISTANT_PORT", "8000")),
        reload=False,
    )


if __name__ == "__main__":
    main()
