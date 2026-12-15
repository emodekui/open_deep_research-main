"""Index attachments in Qdrant and combine vector and SQLite search results."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Any
from uuid import UUID, uuid5

from src.open_deep_research.api import storage
from src.open_deep_research.api.retrieval_ranking import prioritize_chunks, query_priority

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
COLLECTION_NAME = "attachment_chunks_qwen3_06b_v1"
INDEX_BATCH_SIZE = 32
INDEX_POLL_SECONDS = 1
VECTOR_QUERY_SECONDS = 15
RRF_RANK_CONSTANT = 60
_store_lock = Lock()
logger = logging.getLogger(__name__)


class AttachmentRetrievalError(RuntimeError):
    """A selected attachment could not participate in hybrid retrieval."""


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[dict[str, Any]]
    mode: str


def hybrid_enabled() -> bool:
    return os.environ.get("ATTACHMENT_RAG_MODE", "fts").strip().lower() == "hybrid"


@lru_cache(maxsize=1)
def _qdrant_client():
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"),
        api_key=os.environ.get("QDRANT_API_KEY") or None,
        timeout=10,
    )


@lru_cache(maxsize=1)
def _open_vector_store():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_qdrant import QdrantVectorStore
    from qdrant_client import models
    from qdrant_client.http.exceptions import UnexpectedResponse

    client = _qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        try:
            client.create_collection(
                COLLECTION_NAME, vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE),
            )
        except UnexpectedResponse:
            if not client.collection_exists(COLLECTION_NAME):
                raise
    client.create_payload_index(COLLECTION_NAME, "metadata.namespace", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION_NAME, "metadata.document_id", models.PayloadSchemaType.INTEGER)
    embeddings = HuggingFaceEmbeddings(
        model_name=os.environ.get("ATTACHMENT_EMBEDDING_MODEL_PATH") or EMBEDDING_MODEL,
        model_kwargs={"local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"prompt_name": "query", "normalize_embeddings": True},
    )
    return QdrantVectorStore(client=client, collection_name=COLLECTION_NAME, embedding=embeddings)


def _vector_store():
    with _store_lock:
        return _open_vector_store()


def _scope_filter(namespace: str, document_ids: list[int]):
    from qdrant_client import models

    return models.Filter(must=[
        models.FieldCondition(key="metadata.namespace", match=models.MatchValue(value=namespace)),
        models.FieldCondition(key="metadata.document_id", match=models.MatchAny(any=document_ids)),
    ])


def _index_document(document_id: int, namespace: str) -> None:
    from langchain_core.documents import Document

    after_id = 0
    while chunks := storage.document_chunk_batch(document_id, after_id=after_id, limit=INDEX_BATCH_SIZE):
        documents = [
            Document(
                page_content=chunk["content"],
                metadata={"namespace": namespace, "document_id": document_id, "chunk_id": chunk["chunk_id"]},
            )
            for chunk in chunks
        ]
        point_ids = [str(uuid5(UUID(namespace), str(chunk["chunk_id"]))) for chunk in chunks]
        _vector_store().add_documents(documents, ids=point_ids)
        after_id = chunks[-1]["chunk_id"]


def _delete_document(document_id: int, namespace: str) -> None:
    from qdrant_client import models

    client = _qdrant_client()
    if client.collection_exists(COLLECTION_NAME):
        client.delete(
            COLLECTION_NAME,
            points_selector=models.FilterSelector(filter=_scope_filter(namespace, [document_id])),
            wait=True,
        )


def process_next_index_job() -> bool:
    job = storage.claim_vector_job()
    if job is None:
        return False
    operation = _index_document if job["action"] == "index" else _delete_document
    try:
        operation(job["document_id"], storage.vector_namespace())
    except Exception as error:
        logger.warning("附件 %s 的向量索引任务 %s 失败（%s）", job["document_id"], job["action"], type(error).__name__)
        storage.finish_vector_job(job, succeeded=False)
    else:
        storage.finish_vector_job(job, succeeded=True)
    return True


async def run_index_worker() -> None:
    while True:
        try:
            if await asyncio.to_thread(process_next_index_job):
                continue
        except Exception as error:
            logger.warning("读取附件向量索引队列失败（%s）", type(error).__name__)
        await asyncio.sleep(1)


def _vector_chunk_ids(query: str, document_ids: list[int], limit: int) -> list[int]:
    results = _vector_store().similarity_search(
        query, k=limit, filter=_scope_filter(storage.vector_namespace(), document_ids),
    )
    return [doc.metadata["chunk_id"] for doc in results]


def reciprocal_rank_fusion(*rankings: list[int]) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_RANK_CONSTANT + rank)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))


async def _wait_for_indexes(document_ids: list[int]) -> None:
    selected_ids = set(document_ids)
    while True:
        statuses = await asyncio.to_thread(storage.vector_index_statuses, document_ids)
        if selected_ids - statuses.keys():
            raise AttachmentRetrievalError("所选附件已被删除，请重新选择资料。")
        failed_ids = [str(document_id) for document_id, status in statuses.items() if status == "failed"]
        if failed_ids:
            raise AttachmentRetrievalError(
                f"附件 {'、'.join(failed_ids)} 的向量索引构建失败，请在索引就绪后重试混合检索。"
            )
        if all(status == "ready" for status in statuses.values()):
            return
        await asyncio.sleep(INDEX_POLL_SECONDS)


async def retrieve_chunks(query: str, document_ids: list[int], *, limit: int) -> RetrievalResult:
    if not document_ids or not hybrid_enabled():
        chunks = await asyncio.to_thread(storage.search_chunks, query, document_ids, limit)
        return RetrievalResult(chunks, "fts")

    await _wait_for_indexes(document_ids)
    try:
        keyword_chunks = await asyncio.to_thread(storage.search_chunks, query, document_ids, limit)
    except Exception as error:
        raise AttachmentRetrievalError(f"混合检索的关键词查询失败（{type(error).__name__}）。") from error
    try:
        vector_ids = await asyncio.wait_for(
            asyncio.to_thread(_vector_chunk_ids, query, document_ids, limit), timeout=VECTOR_QUERY_SECONDS,
        )
    except Exception as error:
        raise AttachmentRetrievalError(f"混合检索的向量查询失败（{type(error).__name__}）。") from error

    keyword_ids = [chunk["chunk_id"] for chunk in keyword_chunks]
    live_vectors = await asyncio.to_thread(storage.get_retrieval_chunks, vector_ids, document_ids)
    ranked_ids = reciprocal_rank_fusion(keyword_ids, [chunk_id for chunk_id in vector_ids if chunk_id in live_vectors])
    priority = query_priority(query)
    openings = {}
    if priority.needs_document_scope:
        openings = await asyncio.to_thread(storage.get_document_openings, document_ids)
    current_chunks = await asyncio.to_thread(storage.get_retrieval_chunks, ranked_ids, document_ids)
    chunks = [current_chunks[chunk_id] for chunk_id in ranked_ids if chunk_id in current_chunks]
    return RetrievalResult(prioritize_chunks(chunks, priority, openings)[:limit], "hybrid")
