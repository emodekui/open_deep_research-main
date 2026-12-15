"""Measure attachment evidence retrieval with a fixed corpus and labelled queries."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from src.open_deep_research.api import retrieval, storage
from src.open_deep_research.api.documents import extract_document

FIXTURE = Path(__file__).parent / "fixtures" / "attachment_retrieval"
CUTOFFS = (1, 3, 5, 12)
LIMIT = CUTOFFS[-1]
MODES = ("fts", "vector", "hybrid")


def labelled_ranks(hits: list[dict], labels: list[dict]) -> list[dict]:
    return [
        {
            **label,
            "rank": next(
                (
                    rank for rank, hit in enumerate(hits, start=1)
                    if hit["filename"] == label["filename"] and label["anchor"] in hit["content"]
                ),
                None,
            ),
        }
        for label in labels
    ]


def score_ranking(hits: list[dict], case: dict) -> dict:
    evidence = labelled_ranks(hits, case["evidence"])
    distractors = labelled_ranks(hits, case["distractors"])
    first_evidence = min((item["rank"] for item in evidence if item["rank"] is not None), default=None)
    first_distractor = min((item["rank"] for item in distractors if item["rank"] is not None), default=None)
    return {
        "ranking": [{"filename": hit["filename"], "chunk": hit["chunk_index"] + 1} for hit in hits],
        "evidence": evidence,
        "distractors": distractors,
        "recall": {
            str(k): sum(item["rank"] is not None and item["rank"] <= k for item in evidence) / len(evidence)
            for k in CUTOFFS
        } if evidence else None,
        "reciprocal_rank": (1 / first_evidence if first_evidence is not None else 0.0) if evidence else None,
        "distractor_first": (
            first_distractor is not None and (first_evidence is None or first_distractor < first_evidence)
        ) if evidence and distractors else None,
    }


def summarize(cases: list[dict]) -> dict:
    answerable = [case for case in cases if case["evidence"]]
    summary = {}
    for mode in MODES:
        scores = [case["results"][mode] for case in answerable]
        with_distractors = [score["distractor_first"] for score in scores if score["distractor_first"] is not None]
        summary[mode] = {
            "recall": {str(k): mean(score["recall"][str(k)] for score in scores) for k in CUTOFFS},
            "all_evidence": {
                str(k): sum(score["recall"][str(k)] == 1 for score in scores) for k in CUTOFFS
            },
            "mrr_at_12": mean(score["reciprocal_rank"] for score in scores),
            "distractor_first": sum(with_distractors),
            "distractor_cases": len(with_distractors),
            "answerable_cases": len(scores),
        }
    return summary


def prepare_corpus(reuse_db: Path | None) -> tuple[list[int], list[dict]]:
    samples = [
        extract_document(path.name, path.read_bytes())
        for path in sorted((FIXTURE / "corpus").glob("*.txt"))
    ]
    if reuse_db is None:
        storage.initialize()
        for sample in samples:
            storage.index_document(sample["filename"], sample["media_type"], sample["size_bytes"], sample["chunks"])
        while retrieval.process_next_index_job():
            pass
    else:
        with (
            closing(sqlite3.connect(reuse_db.resolve().as_uri() + "?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(storage.DB_PATH)) as destination,
        ):
            source.backup(destination)

    documents = storage.list_documents()
    by_name = {document["filename"]: document["id"] for document in documents}
    if len(documents) != len(samples) or set(by_name) != {sample["filename"] for sample in samples}:
        raise ValueError("评估数据库的文件与固定语料不匹配。")
    document_ids = list(by_name.values())
    chunk_ids = []
    for sample in samples:
        expected = [chunk["content"] for chunk in sample["chunks"]]
        actual = storage.document_chunk_batch(by_name[sample["filename"]], after_id=0, limit=len(expected) + 1)
        if [chunk["content"] for chunk in actual] != expected:
            raise ValueError(f"评估数据库的切块与固定语料不匹配（{sample['filename']}）。")
        chunk_ids.extend(chunk["chunk_id"] for chunk in actual)
    statuses = storage.vector_index_statuses(document_ids)
    if statuses != dict.fromkeys(document_ids, "ready"):
        raise RuntimeError(f"评估语料的向量索引有未就绪项（{statuses}）。")
    return document_ids, list(storage.get_retrieval_chunks(chunk_ids, document_ids).values())


async def evaluate(document_ids: list[int], chunks: list[dict], cases: list[dict]) -> list[dict]:
    for case in cases:
        for label in labelled_ranks(chunks, case["evidence"] + case["distractors"]):
            if label["rank"] is None:
                raise ValueError(f"{case['id']} 的标注无法定位到片段（{label['anchor']}）。")

    results = []
    for case in cases:
        query = case["query"]
        keyword_hits = storage.search_chunks(query, document_ids, LIMIT)
        vector_ids = await asyncio.to_thread(retrieval._vector_chunk_ids, query, document_ids, LIMIT)
        vector_chunks = storage.get_retrieval_chunks(vector_ids, document_ids)
        vector_hits = [vector_chunks[chunk_id] for chunk_id in vector_ids if chunk_id in vector_chunks]
        # Give the production fusion path the same two rankings used for the baselines.
        with (
            patch.object(storage, "search_chunks", return_value=keyword_hits),
            patch.object(retrieval, "_vector_chunk_ids", return_value=vector_ids),
        ):
            hybrid = await retrieval.retrieve_chunks(query, document_ids, limit=LIMIT)
        if hybrid.mode != "hybrid":
            raise RuntimeError("评估需要启用混合检索。")
        rankings = dict(fts=keyword_hits, vector=vector_hits, hybrid=hybrid.chunks)
        results.append({**case, "results": {mode: score_ranking(hits, case) for mode, hits in rankings.items()}})
        print(f"{case['id']} {case['group']} 完成", flush=True)
    return results


def run(reuse_db: Path | None, qdrant_url: str | None) -> dict[str, Any]:
    from qdrant_client import QdrantClient

    cases = json.loads((FIXTURE / "cases.json").read_text(encoding="utf-8-sig"))
    client = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(":memory:")
    retrieval._open_vector_store.cache_clear()
    try:
        with (
            TemporaryDirectory() as directory,
            closing(client),
            patch.dict("os.environ", {"ATTACHMENT_RAG_MODE": "hybrid"}),
            patch.object(storage, "DB_PATH", Path(directory) / "evaluation.sqlite3"),
            patch.object(retrieval, "_qdrant_client", return_value=client),
        ):
            document_ids, chunks = prepare_corpus(reuse_db)
            scope = retrieval._scope_filter(storage.vector_namespace(), document_ids)
            points = client.count(retrieval.COLLECTION_NAME, count_filter=scope, exact=True).count
            if points != len(chunks):
                raise ValueError(f"SQLite 有 {len(chunks)} 个片段，Qdrant 有 {points} 个向量，请使用配套的评估索引。")
            results = asyncio.run(evaluate(document_ids, chunks, cases))
        return {
            "documents": len(document_ids),
            "chunks": len(chunks),
            "embedding_model": retrieval.EMBEDDING_MODEL,
            "cutoffs": CUTOFFS,
            "summary": summarize(results),
            "cases": results,
        }
    finally:
        retrieval._open_vector_store.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="逐题排名和指标 JSON 的保存路径")
    parser.add_argument("--reuse-db", type=Path, help="已有的隔离评估 SQLite 数据库")
    parser.add_argument("--qdrant-url", help="与 --reuse-db 配套的隔离 Qdrant 地址")
    args = parser.parse_args()
    if bool(args.reuse_db) != bool(args.qdrant_url):
        parser.error("--reuse-db 与 --qdrant-url 必须同时提供。")
    report = run(args.reuse_db, args.qdrant_url)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
