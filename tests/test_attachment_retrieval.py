import asyncio
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from src.open_deep_research.api import research, retrieval, storage


class AttachmentRetrievalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        for patcher in (
            patch.object(storage, "DB_PATH", Path(temporary.name) / "test.sqlite3"),
            patch.dict(os.environ, {"ATTACHMENT_RAG_MODE": "hybrid"}),
            patch.object(retrieval, "INDEX_POLL_SECONDS", 0.01),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        storage.initialize()
        self.document_id, self.chunk_id = self.add_document("已选资料.pdf", "故障转移流程")
        self.other_id, self.other_chunk_id = self.add_document("其他资料.pdf", "主库挂了怎么办")

    def add_document(self, name, text):
        document = storage.index_document(name, "application/pdf", 20, [{"page_number": 12, "content": text}])
        document_id = document["id"]
        return document_id, storage.document_chunk_batch(document_id, after_id=0, limit=1)[0]["chunk_id"]

    def finish_next_job(self):
        job = storage.claim_vector_job()
        self.assertIsNotNone(job)
        storage.finish_vector_job(job, succeeded=True)
        return job

    async def test_semantic_match_enters_graph_with_correct_citation_and_scope(self):
        self.finish_next_job()
        self.finish_next_job()
        task_id = storage.create_task("主库挂了怎么办", [self.document_id])
        self.assertEqual(storage.search_chunks("主库挂了怎么办", [self.document_id]), [])
        graph = AsyncMock(return_value={"final_report": "查阅故障转移流程 [D1]"})
        with patch.dict(os.environ, {"MODEL_PROVIDER": "openai", "OPENAI_API_KEY": "test-key"}), patch.object(
            retrieval, "_vector_chunk_ids", return_value=[self.other_chunk_id, self.chunk_id],
        ) as vector_search, patch.object(research.deep_researcher, "ainvoke", graph):
            await research.run_research_task(task_id)
        vector_search.assert_called_once_with("主库挂了怎么办", [self.document_id], 12)
        self.assertEqual(graph.await_args.args[0]["reference_material"], [{
            "citation_id": "D1", "title": "已选资料.pdf", "location": "第 12 页", "content": "故障转移流程",
        }])
        saved = storage.get_task(task_id)
        self.assertEqual(saved["status"], "completed")
        self.assertEqual(saved["sources"][0]["location"], "第 12 页")

    async def test_task_waits_for_all_selected_indexes_before_retrieval(self):
        self.finish_next_job()
        document_ids = [self.document_id, self.other_id]
        query = "故障转移"
        task_id = storage.create_task(query, document_ids)
        graph = AsyncMock(return_value={"final_report": "查阅故障转移流程 [D1]"})
        loop = asyncio.get_running_loop()
        observed = {status: asyncio.Event() for status in ("pending", "indexing")}
        read_statuses = storage.vector_index_statuses

        def observe_statuses(ids):
            statuses = read_statuses(ids)
            event = observed.get(statuses.get(self.other_id))
            if event is not None:
                loop.call_soon_threadsafe(event.set)
            return statuses

        with (
            patch.dict(os.environ, {"MODEL_PROVIDER": "openai", "OPENAI_API_KEY": "test-key"}),
            patch.object(storage, "vector_index_statuses", side_effect=observe_statuses),
            patch.object(storage, "search_chunks", wraps=storage.search_chunks) as keyword_search,
            patch.object(retrieval, "_vector_chunk_ids", return_value=[self.chunk_id]) as vector_search,
            patch.object(research.deep_researcher, "ainvoke", graph),
        ):
            task = asyncio.create_task(research.run_research_task(task_id))
            try:
                await asyncio.wait_for(observed["pending"].wait(), timeout=3)
                job = storage.claim_vector_job()
                self.assertEqual(job["document_id"], self.other_id)
                await asyncio.wait_for(observed["indexing"].wait(), timeout=3)
                self.assertEqual(storage.get_task(task_id)["stage"], "等待附件向量索引就绪")
                keyword_search.assert_not_called()
                vector_search.assert_not_called()
                graph.assert_not_awaited()

                storage.finish_vector_job(job, succeeded=True)
                await asyncio.wait_for(task, timeout=3)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        vector_search.assert_called_once_with(query, document_ids, 12)
        graph.assert_awaited_once()
        saved = storage.get_task(task_id)
        self.assertEqual(saved["status"], "completed")
        self.assertTrue(any("附件检索完成（hybrid）" in event["message"] for event in saved["events"]))

    async def test_one_failed_index_stops_hybrid_task(self):
        self.finish_next_job()
        job = storage.claim_vector_job()
        self.assertEqual(job["document_id"], self.other_id)
        storage.finish_vector_job(job, succeeded=False)
        task_id = storage.create_task("故障转移", [self.document_id, self.other_id])
        graph = AsyncMock()
        with (
            patch.dict(os.environ, {"MODEL_PROVIDER": "openai", "OPENAI_API_KEY": "test-key"}),
            patch.object(storage, "search_chunks") as keyword_search,
            patch.object(retrieval, "_vector_chunk_ids") as vector_search,
            patch.object(research.deep_researcher, "ainvoke", graph),
        ):
            await research.run_research_task(task_id)
        keyword_search.assert_not_called()
        vector_search.assert_not_called()
        graph.assert_not_awaited()
        saved = storage.get_task(task_id)
        self.assertEqual(saved["status"], "failed")
        self.assertIn(f"附件 {self.other_id} 的向量索引构建失败", saved["error"])
        self.assertFalse(any(event["event_type"] == "retrieval" for event in saved["events"]))

    async def test_either_query_failure_stops_hybrid_task(self):
        self.finish_next_job()
        for module, method, channel in (
            (storage, "search_chunks", "关键词"),
            (retrieval, "_vector_chunk_ids", "向量"),
        ):
            with self.subTest(channel=channel):
                task_id = storage.create_task("故障转移", [self.document_id])
                graph = AsyncMock()
                with (
                    patch.dict(os.environ, {"MODEL_PROVIDER": "openai", "OPENAI_API_KEY": "test-key"}),
                    patch.object(module, method, side_effect=TimeoutError("private details")),
                    patch.object(research.deep_researcher, "ainvoke", graph),
                ):
                    await research.run_research_task(task_id)
                graph.assert_not_awaited()
                saved = storage.get_task(task_id)
                self.assertEqual(saved["status"], "failed")
                self.assertIn(f"{channel}查询失败（TimeoutError）", saved["error"])
                self.assertNotIn("private details", saved["error"])
                self.assertFalse(any(event["event_type"] == "retrieval" for event in saved["events"]))

    async def test_explicit_fts_mode_can_search_pending_document(self):
        with patch.dict(os.environ, {"ATTACHMENT_RAG_MODE": "fts"}), patch.object(
            retrieval, "_wait_for_indexes",
        ) as wait_for_indexes:
            result = await retrieval.retrieve_chunks("故障转移", [self.document_id], limit=12)
        wait_for_indexes.assert_not_awaited()
        self.assertEqual(result.mode, "fts")
        self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], [self.chunk_id])

    async def test_removed_attachment_cannot_be_silently_skipped(self):
        storage.delete_document(self.document_id)
        with self.assertRaisesRegex(retrieval.AttachmentRetrievalError, "已被删除"):
            await retrieval.retrieve_chunks("故障转移", [self.document_id], limit=12)

    async def test_successful_vector_query_can_return_no_hits(self):
        self.finish_next_job()
        with patch.object(retrieval, "_vector_chunk_ids", return_value=[]):
            result = await retrieval.retrieve_chunks("故障转移", [self.document_id], limit=12)
        self.assertEqual(result.mode, "hybrid")
        self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], [self.chunk_id])

    async def test_fusion_ignores_duplicate_hits(self):
        self.finish_next_job()
        with patch.object(retrieval, "_vector_chunk_ids", return_value=[self.chunk_id, self.chunk_id]):
            result = await retrieval.retrieve_chunks("故障转移", [self.document_id], limit=12)
        self.assertEqual(result.mode, "hybrid")
        self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], [self.chunk_id])
        self.assertEqual(retrieval.reciprocal_rank_fusion([1, 2], [3, 2]), [2, 1, 3])

    async def test_full_identifier_match_is_applied_before_the_limit(self):
        distractor_id, distractor_chunk = self.add_document("告警目录.pdf", "FSW-7319、PERF-73190、OLD-PERF-7319 均为其他编号。")
        exact_id, exact_chunk = self.add_document("容量压测.pdf", "PERF‑7319 是容量压测日志的归档编号。")
        for _ in range(4):
            self.finish_next_job()
        selected = [distractor_id, exact_id]
        keyword_hit = storage.get_retrieval_chunks([distractor_chunk], selected)[distractor_chunk]
        with (
            patch.object(storage, "search_chunks", return_value=[keyword_hit]),
            patch.object(retrieval, "_vector_chunk_ids", return_value=[exact_chunk]),
        ):
            result = await retrieval.retrieve_chunks("验收工单只有 PERF-7319，对应什么测试？", selected, limit=1)
        self.assertEqual(result.mode, "hybrid")
        self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], [exact_chunk])

    async def test_document_scope_applies_to_later_chunks_and_respects_historical_queries(self):
        old = storage.index_document("旧规程.pdf", "application/pdf", 20, [
            {"content": "切换规程\n适用环境：预演\n版本：v2\n状态：已废止"},
            {"content": "OPS-228 规定 90 秒后自动回切。"},
        ])
        current = storage.index_document("新规程.pdf", "application/pdf", 20, [
            {"content": "切换规程\n适用环境：生产\n版本：v3\n状态：现行"},
            {"content": "连续稳定 180 秒后，才可按规程进行人工回切。"},
        ])
        for _ in range(4):
            self.finish_next_job()
        selected = [old["id"], current["id"]]
        later_chunks = [storage.document_chunk_batch(doc_id, after_id=0, limit=2)[1]["chunk_id"] for doc_id in selected]
        keyword_hits = storage.get_retrieval_chunks(later_chunks, selected)
        for query, first in (
            ("评审引用了编号 OPS-228，实际环境是生产。请给出现行回切条件。", later_chunks[1]),
            ("按版本 v2 回看生产切换的历史规程。", later_chunks[0]),
            ("对比生产 v3 和预演 v2 的回切条件。", later_chunks[0]),
        ):
            with (
                self.subTest(query=query),
                patch.object(storage, "search_chunks", return_value=[keyword_hits[item] for item in later_chunks]),
                patch.object(retrieval, "_vector_chunk_ids", return_value=later_chunks),
            ):
                result = await retrieval.retrieve_chunks(query, selected, limit=2)
                self.assertEqual(result.chunks[0]["chunk_id"], first)
                self.assertCountEqual([chunk["chunk_id"] for chunk in result.chunks], later_chunks)

    async def test_attachment_deleted_during_scope_lookup_is_excluded(self):
        self.finish_next_job()
        self.finish_next_job()
        selected = [self.document_id, self.other_id]
        read_openings = storage.get_document_openings

        def read_then_delete(document_ids):
            openings = read_openings(document_ids)
            storage.delete_document(self.other_id)
            return openings

        with (
            patch.object(storage, "get_document_openings", side_effect=read_then_delete),
            patch.object(retrieval, "_vector_chunk_ids", return_value=[self.other_chunk_id, self.chunk_id]),
        ):
            result = await retrieval.retrieve_chunks("查生产环境的现行故障转移规则", selected, limit=12)
        self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], [self.chunk_id])

    def test_old_documents_are_enqueued_once_and_retries_use_same_point_ids(self):
        with storage.connect() as connection:
            connection.execute("DELETE FROM attachment_index_jobs")
        storage.enqueue_existing_documents()
        storage.enqueue_existing_documents()
        vector_store = Mock()
        vector_store.add_documents.side_effect = [TimeoutError(), None, None]
        with patch.object(retrieval, "_vector_store", return_value=vector_store), patch.object(storage.time, "time") as now:
            now.return_value = 100
            self.assertTrue(retrieval.process_next_index_job())
            self.assertEqual(storage.vector_index_statuses([self.document_id]), {self.document_id: "failed"})
            self.assertTrue(retrieval.process_next_index_job())
            self.assertFalse(retrieval.process_next_index_job())
            now.return_value = 103
            self.assertTrue(retrieval.process_next_index_job())
            self.assertFalse(retrieval.process_next_index_job())
        first, _, retried = vector_store.add_documents.call_args_list
        self.assertEqual(first.kwargs["ids"], retried.kwargs["ids"])
        self.assertEqual(storage.vector_index_statuses([self.document_id]), {self.document_id: "ready"})

    def test_deletion_during_indexing_is_queued_for_cleanup(self):
        job = storage.claim_vector_job()
        self.assertEqual(job["document_id"], self.document_id)
        storage.delete_document(self.document_id)
        self.assertEqual(storage.get_retrieval_chunks([self.chunk_id], [self.document_id]), {})
        self.assertEqual(self.finish_next_job()["document_id"], self.other_id)
        self.assertIsNone(storage.claim_vector_job())
        storage.finish_vector_job(job, succeeded=True)
        with patch.object(retrieval, "_delete_document") as delete_vectors:
            self.assertTrue(retrieval.process_next_index_job())
        delete_vectors.assert_called_once_with(self.document_id, storage.vector_namespace())
        self.assertIsNone(storage.claim_vector_job())

    @unittest.skipUnless(find_spec("langchain_qdrant") and find_spec("langchain_huggingface"), "install the rag extra")
    async def test_qdrant_adapter_indexes_filters_and_deletes_points(self):
        from langchain_core.embeddings import Embeddings
        from qdrant_client import QdrantClient

        class TestEmbeddings(Embeddings):
            def embed_documents(self, texts):
                return [self.embed_query(text) for text in texts]

            def embed_query(self, text):
                return [1.0, *([0.0] * 1023)]

        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        retrieval._open_vector_store.cache_clear()
        self.addCleanup(retrieval._open_vector_store.cache_clear)
        with patch.object(retrieval, "_qdrant_client", return_value=client), patch(
            "langchain_huggingface.HuggingFaceEmbeddings", return_value=TestEmbeddings(),
        ) as embedding_factory:
            self.assertTrue(retrieval.process_next_index_job())
            self.assertTrue(retrieval.process_next_index_job())
            result = await retrieval.retrieve_chunks("主库挂了怎么办", [self.document_id], limit=12)
            self.assertEqual(result.mode, "hybrid")
            self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], [self.chunk_id])
            self.assertEqual(embedding_factory.call_args.kwargs["model_name"], retrieval.EMBEDDING_MODEL)
            self.assertEqual(embedding_factory.call_args.kwargs["query_encode_kwargs"]["prompt_name"], "query")

            storage.delete_document(self.document_id)
            self.assertTrue(retrieval.process_next_index_job())
            self.assertEqual(retrieval._vector_chunk_ids("主库挂了怎么办", [self.document_id, self.other_id], 12), [self.other_chunk_id])
