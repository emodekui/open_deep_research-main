import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.open_deep_research.api import storage


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(storage, "DB_PATH", Path(self.temp_dir.name) / "test.sqlite3")
        self.db_patch.start()
        storage.initialize()
        self.document = storage.index_document(
            "研究说明.md",
            "text/markdown",
            64,
            [{"page_number": None, "content": "检索增强生成可以依据本地研究资料提供上下文。"}],
        )

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_chinese_full_text_search_returns_cited_chunk_metadata(self):
        results = storage.search_chunks("本地研究资料 检索增强", [self.document["id"]], limit=3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["filename"], "研究说明.md")
        self.assertIn("检索增强生成", results[0]["content"])

    def test_research_task_round_trip(self):
        task_id = storage.create_task("研究主题", [self.document["id"]])
        storage.add_task_event(task_id, "node", "开始需求建模", "输入已交给图节点")
        storage.complete_task(task_id, "报告内容", [{"citation_id": "D1"}], [])
        result = storage.get_task(task_id)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["document_ids"], [self.document["id"]])
        self.assertEqual(result["sources"][0]["citation_id"], "D1")
        self.assertEqual(result["events"][0]["message"], "开始需求建模")
        self.assertEqual(result["events"][0]["detail"], "输入已交给图节点")

    def test_task_event_history_keeps_only_recent_events(self):
        task_id = storage.create_task("研究主题", [])
        for index in range(5):
            storage.add_task_event(task_id, "node", f"事件 {index}", limit=3)

        events = storage.get_task(task_id)["events"]
        self.assertEqual([event["message"] for event in events], ["事件 2", "事件 3", "事件 4"])

    def test_delete_document_removes_it_from_search(self):
        document_id = self.document["id"]
        self.assertTrue(storage.delete_document(document_id))
        self.assertEqual(storage.search_chunks("研究资料", [document_id]), [])


if __name__ == "__main__":
    unittest.main()
