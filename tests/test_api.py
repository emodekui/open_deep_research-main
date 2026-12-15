import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.open_deep_research.api import storage
from src.open_deep_research.api.main import app
from src.open_deep_research.api.research import ATTACHMENT_INDEX_STAGE


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(storage, "DB_PATH", Path(self.temp_dir.name) / "api.sqlite3")
        self.db_patch.start()
        self.client_context = TestClient(app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_index_serves_workbench_page(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("技术方案选型台", response.text)

    def test_health_does_not_expose_credentials(self):
        with patch.dict(os.environ, {"MODEL_PROVIDER": "openai", "OPENAI_API_KEY": "", "TAVILY_API_KEY": ""}):
            response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["model_configured"])
        self.assertNotIn("api_key", response.json())

    def test_budget_approval_reports_missing_and_unavailable_execution(self):
        for action in ("approve", "finish"):
            self.assertEqual(self.client.post(f"/api/research/missing/budget/{action}", json={"approval_id": "id"}).status_code, 404)
        task_id = storage.create_task("比较方案", [])
        storage.update_task(task_id, status="awaiting_approval")
        saved = self.client.get(f"/api/research/{task_id}").json()
        self.assertFalse(saved["can_resume"])
        for action in ("approve", "finish"):
            response = self.client.post(f"/api/research/{task_id}/budget/{action}", json={"approval_id": "id"})
            self.assertEqual(response.status_code, 409)
            self.assertIn("执行现场", response.json()["detail"])

    def test_health_reports_deepseek_without_exposing_its_key(self):
        with patch.dict(os.environ, {
            "MODEL_PROVIDER": "deepseek",
            "DEEPSEEK_API_KEY": "secret-test-key",
        }, clear=True):
            response = self.client.get("/api/health")

        self.assertTrue(response.json()["model_configured"])
        self.assertEqual(response.json()["model_provider"], "deepseek")
        self.assertNotIn("secret-test-key", response.text)

    def test_health_reports_mimo_missing_configuration_without_exposing_key(self):
        with patch.dict(os.environ, {"MODEL_PROVIDER": "mimo", "MIMO_API_KEY": "secret-test-key"}, clear=True):
            response = self.client.get("/api/health")

        self.assertEqual(response.json()["model_provider"], "mimo")
        self.assertFalse(response.json()["model_configured"])
        self.assertEqual(response.json()["model_missing"], ["MIMO_MODEL", "MIMO_BASE_URL"])
        self.assertNotIn("secret-test-key", response.text)

    def test_upload_and_research_task_lifecycle(self):
        upload = self.client.post(
            "/api/documents",
            files=[("files", ("notes.md", "本地研究资料包含模型成本比较。", "text/markdown"))],
        )
        self.assertEqual(upload.status_code, 200)
        document = upload.json()["documents"][0]
        self.assertEqual(document["filename"], "notes.md")

        with patch.dict(os.environ, {"MODEL_PROVIDER": "openai", "OPENAI_API_KEY": "", "TAVILY_API_KEY": ""}):
            response = self.client.post(
                "/api/research",
                data={"query": "比较模型成本", "document_ids": f"[{document['id']}]"},
            )
        self.assertEqual(response.status_code, 202)
        task_id = response.json()["id"]
        task = self.client.get(f"/api/research/{task_id}").json()
        self.assertEqual(task["status"], "failed")
        self.assertIn("OPENAI_API_KEY", task["error"])
        self.assertTrue(any("模型配置不完整" in event["message"] for event in task["events"]))

    def test_waiting_task_reports_live_statuses_for_selected_attachments(self):
        upload = self.client.post(
            "/api/documents",
            files=[("files", (f"notes-{index}.txt", "索引进度测试", "text/plain")) for index in range(4)],
        )
        self.assertEqual(upload.status_code, 200)
        ready, building, pending, other = [document["id"] for document in upload.json()["documents"]]
        first = storage.claim_vector_job()
        storage.finish_vector_job(first, succeeded=True)
        second = storage.claim_vector_job()
        task_id = storage.create_task("比较方案", [ready, building, pending])
        storage.update_task(task_id, status="running", stage=ATTACHMENT_INDEX_STAGE)
        url = f"/api/research/{task_id}?include_event_details=false"

        status = self.client.get(url).json()["attachment_index_statuses"]
        self.assertEqual(status, {str(ready): "ready", str(building): "indexing", str(pending): "pending"})
        self.assertNotIn(str(other), status)

        storage.finish_vector_job(second, succeeded=True)
        status = self.client.get(url).json()["attachment_index_statuses"]
        self.assertEqual(status[str(building)], "ready")

        storage.update_task(task_id, stage="技术需求建模与证据研究")
        self.assertNotIn("attachment_index_statuses", self.client.get(url).json())


if __name__ == "__main__":
    unittest.main()
