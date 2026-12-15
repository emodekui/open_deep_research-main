import json
import tempfile
import unittest
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from src.open_deep_research.api import storage
from src.open_deep_research.api.tracing import TaskTraceCallbackHandler


class TraceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        db_patch = patch.object(storage, "DB_PATH", Path(temporary.name) / "trace.sqlite3")
        db_patch.start()
        self.addCleanup(db_patch.stop)
        storage.initialize()
        self.task_id = storage.create_task("验证完整数据流", [])
        self.trace = TaskTraceCallbackHandler(self.task_id)
        self.long_text = "研究证据和上下文。" * 2000 + "结尾来源 [D12] https://example.org/end"

    def events(self):
        return storage.get_task(self.task_id)["events"]

    def test_long_detail_round_trip_and_lightweight_preview(self):
        self.trace.record("tool", "搜索完成", self.long_text)
        event = self.events()[0]
        self.assertEqual(event["detail"], self.long_text)
        preview = storage.get_task(self.task_id, include_event_details=False)["events"][0]
        self.assertEqual(preview["detail"], self.long_text[:520])
        self.assertEqual(preview["detail_length"], len(self.long_text))
        self.assertTrue(preview["detail_truncated"])
        self.assertFalse(event["detail_truncated"])
        full = storage.get_task_event(self.task_id, event["event_id"])
        self.assertEqual(full["detail"], self.long_text)

    def test_default_retains_more_than_300_events(self):
        for index in range(305):
            storage.add_task_event(self.task_id, "node", f"event-{index}")
        events = self.events()
        self.assertEqual(len(events), 305)
        self.assertEqual(events[0]["message"], "event-0")

    def test_explicit_retention_still_supported(self):
        for index in range(5):
            storage.add_task_event(self.task_id, "node", str(index), limit=3)
        self.assertEqual([event["message"] for event in self.events()], ["2", "3", "4"])

    def test_model_records_all_messages_calls_annotations_and_usage(self):
        run_id, parent_id = uuid4(), uuid4()
        call = {"name": "search", "id": "call-1", "args": {"query": "成本"}}
        messages = [
            SystemMessage(self.long_text), HumanMessage("主题"),
            AIMessage(content="继续查证", tool_calls=[call]),
            ToolMessage(self.long_text, tool_call_id="call-1"),
        ]
        self.trace.on_chat_model_start({}, [messages], run_id=run_id, parent_run_id=parent_id)
        result = AIMessage(
            content=self.long_text, tool_calls=[call],
            additional_kwargs={"tool_outputs": [{"url": "https://example.org/native"}]},
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
        self.trace.on_llm_end(LLMResult(generations=[[ChatGeneration(message=result)]]), run_id=run_id, parent_run_id=parent_id)
        start, end = [json.loads(event["detail"]) for event in self.events()]
        self.assertEqual(start["messages"][0][0]["content"], self.long_text)
        self.assertEqual(start["messages"][0][-1]["tool_call_id"], "call-1")
        output = end["generations"][0][0]["message"]
        self.assertEqual(output["content"], self.long_text)
        self.assertEqual(output["tool_calls"][0]["id"], "call-1")
        self.assertEqual(output["usage_metadata"]["total_tokens"], 15)
        self.assertEqual(output["additional_kwargs"], result.additional_kwargs)
        self.assertEqual(start["run_id"], end["run_id"])
        self.assertEqual(end["parent_run_id"], str(parent_id))

    def test_command_and_send_keep_updates_routes_and_original_messages(self):
        run_id = uuid4()
        original = HumanMessage(self.long_text)
        self.trace.on_chain_start({}, {"researcher_messages": [original]}, run_id=run_id, name="compress_research")
        self.trace.on_chain_end(Command(
            update={"raw_notes": [self.long_text], "compressed_research": "摘要 [D12]"},
            goto=[Send("researcher", {"research_topic": self.long_text})],
        ), run_id=run_id)
        start, end = [json.loads(event["detail"]) for event in self.events()]
        self.assertEqual(start["input"]["researcher_messages"][0]["content"], self.long_text)
        self.assertEqual(end["output"]["update"]["raw_notes"], [self.long_text])
        self.assertEqual(end["output"]["goto"][0]["arg"]["research_topic"], self.long_text)
        self.assertEqual(original.content, self.long_text)

    def test_real_graph_records_node_input_and_output_once(self):
        class State(TypedDict):
            raw_notes: list[str]
            compressed_research: str

        def compress_research(state):
            return {"compressed_research": state["raw_notes"][0]}

        builder = StateGraph(State)
        builder.add_node("compress_research", compress_research)
        builder.add_edge(START, "compress_research")
        builder.add_edge("compress_research", END)
        builder.compile().invoke({"raw_notes": [self.long_text]}, {"callbacks": [self.trace]})
        events = self.events()
        self.assertEqual([event["message"] for event in events], [
            "开始：压缩研究发现（compress_research）", "完成：压缩研究发现（compress_research）",
        ])
        self.assertEqual(json.loads(events[1]["detail"])["output"]["compressed_research"], self.long_text)

    def test_tool_result_retains_call_id_and_long_content(self):
        run_id = uuid4()
        self.trace.on_tool_start({"name": "search"}, self.long_text, run_id=run_id, tool_call_id="call-7")
        self.trace.on_tool_end(ToolMessage(self.long_text, tool_call_id="call-7"), run_id=run_id)
        start, end = [json.loads(event["detail"]) for event in self.events()]
        self.assertEqual(start["input"], self.long_text)
        self.assertEqual(start["tool_call_id"], end["output"]["tool_call_id"])
        self.assertEqual(end["output"]["content"], self.long_text)

    def test_interleaved_research_keeps_numbers_on_start_end_model_tool_and_error(self):
        roots = {number: uuid4() for number in (1, 2)}
        models = {number: uuid4() for number in (1, 2)}
        tools = {number: uuid4() for number in (1, 2)}
        # Research 2 emits first; explicit dispatch numbers must not be renumbered.
        for number in (2, 1):
            self.trace.on_chain_start({}, {}, run_id=roots[number], name="researcher_subgraph", metadata={
                "research_unit_id": f"call-{number}", "research_unit_number": number,
                "research_topic": f"topic-{number}", "langgraph_node": "supervisor_tools",
            })
            self.trace.on_chat_model_start({}, [[HumanMessage("task")]], run_id=models[number],
                                           parent_run_id=roots[number], metadata={"langgraph_node": "researcher"})
            self.trace.on_tool_start({"name": "search"}, "query", run_id=tools[number],
                                     parent_run_id=roots[number], metadata={"langgraph_node": "researcher_tools"})
        self.trace.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage("done"))]]),
                              run_id=models[1], parent_run_id=roots[1])
        self.trace.on_tool_end("result", run_id=tools[2], parent_run_id=roots[2])
        self.trace.on_tool_error(RuntimeError("tool failed"), run_id=tools[1], parent_run_id=roots[1])
        self.trace.on_llm_error(RuntimeError("model failed"), run_id=models[2], parent_run_id=roots[2])
        self.trace.on_chain_end({"compression_status": "partial"}, run_id=roots[2])
        self.trace.on_chain_error(RuntimeError("research failed"), run_id=roots[1])
        for event in self.events():
            detail = json.loads(event["detail"])
            number = detail["research_unit_number"]
            self.assertIn(f"［研究{number}］", event["message"])
            self.assertIn(f"（{detail['node']}）", event["message"])
            self.assertEqual(detail["research_unit_id"], f"call-{number}")
            self.assertEqual(detail["research_topic"], f"topic-{number}")
        self.assertIn("部分完成", self.events()[-2]["message"])
        self.assertEqual(self.trace._contexts, {})

    def test_number_is_stable_without_budget_metadata(self):
        for _ in range(2):
            for identifier, expected in (("a", 1), ("b", 2)):
                run_id = uuid4()
                self.trace.on_chain_start({}, {}, run_id=run_id, name="researcher", metadata={
                    "research_unit_id": identifier,
                })
                self.trace.on_chain_end({}, run_id=run_id)
                self.assertIn(f"研究{expected}", self.events()[-1]["message"])

    def test_full_details_are_redacted_and_config_is_excluded(self):
        run_id = uuid4()
        payload = {
            "api_key": "structured-secret", "password": "password with spaces",
            "config": {"opaque": "runtime-secret"},
            "message": HumanMessage('api_key=plain-secret; {"api_key": "json-secret"} Bearer bearer-secret-value'),
            "late_secret": "sk-abcdefghijklmnopqrstuv",
            "research": self.long_text,
        }
        self.trace.on_chain_start({}, payload, name="researcher", run_id=run_id)
        detail = self.events()[0]["detail"]
        for secret in ("structured-secret", "password with spaces", "runtime-secret", "plain-secret", "json-secret", "bearer-secret-value", "sk-abcdefghijklmnopqrstuv"):
            self.assertNotIn(secret, detail)
        parsed = json.loads(detail)
        self.assertEqual(parsed["input"]["research"], self.long_text)
        self.assertNotIn("config", parsed["input"])
        self.assertEqual(payload["api_key"], "structured-secret")

    def test_plain_text_key_redaction_does_not_leave_key_prefix(self):
        self.trace.record("test", "事件", "sk-abcdefghijklmnopqrstuv api_key=hidden-secret")
        text = self.events()[0]["detail"]
        self.assertNotIn("sk-", text)
        self.assertNotIn("hidden-secret", text)

    def test_api_preview_full_detail_and_task_scoping(self):
        from src.open_deep_research.api.main import app

        self.trace.record("node", "节点输出", self.long_text)
        with TestClient(app) as client:
            preview = client.get(f"/api/research/{self.task_id}?include_event_details=false").json()["events"][0]
            self.assertTrue(preview["detail_truncated"])
            response = client.get(f"/api/research/{self.task_id}/events/{preview['event_id']}")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["detail"], self.long_text)
            full = client.get(f"/api/research/{self.task_id}").json()
            self.assertEqual(full["events"][0]["detail"], self.long_text)
            other_id = storage.create_task("另一个任务", [])
            self.assertEqual(client.get(f"/api/research/{other_id}/events/{preview['event_id']}").status_code, 404)

    def test_budget_progress_is_not_truncated_by_preview_mode(self):
        from src.open_deep_research.runtime import TaskBudget

        budget = TaskBudget(40, emit=lambda value: self.trace.record("budget", "进度", json.dumps(value)))
        for index in range(10):
            budget.unit(f"unit-{index}")
        budget.claim_page("unit-0", "https://example.test/one")
        task = storage.get_task(self.task_id, include_event_details=False)
        self.assertTrue(task["events"][-1]["detail_truncated"])
        self.assertEqual(len(task["budget"]["units"]), 10)
        self.assertEqual(task["budget"]["units"]["unit-0"]["pages"], 1)

    def test_adapter_records_full_detail_and_exception(self):
        from src.open_deep_research.api.research import _exception_diagnostics, _record_task_event

        _record_task_event(self.task_id, "retrieval", "附件", self.long_text)
        self.assertEqual(self.events()[0]["detail"], self.long_text)
        self.assertIn(self.long_text, _exception_diagnostics(RuntimeError(self.long_text)))


if __name__ == "__main__":
    unittest.main()
