import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from src.open_deep_research.api import research, storage
from src.open_deep_research.api.tracing import TaskTraceCallbackHandler
from src.open_deep_research.deep_researcher import (
    _require_selection_assessment,
    build_selection_frame,
    configurable_model,
    researcher_tools,
)
from src.open_deep_research.runtime import TaskBudget
from src.open_deep_research.utils import get_all_tools
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool


class ResearchAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(storage, "DB_PATH", Path(self.temp_dir.name) / "adapter.sqlite3")
        self.db_patch.start()
        storage.initialize()
        self.document = storage.index_document(
            "部署说明.md",
            "text/markdown",
            100,
            [{"page_number": None, "content": "系统需要低延迟部署，当前团队熟悉 PostgreSQL。"}],
        )
        self.task_id = storage.create_task("为在线服务选择数据库方案，优先考虑低延迟", [self.document["id"]])

    async def asyncTearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    async def test_adapter_passes_retrieved_documents_to_original_graph(self):
        report = "## 推荐\n参考 [D1] 和 [PostgreSQL Docs](https://www.postgresql.org/docs/current/)。"
        with patch.dict(
            os.environ,
            {
                "MODEL_PROVIDER": "deepseek",
                "DEEPSEEK_API_KEY": "test-key",
                "SEARCH_API": "tavily",
                "TAVILY_API_KEY": "",
            },
        ), patch.object(research.deep_researcher, "ainvoke", new_callable=AsyncMock) as graph:
            graph.return_value = {"final_report": report}
            await research.run_research_task(self.task_id)

        graph.assert_awaited_once()
        graph_input = graph.await_args.args[0]
        graph_config = graph.await_args.kwargs["config"]["configurable"]
        self.assertEqual(graph_input["reference_material"][0]["citation_id"], "D1")
        self.assertIn("低延迟", graph_input["reference_material"][0]["content"])
        self.assertTrue(graph_config["allow_clarification"])
        callbacks = graph.await_args.kwargs["config"]["callbacks"]
        self.assertTrue(any(isinstance(callback, TaskBudget) for callback in callbacks))
        self.assertEqual(graph_config["search_api"], "none")
        self.assertNotIn("mcp_servers", graph_config)

        task = storage.get_task(self.task_id)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["sources"][0]["citation_id"], "D1")
        self.assertEqual(task["sources"][1]["url"], "https://www.postgresql.org/docs/current/")

    async def test_unknown_document_citations_are_replaced(self):
        report = "有资料支持 [D1]，但 [D9] 不存在。"
        result = research._sanitize_document_citations(report, [{"citation_id": "D1"}])

        self.assertEqual(result, "有资料支持 [D1]，但 [未匹配到用户资料] 不存在。")

    async def test_repair_budget_approval_api_keeps_task_alive_and_continues_same_graph(self):
        import httpx
        from src.open_deep_research.api.main import app

        waiting = asyncio.Event()

        async def graph_run(inputs, config):
            budget = next(callback for callback in config["callbacks"] if isinstance(callback, TaskBudget))
            budget.unit("a").compression_limit = 2
            budget.reserve_compression("a", 2)
            metadata = {"research_unit_id": "a", "budget_phase": "compress_research", "compression_use_reservation": True}
            for index in (1, 2):
                budget.on_chat_model_start({}, [], run_id=uuid4(), metadata=metadata)
                if index == 1:
                    budget.complete_compression_batch("a", 1)
            plan = asyncio.create_task(budget.plan_compression(
                "a", 1, call_limit=0, repairs=[{"batch": 2, "error": "invalid reference [D99]"}],
            ))
            await asyncio.sleep(0)
            waiting.set()
            await plan
            budget.on_chat_model_start({}, [], run_id=uuid4(), metadata=metadata)
            budget.complete_compression_batch("a", 2)
            budget.release_compression("a")
            return {"final_report": "已继续使用本次材料 [D1]。"}

        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key", "TAVILY_API_KEY": ""}), patch.object(
            research.deep_researcher, "ainvoke", AsyncMock(side_effect=graph_run),
        ) as graph:
            task = asyncio.create_task(research.run_research_task(self.task_id))
            try:
                await asyncio.wait_for(waiting.wait(), 2)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    saved = (await client.get(f"/api/research/{self.task_id}?include_event_details=false")).json()
                    self.assertEqual(saved["status"], "awaiting_approval")
                    self.assertIn("失败批次修复", saved["stage"])
                    self.assertEqual(saved["budget"]["units"]["a"]["compression_completed_batches"], 1)
                    self.assertEqual(saved["budget"]["approval"]["requests"][0]["purpose"], "repair")
                    self.assertTrue(saved["can_resume"])
                    self.assertIsNone(saved["report"])
                    self.assertFalse(task.done())
                    url = f"/api/research/{self.task_id}/budget/approve"
                    self.assertEqual((await client.post(url, json={"approval_id": "stale"})).status_code, 409)
                    approval_id = saved["budget"]["approval"]["id"]
                    response = await client.post(url, json={"approval_id": approval_id})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["budget"]["units"]["a"]["compression_reserved"], 1)
                    await asyncio.wait_for(task, 2)
                    self.assertEqual((await client.post(url, json={"approval_id": approval_id})).status_code, 409)
                self.assertEqual(storage.get_task(self.task_id)["status"], "completed")
                self.assertFalse(research.budget_is_active(self.task_id))
                graph.assert_awaited_once()
            finally:
                if not task.done():
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task

    async def test_online_research_passes_deepwiki_exa_and_tavily_to_graph(self):
        with patch.dict(
            os.environ,
            {
                "MODEL_PROVIDER": "deepseek",
                "DEEPSEEK_API_KEY": "test-key",
                "SEARCH_API": "tavily",
                "TAVILY_API_KEY": "test-key",
            },
        ), patch.object(research.deep_researcher, "ainvoke", new_callable=AsyncMock) as graph:
            graph.return_value = {"final_report": "已完成选型报告。"}
            await research.run_research_task(self.task_id)

        graph.assert_awaited_once()
        config = graph.await_args.kwargs["config"]["configurable"]
        self.assertEqual(config["search_api"], "tavily")
        self.assertEqual(config["mcp_servers"], [
            {
                "url": "https://mcp.deepwiki.com",
                "tools": ["read_wiki_structure", "ask_wiki_question"],
            },
            {
                "url": "https://mcp.exa.ai",
                "tools": ["web_search_exa", "web_fetch_exa"],
            },
        ])

    async def test_mcp_servers_load_independently_with_tool_allowlists(self):
        config = {
            "configurable": {
                "search_api": "tavily",
                "mcp_config": {
                    "url": "https://mcp.deepwiki.com",
                    "tools": ["read_wiki_structure"],
                },
                "mcp_servers": [{"url": "https://mcp.exa.ai", "tools": ["web_search_exa"]}],
            }
        }

        async def mock_tool() -> str:
            return "tool result"

        def make_tool(name):
            return StructuredTool.from_function(coroutine=mock_tool, name=name, description=name)

        deepwiki = Mock(get_tools=AsyncMock(return_value=[
            make_tool("read_wiki_structure"), make_tool("read_wiki_contents"),
        ]))
        exa = Mock(get_tools=AsyncMock(side_effect=[
            [make_tool("web_search_exa"), make_tool("agent_run")],
            ConnectionError("server unavailable"),
        ]))

        def connect(servers):
            url = servers["server_1"]["url"]
            return {"https://mcp.deepwiki.com/mcp": deepwiki, "https://mcp.exa.ai/mcp": exa}[url]

        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek"}, clear=True), patch(
            "langchain_mcp_adapters.client.MultiServerMCPClient", side_effect=connect,
        ):
            combined = {tool.name for tool in await get_all_tools(config)}
            remaining = {tool.name for tool in await get_all_tools(config)}

        self.assertEqual(remaining, {"ResearchComplete", "think_tool", "tavily_search", "read_wiki_structure"})
        self.assertEqual(combined, remaining | {"web_search_exa"})

    async def test_researcher_continues_when_a_selected_mcp_tool_disappears(self):
        message = AIMessage(content="", tool_calls=[
            {"id": "exa-search", "name": "web_search_exa", "args": {"query": "LangGraph checkpointers"}},
        ])
        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek"}, clear=True), patch(
            "src.open_deep_research.deep_researcher.get_all_tools", new_callable=AsyncMock, return_value=[],
        ):
            result = await researcher_tools({"researcher_messages": [message]}, {})

        self.assertEqual(result.goto, "researcher")
        output = result.update["researcher_messages"][0]
        self.assertEqual(output.tool_call_id, "exa-search")
        self.assertIn("当前不可用", output.content)

    async def test_missing_provider_key_fails_without_calling_graph(self):
        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": ""}), patch.object(
            research.deep_researcher, "ainvoke", new_callable=AsyncMock
        ) as graph:
            await research.run_research_task(self.task_id)

        graph.assert_not_awaited()
        task = storage.get_task(self.task_id)
        self.assertEqual(task["status"], "failed")
        self.assertIn("DEEPSEEK_API_KEY", task["error"])

    async def test_finish_budget_api_continues_to_report_without_increasing_limits(self):
        import httpx
        from src.open_deep_research.api.main import app
        from src.open_deep_research.runtime import BudgetExceeded

        waiting = asyncio.Event()

        async def graph_run(inputs, config):
            budget = next(callback for callback in config["callbacks"] if isinstance(callback, TaskBudget))
            budget.unit("a").compression_limit = 1
            plan = asyncio.create_task(budget.plan_compression("a", 2, call_limit=1))
            await asyncio.sleep(0)
            waiting.set()
            try:
                await plan
                self.fail("Finish must end the pending compression plan")
            except BudgetExceeded:
                return {"final_report": "# 基于现有证据的报告\n评分、复核与待验证事项。", "research_incomplete": True}

        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key", "TAVILY_API_KEY": ""}), patch.object(
            research.deep_researcher, "ainvoke", AsyncMock(side_effect=graph_run),
        ):
            task = asyncio.create_task(research.run_research_task(self.task_id))
            try:
                await asyncio.wait_for(waiting.wait(), 2)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    saved = (await client.get(f"/api/research/{self.task_id}?include_event_details=false")).json()
                    approval_id = saved["budget"]["approval"]["id"]
                    url = f"/api/research/{self.task_id}/budget/finish"
                    self.assertEqual((await client.post(url, json={"approval_id": "stale"})).status_code, 409)
                    response = await client.post(url, json={"approval_id": approval_id})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["budget"]["limit"], saved["budget"]["limit"])
                    self.assertTrue(response.json()["budget"]["finish_requested"])
                    await asyncio.wait_for(task, 2)
                    self.assertEqual((await client.post(url, json={"approval_id": approval_id})).status_code, 409)
                completed = storage.get_task(self.task_id)
                self.assertEqual(completed["status"], "completed")
                self.assertIsNotNone(completed["report"])
                self.assertTrue(completed["warnings"])
            finally:
                if not task.done():
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task

    async def test_partial_research_is_completed_with_report_and_limits(self):
        report = "# 研究报告\n已根据有效证据完成评分与复核，研究1仅完成1/3批次。"
        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key", "TAVILY_API_KEY": ""}), patch.object(
            research.deep_researcher, "ainvoke", AsyncMock(return_value={
                "final_report": report, "research_incomplete": True, "evidence_gaps": ["研究1仅完成1/3批次"],
            }),
        ):
            await research.run_research_task(self.task_id)
        task = storage.get_task(self.task_id)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["report"], report)
        self.assertIsNone(task["error"])
        self.assertIn("研究1仅完成1/3批次", task["warnings"])

    async def test_graph_failure_records_exception_stack_in_task_events(self):
        with patch.dict(
            os.environ,
            {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key", "TAVILY_API_KEY": ""},
        ), patch.object(
            research.deep_researcher,
            "ainvoke",
            new_callable=AsyncMock,
            side_effect=AttributeError("'NoneType' object has no attribute 'candidates'"),
        ):
            await research.run_research_task(self.task_id)

        task = storage.get_task(self.task_id)
        error_event = next(event for event in task["events"] if event["message"] == "研究流程异常")
        self.assertIn("AttributeError", error_event["detail"])
        self.assertIn("run_research_task", error_event["detail"])

    async def test_mimo_provider_runs_with_configured_credentials_and_model(self):
        with patch.dict(
            os.environ,
            {
                "MODEL_PROVIDER": "mimo",
                "MIMO_API_KEY": "test-key",
                "MIMO_MODEL": "mimo-flash-test",
                "MIMO_BASE_URL": "https://mimo.example.test/v1",
                "TAVILY_API_KEY": "",
            },
        ), patch.object(research.deep_researcher, "ainvoke", new_callable=AsyncMock) as graph:
            graph.return_value = {"final_report": "完成。"}
            await research.run_research_task(self.task_id)

        graph.assert_awaited_once()
        self.assertEqual(storage.get_task(self.task_id)["status"], "completed")

    async def test_research_task_records_flow_and_model_tool_callbacks(self):
        with patch.dict(
            os.environ,
            {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key", "TAVILY_API_KEY": ""},
        ), patch.object(research.deep_researcher, "ainvoke", new_callable=AsyncMock) as graph:
            graph.return_value = {"final_report": "已完成选型报告。"}
            await research.run_research_task(self.task_id)

        callback = next(callback for callback in graph.await_args.kwargs["config"]["callbacks"]
                        if isinstance(callback, TaskTraceCallbackHandler))
        callback.on_chain_start(
            {}, {}, run_id=uuid4(), metadata={"langgraph_node": "build_selection_frame"}
        )
        node_run = next(run_id for run_id, value in callback._runs.items() if value == ("node", "build_selection_frame"))
        callback.on_chain_end({"selection_frame": {"decision": "选型"}}, run_id=node_run)

        model_run = uuid4()
        callback.on_chat_model_start({}, [[HumanMessage(content="比较数据库" )]], run_id=model_run)
        callback.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=AIMessage(content="推荐方案 A"))]]),
            run_id=model_run,
        )
        tool_run = uuid4()
        callback.on_tool_start({"name": "web_search"}, "{query: 数据库}", run_id=tool_run)
        callback.on_tool_end("搜索结果摘要", run_id=tool_run)

        events = storage.get_task(self.task_id)["events"]
        messages = [event["message"] for event in events]
        details = "\n".join(event["detail"] or "" for event in events)
        self.assertTrue(any("附件检索完成" in message for message in messages))
        self.assertIn("开始：建立候选与评估维度（build_selection_frame）", messages)
        self.assertIn("模型返回", messages)
        self.assertIn("工具返回：web_search", messages)
        self.assertIn("比较数据库", details)
        self.assertIn("推荐方案 A", details)
        self.assertIn("搜索结果摘要", details)

    async def test_trace_redacts_api_key_like_values(self):
        task_id = storage.create_task("测试", [])
        trace = TaskTraceCallbackHandler(task_id)
        trace.record("test", "请求发送", "api_key=secret_value_123456")

        event = storage.get_task(task_id)["events"][0]
        self.assertNotIn("secret_value_123456", event["detail"])
        self.assertIn("[REDACTED]", event["detail"])

    async def test_selection_frame_retries_when_model_output_is_empty(self):
        frame = {
            "decision": "消息数据库选型",
            "scenario": "聊天消息存储",
            "constraints": [],
            "assumptions": [],
            "candidates": [
                {"name": "Cassandra", "summary": "优化现有集群"},
                {"name": "ScyllaDB", "summary": "迁移数据库"},
            ],
            "criteria": [
                {"name": name, "weight": 3, "rationale": "与消息库需求相关"}
                for name in ("读延迟", "写延迟", "兼容性", "迁移风险")
            ],
        }
        responses = AsyncMock(side_effect=[None, frame])
        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek"}, clear=True), patch.object(
            configurable_model, "with_structured_output", return_value=RunnableLambda(responses),
        ):
            command = await build_selection_frame(
                {"messages": [HumanMessage(content="比较 Cassandra 和 ScyllaDB")]},
                {"configurable": {"max_structured_output_retries": 2}},
            )

        self.assertEqual(responses.await_count, 2)
        self.assertEqual(command.goto, "research_supervisor")
        self.assertEqual(
            [candidate["id"] for candidate in command.update["selection_frame"]["candidates"]],
            ["C1", "C2"],
        )

    async def test_selection_frame_reports_invalid_output_after_retries(self):
        responses = AsyncMock(return_value=None)
        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek"}, clear=True), patch.object(
            configurable_model, "with_structured_output", return_value=RunnableLambda(responses),
        ):
            with self.assertRaisesRegex(ValueError, "研究模型未返回有效的候选方案与评估维度"):
                await build_selection_frame(
                    {"messages": [HumanMessage(content="比较 Cassandra 和 ScyllaDB")]},
                    {"configurable": {"max_structured_output_retries": 2}},
                )
        self.assertEqual(responses.await_count, 2)

    async def test_empty_selection_assessment_is_reported_as_invalid_model_output(self):
        with self.assertRaisesRegex(ValueError, "未返回有效的结构化候选评估结果"):
            _require_selection_assessment(None)


if __name__ == "__main__":
    unittest.main()
