import asyncio
import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import TypedDict
from unittest.mock import AsyncMock, patch

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from src.open_deep_research import deep_researcher as graph, utils
from src.open_deep_research.compression import compress_in_batches
from src.open_deep_research.configuration import Configuration
from src.open_deep_research.runtime import BudgetAwaitingApproval, BudgetExceeded, TaskBudget
from src.open_deep_research.state import Summary


class CountingModel(BaseChatModel):
    calls: int = 0
    fail: bool = False

    @property
    def _llm_type(self):
        return "counting-test-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.fail:
            raise ValueError("simulated provider failure")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="checked evidence"))])

    def with_structured_output(self, schema, **kwargs):
        async def summarize(messages, config):
            response = await self.ainvoke(messages, config)
            return Summary(summary=response.content, key_excerpts="excerpt")
        return RunnableLambda(summarize)


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    def decision_frame(self):
        return graph.normalize_frame(graph.TechnicalSelectionFrame(
            decision="数据库选型", scenario="在线服务", constraints=["兼容现有客户端"], assumptions=[],
            candidates=[{"name": "方案A", "summary": "数据库"}, {"name": "方案B", "summary": "另一数据库"}],
            criteria=[{"name": name, "weight": 5, "rationale": "在线服务需求"}
                      for name in ("兼容性", "成本", "性能", "维护")],
        ))

    async def test_real_parallel_subgraphs_emit_matching_start_and_completion_numbers(self):
        from src.open_deep_research.api import storage
        from src.open_deep_research.api.tracing import TaskTraceCallbackHandler

        class State(TypedDict):
            research_topic: str
            compressed_research: str
            compression_status: str

        async def researcher(state):
            return {"compressed_research": state["research_topic"], "compression_status": "complete"}

        builder = StateGraph(State)
        builder.add_node("researcher", researcher)
        builder.add_edge(START, "researcher")
        builder.add_edge("researcher", END)
        child = builder.compile(name="researcher_subgraph")
        calls = [{"name": "ConductResearch", "id": f"call-{i}", "args": {"research_topic": f"topic-{i}"}}
                 for i in (1, 2)]
        with tempfile.TemporaryDirectory() as directory, patch.object(storage, "DB_PATH", Path(directory) / "trace.sqlite3"):
            storage.initialize()
            task = storage.create_task("parallel trace", [])
            trace = TaskTraceCallbackHandler(task)
            with patch.object(graph, "researcher_subgraph", child):
                await graph.supervisor_tools({"supervisor_messages": [AIMessage("", tool_calls=calls)]}, {
                    "callbacks": [TaskBudget(40), trace], "configurable": {"max_concurrent_research_units": 2},
                })
            roots = [(event["message"], json.loads(event["detail"]))
                     for event in storage.get_task(task)["events"]
                     if json.loads(event["detail"])["node"] == "researcher_subgraph"]
        self.assertEqual(len(roots), 4)
        for number in (1, 2):
            matching = [title for title, detail in roots if detail["research_unit_number"] == number]
            self.assertEqual(len(matching), 2)
            self.assertTrue(any(title.startswith("开始：") for title in matching))
            self.assertTrue(any(title.startswith("完成：") for title in matching))
            self.assertTrue(all(f"［研究{number}］" in title for title in matching))

    async def test_dispatch_numbers_follow_task_order_and_continue_across_waves(self):
        budget = TaskBudget(40)
        calls = [
            {"name": "ConductResearch", "id": f"call-{index}", "args": {"research_topic": f"topic-{index}"}}
            for index in range(3)
        ]
        model = AsyncMock(return_value={"compressed_research": "findings", "compression_status": "complete"})
        config = {"callbacks": [budget], "configurable": {"max_concurrent_research_units": 2}}
        with patch.object(graph.researcher_subgraph, "ainvoke", model):
            for wave in (calls[:2], calls[2:]):
                await graph.supervisor_tools({"supervisor_messages": [AIMessage("", tool_calls=wave)]}, config)
        metadata = [call.args[1]["metadata"] for call in model.await_args_list]
        self.assertEqual([value["research_unit_number"] for value in metadata], [1, 2, 3])
        self.assertEqual([value["research_topic"] for value in metadata], ["topic-0", "topic-1", "topic-2"])
        self.assertEqual([unit["number"] for unit in budget.snapshot()["units"].values()], [1, 2, 3])

    async def test_graph_inherits_budget_and_reaches_report_after_research_exhaustion(self):
        class State(TypedDict):
            research_done: bool
            scored: bool
            final_report: str

        budget = TaskBudget(8)
        model = CountingModel()

        async def research(state, config):
            for _ in range(6):
                try:
                    await model.ainvoke([HumanMessage("research")])
                except BudgetExceeded:
                    break
            return {"research_done": True}

        async def assess(state):
            await model.ainvoke([HumanMessage("score")])
            return {"scored": True}

        async def report(state):
            await model.ainvoke([HumanMessage("report")])
            return {"final_report": "partial report"}

        builder = StateGraph(State)
        builder.add_node("researcher", research)
        builder.add_node("assess_selection", assess)
        builder.add_node("final_report_generation", report)
        builder.add_edge(START, "researcher")
        builder.add_edge("researcher", "assess_selection")
        builder.add_edge("assess_selection", "final_report_generation")
        builder.add_edge("final_report_generation", END)
        result = await builder.compile().ainvoke({}, {"callbacks": [budget]})
        self.assertEqual(result["final_report"], "partial report")
        self.assertEqual(budget.research_used, 4)
        self.assertEqual(budget.reserved_used, {"assess_selection": 1, "final_report_generation": 1})
        self.assertEqual(model.calls, 6)

    async def test_parallel_calls_cannot_consume_scoring_and_report_reservations(self):
        budget = TaskBudget(8)
        model = CountingModel()
        config = {"callbacks": [budget], "metadata": {"langgraph_node": "researcher"}}
        results = await asyncio.gather(*(
            model.ainvoke([HumanMessage("test")], config) for _ in range(6)
        ), return_exceptions=True)
        self.assertEqual(sum(isinstance(result, BudgetExceeded) for result in results), 2)
        self.assertEqual(model.calls, 4)
        for node in ("assess_selection", "final_report_generation"):
            config["metadata"] = {"langgraph_node": node}
            for _ in range(2):
                await model.ainvoke([HumanMessage("close")], config)
        self.assertEqual(model.calls, 8)
        self.assertEqual(budget.used, 8)
        with self.assertRaises(BudgetExceeded):
            await model.ainvoke([HumanMessage("overflow")], config)
        self.assertEqual(model.calls, 8)

    async def test_runnable_retries_are_counted_before_provider_requests(self):
        budget = TaskBudget(8)
        model = CountingModel(fail=True)
        retry = model.with_retry(stop_after_attempt=5, wait_exponential_jitter=False)
        with self.assertRaises(BudgetExceeded):
            await retry.ainvoke([HumanMessage("test")], {"callbacks": [budget]})
        self.assertEqual(model.calls, 4)
        self.assertEqual(budget.used, 4)

    async def test_compression_limit_counts_retries_and_is_per_unit(self):
        budget = TaskBudget(40, compression_limit=2)
        model = CountingModel()
        config = {"callbacks": [budget], "metadata": {"langgraph_node": "compress_research", "research_unit_id": "a"}}
        for _ in range(2):
            await model.ainvoke([HumanMessage("test")], config)
        with self.assertRaises(BudgetExceeded):
            await model.ainvoke([HumanMessage("test")], config)
        config["metadata"]["research_unit_id"] = "b"
        await model.ainvoke([HumanMessage("test")], config)
        self.assertEqual(budget.unit("a").compression_calls, 2)
        self.assertEqual(budget.unit("b").compression_calls, 1)

    async def test_provider_internal_retries_are_disabled_only_for_budgeted_calls(self):
        config = {"callbacks": [TaskBudget(40)]}
        settings = utils.get_model_runtime_config("openai:test", config, 3000)
        self.assertEqual(settings["max_retries"], 0)
        self.assertEqual(settings["max_tokens"], 3000)

    async def test_configurable_model_receives_sdk_retry_setting(self):
        from langchain_openai import ChatOpenAI
        observed = []

        async def fake_generate(instance, messages, **kwargs):
            observed.append((instance.max_retries, instance.max_tokens))
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])

        bound = graph.configurable_model.with_config({
            "model": "openai:test", "api_key": "test-placeholder", "max_retries": 0, "max_tokens": 3000,
        })
        with patch.object(ChatOpenAI, "_agenerate", fake_generate):
            await bound.ainvoke([HumanMessage("test")], {"callbacks": [TaskBudget(40)]})
        self.assertEqual(observed, [(0, 3000)])

    async def test_search_query_cap_and_parallel_summary_page_limit(self):
        budget = TaskBudget(40)
        model = CountingModel()
        config = {"callbacks": [budget], "metadata": {"research_unit_id": "a", "langgraph_node": "researcher_tools"}}
        results = [{"query": "test", "results": [
            {"url": f"https://example.test/{i}", "title": str(i), "content": "search excerpt", "raw_content": "page body"}
            for i in range(10)
        ]}]
        search = AsyncMock(return_value=results)
        with patch.object(utils, "tavily_search_async", search), patch.object(utils, "init_chat_model", return_value=model):
            await asyncio.gather(*(
                utils.tavily_search.ainvoke({"queries": ["a", "b", "c", "d"]}, config) for _ in range(2)
            ))
        self.assertTrue(all(len(call.args[0]) <= 2 for call in search.await_args_list))
        self.assertEqual(model.calls, 6)
        self.assertEqual(len(budget.unit("a").pages), 6)

    async def test_summary_cache_reuses_url_across_searches(self):
        budget = TaskBudget(40)
        model = CountingModel()
        config = {"callbacks": [budget], "metadata": {"research_unit_id": "a"}}
        results = [{"query": "test", "results": [
            {"url": "https://example.test/one", "title": "one", "content": "excerpt", "raw_content": "body"},
        ]}]
        with patch.object(utils, "tavily_search_async", AsyncMock(return_value=results)), patch.object(utils, "init_chat_model", return_value=model):
            first = await utils.tavily_search.ainvoke({"queries": ["a"]}, config)
            second = await utils.tavily_search.ainvoke({"queries": ["b"]}, config)
        self.assertEqual(first, second)
        self.assertEqual(model.calls, 1)

    async def test_compression_preflight_rejects_insufficient_calls_without_model_requests(self):
        messages = [HumanMessage(f"Evidence [D{i}] " + "content " * 120) for i in range(1, 9)]
        original = copy.deepcopy(messages)
        async def summarize(request, **kwargs):
            import re
            refs = sorted(set(re.findall(r"\[D\d+\]", "\n".join(str(m.content) for m in request[2:-1]))))
            return AIMessage(content="Evidence " + " ".join(refs))
        model = type("Model", (), {"ainvoke": AsyncMock(side_effect=summarize)})()
        result = await compress_in_batches(
            model, messages, topic="task", system_prompt="evidence", input_token_budget=2500,
            context_tokens=16000, output_tokens=1000, retries=3,
            is_context_error=lambda error: False, max_calls=3,
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.calls, 0)
        self.assertTrue(any("预算预检失败" in warning for warning in result.warnings))
        model.ainvoke.assert_not_awaited()
        self.assertEqual(len(result.source_registry), 8)
        self.assertLess(result.completed_batches, result.total_batches)
        self.assertEqual(messages, original)

    async def test_parallel_reservations_cannot_overbook_shared_task_budget(self):
        budget = TaskBudget(8)
        results = await asyncio.gather(*(
            asyncio.to_thread(budget.reserve_compression, name, 3) for name in ("a", "b")
        ), return_exceptions=True)
        self.assertEqual(sum(isinstance(result, BudgetExceeded) for result in results), 1)
        self.assertEqual(sum(unit.compression_reserved for unit in budget.units.values()), 3)
        self.assertEqual(budget.used, 0)

    async def test_approval_preserves_evidence_and_resumes_without_restarting_research(self):
        waiting = asyncio.Event()
        budget = TaskBudget(8, compression_limit=1, allow_budget_approval=True,
                            emit=lambda snapshot: waiting.set() if snapshot["approval"] else None)
        model = CountingModel()
        for _ in range(3):
            await model.ainvoke([HumanMessage("research")], {"callbacks": [budget]})
        messages = [HumanMessage("evidence " + "content " * 300) for _ in range(2)]
        original = copy.deepcopy(messages)
        task = asyncio.create_task(compress_in_batches(
            model, messages, topic="task", system_prompt="evidence", input_token_budget=4000,
            context_tokens=16000, output_tokens=1000, retries=2, max_calls=1,
            is_context_error=lambda error: False,
            config={"callbacks": [budget], "metadata": {"research_unit_id": "a", "budget_phase": "compress_research"}},
        ))
        try:
            await asyncio.wait_for(waiting.wait(), 2)
            approval = budget.snapshot()["approval"]
            self.assertFalse(task.done())
            self.assertEqual(model.calls, 3)
            self.assertEqual(approval["suggested_task_limit"], 9)
            self.assertEqual(approval["requests"][0]["suggested_limit"], 2)
            with self.assertRaises(BudgetExceeded):
                await model.ainvoke([HumanMessage("new research")], {"callbacks": [budget]})
            self.assertEqual(model.calls, 3)
            with self.assertRaises(ValueError):
                budget.approve_compression("stale-request")
            budget.approve_compression(approval["id"])
            with self.assertRaises(ValueError):
                budget.approve_compression(approval["id"])
            result = await asyncio.wait_for(task, 2)
            self.assertEqual(result.status, "complete")
            self.assertEqual(result.completed_batches, 2)
            self.assertEqual(model.calls, 5)
            self.assertEqual(budget.limit, 9)
            self.assertEqual(budget.unit("a").compression_limit, 2)
            self.assertEqual(messages, original)
            self.assertIsNone(budget.snapshot()["approval"])
        finally:
            if not task.done():
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

    async def test_parallel_approvals_reserve_all_requested_capacity_atomically(self):
        budget = TaskBudget(8, compression_limit=2, allow_budget_approval=True)
        first = asyncio.create_task(budget.plan_compression("a", 3, call_limit=2))
        await asyncio.sleep(0)
        old_id = budget.snapshot()["approval"]["id"]
        second = asyncio.create_task(budget.plan_compression("b", 3, call_limit=2))
        await asyncio.sleep(0)
        gate = asyncio.create_task(budget.wait_until_resumed())
        await asyncio.sleep(0)
        try:
            self.assertFalse(gate.done())
            approval = budget.snapshot()["approval"]
            self.assertEqual(len(approval["requests"]), 2)
            self.assertEqual(approval["suggested_task_limit"], 10)
            with self.assertRaises(ValueError):
                budget.approve_compression(old_id)
            budget.approve_compression(approval["id"])
            await asyncio.wait_for(asyncio.gather(first, second, gate), 2)
            self.assertEqual(sum(unit.compression_reserved for unit in budget.units.values()), 6)
            self.assertFalse(budget.research_available)
            self.assertEqual(budget.used, 0)
        finally:
            for task in (first, second, gate):
                task.cancel()
            await asyncio.gather(first, second, gate, return_exceptions=True)

    async def test_failed_fifth_and_tenth_batches_pause_then_only_repair_those_batches(self):
        waiting = asyncio.Event()
        budget = TaskBudget(40, compression_limit=10, allow_budget_approval=True,
                            emit=lambda snapshot: waiting.set() if snapshot["approval"] else None)
        model = CountingModel()
        for _ in range(26):
            await model.ainvoke([HumanMessage("research")], {"callbacks": [budget]})
        await model.ainvoke([HumanMessage("score")], {"callbacks": [budget], "metadata": {"langgraph_node": "assess_selection"}})
        seen, repair_prompts = [], []

        def respond(instance, messages, stop=None, run_manager=None, **kwargs):
            instance.calls += 1
            text = "\n".join(str(message.content) for message in messages[2:-1])
            index = int(re.search(r"BATCH_(\d+)", text).group(1))
            seen.append(index)
            if index in (5, 10) and seen.count(index) == 1:
                return ChatResult(generations=[ChatGeneration(message=AIMessage("wrong source [D99]"))])
            if index in (5, 10):
                repair_prompts.append(messages[-1].content)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(f"BATCH_{index} https://example.test/{index}"))])

        messages = [HumanMessage(f"BATCH_{index} https://example.test/{index} " + "content " * 300)
                    for index in range(1, 11)]
        original = copy.deepcopy(messages)
        with patch.object(CountingModel, "_generate", respond):
            task = asyncio.create_task(compress_in_batches(
                model, messages, topic="task", system_prompt="evidence", input_token_budget=4000,
                context_tokens=16000, output_tokens=1000, retries=3, max_calls=10,
                is_context_error=lambda error: False,
                config={"callbacks": [budget], "metadata": {"research_unit_id": "a", "budget_phase": "compress_research"}},
            ))
            try:
                await asyncio.wait_for(waiting.wait(), 3)
                snapshot = budget.snapshot()
                approval = snapshot["approval"]
                self.assertEqual(seen, list(range(1, 11)))
                self.assertEqual(snapshot["used"], 37)
                self.assertEqual(snapshot["units"]["a"]["compression_completed_batches"], 8)
                self.assertEqual(snapshot["units"]["a"]["compression_batches"], 10)
                self.assertEqual(approval["suggested_task_limit"], 42)
                request = approval["requests"][0]
                self.assertEqual(request["purpose"], "repair")
                self.assertEqual([item["batch"] for item in request["repairs"]], [5, 10])
                self.assertTrue(all("[D99]" in item["error"] for item in request["repairs"]))
                self.assertEqual(request["suggested_limit"], 12)
                self.assertFalse(task.done())
                budget.approve_compression(approval["id"])
                result = await asyncio.wait_for(task, 3)
                self.assertEqual(seen, [*range(1, 11), 5, 10])
                self.assertEqual(result.status, "complete")
                self.assertEqual(result.calls, 12)
                self.assertEqual(result.completed_batches, 10)
                self.assertFalse(result.warnings)
                self.assertEqual(result.summary.splitlines()[::2], [f"BATCH_{index} https://example.test/{index}" for index in range(1, 11)])
                self.assertTrue(all("[D99]" in prompt and "Fix the previous validation error" in prompt for prompt in repair_prompts))
                self.assertEqual(budget.unit("a").compression_completed_batches, 10)
                self.assertEqual(budget.unit("a").compression_repairs, [])
                self.assertFalse(budget.research_available)
                self.assertEqual(messages, original)
            finally:
                if not task.done():
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task

    async def test_persistent_repair_errors_stop_at_two_attempts_without_repeated_approval(self):
        waiting = asyncio.Event()
        approvals = []

        def emit(snapshot):
            if snapshot["approval"]:
                approvals.append(snapshot["approval"]["id"])
                waiting.set()

        budget = TaskBudget(8, compression_limit=2, allow_budget_approval=True, emit=emit)
        model = CountingModel()

        def invalid(instance, messages, stop=None, run_manager=None, **kwargs):
            instance.calls += 1
            return ChatResult(generations=[ChatGeneration(message=AIMessage("wrong source [D99]"))])

        with patch.object(CountingModel, "_generate", invalid):
            task = asyncio.create_task(compress_in_batches(
                model, [HumanMessage(f"evidence [D{i}] " + "content " * 300) for i in (1, 2)],
                topic="task", system_prompt="evidence", input_token_budget=4000, context_tokens=16000,
                output_tokens=1000, retries=99, max_calls=2, is_context_error=lambda error: False,
                config={"callbacks": [budget], "metadata": {"research_unit_id": "a", "budget_phase": "compress_research"}},
            ))
            try:
                await asyncio.wait_for(waiting.wait(), 2)
                budget.approve_compression(budget.snapshot()["approval"]["id"])
                result = await asyncio.wait_for(task, 2)
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.calls, 4)
                self.assertEqual(model.calls, 4)
                self.assertEqual(len(set(approvals)), 1)
                self.assertIsNone(budget.snapshot()["approval"])
                self.assertTrue(all("2/2" in warning for warning in result.warnings))
            finally:
                if not task.done():
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task

    async def test_repair_plan_with_available_capacity_keeps_original_progress(self):
        budget = TaskBudget(12, compression_limit=3)
        model = CountingModel()
        budget.reserve_compression("a", 2)
        config = {"callbacks": [budget], "metadata": {
            "research_unit_id": "a", "budget_phase": "compress_research", "compression_use_reservation": True,
        }}
        await model.ainvoke([HumanMessage("successful batch")], config)
        budget.complete_compression_batch("a", 1)
        await model.ainvoke([HumanMessage("invalid batch")], config)
        await budget.plan_compression("a", 1, call_limit=1, repairs=[{"batch": 2, "error": "wrong reference"}])
        self.assertEqual(budget.unit("a").compression_batches, 2)
        self.assertEqual(budget.unit("a").compression_completed_batches, 1)
        self.assertIsNone(budget.snapshot()["approval"])
        await model.ainvoke([HumanMessage("repaired batch")], config)
        budget.complete_compression_batch("a", 2)
        budget.release_compression("a")
        self.assertEqual(budget.unit("a").compression_completed_batches, 2)
        self.assertEqual(budget.unit("a").compression_repairs, [])

    async def test_finish_pending_repair_keeps_successful_summaries_and_reserved_closing_calls(self):
        waiting = asyncio.Event()
        budget = TaskBudget(12, compression_limit=3, allow_budget_approval=True,
                            emit=lambda snapshot: waiting.set() if snapshot["approval"] else None)
        model = CountingModel()
        seen = []

        def respond(instance, messages, stop=None, run_manager=None, **kwargs):
            instance.calls += 1
            text = "\n".join(str(message.content) for message in messages[2:-1])
            index = int(re.search(r"BATCH_(\d+)", text).group(1))
            seen.append(index)
            content = "invalid [D99]" if index == 2 else f"BATCH_{index} https://example.test/{index}"
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content))])

        with patch.object(CountingModel, "_generate", respond):
            task = asyncio.create_task(compress_in_batches(
                model, [HumanMessage(f"BATCH_{i} https://example.test/{i} " + "content " * 300) for i in (1, 2, 3)],
                topic="task", system_prompt="evidence", input_token_budget=4000, context_tokens=16000,
                output_tokens=1000, retries=2, max_calls=3, is_context_error=lambda error: False,
                config={"callbacks": [budget], "metadata": {"research_unit_id": "a", "budget_phase": "compress_research"}},
            ))
            try:
                await asyncio.wait_for(waiting.wait(), 2)
                approval = budget.snapshot()["approval"]
                budget.finish_with_current_evidence(approval["id"])
                result = await asyncio.wait_for(task, 2)
                self.assertEqual(seen, [1, 2, 3])
                self.assertEqual(result.status, "partial")
                self.assertEqual(result.completed_batches, 2)
                self.assertIn("BATCH_1", result.summary)
                self.assertIn("BATCH_3", result.summary)
                self.assertEqual(budget.limit, 12)
                self.assertEqual(budget.unit("a").compression_limit, 3)
                self.assertIsNone(budget.snapshot()["approval"])
                with self.assertRaises(ValueError):
                    budget.approve_compression(approval["id"])
            finally:
                if not task.done():
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
        for node in ("assess_selection", "final_report_generation"):
            await model.ainvoke([HumanMessage("closing")], {"callbacks": [budget], "metadata": {"langgraph_node": node}})
        self.assertEqual(model.calls, 5)
        self.assertFalse(budget.research_available)

    async def test_parallel_initial_and_repair_approvals_preserve_separate_progress(self):
        budget = TaskBudget(8, compression_limit=2, allow_budget_approval=True)
        budget.reserve_compression("a", 2)
        model = CountingModel()
        config = {"callbacks": [budget], "metadata": {
            "research_unit_id": "a", "budget_phase": "compress_research", "compression_use_reservation": True,
        }}
        for _ in range(2):
            await model.ainvoke([HumanMessage("batch")], config)
        budget.complete_compression_batch("a", 1)
        repair = asyncio.create_task(budget.plan_compression("a", 1, call_limit=0, repairs=[{"batch": 2, "error": "invalid source"}]))
        initial = asyncio.create_task(budget.plan_compression("b", 3, call_limit=2))
        await asyncio.sleep(0)
        try:
            approval = budget.snapshot()["approval"]
            self.assertEqual([item["purpose"] for item in approval["requests"]], ["repair", "initial"])
            self.assertEqual(approval["suggested_task_limit"], 10)
            budget.approve_compression(approval["id"])
            await asyncio.wait_for(asyncio.gather(repair, initial), 2)
            self.assertEqual(budget.unit("a").compression_completed_batches, 1)
            self.assertEqual(budget.unit("a").compression_batches, 2)
            self.assertEqual(budget.unit("b").compression_completed_batches, 0)
            self.assertEqual(budget.unit("b").compression_batches, 3)
            self.assertEqual(sum(unit.compression_reserved for unit in budget.units.values()), 4)
        finally:
            repair.cancel()
            initial.cancel()
            await asyncio.gather(repair, initial, return_exceptions=True)
            budget.release_compression("a")
            budget.release_compression("b")

    async def test_cancelling_pending_approval_removes_waiting_state(self):
        budget = TaskBudget(8, compression_limit=1, allow_budget_approval=True)
        task = asyncio.create_task(budget.plan_compression("a", 2, call_limit=1))
        await asyncio.sleep(0)
        self.assertIsNotNone(budget.snapshot()["approval"])
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIsNone(budget.snapshot()["approval"])
        self.assertEqual(budget.unit("a").compression_reserved, 0)

    async def test_compression_admission_race_returns_to_waiting_without_spending_a_call(self):
        from langchain_core.callbacks import AsyncCallbackHandler

        rejected = asyncio.Event()
        plans = []

        class AdmissionBudget(TaskBudget):
            def on_chat_model_start(self, *args, **kwargs):
                try:
                    return super().on_chat_model_start(*args, **kwargs)
                except BudgetAwaitingApproval:
                    rejected.set()
                    raise

        budget = AdmissionBudget(8, compression_limit=1, allow_budget_approval=True)
        budget.unit("a").compression_limit = 2

        class PauseBeforeAdmission(AsyncCallbackHandler):
            run_inline = True

            async def on_chat_model_start(self, *args, **kwargs):
                if not plans:
                    plans.append(asyncio.create_task(budget.plan_compression("b", 2, call_limit=1)))
                    await asyncio.sleep(0)

        model = CountingModel()
        task = asyncio.create_task(compress_in_batches(
            model, [HumanMessage("evidence " + "content " * 300) for _ in range(2)],
            topic="task", system_prompt="evidence", input_token_budget=4000, context_tokens=16000,
            output_tokens=1000, retries=2, max_calls=2, is_context_error=lambda error: False,
            config={"callbacks": [PauseBeforeAdmission(), budget],
                    "metadata": {"research_unit_id": "a", "budget_phase": "compress_research"}},
        ))
        try:
            await asyncio.wait_for(rejected.wait(), 2)
            self.assertFalse(task.done())
            self.assertEqual(model.calls, 0)
            self.assertEqual(budget.used, 0)
            budget.approve_compression(budget.snapshot()["approval"]["id"])
            result = await asyncio.wait_for(task, 2)
            await asyncio.wait_for(asyncio.gather(*plans), 2)
            self.assertEqual(result.status, "complete")
            self.assertEqual(result.calls, 2)
            self.assertEqual(model.calls, 2)
        finally:
            task.cancel()
            for plan in plans:
                plan.cancel()
            await asyncio.gather(task, *plans, return_exceptions=True)
            budget.release_compression("b")

    async def test_reserved_batch_calls_survive_other_research_and_retry_attempts(self):
        budget = TaskBudget(8)
        budget.reserve_compression("a", 2)
        budget.reserve_compression("b", 2)
        model = CountingModel()
        with self.assertRaises(BudgetExceeded):
            await model.ainvoke([HumanMessage("extra research")], {"callbacks": [budget]})
        with self.assertRaises(BudgetExceeded):
            await model.ainvoke([HumanMessage("retry")], {"callbacks": [budget], "metadata": {
                "budget_phase": "compress_research", "research_unit_id": "a", "compression_use_reservation": False,
            }})
        for name in ("a", "b"):
            for _ in range(2):
                await model.ainvoke([HumanMessage("batch")], {"callbacks": [budget], "metadata": {
                    "budget_phase": "compress_research", "research_unit_id": name, "compression_use_reservation": True,
                }})
        self.assertEqual(model.calls, 4)
        self.assertEqual(budget.used, 4)
        self.assertEqual(sum(unit.compression_reserved for unit in budget.units.values()), 0)

    async def test_shared_budget_shortage_is_reported_before_compression(self):
        budget = TaskBudget(8)
        model = CountingModel()
        for _ in range(3):
            await model.ainvoke([HumanMessage("research")], {"callbacks": [budget]})
        result = await compress_in_batches(
            model, [HumanMessage(f"evidence [D{i}] " + "content " * 300) for i in (1, 2)],
            topic="task", system_prompt="evidence", input_token_budget=4000, context_tokens=16000,
            output_tokens=1000, retries=2, is_context_error=lambda error: False,
            config={"callbacks": [budget], "metadata": {"research_unit_id": "a", "budget_phase": "compress_research"}},
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.calls, 0)
        self.assertEqual(model.calls, 3)
        self.assertTrue(budget.unit("a").compression_plan_error)
        self.assertEqual(budget.unit("a").compression_reserved, 0)

    async def test_cancelling_compression_releases_unused_reservations(self):
        entered, release = asyncio.Event(), asyncio.Event()
        budget = TaskBudget(40)
        model = CountingModel()

        async def wait_for_result(instance, messages, **kwargs):
            entered.set()
            await release.wait()

        with patch.object(CountingModel, "_agenerate", wait_for_result):
            task = asyncio.create_task(compress_in_batches(
                model, [HumanMessage(f"evidence [D{i}] " + "content " * 300) for i in (1, 2)],
                topic="task", system_prompt="evidence", input_token_budget=4000, context_tokens=16000,
                output_tokens=1000, retries=2, is_context_error=lambda error: False,
                config={"callbacks": [budget], "metadata": {"research_unit_id": "a", "budget_phase": "compress_research"}},
            ))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                self.assertEqual(budget.unit("a").compression_reserved, 1)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertEqual(budget.unit("a").compression_reserved, 0)

    async def test_supervisor_returns_valid_partial_findings_for_scoring(self):
        budget = TaskBudget(40)
        state = {"supervisor_messages": [AIMessage(content="", tool_calls=[
            {"name": "ConductResearch", "id": "unit1", "args": {"research_topic": "topic"}},
        ])], "research_iterations": 1}
        result = {"compressed_research": "Supported finding [D1]", "compression_status": "partial",
                  "compression_warnings": ["unprocessed batches"], "source_registry": [{"sources": ["[D1]"]}],
                  "raw_notes": ["original evidence"]}
        with patch.object(graph.researcher_subgraph, "ainvoke", AsyncMock(return_value=result)):
            result_command = await graph.supervisor_tools(state, {"callbacks": [budget]})
        self.assertFalse(budget.research_available)
        self.assertEqual(result_command.goto, END)
        self.assertEqual(result_command.update["notes"]["value"], ["Supported finding [D1]"])
        self.assertTrue(result_command.update["research_incomplete"])
        self.assertEqual(result_command.update["raw_notes"], ["original evidence"])
        self.assertEqual(result_command.update["research_provenance"][0]["status"], "partial")

    async def test_supervisor_waits_for_sibling_even_when_one_branch_errors(self):
        entered, release = asyncio.Event(), asyncio.Event()
        budget = TaskBudget(40)
        calls = [{"name": "ConductResearch", "id": f"unit-{i}", "args": {"research_topic": str(i)}} for i in (1, 2)]
        state = {"supervisor_messages": [AIMessage("", tool_calls=calls)], "research_iterations": 1}

        async def research(state, config):
            if state["research_topic"] == "1":
                raise RuntimeError("one research failed")
            entered.set()
            await release.wait()
            return {"compressed_research": "done", "compression_status": "complete"}

        with patch.object(graph.researcher_subgraph, "ainvoke", side_effect=research):
            task = asyncio.create_task(graph.supervisor_tools(state, {"callbacks": [budget], "configurable": {"max_concurrent_research_units": 2}}))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                self.assertFalse(task.done())
                self.assertTrue(budget.research_available)
            finally:
                release.set()
                result = await task
                self.assertEqual(result.goto, END)
                self.assertEqual(result.update["notes"]["value"], ["done"])
                self.assertTrue(result.update["research_incomplete"])

    async def test_partial_compression_runs_scoring_review_and_report(self):
        calls = [{"name": "ConductResearch", "id": "one", "args": {"research_topic": "topic"}}]
        url, invalid = "https://example.test/valid", "https://example.test/invalid"
        partial = {"compressed_research": f"supported finding {url}", "compression_status": "partial",
                   "compression_warnings": [f"invalid source {invalid}"],
                   "compression_progress": {"completed_batches": 9, "total_batches": 12}}
        from src.open_deep_research.selection import CandidateAssessment, CriterionAssessment

        frame = self.decision_frame()
        assessment = graph.SelectionAssessment(candidates=[CandidateAssessment(
            candidate_id="C1", constraint_status="pass", constraint_rationale="官方验证",
            constraint_evidence=[url], scores=[CriterionAssessment(
                criterion_id="K1", score=4, confidence="high", evidence=[url, invalid], rationale="支持客户端",
            )],
        )])
        observed = []

        async def evaluate(messages):
            observed.append("score")
            self.assertEqual(messages[0].content.count("https://example.test/earlier"), 1)
            return assessment

        async def report(messages):
            observed.append("report")
            return AIMessage("# 决策报告\n基于已有证据的建议。")

        async def plan(messages):
            observed.append("plan")
            return AIMessage("", tool_calls=calls)

        builder = StateGraph(graph.AgentState)
        builder.add_node("research_supervisor", graph.supervisor_subgraph)
        builder.add_node("assess_selection", graph.assess_selection)
        builder.add_node("evidence_gap_review", graph.evidence_gap_review)
        builder.add_node("final_report_generation", graph.final_report_generation)
        builder.add_edge(START, "research_supervisor")
        builder.add_edge("research_supervisor", "assess_selection")
        builder.add_edge("assess_selection", "evidence_gap_review")
        builder.add_conditional_edges("evidence_gap_review", graph.route_after_evidence_review, {"research": "research_supervisor", "report": "final_report_generation"})
        builder.add_edge("final_report_generation", END)
        with patch.object(graph.researcher_subgraph, "ainvoke", AsyncMock(return_value=partial)) as researcher, patch.object(
            graph.configurable_model, "with_structured_output", return_value=RunnableLambda(evaluate),
        ), patch.object(graph.configurable_model, "with_config", return_value=RunnableLambda(report)), patch.object(
            graph.configurable_model, "bind_tools", return_value=RunnableLambda(plan),
        ):
            result = await builder.compile().ainvoke({
                "supervisor_messages": [HumanMessage("研究主题")], "selection_frame": frame.model_dump(),
                "notes": ["earlier evidence https://example.test/earlier"],
            }, {"callbacks": [TaskBudget(40)]})
        self.assertEqual(observed, ["plan", "score", "report"])
        researcher.assert_awaited_once()
        self.assertFalse(result["needs_evidence_review"])
        self.assertTrue(result["research_incomplete"])
        self.assertEqual(result["selection_results"]["ranking"][0]["weighted_score"], 75.0)
        self.assertEqual(result["selection_assessment"]["candidates"][0]["scores"][0]["evidence"], [url])
        self.assertIn("9/12", result["final_report"])
        self.assertTrue(result["evidence_gaps"])

    async def test_report_budget_exhaustion_returns_saved_findings(self):
        model = type("Model", (), {"ainvoke": AsyncMock(side_effect=BudgetExceeded("used"))})()
        with patch.object(graph.configurable_model, "with_config", return_value=model):
            result = await graph.final_report_generation({"notes": ["finding [D1]"], "evidence_gaps": ["needs verification"]}, {})
        self.assertIn("finding [D1]", result["final_report"])
        self.assertIn("needs verification", result["final_report"])
        self.assertNotIn("Error generating", result["final_report"])

    async def test_no_valid_research_still_returns_scoring_review_and_a_report(self):
        frame = self.decision_frame()
        state = {"selection_frame": frame.model_dump(), "research_incomplete": True, "notes": [],
                 "research_provenance": [{"research_unit_number": 2, "status": "failed",
                                          "progress": {"completed_batches": 0, "total_batches": 12},
                                          "warnings": ["压缩未取得有效摘要"]}]}

        async def unavailable(messages):
            raise BudgetExceeded("no calls")

        with patch.object(graph.configurable_model, "with_structured_output", return_value=RunnableLambda(unavailable)):
            state.update(await graph.assess_selection(state, {"configurable": {"max_structured_output_retries": 1}}))
        state.update(await graph.evidence_gap_review(state, {}))
        model = type("Model", (), {"ainvoke": AsyncMock(side_effect=RuntimeError("provider unavailable"))})()
        with patch.object(graph.configurable_model, "with_config", return_value=model):
            report = (await graph.final_report_generation(state, {}))["final_report"]
        self.assertFalse(state["needs_evidence_review"])
        self.assertTrue(all(item["weighted_score"] is None for item in state["selection_results"]["ranking"]))
        for section in ("最终评分", "复核与敏感性分析", "证据缺口", "0/12", "不可判定"):
            self.assertIn(section, report)
        self.assertNotIn("Error generating", report)

    async def test_scoring_failure_preserves_prior_valid_assessment(self):
        frame = self.decision_frame()
        url = "https://example.test/earlier"
        prior = {"candidates": [{"candidate_id": "C1", "constraint_status": "pass", "constraint_rationale": "已验证",
                                  "constraint_evidence": [url], "scores": [{"criterion_id": "K1", "score": 4,
                                  "confidence": "high", "evidence": [url], "rationale": "已有验证"}]}]}
        state = {"selection_frame": frame.model_dump(), "selection_assessment": prior,
                 "notes": [f"previous evidence {url}"], "research_incomplete": True}

        async def unavailable(messages):
            raise BudgetExceeded("no calls")

        with patch.object(graph.configurable_model, "with_structured_output", return_value=RunnableLambda(unavailable)):
            scored = await graph.assess_selection(state, {"configurable": {"max_structured_output_retries": 1}})
        self.assertEqual(scored["selection_assessment"]["candidates"][0]["scores"][0]["evidence"], [url])
        self.assertEqual(scored["selection_results"]["ranking"][0]["weighted_score"], 75.0)
        self.assertTrue(scored["selection_results"]["evidence_gaps"])

    async def test_blank_or_truncated_report_uses_saved_scoring_report(self):
        for response in (AIMessage(""), AIMessage("unfinished", response_metadata={"finish_reason": "length"})):
            with self.subTest(response=response):
                model = type("Model", (), {"ainvoke": AsyncMock(return_value=response)})()
                with patch.object(graph.configurable_model, "with_config", return_value=model):
                    result = await graph.final_report_generation({"notes": ["verified https://example.test/source"]}, {})
                self.assertIn("最终评分", result["final_report"])
                self.assertIn("https://example.test/source", result["final_report"])


if __name__ == "__main__":
    unittest.main()
