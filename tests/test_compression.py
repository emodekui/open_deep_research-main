import copy
import asyncio
import re
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.open_deep_research import deep_researcher as graph
from src.open_deep_research.citations import extract_references
from src.open_deep_research.compression import (
    CompressionError,
    _token_upper_estimate,
    compress_in_batches,
)


class ContextLimitError(RuntimeError):
    pass


def evidence_summary(messages, **kwargs):
    text = "\n".join(str(message.content) for message in messages)
    evidence = set(re.findall(r"FACT_[A-Z]+|\[D\d+\]|https://example\.test/[a-z0-9-]+", text))
    return AIMessage(content="Evidence: " + " ".join(sorted(evidence)))


def tool_round(call_id, content):
    return [
        AIMessage(content="", tool_calls=[{
            "name": "tavily_search", "args": {"queries": ["database constraints"]}, "id": call_id,
        }]),
        ToolMessage(content=content, tool_call_id=call_id),
    ]


class CompressionTests(unittest.IsolatedAsyncioTestCase):
    async def compress(self, model, messages, **overrides):
        options = {
            "topic": "Compare candidates A and B under the deployment constraints.",
            "system_prompt": "Preserve findings and citations.",
            "input_token_budget": 4000,
            "context_tokens": 16000,
            "output_tokens": 1000,
            "retries": 2,
            "is_context_error": lambda error: isinstance(error, ContextLimitError),
        }
        options.update(overrides)
        return await compress_in_batches(model, messages, **options)

    def assert_complete_tool_rounds(self, request):
        pending = set()
        for message in request:
            if isinstance(message, ToolMessage):
                self.assertIn(message.tool_call_id, pending)
                pending.remove(message.tool_call_id)
            else:
                self.assertFalse(pending)
                if isinstance(message, AIMessage):
                    pending = {call["id"] for call in message.tool_calls}
        self.assertFalse(pending)

    def test_reference_boundaries_keep_chinese_notes_out_of_urls(self):
        url = "https://cloud.tencent.com/document/product/409/49577"
        for text in (
            f"**可用证据（{url}）：**",
            f"来源 {url}）；来源记录（tool_call_id: call-1）",
            f"{url}（更新 2026-10-26）。",
            f"`{url}`，计费文档。",
            f"“{url}”与附件 [D1]。",
            f"[官方文档]({url})。",
        ):
            with self.subTest(text=text):
                expected = {url, "[D1]"} if "[D1]" in text else {url}
                self.assertEqual(extract_references(text), expected)

    def test_reference_extraction_preserves_unicode_paths_queries_and_fragments(self):
        url = "https://example.test/文档/%E8%B4%B9?region=cn&sku=16#价格"
        self.assertEqual(extract_references(f"来源：{url}（计费条件）。"), {url})

    def test_references_preserve_urls_inside_markdown_and_serialized_lines(self):
        url = "https://example.test/research/"
        for text in (f"**原文：{url}**", f"**URL: {url}:**", f"__URL: {url}__", rf"URL: {url}\nPublished:"):
            with self.subTest(text=text):
                self.assertEqual(extract_references(text), {url})
        self.assertEqual(extract_references(f"URL: {url}**"), {url + "**"})

    async def test_tencent_citations_with_chinese_punctuation_pass_without_retries(self):
        cases = (
            ("https://cloud.tencent.com/document/product/409/49577", "）：** 免费额度为容量的 100%。"),
            ("https://cloud.tencent.com/product/postgres", "）；来源记录（tool_call_id: call-1）。"),
            ("https://cloud.tencent.com/document/product/876/127357", "（更新 2026-10-26）。"),
        )
        for url, suffix in cases:
            with self.subTest(url=url):
                model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content=f"计费说明（{url}{suffix}")))
                messages = tool_round("source", f"URL: {url}（官方文档）\n" + "Evidence. " * 80)
                result = await self.compress(model, messages)
                self.assertEqual(result.status, "complete")
                self.assertEqual(result.calls, 1)
                self.assertEqual(result.source_registry[0]["sources"], [url])
                model.ainvoke.assert_awaited_once()

    async def test_punctuation_handling_does_not_validate_different_urls(self):
        url = "https://example.test/source?region=cn&sku=16#price"
        for unsupported in (
            url.replace("sku=16", "sku=32"),
            url.replace("/source?", "/source-other?"),
            url.replace("example.test", "another.test"),
            "[D99]",
        ):
            with self.subTest(unsupported=unsupported):
                model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content=f"错误来源：{unsupported}（引用）。")))
                result = await self.compress(model, tool_round("source", f"URL: {url}\nEvidence. " * 20), retries=1)
                self.assertEqual(result.status, "failed")
                self.assertTrue(any("原始证据记录中不存在" in warning for warning in result.warnings))

    async def test_small_research_keeps_real_tool_pairs_and_does_not_mutate_input(self):
        messages = [HumanMessage(content="Original task"), *tool_round("call-1", "FACT_EARLY [D1] https://example.test/a")]
        before = copy.deepcopy(messages)
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=evidence_summary))

        result = await self.compress(model, messages)

        model.ainvoke.assert_awaited_once()
        request = model.ainvoke.await_args.args[0]
        self.assert_complete_tool_rounds(request)
        self.assertTrue(any(isinstance(message, ToolMessage) for message in request))
        self.assertIn("[D1]", result.summary)
        self.assertIn("https://example.test/a", result.summary)
        self.assertEqual(messages, before)
        self.assertIn("Compress the supplied research evidence", request[-1].content)

    async def test_large_research_preserves_early_and_latest_evidence_and_unicode(self):
        messages = [HumanMessage(content="Research brief")]
        messages += tool_round("first", "FACT_EARLY [D1] https://example.test/old\n" + "中文性能证据。" * 180)
        messages += tool_round("last", "中文兼容证据。" * 180 + "\nFACT_LATEST [D2] https://example.test/new")
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=evidence_summary))

        result = await self.compress(model, messages, input_token_budget=2400, max_calls=12)

        self.assertGreater(model.ainvoke.await_count, 2)
        for expected in ("FACT_EARLY", "FACT_LATEST", "[D1]", "[D2]", "https://example.test/old", "https://example.test/new"):
            self.assertIn(expected, result.summary)
        for call in model.ainvoke.await_args_list:
            request = call.args[0]
            self.assertLessEqual(_token_upper_estimate(request), 2400)
            self.assert_complete_tool_rounds(request)
            self.assertIn("Compare candidates A and B", request[1].content)
            self.assertIn("Compress the supplied research evidence", request[-1].content)
        transcripts = "\n".join(str(message.content) for call in model.ainvoke.await_args_list for message in call.args[0])
        self.assertIn('"id": "first"', transcripts)
        self.assertIn('"tool_call_id": "last"', transcripts)

    async def test_multiple_tool_calls_are_kept_with_all_responses(self):
        messages = [AIMessage(content="", tool_calls=[
            {"name": "search", "args": {}, "id": "a"},
            {"name": "search", "args": {}, "id": "b"},
        ]), ToolMessage(content="FACT_A [D1]", tool_call_id="a"), ToolMessage(content="FACT_B [D2]", tool_call_id="b")]
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=evidence_summary))

        result = await self.compress(model, messages)

        self.assert_complete_tool_rounds(model.ainvoke.await_args.args[0])
        self.assertIn("FACT_A", result.summary)
        self.assertIn("FACT_B", result.summary)

    async def test_context_error_stops_and_retains_registry_without_unbounded_splitting(self):
        messages = tool_round("retry-call", "FACT_EARLY [D1]\n" + "Evidence. " * 100 + "\nFACT_LATEST https://example.test/end")
        calls = 0

        def respond(request):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ContextLimitError("provider rejected the estimated context")
            return evidence_summary(request)

        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=respond))
        result = await self.compress(model, messages)

        self.assertEqual(calls, 1)
        self.assertEqual(result.status, "failed")
        self.assertIn("https://example.test/end", result.source_registry[0]["sources"])
        for call in model.ainvoke.await_args_list:
            self.assert_complete_tool_rounds(call.args[0])
            self.assertIn("Compress the supplied research evidence", call.args[0][-1].content)

    async def test_unused_sources_are_kept_in_registry_and_invented_reference_is_rejected(self):
        messages = tool_round("ref", "FACT_A [D1] https://example.test/source")
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
            AIMessage(content="FACT_A [D1]"),
            AIMessage(content="FACT_A [D1] https://example.test/source"),
        ]))
        result = await self.compress(model, messages)
        self.assertIn("https://example.test/source", result.source_registry[0]["sources"])
        self.assertEqual(model.ainvoke.await_count, 1)

        model.ainvoke = AsyncMock(return_value=AIMessage(content=result.summary + " [D99]"))
        rejected = await self.compress(model, messages)
        self.assertEqual(rejected.status, "failed")
        self.assertEqual(model.ainvoke.await_count, 2)

    async def test_persistent_context_errors_are_bounded(self):
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=ContextLimitError("too long")))
        result = await self.compress(model, tool_round("bounded", "evidence " * 100))
        self.assertEqual(result.status, "failed")
        self.assertLessEqual(model.ainvoke.await_count, 6)

    async def test_fixed_context_and_output_reservation_are_checked_before_calling_model(self):
        model = SimpleNamespace(ainvoke=AsyncMock())
        result = await self.compress(model, [HumanMessage(content="evidence [D1]")], context_tokens=2048, output_tokens=1800)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.source_registry[0]["sources"], ["[D1]"])
        result = await self.compress(model, [HumanMessage(content="evidence")], topic="长主题" * 3000)
        self.assertEqual(result.status, "failed")
        model.ainvoke.assert_not_awaited()

    async def test_orphaned_tool_result_is_not_sent_to_model(self):
        model = SimpleNamespace(ainvoke=AsyncMock())
        with self.assertRaises(CompressionError):
            await self.compress(model, [ToolMessage(content="orphan", tool_call_id="missing")])
        with self.assertRaises(CompressionError):
            await self.compress(model, tool_round("unanswered", "result")[:1])
        model.ainvoke.assert_not_awaited()

    async def test_native_search_metadata_is_available_to_the_compressor(self):
        messages = [AIMessage(content="Search complete", additional_kwargs={"tool_outputs": [{
            "type": "web_search_call", "url": "https://example.test/native", "finding": "FACT_NATIVE",
        }]})]
        before = copy.deepcopy(messages)
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=evidence_summary))

        result = await self.compress(model, messages)

        self.assertIn("https://example.test/native", result.summary)
        self.assertIn("FACT_NATIVE", result.summary)
        self.assertEqual(messages, before)

    async def test_structured_content_keeps_source_annotations_and_accepts_text_blocks(self):
        messages = [AIMessage(content=[{
            "type": "text", "text": "FACT_BLOCK [D1]", "annotations": [{"url": "https://example.test/block"}],
        }])]
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content=[{
            "type": "text", "text": "FACT_BLOCK [D1]\nhttps://example.test/block",
        }])))
        result = await self.compress(model, messages)
        self.assertIn("https://example.test/block", result.summary)
        self.assertIn("[D1]", result.summary)
        evidence = model.ainvoke.await_args.args[0][2].content
        self.assertIsInstance(evidence, str)
        self.assertIn("https://example.test/block", evidence)

    async def test_fragmented_mcp_text_keeps_original_source_for_compression(self):
        url = "https://example.test/research/"
        messages = tool_round("exa", [{
            "type": "text", "id": "result",
            "text": f"Title: Engineering report\nURL: {url}\nPublished: 2022\n" + "Measured evidence. " * 300,
        }])

        def summarize(request):
            evidence = "\n".join(str(message.content) for message in request[2:-1])
            return AIMessage(content=f"**URL: {url}:** Measured evidence." if url in evidence else "Research query.")

        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=summarize))

        result = await self.compress(model, messages, input_token_budget=2400, max_calls=16)

        self.assertGreater(result.total_batches, 1)
        self.assertEqual(result.status, "complete")
        self.assertIn(url, extract_references(result.summary))
        tool_records = [record for record in result.source_registry[0]["source_records"] if record["tool_call_ids"]]
        self.assertEqual([record["sources"] for record in tool_records], [[url]])
        self.assertTrue(any(
            f"URL: {url}\nPublished:" in str(message.content)
            for call in model.ainvoke.await_args_list for message in call.args[0]
        ))

    async def test_summaries_that_do_not_shrink_stop_with_a_clear_error(self):
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content="Evidence. " * 1500)))
        result = await self.compress(model, [HumanMessage(content="Research. " * 100)])
        self.assertEqual(result.status, "failed")
        self.assertLessEqual(model.ainvoke.await_count, 6)
        self.assertGreater(model.ainvoke.await_count, 1)

    async def test_inflight_compression_is_awaited_before_returning(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def summarize(request):
            entered.set()
            await release.wait()
            return AIMessage(content="Evidence [D1]")

        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=summarize))
        task = asyncio.create_task(self.compress(model, [HumanMessage("Evidence [D1]")]))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            self.assertFalse(task.done())
        finally:
            release.set()
            result = await task
        self.assertEqual(result.status, "complete")

    async def test_failed_batch_does_not_skip_remaining_batches(self):
        messages = [HumanMessage(f"Evidence [D{i}] " + "content " * 300) for i in (1, 2, 3)]

        def summarize(request):
            text = "\n".join(str(message.content) for message in request[2:-1])
            if "[D1]" in text:
                return AIMessage(content="invented source [D99]")
            return evidence_summary(request)

        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=summarize))
        result = await self.compress(model, messages)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.completed_batches, 2)
        self.assertEqual(result.total_batches, 3)
        self.assertIn("[D2]", result.summary)
        self.assertIn("[D3]", result.summary)
        self.assertEqual(model.ainvoke.await_count, 4)

    async def test_last_call_is_used_for_evidence_instead_of_reserved_for_merging(self):
        messages = [HumanMessage(f"Evidence [D{i}] " + "content " * 300) for i in (1, 2)]
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=evidence_summary))
        result = await self.compress(model, messages, max_calls=2, retries=1)
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.completed_batches, result.total_batches)
        self.assertEqual(model.ainvoke.await_count, 2)
        self.assertIn("[D1]", result.summary)
        self.assertIn("[D2]", result.summary)

    async def test_longer_than_target_is_accepted_when_shorter_and_within_context(self):
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content="x" * 1800 + " [D1]")))
        result = await self.compress(model, [HumanMessage("evidence " * 750 + " [D1]")], input_token_budget=12000)
        self.assertEqual(result.status, "complete")
        self.assertGreater(len(result.summary), 1400)
        model.ainvoke.assert_awaited_once()

    async def test_one_source_can_be_cited_in_later_fragments_of_its_record(self):
        url = "https://example.test/record"
        messages = tool_round("source-call", f"URL: {url}\n" + "measurement evidence. " * 160)
        inherited = []

        def summarize(request):
            for message in request:
                text = str(message.content)
                if "Evidence fragment:\n" in text:
                    fragment = text.split("Evidence fragment:\n", 1)[1]
                    if url in text and url not in fragment:
                        inherited.append(True)
            return evidence_summary(request)

        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=summarize))
        result = await self.compress(model, messages, input_token_budget=2400, max_calls=12)
        self.assertEqual(result.status, "complete")
        self.assertTrue(inherited)
        self.assertIn(url, result.summary)

    async def test_source_from_another_original_web_record_is_still_rejected(self):
        first, second = "https://example.test/first", "https://example.test/second"
        text = (f"--- SOURCE 1: First ---\nURL: {first}\n" + "data-a " * 260 +
                f"\n--- SOURCE 2: Second ---\nURL: {second}\n" + "data-b " * 260)

        def summarize(request):
            text = "\n".join(str(message.content) for message in request[2:-1])
            if first in text and second not in text:
                return AIMessage(content=f"Unsupported attribution {second}")
            return evidence_summary(request)

        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=summarize))
        result = await self.compress(model, tool_round("two-sources", text), max_calls=12)
        self.assertEqual(result.status, "partial")
        self.assertTrue(any("原始证据记录中不存在" in warning for warning in result.warnings))
        records = result.source_registry[0]["source_records"]
        self.assertTrue(any(record["sources"] == [first] for record in records))
        self.assertTrue(any(record["sources"] == [second] for record in records))

    async def test_truncated_model_output_is_not_accepted_as_complete_evidence(self):
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(
            content="FACT_A [D1]", response_metadata={"finish_reason": "length"},
        )))
        result = await self.compress(model, [HumanMessage(content="FACT_A [D1]")])
        self.assertEqual(result.status, "failed")
        self.assertEqual(model.ainvoke.await_count, 2)

    async def test_successful_node_also_keeps_full_original_record(self):
        messages = [HumanMessage(content="Attachment [D1]"), *tool_round("success", "FACT_A https://example.test/a")]
        before = copy.deepcopy(messages)
        configuration = graph.Configuration()
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=evidence_summary))
        with patch.object(graph.Configuration, "from_runnable_config", return_value=configuration), patch.object(
            graph.configurable_model, "with_config", return_value=model
        ), patch.object(graph, "get_model_runtime_config", return_value={}):
            result = await graph.compress_research({"research_topic": "Decision", "researcher_messages": messages}, {})
        self.assertFalse(result["compressed_research"].startswith("Error"))
        self.assertIn("Attachment [D1]", result["raw_notes"][0])
        self.assertIn('"tool_call_id": "success"', result["raw_notes"][0])
        self.assertEqual(messages, before)

    async def test_node_preserves_original_notes_even_when_compression_fails(self):
        messages = [HumanMessage(content="Original attachments [D1]"), *tool_round("saved", "EARLY EVIDENCE\nhttps://example.test/saved")]
        state = {"research_topic": "Decision", "researcher_messages": messages}
        before = copy.deepcopy(state)
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=ContextLimitError("too long")))
        configuration = graph.Configuration(compression_model="mimo:compression", research_model="deepseek:research")
        with patch.object(graph.Configuration, "from_runnable_config", return_value=configuration), patch.object(
            graph.configurable_model, "with_config", return_value=model
        ), patch.object(graph, "get_model_runtime_config", return_value={}), patch.object(
            graph, "is_token_limit_exceeded", side_effect=lambda error, name: isinstance(error, ContextLimitError)
        ) as detector:
            result = await graph.compress_research(state, {})

        self.assertEqual(result["compression_status"], "failed")
        self.assertEqual(result["compressed_research"], "")
        self.assertIn("EARLY EVIDENCE", result["raw_notes"][0])
        self.assertIn("Original attachments [D1]", result["raw_notes"][0])
        self.assertIn('"tool_call_id": "saved"', result["raw_notes"][0])
        self.assertIn("https://example.test/saved", result["raw_notes"][0])
        self.assertEqual(state, before)
        self.assertTrue(detector.called)
        self.assertTrue(all(call.args[1] == "mimo:compression" for call in detector.call_args_list))


if __name__ == "__main__":
    unittest.main()
