"""Adapter from the local research-task API to the project's technical-selection graph."""

from __future__ import annotations

import os
import re
import logging
import traceback
import json
from typing import Any

from langchain_core.messages import HumanMessage

from src.open_deep_research.api import retrieval, storage
from src.open_deep_research.api.tracing import TaskTraceCallbackHandler, sanitize_trace_text
from src.open_deep_research.configuration import Configuration
from src.open_deep_research.runtime import TaskBudget
from src.open_deep_research.deep_researcher import deep_researcher
from src.open_deep_research.model_providers import (
    get_missing_provider_environment,
    get_model_provider_spec,
    normalize_model_provider,
)


_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_DOCUMENT_CITATION = re.compile(r"\[(D\d+)\]")
logger = logging.getLogger("open_deep_research.trace")
_active_budgets: dict[str, TaskBudget] = {}
ATTACHMENT_INDEX_STAGE = "等待附件向量索引就绪"


def budget_is_active(task_id: str) -> bool:
    return task_id in _active_budgets


def approve_task_budget(task_id: str, approval_id: str) -> dict:
    budget = _active_budgets.get(task_id)
    if budget is None:
        raise ValueError("本任务的执行现场已不在当前服务进程中，无法直接续跑；原始过程日志仍保留。")
    return budget.approve_compression(approval_id)


def finish_task_research(task_id: str, approval_id: str) -> dict:
    budget = _active_budgets.get(task_id)
    if budget is None:
        raise ValueError("本任务的执行现场已不在当前服务进程中，无法直接续跑；原始过程日志仍保留。")
    return budget.finish_with_current_evidence(approval_id)


def _record_task_event(task_id: str, event_type: str, message: str, detail: str | None = None) -> None:
    safe_message = sanitize_trace_text(message)
    safe_detail = sanitize_trace_text(detail) if detail else None
    storage.add_task_event(task_id, event_type, safe_message, safe_detail)
    logger.info("task=%s event=%s message=%s", task_id, event_type, safe_message)


def _exception_diagnostics(error: BaseException) -> str:
    summary = f"{type(error).__name__}: {error}"
    cause = error.__cause__ or error.__context__
    if cause:
        summary += f"\n原因：{type(cause).__name__}: {cause}"
    frames = traceback.extract_tb(error.__traceback__)
    stack = " <- ".join(
        f"{os.path.basename(frame.filename)}:{frame.lineno} in {frame.name}"
        for frame in frames
    )
    diagnostics = sanitize_trace_text(summary)
    if stack:
        diagnostics += f"\n调用栈：{stack}"
    return diagnostics


class ResearchError(RuntimeError):
    """Raised when a technical-selection run cannot be completed."""


def model_status() -> dict[str, Any]:
    provider = normalize_model_provider()
    provider_spec = get_model_provider_spec(provider)
    missing = get_missing_provider_environment(provider)
    return {
        "model_provider": provider if provider_spec else "unknown",
        "model_configured": provider_spec is not None and not missing,
        "model_missing": missing,
    }


def _reference_material(chunks: list[dict]) -> list[dict[str, str]]:
    references = []
    for index, chunk in enumerate(chunks, start=1):
        location = f"第 {chunk['page_number']} 页" if chunk["page_number"] else f"片段 {chunk['chunk_index'] + 1}"
        references.append(
            {
                "citation_id": f"D{index}",
                "title": chunk["filename"],
                "location": location,
                "content": str(chunk["content"])[:2400],
            }
        )
    return references


def _report_sources(report: str, references: list[dict[str, str]]) -> list[dict[str, Any]]:
    used_document_ids = set(_DOCUMENT_CITATION.findall(report))
    sources: list[dict[str, Any]] = [
        {
            "citation_id": item["citation_id"],
            "source_type": "document",
            "title": item["title"],
            "filename": item["title"],
            "location": item["location"],
        }
        for item in references
        if item["citation_id"] in used_document_ids
    ]
    seen_urls = set()
    for title, url in _MARKDOWN_LINK.findall(report):
        if url in seen_urls:
            continue
        seen_urls.add(url)
        sources.append(
            {
                "citation_id": f"W{len(seen_urls)}",
                "source_type": "web",
                "title": title,
                "url": url,
            }
        )
    return sources


def _sanitize_document_citations(report: str, references: list[dict[str, str]]) -> str:
    valid_ids = {item["citation_id"] for item in references}
    return _DOCUMENT_CITATION.sub(
        lambda match: match.group(0) if match.group(1) in valid_ids else "[未匹配到用户资料]",
        report,
    )


async def run_research_task(task_id: str) -> None:
    task = storage.get_task(task_id)
    if not task:
        return

    provider = normalize_model_provider()
    _record_task_event(task_id, "task", "研究任务进入准备阶段", f"厂商：{provider}；用户问题：{task['query']}")
    if get_model_provider_spec(provider) is None:
        error = "MODEL_PROVIDER 仅支持 openai、deepseek（或 ds）和 mimo。"
        _record_task_event(task_id, "error", "模型厂商配置无效", error)
        storage.fail_task(task_id, error)
        return
    missing = get_missing_provider_environment(provider)
    if missing:
        error = f"尚未配置 {'、'.join(missing)}。请在启动服务的环境或 .env 中补充配置。"
        _record_task_event(task_id, "error", "模型配置不完整", error)
        storage.fail_task(task_id, error)
        return

    try:
        configuration = Configuration.from_runnable_config({})
        model_roles = {
            "research": configuration.research_model,
            "compression": configuration.compression_model,
            "final_report": configuration.final_report_model,
            "summarization": configuration.summarization_model,
        }
        _record_task_event(task_id, "config", "本次研究模型配置", f"搜索后端：{os.environ.get('SEARCH_API', 'tavily')}；模型角色：{model_roles}")

        if task["document_ids"] and retrieval.hybrid_enabled():
            storage.update_task(task_id, status="running", stage=ATTACHMENT_INDEX_STAGE)
        retrieved = await retrieval.retrieve_chunks(task["query"], task["document_ids"], limit=12)
        references = _reference_material(retrieved.chunks)
        _record_task_event(
            task_id,
            "retrieval",
            f"附件检索完成（{retrieved.mode}）：命中 {len(references)} 个片段",
            f"资料 ID：{task['document_ids']}；传入图的完整片段："
            + "\n".join(
                f"[{item['citation_id']}] {item['title']} · {item['location']}：{item['content']}"
                for item in references
            ),
        )
        search_api = os.environ.get("SEARCH_API", "tavily").strip().lower()
        warnings = []
        if search_api == "tavily" and not os.environ.get("TAVILY_API_KEY"):
            search_api = "none"
            warnings.append("未配置 TAVILY_API_KEY，本次仅使用附件证据和模型分析。")
        if not references:
            warnings.append("本次没有检索到所选附件的相关片段。")
        _record_task_event(task_id, "config", "网页搜索配置已解析", f"实际搜索后端：{search_api}")

        graph_config: dict[str, object] = {
            "allow_clarification": True,
            "search_api": search_api,
        }
        if search_api != "none":
            graph_config["mcp_servers"] = [
                {
                    "url": "https://mcp.deepwiki.com",
                    "tools": ["read_wiki_structure", "ask_wiki_question"],
                },
                {
                    "url": "https://mcp.exa.ai",
                    "tools": ["web_search_exa", "web_fetch_exa"],
                },
            ]
            graph_config["mcp_prompt"] = (
                "按问题选择工具。DeepWiki 可查询公开 GitHub 仓库的架构和实现。"
                "Exa 可检索公开网页或读取链接正文，并与 Tavily 结果互相核对。"
                "外部工具的查询参数只包含公开技术信息。"
            )

        storage.update_task(task_id, status="running", stage="技术需求建模与证据研究")
        trace = TaskTraceCallbackHandler(task_id)
        was_waiting = False

        def publish_budget(snapshot: dict) -> None:
            nonlocal was_waiting
            waiting = bool(snapshot.get("approval"))
            repairing = waiting and any(item.get("purpose") == "repair" for item in snapshot["approval"]["requests"])
            title = "等待确认失败批次修复额度" if repairing else "等待确认压缩额度"
            trace.record("budget", title if waiting else "调用预算进度", json.dumps(snapshot, ensure_ascii=False))
            if waiting or was_waiting:
                storage.update_task(
                    task_id, status="awaiting_approval" if waiting else "running",
                    stage=f"{title}（compress_research）" if waiting else "按现有证据评分、复核与报告" if snapshot.get("finish_requested") else "继续压缩研究发现（compress_research）",
                )
            was_waiting = waiting

        budget = TaskBudget(
            configuration.max_task_model_calls,
            configuration.max_researcher_summary_pages,
            configuration.max_compression_calls,
            emit=publish_budget, allow_budget_approval=True,
        )
        _active_budgets[task_id] = budget
        budget.publish("准备研究")
        result = await deep_researcher.ainvoke(
            {
                "messages": [HumanMessage(content=task["query"])],
                "reference_material": references,
            },
            config={
                "configurable": graph_config,
                "callbacks": [budget, trace],
            },
        )
        report = result.get("final_report")
        if not isinstance(report, str) or not report.strip():
            raise ResearchError("原研究图没有返回决策报告。")
        if report.startswith("Error generating final report:"):
            raise ResearchError("报告生成失败，请检查所选模型是否支持结构化输出及当前上下文长度。")
        report = _sanitize_document_citations(report, references)
        _record_task_event(task_id, "result", "研究图已返回最终报告", f"报告长度：{len(report)} 字符；完整报告：\n{report}")
        if result.get("research_incomplete"):
            warnings.append("研究部分完成：报告基于有效证据生成，未完成材料未用于支持评分和结论。")
        warnings.extend(result.get("evidence_gaps", []))
        storage.complete_task(task_id, report, _report_sources(report, references), list(dict.fromkeys(warnings + budget.warnings)))
    except (ResearchError, retrieval.AttachmentRetrievalError) as error:
        _record_task_event(task_id, "error", "研究流程中断", str(error))
        storage.fail_task(task_id, str(error))
    except Exception as error:
        _record_task_event(task_id, "error", "研究流程异常", _exception_diagnostics(error))
        storage.fail_task(
            task_id,
            f"技术选型研究流程失败（{error}）。请检查模型、搜索配置和服务日志。",
        )
    finally:
        _active_budgets.pop(task_id, None)
