"""Complete, redacted tracing for model and tool data flowing through a task."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import fields, is_dataclass
from threading import RLock
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langgraph.types import Send
from pydantic import BaseModel

from src.open_deep_research.api import storage


logger = logging.getLogger("open_deep_research.trace")
_SECRET_PATTERNS = (
    (re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----.*?-----END (?:[A-Z]+ )?PRIVATE KEY-----", re.DOTALL), "[REDACTED]"),
    (re.compile(r"(?i)\bsk-[a-z0-9_-]{12,}\b"), "[REDACTED]"),
    (re.compile(r"(?i)\b(Bearer\s+)[a-z0-9._~+/-]+"), r"\1[REDACTED]"),
    (re.compile(r'''(?i)([\w-]*(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|authorization|cookie)[\w-]*["']?\s*[:=]\s*)(?:"[^"\n]*"|'[^'\n]*'|[^\s,;\]}]+)'''), r'\1"[REDACTED]"'),
)
_SECRET_KEY = re.compile(r"(?i)(api[_-]?key|access[_-]?token|refresh[_-]?token|secret|password|authorization|cookie|credential|private[_-]?key)")
_GRAPH_NODES = {
    "clarify_with_user": "需求澄清",
    "build_selection_frame": "建立候选与评估维度",
    "research_supervisor": "研究任务规划与分派",
    "researcher_subgraph": "并行研究任务",
    "supervisor": "研究任务规划",
    "supervisor_tools": "执行并行研究任务",
    "researcher": "研究员分析与搜索规划",
    "researcher_tools": "执行搜索/研究工具",
    "compress_research": "压缩研究发现",
    "assess_selection": "证据评分与约束核验",
    "evidence_gap_review": "检查证据缺口",
    "final_report_generation": "生成最终选型报告",
}


def _redact(text: str) -> str:
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def sanitize_trace_text(text: str) -> str:
    """Redact common credential formats before a trace is stored or logged."""
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return _redact(text)
    if isinstance(value, (dict, list)):
        return json.dumps(_trace_value(value), ensure_ascii=False, indent=2)
    return _redact(text)


def _trace_value(value: Any) -> Any:
    """Keep message/call fields and Command updates without serializing runtime config."""
    if isinstance(value, BaseModel):
        return _trace_value(value.model_dump(serialize_as_any=True))
    if isinstance(value, Send):
        return {"node": value.node, "arg": _trace_value(value.arg)}
    if is_dataclass(value) and not isinstance(value, type):
        return _trace_value({field.name: getattr(value, field.name) for field in fields(value)})
    if isinstance(value, dict):
        return {
            str(key): "[REDACTED]" if _SECRET_KEY.search(str(key)) else _trace_value(item)
            for key, item in value.items()
            if str(key) not in {"config", "callbacks"}
        }
    if isinstance(value, (list, tuple)):
        return [_trace_value(item) for item in value]
    if isinstance(value, str):
        return _redact(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _redact(str(value))


def _detail(run_id: UUID, parent_run_id: UUID | None, **data: Any) -> str:
    return json.dumps(
        _trace_value({"run_id": run_id, "parent_run_id": parent_run_id, **data}),
        ensure_ascii=False, indent=2,
    )


class TaskTraceCallbackHandler(BaseCallbackHandler):
    """Record node, model, and tool inputs/outputs with call correlations."""

    raise_error = False

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self._runs: dict[UUID, tuple[str, str]] = {}
        self._contexts: dict[UUID, dict[str, Any]] = {}
        self._research_numbers: dict[str, int] = {}
        self._lock = RLock()

    def _remember(self, run_id, parent_run_id, metadata=None, node=None):
        with self._lock:
            context = dict(self._contexts.get(parent_run_id, {}))
            metadata = metadata or {}
            for key in ("research_unit_id", "research_unit_number", "research_topic"):
                if metadata.get(key) is not None:
                    context[key] = metadata[key]
            if node or metadata.get("langgraph_node"):
                context["node"] = node or metadata["langgraph_node"]
            unit_id = context.get("research_unit_id")
            if unit_id:
                if unit_id not in self._research_numbers:
                    number = context.get("research_unit_number")
                    if not isinstance(number, int) or number < 1 or number in self._research_numbers.values():
                        number = max(self._research_numbers.values(), default=0) + 1
                    self._research_numbers[unit_id] = number
                context["research_unit_number"] = self._research_numbers[unit_id]
            self._contexts[run_id] = context
            return context

    def _finish(self, run_id):
        with self._lock:
            return self._runs.pop(run_id, None), self._contexts.pop(run_id, {})

    @staticmethod
    def _label(context):
        node = context.get("node")
        title = f"{_GRAPH_NODES.get(node, node)}（{node}）" if node else ""
        number = context.get("research_unit_number")
        return title + (f"［研究{number}］" if number else "")

    def _with_context(self, title, context):
        label = self._label(context)
        return f"{title}｜{label}" if label else title

    def record(self, event_type: str, message: str, detail: str | None = None) -> None:
        safe_message = sanitize_trace_text(message)
        safe_detail = sanitize_trace_text(detail) if detail else None
        storage.add_task_event(self.task_id, event_type, safe_message, safe_detail)
        logger.info(
            "task=%s event=%s message=%s",
            self.task_id,
            event_type,
            safe_message,
        )

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        # Nested runnable callbacks inherit langgraph_node; record the actual node once.
        node = name if name in _GRAPH_NODES else None
        if name is None:
            node = (metadata or {}).get("langgraph_node")
        context = self._remember(run_id, parent_run_id, metadata, node)
        if node:
            self._runs[run_id] = ("node", str(node))
            self.record("node", f"开始：{self._label(context)}", _detail(run_id, parent_run_id, **context, input=inputs))

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        run, context = self._finish(run_id)
        if not run:
            return
        kind, name = run
        if kind != "node":
            return
        title = f"完成：{self._label(context)}"
        if name == "researcher_subgraph" and isinstance(outputs, dict):
            status = {"complete": "完整", "partial": "部分完成", "failed": "未完成"}.get(outputs.get("compression_status"))
            if status:
                title += f"｜{status}"
        self.record("node", title, _detail(run_id, parent_run_id, **context, output=outputs))

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        run, context = self._finish(run_id)
        if run and run[0] == "node":
            self.record("error", f"节点失败：{self._label(context)}", _detail(run_id, parent_run_id, **context, error=str(error)))

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._runs[run_id] = ("model", "chat model")
        context = self._remember(run_id, parent_run_id, metadata)
        model_name = (metadata or {}).get("ls_model_name") or (serialized or {}).get("kwargs", {}).get("model_name") or "configured model"
        self.record(
            "model",
            self._with_context(f"调用模型：{model_name}", context),
            _detail(run_id, parent_run_id, **context, model=model_name, messages=messages),
        )

    def on_llm_end(self, response: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        run, context = self._finish(run_id)
        if not run or run[0] != "model":
            return
        self.record("model", self._with_context("模型返回", context), _detail(
            run_id, parent_run_id, **context,
            generations=getattr(response, "generations", []) or [],
            llm_output=getattr(response, "llm_output", None),
        ))

    def on_llm_error(self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        _, context = self._finish(run_id)
        self.record("error", self._with_context("模型调用失败", context), _detail(run_id, parent_run_id, **context, error=str(error)))

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        tool = (serialized or {}).get("name", "tool")
        self._runs[run_id] = ("tool", str(tool))
        context = self._remember(run_id, parent_run_id, metadata)
        self.record("tool", self._with_context(f"开始工具：{tool}", context), _detail(
            run_id, parent_run_id, **context, tool=tool, input=inputs if inputs is not None else input_str,
            tool_call_id=kwargs.get("tool_call_id"),
        ))

    def on_tool_end(self, output: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        run, context = self._finish(run_id)
        if run and run[0] == "tool":
            self.record("tool", self._with_context(f"工具返回：{run[1]}", context), _detail(run_id, parent_run_id, **context, tool=run[1], output=output))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        run, context = self._finish(run_id)
        self.record("error", self._with_context(f"工具失败：{run[1] if run else 'unknown'}", context), _detail(run_id, parent_run_id, **context, error=str(error)))
