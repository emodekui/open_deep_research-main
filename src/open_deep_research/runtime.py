"""Per-task call budgets shared by concurrent graph branches and model retries."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Callable
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig


class BudgetExceeded(RuntimeError):
    """No model request may be sent for this phase."""


class BudgetAwaitingApproval(BudgetExceeded):
    """Admission raced with a new approval request; retry after the pause."""


@dataclass
class ResearchUnit:
    page_limit: int
    compression_limit: int
    number: int = 0
    topic: str = ""
    pages: set[str] = field(default_factory=set)
    cache: dict[str, str] = field(default_factory=dict)
    compression_calls: int = 0
    compression_reserved: int = 0
    compression_batches: int = 0
    compression_completed_batches: int = 0
    compression_plan_error: str = ""
    compression_repairs: list[dict[str, Any]] = field(default_factory=list)


class TaskBudget(BaseCallbackHandler):
    """Admission runs before the provider call, including Runnable retries."""

    raise_error = True
    run_inline = True

    def __init__(self, limit: int, page_limit: int = 6, compression_limit: int = 6,
                 emit: Callable[[dict[str, Any]], None] | None = None,
                 *, allow_budget_approval: bool = False):
        if limit < 8:
            raise ValueError("Task model budget must be at least 8 calls.")
        self.limit = limit
        self.page_limit = page_limit
        self.compression_limit = compression_limit
        self.used = 0
        self.research_used = 0
        self.reserved_used = {"assess_selection": 0, "final_report_generation": 0}
        self.units: dict[str, ResearchUnit] = {}
        self.stop_reason = ""
        self.warnings: list[str] = []
        self._admitted: set[str] = set()
        self._lock = RLock()
        self._emit = emit
        self.allow_budget_approval = allow_budget_approval
        self._pending: dict[str, int] = {}
        self._approval_id = ""
        self.finish_requested = False
        self._resumed = asyncio.Event()
        self._resumed.set()

    def unit(self, unit_id: str, *, topic: str = "") -> ResearchUnit:
        with self._lock:
            if unit_id not in self.units:
                self.units[unit_id] = ResearchUnit(
                    self.page_limit, self.compression_limit, number=len(self.units) + 1, topic=topic,
                )
            elif topic:
                self.units[unit_id].topic = topic
            return self.units[unit_id]

    @property
    def research_available(self) -> bool:
        with self._lock:
            return not self._pending and not self.stop_reason and self._unreserved_calls() > 0

    def _unreserved_calls(self) -> int:
        return self.limit - 4 - self.research_used - sum(unit.compression_reserved for unit in self.units.values())

    def reserve_compression(self, unit_id: str, batches: int, *, call_limit: int | None = None,
                            repairs: list[dict[str, Any]] | None = None) -> None:
        with self._lock:
            unit = self.unit(unit_id)
            if batches < 1 or unit.compression_reserved:
                raise ValueError("压缩计划批数无效，或该研究已有进行中的压缩计划。")
            if repairs is not None:
                if len(repairs) != batches:
                    raise ValueError("修复计划的批次数与错误记录不一致。")
                unit.compression_repairs = [dict(item) for item in repairs]
            else:
                unit.compression_batches = batches
                unit.compression_completed_batches = 0
                unit.compression_repairs = []
            unit.compression_plan_error = ""
            local = unit.compression_limit - unit.compression_calls
            if call_limit is not None:
                local = min(local, call_limit)
            #计算整个任务还能分配多少次
            available = max(0, self._unreserved_calls())
            if self.stop_reason or batches > local or batches > available:
                unit.compression_plan_error = (
                    f"压缩预算预检失败：共 {batches} 批，至少需要 {batches} 次调用；"
                    f"本研究员剩余 {local} 次，任务当前可分配 {available} 次（已扣除评分、报告和其他研究的预留）。"
                )
                self.publish("压缩预算检查", unit_id)
                raise BudgetExceeded(unit.compression_plan_error)
            unit.compression_reserved = batches
            self.publish("压缩预算检查", unit_id)

    def compression_extra_calls(self, unit_id: str) -> int:
        with self._lock:
            unit = self.unit(unit_id)
            return max(0, min(
                unit.compression_limit - unit.compression_calls - unit.compression_reserved,
                self._unreserved_calls(),
            )) if not self.stop_reason else 0

    def _approval(self) -> dict[str, Any] | None:
        if not self._pending:
            return None
        requests = [{
            "unit_id": key, "number": self.unit(key).number, "batches": batches,
            "purpose": "repair" if self.unit(key).compression_repairs else "initial",
            "repairs": [dict(item) for item in self.unit(key).compression_repairs],
            "current_limit": self.unit(key).compression_limit,
            "suggested_limit": max(self.unit(key).compression_limit, self.unit(key).compression_calls + batches),
        } for key, batches in self._pending.items()]
        extra = max(0, sum(self._pending.values()) - self._unreserved_calls())
        return {"id": self._approval_id, "requests": requests,
                "current_task_limit": self.limit, "suggested_task_limit": self.limit + extra}

    async def wait_until_resumed(self) -> None:
        while self._pending:
            await self._resumed.wait()

    async def plan_compression(self, unit_id: str, batches: int, *, call_limit: int,
                               repairs: list[dict[str, Any]] | None = None) -> None:
        """Keep the coroutine and evidence alive until the user approves capacity."""
        try:
            self.reserve_compression(unit_id, batches, call_limit=call_limit, repairs=repairs)
            return
        except BudgetExceeded:
            if not self.allow_budget_approval or self.finish_requested:
                raise
        with self._lock:
            self._pending[unit_id] = batches
            unit = self.unit(unit_id)
            unit.compression_plan_error = unit.compression_plan_error.replace(
                "压缩预算预检失败：", "压缩额度不足，等待用户确认增额：",
            )
            self._approval_id = str(uuid4())
            self._resumed.clear()
            self.publish("等待压缩额度确认", unit_id)
        try:
            await self.wait_until_resumed()
            if self.finish_requested:
                raise BudgetExceeded("已选择停止新增研究，按现有有效证据完成评分、复核与报告。")
        except BaseException:
            self.release_compression(unit_id)
            raise

    def approve_compression(self, approval_id: str) -> dict[str, Any]:
        with self._lock:
            approval = self._approval()
            if not approval or approval_id != approval["id"]:
                raise ValueError("额度确认事项已变化或已经处理，请刷新后重试。")
            self.limit = approval["suggested_task_limit"]
            for request in approval["requests"]:
                unit = self.unit(request["unit_id"])
                unit.compression_limit = request["suggested_limit"]
                # Reserve atomically so other branches cannot consume approved capacity.
                unit.compression_reserved = request["batches"]
                unit.compression_plan_error = ""
            if self.stop_reason == "研究模型调用预算已用完，停止新增研究并使用预留额度收尾。":
                self.stop_reason = ""
            self._pending.clear()
            self._resumed.set()
            self.publish("已确认额度，继续压缩")
            return self.snapshot("已确认额度，继续压缩")

    def finish_with_current_evidence(self, approval_id: str) -> dict[str, Any]:
        with self._lock:
            approval = self._approval()
            if not approval or approval_id != approval["id"]:
                raise ValueError("额度确认事项已变化或已经处理，请刷新后重试。")
            self.finish_requested = True
            self._pending.clear()
            self._resumed.set()
            self.stop_reason = "已选择不再增加研究额度，使用现有有效证据完成评分、复核与报告。"
            self.warnings.append(self.stop_reason)
            self.publish("按现有证据收尾")
            return self.snapshot("按现有证据收尾")

    def complete_compression_batch(self, unit_id: str, batch_number: int | None = None) -> None:
        with self._lock:
            unit = self.unit(unit_id)
            unit.compression_completed_batches += 1
            if batch_number is not None:
                unit.compression_repairs = [item for item in unit.compression_repairs if item["batch"] != batch_number]
            self.publish("compress_research", unit_id)

    def release_compression(self, unit_id: str) -> None:
        with self._lock:
            self.unit(unit_id).compression_reserved = 0
            if self._pending.pop(unit_id, None) is not None:
                self._approval_id = str(uuid4())
                if not self._pending:
                    self._resumed.set()
            self.publish("compress_research", unit_id)

    def stop_research(self, reason: str) -> None:
        with self._lock:
            self.stop_reason = self.stop_reason or reason
            if reason not in self.warnings:
                self.warnings.append(reason)
            self.publish("研究收尾")

    def snapshot(self, phase: str = "", unit_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            return {
                "phase": phase, "used": self.used, "limit": self.limit,
                "research_used": self.research_used, "research_limit": self.limit - 4,
                "reserved_used": dict(self.reserved_used), "stop_reason": self.stop_reason,
                "unit_id": unit_id,
                "approval": self._approval(),
                "finish_requested": self.finish_requested,
                "units": {key: {"number": unit.number, "topic": unit.topic,
                                "pages": len(unit.pages), "page_limit": unit.page_limit,
                                "compression_calls": unit.compression_calls,
                                "compression_limit": unit.compression_limit,
                                "compression_batches": unit.compression_batches,
                                "compression_completed_batches": unit.compression_completed_batches,
                                "compression_reserved": unit.compression_reserved,
                                "compression_plan_error": unit.compression_plan_error,
                                "compression_repairs": [dict(item) for item in unit.compression_repairs]}
                          for key, unit in self.units.items()},
            }

    def publish(self, phase: str = "", unit_id: str | None = None) -> None:
        if self._emit:
            self._emit(self.snapshot(phase, unit_id))

    def claim_page(self, unit_id: str, url: str) -> bool:
        with self._lock:
            unit = self.unit(unit_id)
            if not self.research_available or url in unit.pages or len(unit.pages) >= unit.page_limit:
                return False
            unit.pages.add(url)
            self.publish("网页摘要", unit_id)
            return True

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        metadata = metadata or {}
        node = metadata.get("langgraph_node", "research")
        unit_id = metadata.get("research_unit_id")
        phase = metadata.get("budget_phase", node)
        with self._lock:
            if str(run_id) in self._admitted:
                return
            if self._pending:
                raise BudgetAwaitingApproval("正在等待用户确认压缩额度，暂停新增模型请求。")
            if self.used >= self.limit:
                raise BudgetExceeded("任务模型调用预算已用完。")
            if node in self.reserved_used:
                if self.reserved_used[node] >= 2:
                    raise BudgetExceeded(f"{node} 的两次收尾调用额度已用完。")
                self.reserved_used[node] += 1
            else:
                unit = self.unit(unit_id) if phase == "compress_research" and unit_id else None
                use_reservation = bool(unit and unit.compression_reserved and metadata.get("compression_use_reservation"))
                if self.stop_reason or (not use_reservation and not self.research_available):
                    raise BudgetExceeded(self.stop_reason or "可分配的研究调用预算已用完，其余额度已为压缩、评分和报告预留。")
                if phase == "compress_research" and unit_id:
                    if unit.compression_calls >= unit.compression_limit:
                        raise BudgetExceeded("本研究员的压缩调用预算已用完。")
                    if not use_reservation and unit.compression_calls + unit.compression_reserved >= unit.compression_limit:
                        raise BudgetExceeded("本研究员的剩余调用已预留给其他正文批次，不能用于重试或合并。")
                    if use_reservation:
                        unit.compression_reserved -= 1
                    unit.compression_calls += 1
                self.research_used += 1
            self.used += 1
            self._admitted.add(str(run_id))
            if self.research_used >= self.limit - 4 and not self.stop_reason:
                self.stop_reason = "研究模型调用预算已用完，停止新增研究并使用预留额度收尾。"
                self.warnings.append(self.stop_reason)
            self.publish(str(phase), unit_id)


def get_budget(config: RunnableConfig | None) -> TaskBudget | None:
    callbacks = (config or {}).get("callbacks") or []
    handlers = callbacks if isinstance(callbacks, (list, tuple)) else callbacks.handlers
    return next((handler for handler in handlers if isinstance(handler, TaskBudget)), None)


def unit_id(config: RunnableConfig | None) -> str:
    return str((config or {}).get("metadata", {}).get("research_unit_id", "standalone"))


def research_available(config: RunnableConfig | None) -> bool:
    budget = get_budget(config)
    return budget is None or budget.research_available
