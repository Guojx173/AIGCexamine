"""内存任务状态与 SSE 事件流缓冲管理器（Services 层，对齐 SPEC §6.2/§6.3 与 ARCHITECTURE §6.4）。

职责：
1. `TaskRun`：按任务维护单调递增 `seq`（从 0 开始）、内存事件缓冲 `events`、`asyncio.Condition`、
   结束标志 `done`、`finished_at` 时间戳及后台协程强引用 `runner`；
2. `TaskRun.emit(event_type, payload)`：仅允许在事件循环线程同步调用，补全 `seq` / `task_id` / `ts`
   事件信封（对齐 `app.schemas.BaseEventPayload`），追加至缓冲并唤醒所有等待中的订阅者；
   收到终态事件（`final` / `error`）时自动标记 `done=True` 并记录 `finished_at`；
3. `subscribe(after_seq)`：异步生成器，先按序补发缓冲中已有的历史事件（支持晚订阅与
   `Last-Event-ID` 断线续传），再等待实时新事件，在 `done=True` 且缓冲耗尽后自动退出；
4. `TaskManager`：管理任务注册、查询、订阅及后台周期性 TTL 过期清理（默认每 60s 扫描一次，
   清理 `finished_at` 已超过 `TASK_TTL_S=600s` 的已结束任务，未完成任务绝不误删）。

分层约束：
本模块仅依赖标准库、`python-ulid`、`pydantic` 及叶子层 `app.config` / `app.schemas`，
严禁导入 `fastapi`、`starlette`、`sse_starlette`、`langgraph`、`app.graph` 或 `app.api`。
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from types import TracebackType
from typing import Any, Final, Literal

from pydantic import BaseModel
from ulid import ULID

from app.config import Settings
from app.schemas import BaseEventPayload, EventType

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SWEEP_INTERVAL_S",
    "DEFAULT_TASK_TTL_S",
    "TERMINAL_EVENT_TYPES",
    "VALID_EVENT_TYPES",
    "TaskManager",
    "TaskNotFoundError",
    "TaskRun",
    "TaskStatus",
]

TaskStatus = Literal["queued", "running", "succeeded", "failed"]

DEFAULT_TASK_TTL_S: Final[float] = 600.0
DEFAULT_SWEEP_INTERVAL_S: Final[float] = 60.0

VALID_EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "task_started",
        "node_start",
        "node_end",
        "route_decision",
        "final",
        "error",
    }
)
TERMINAL_EVENT_TYPES: Final[frozenset[str]] = frozenset({"final", "error"})
_ENVELOPE_KEYS: Final[frozenset[str]] = frozenset({"seq", "task_id", "ts"})


class TaskNotFoundError(KeyError):
    """请求查询或订阅的 `task_id` 不在 `TaskManager` 内存表中时抛出的异常。"""

    def __init__(self, task_id: str) -> None:
        self.task_id: str = task_id
        super().__init__(f"任务不存在或已过期清理: {task_id}")


def _normalize_payload(payload: Mapping[str, Any] | BaseModel | None) -> dict[str, Any]:
    """将事件业务负载统一转换为可 JSON 序列化的浅拷贝字典，并剔除保留信封字段。"""
    if payload is None:
        return {}
    if isinstance(payload, BaseModel):
        raw_map: Mapping[str, Any] = payload.model_dump(mode="json")
    elif isinstance(payload, Mapping):
        raw_map = payload
    else:
        raise TypeError(f"事件 payload 必须为 Mapping 或 BaseModel，收到: {type(payload).__name__}")

    cleaned: dict[str, Any] = {}
    for key, value in raw_map.items():
        if key in _ENVELOPE_KEYS:
            continue
        cleaned[key] = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    return cleaned


class TaskRun:
    """单个检测任务的运行时内存状态与有序事件缓冲（对齐 ARCHITECTURE §6.4）。"""

    def __init__(
        self,
        task_id: str,
        *,
        image_sha256: str | None = None,
        force_deep: bool = False,
        pipeline_version: str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        cleaned_id = task_id.strip()
        if not cleaned_id:
            raise ValueError("task_id 不能为空字符串")

        self.task_id: str = cleaned_id
        self.events: list[dict[str, Any]] = []
        self.next_seq: int = 0
        self.done: bool = False
        self.cond: asyncio.Condition = asyncio.Condition()

        self._clock: Callable[[], float] = clock
        self.created_at: float = float(self._clock())
        self.finished_at: float | None = None

        # 保存 asyncio.create_task(...) 返回的后台协程强引用，防止运行期被 GC 回收（SPEC §6.2）
        self.runner: asyncio.Task[Any] | None = None

        # 运行期状态快照（供 GET /api/v1/detections/{task_id} 优先从内存读取，SPEC §6.1）
        self.status: TaskStatus = "queued"
        self.image_sha256: str | None = image_sha256
        self.force_deep: bool = bool(force_deep)
        self.pipeline_version: str | None = pipeline_version
        self.result: dict[str, Any] | None = None
        self.error: str | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread_id: int | None = None
        self._notify_pending: bool = False
        self._notify_task: asyncio.Task[None] | None = None
        self._try_capture_running_loop()

    @property
    def buffer(self) -> list[dict[str, Any]]:
        """`self.events` 的只读属性别名，便于按缓冲语义访问。"""
        return self.events

    def _try_capture_running_loop(self) -> asyncio.AbstractEventLoop | None:
        """若当前线程正处于运行中的事件循环，则记录循环实例与所属线程 ID。"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        if self._loop is None:
            self._loop = loop
            self._loop_thread_id = threading.get_ident()
        return loop

    def _ensure_event_loop_thread(self, caller: str) -> asyncio.AbstractEventLoop | None:
        """强制校验 `emit` / `mark_done` 只在所属事件循环线程内同步调用（ARCHITECTURE §6.4）。"""
        current_tid = threading.get_ident()
        if self._loop_thread_id is not None and current_tid != self._loop_thread_id:
            raise RuntimeError(
                f"TaskRun.{caller}() 只允许在事件循环所在线程中同步调用 "
                f"(expected_tid={self._loop_thread_id}, current_tid={current_tid})"
            )

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            if self._loop is not None and self._loop.is_running():
                raise RuntimeError(
                    f"TaskRun.{caller}() 只允许在事件循环线程中调用，禁止在工作线程直接调用"
                ) from exc
            return None

        if self._loop is None:
            self._loop = running_loop
            self._loop_thread_id = current_tid
        elif running_loop is not self._loop:
            raise RuntimeError(f"TaskRun.{caller}() 不允许跨不同的 asyncio 事件循环调用")

        return running_loop

    def _schedule_notify(self, loop: asyncio.AbstractEventLoop | None) -> None:
        """在事件循环中调度一次合并唤醒任务，安全获取 `self.cond` 锁并唤醒全部订阅者。"""
        if loop is None:
            return
        self._notify_pending = True
        if self._notify_task is None or self._notify_task.done():
            self._notify_task = loop.create_task(self._notify_waiters())

    async def _notify_waiters(self) -> None:
        """排空合并通知标志并通过 `Condition.notify_all()` 唤醒所有等待新事件的订阅协程。"""
        try:
            while self._notify_pending:
                self._notify_pending = False
                async with self.cond:
                    self.cond.notify_all()
        except asyncio.CancelledError:
            return

    def emit(
        self,
        event_type: EventType,
        payload: Mapping[str, Any] | BaseModel | None = None,
    ) -> dict[str, Any]:
        """同步追加一条事件到内存缓冲并通知所有订阅者（只允许在事件循环线程中调用）。

        自动补全 `seq`（从 0 单调递增）、`task_id` 与 `ts` 信封字段；
        当 `event_type` 为终态事件（`final` 或 `error`）时，自动记录 `done=True` 与 `finished_at`。
        """
        if event_type not in VALID_EVENT_TYPES:
            allowed = ", ".join(sorted(VALID_EVENT_TYPES))
            raise ValueError(f"非法 SSE 事件类型 {event_type!r}（仅支持 {allowed}）")

        loop = self._ensure_event_loop_thread("emit")

        if self.done:
            raise RuntimeError(
                f"TaskRun(task_id={self.task_id!r}) 已处于 done 状态，禁止发送事件 {event_type!r}"
            )

        seq = self.next_seq
        self.next_seq += 1
        ts = float(self._clock())

        envelope = BaseEventPayload(seq=seq, task_id=self.task_id, ts=ts).model_dump(mode="json")
        body = _normalize_payload(payload)
        data: dict[str, Any] = {**envelope, **body}

        record: dict[str, Any] = {
            "seq": seq,
            "event": event_type,
            "data": data,
        }
        self.events.append(record)

        if event_type == "task_started":
            self.status = "running"
            if isinstance(body.get("image_sha256"), str):
                self.image_sha256 = body["image_sha256"]
            if "force_deep" in body:
                self.force_deep = bool(body["force_deep"])
            if isinstance(body.get("pipeline_version"), str):
                self.pipeline_version = body["pipeline_version"]
        elif self.status == "queued" and event_type not in TERMINAL_EVENT_TYPES:
            self.status = "running"

        if event_type == "final":
            raw_result = body.get("result")
            if isinstance(raw_result, Mapping):
                self.result = dict(raw_result)
            self.status = "succeeded"
            self.done = True
            self.finished_at = ts
        elif event_type == "error":
            raw_msg = body.get("message")
            self.error = str(raw_msg) if raw_msg is not None else "INTERNAL"
            self.status = "failed"
            self.done = True
            self.finished_at = ts

        self._schedule_notify(loop)
        return record

    def mark_done(
        self,
        *,
        status: Literal["succeeded", "failed"] | None = None,
        error: str | None = None,
    ) -> None:
        """幂等地标记任务结束，记录 `finished_at` 并唤醒全部等待中的订阅者使其退出。"""
        loop = self._ensure_event_loop_thread("mark_done")

        if error is not None and self.error is None:
            self.error = error

        if self.done:
            if status is not None:
                self.status = status
            return

        self.done = True
        self.finished_at = float(self._clock())
        if status is not None:
            self.status = status
        elif self.status in {"queued", "running"}:
            self.status = "failed" if self.error is not None else "succeeded"

        self._schedule_notify(loop)

    async def subscribe(
        self,
        after_seq: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """订阅任务事件流：先补发缓冲中 `seq > after_seq` 的事件，再等待新事件，`done` 后退出。

        参数：
        - `after_seq=None`（默认）或负数：从 `seq=0` 起完整推送全部事件；
        - `after_seq >= 0`（对应 `Last-Event-ID` 断线重连）：从 `after_seq + 1` 起续传后续事件。
        """
        loop = self._ensure_event_loop_thread("subscribe")
        _ = loop

        cursor = 0 if (after_seq is None or after_seq < 0) else (int(after_seq) + 1)

        while True:
            if cursor < len(self.events):
                batch = self.events[cursor:]
                cursor += len(batch)
                for item in batch:
                    # 重要：绝不在持有 self.cond 锁期间 yield，避免慢消费者阻塞其他订阅者或通知协程
                    yield {
                        "seq": item["seq"],
                        "event": item["event"],
                        "data": dict(item["data"]),
                    }
                continue

            if self.done:
                break

            async with self.cond:
                if cursor < len(self.events) or self.done:
                    continue
                await self.cond.wait()

    def to_status_dict(self) -> dict[str, Any]:
        """导出与数据库查询结构对齐的内存任务状态快照（供 `GET /detections/{id}` 读取）。"""
        return {
            "task_id": self.task_id,
            "status": self.status,
            "image_sha256": self.image_sha256,
            "force_deep": self.force_deep,
            "pipeline_version": self.pipeline_version,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


class TaskManager:
    """进程内检测任务注册表、事件流订阅入口与 TTL 定期清理器（对齐 ARCHITECTURE §5.1/§6.4）。"""

    def __init__(
        self,
        ttl_s: float = DEFAULT_TASK_TTL_S,
        sweep_interval_s: float = DEFAULT_SWEEP_INTERVAL_S,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError(f"ttl_s 必须大于 0，当前为 {ttl_s}")
        if sweep_interval_s <= 0:
            raise ValueError(f"sweep_interval_s 必须大于 0，当前为 {sweep_interval_s}")

        self.ttl_s: float = float(ttl_s)
        self.sweep_interval_s: float = float(sweep_interval_s)
        self._clock: Callable[[], float] = clock
        self._tasks: dict[str, TaskRun] = {}
        self._cleanup_task: asyncio.Task[None] | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        sweep_interval_s: float = DEFAULT_SWEEP_INTERVAL_S,
        clock: Callable[[], float] = time.time,
    ) -> TaskManager:
        """从全局 `Settings`（读取 `TASK_TTL_S`）构造 `TaskManager` 实例。"""
        return cls(
            ttl_s=float(settings.task_ttl_s),
            sweep_interval_s=sweep_interval_s,
            clock=clock,
        )

    def __len__(self) -> int:
        return len(self._tasks)

    def __contains__(self, task_id: object) -> bool:
        return isinstance(task_id, str) and task_id in self._tasks

    @property
    def is_cleanup_running(self) -> bool:
        """后台 TTL 清理协程当前是否正在运行。"""
        return self._cleanup_task is not None and not self._cleanup_task.done()

    def create(
        self,
        task_id: str | None = None,
        *,
        image_sha256: str | None = None,
        force_deep: bool = False,
        pipeline_version: str | None = None,
    ) -> TaskRun:
        """创建并注册一个新的 `TaskRun`（未传 `task_id` 时自动生成 26 位 ULID）。"""
        resolved_id = task_id.strip() if (task_id and task_id.strip()) else str(ULID())
        if resolved_id in self._tasks:
            raise ValueError(f"task_id 已存在，禁止重复创建: {resolved_id}")

        run = TaskRun(
            resolved_id,
            image_sha256=image_sha256,
            force_deep=force_deep,
            pipeline_version=pipeline_version,
            clock=self._clock,
        )
        self._tasks[resolved_id] = run
        return run

    def get(self, task_id: str) -> TaskRun | None:
        """按 `task_id` 查询内存中的 `TaskRun`；不存在或已被 TTL 清理时返回 `None`。"""
        return self._tasks.get(task_id)

    def subscribe(
        self,
        task_id: str,
        after_seq: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """按 `task_id` 获取事件订阅异步生成器；未知或已过期任务立即抛出 `TaskNotFoundError`。"""
        run = self._tasks.get(task_id)
        if run is None:
            raise TaskNotFoundError(task_id)
        return run.subscribe(after_seq=after_seq)

    def cleanup_expired(self, *, now: float | None = None) -> list[str]:
        """执行一次同步过期扫描，删除 `done=True` 且 `now - finished_at > ttl_s` 的任务。

        正在运行（`done=False` 或 `finished_at is None`）及未超 TTL 的已完成任务均原样保留。
        返回本次被清理移除的 `task_id` 列表。
        """
        current_ts = float(self._clock()) if now is None else float(now)
        expired_ids: list[str] = [
            tid
            for tid, run in self._tasks.items()
            if run.done
            and run.finished_at is not None
            and (current_ts - run.finished_at) > self.ttl_s
        ]
        for tid in expired_ids:
            self._tasks.pop(tid, None)
        return expired_ids

    async def _cleanup_loop(self) -> None:
        """后台周期性 TTL 清理协程（默认每 60 秒扫描一次，ARCHITECTURE §6.4）。"""
        try:
            while True:
                await asyncio.sleep(self.sweep_interval_s)
                try:
                    removed = self.cleanup_expired()
                    if removed:
                        logger.debug(
                            "TaskManager TTL 清理移除了 %d 个过期任务: %s",
                            len(removed),
                            removed,
                        )
                except Exception:
                    logger.exception("TaskManager TTL 清理扫描出现异常")
        except asyncio.CancelledError:
            raise

    def start_cleanup(self) -> asyncio.Task[None]:
        """在当前运行中的事件循环启动后台 TTL 清理任务（幂等，重复调用复用同一 Task）。"""
        if self._cleanup_task is not None and not self._cleanup_task.done():
            return self._cleanup_task

        loop = asyncio.get_running_loop()
        self._cleanup_task = loop.create_task(
            self._cleanup_loop(),
            name="task-manager-ttl-cleanup",
        )
        return self._cleanup_task

    async def stop_cleanup(self) -> None:
        """优雅停止并等待后台 TTL 清理任务退出（幂等）。"""
        task = self._cleanup_task
        self._cleanup_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def aclose(self) -> None:
        """`stop_cleanup()` 的异步关闭别名，便于在应用 lifespan 退出阶段统一清理。"""
        await self.stop_cleanup()

    async def __aenter__(self) -> TaskManager:
        self.start_cleanup()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _ = (exc_type, exc, tb)
        await self.stop_cleanup()
