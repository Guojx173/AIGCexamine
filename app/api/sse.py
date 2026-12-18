"""SSE 事件流端点（Entry 层，对齐 SPEC §6.3 与 ARCHITECTURE §6.5）。"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Header, Query, Request, status
from sse_starlette.sse import EventSourceResponse, ServerSentEvent

from app.api.errors import APIError
from app.config import Settings
from app.services.task_manager import TERMINAL_EVENT_TYPES, TaskManager, TaskNotFoundError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["sse"])


def _parse_after_seq(
    header_value: str | None,
    query_value: str | None,
) -> int | None:
    """解析 `Last-Event-ID` 请求头或 `?last_event_id=` 参数，返回续传起始序号。"""
    raw = header_value if (header_value is not None and header_value.strip() != "") else query_value
    if raw is None or raw.strip() == "":
        return None
    try:
        parsed = int(raw.strip())
    except ValueError as exc:
        raise APIError(
            code="INVALID_REQUEST",
            http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
            message=f"invalid Last-Event-ID: {raw!r}",
        ) from exc
    return parsed


@router.get("/detections/{task_id}/events")
async def stream_detection_events(
    request: Request,
    task_id: str,
    last_event_id_header: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    last_event_id_query: Annotated[str | None, Query(alias="last_event_id")] = None,
) -> EventSourceResponse:
    """按 `seq` 顺序推送任务事件流，支持 `Last-Event-ID` 断线重放与心跳保活。"""
    settings: Settings = request.app.state.settings
    task_manager: TaskManager = request.app.state.task_manager
    after_seq = _parse_after_seq(last_event_id_header, last_event_id_query)

    try:
        subscription = task_manager.subscribe(task_id, after_seq=after_seq)
    except TaskNotFoundError as exc:
        raise APIError(
            code="TASK_NOT_FOUND",
            http_status=status.HTTP_404_NOT_FOUND,
            message=f"task not found: {task_id}",
        ) from exc

    async def _event_generator() -> AsyncIterator[dict[str, str]]:
        try:
            async for item in subscription:
                if await request.is_disconnected():
                    break
                event_type = str(item["event"])
                yield {
                    "id": str(item["seq"]),
                    "event": event_type,
                    "data": json.dumps(
                        item["data"],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                }
                if event_type in TERMINAL_EVENT_TYPES:
                    break
        finally:
            if hasattr(subscription, "aclose"):
                await subscription.aclose()

    return EventSourceResponse(
        _event_generator(),
        ping=settings.sse_ping_s,
        ping_message_factory=lambda: ServerSentEvent(comment="ping"),
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
