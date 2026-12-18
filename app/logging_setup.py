"""结构化日志与 task_id 上下文模块（叶子层，严禁导入 Web/Graph/服务层模块）。"""

from __future__ import annotations

import json
import logging
import sys
import time
from contextvars import ContextVar
from typing import Any, Literal

__all__ = [
    "get_task_id",
    "set_task_id",
    "setup_logging",
    "task_id_var",
]

task_id_var: ContextVar[str] = ContextVar("task_id", default="-")


def set_task_id(task_id: str | None) -> None:
    """设置当前协程/线程上下文中的 `task_id`。"""
    task_id_var.set(task_id.strip() if (task_id and task_id.strip()) else "-")


def get_task_id() -> str:
    """读取当前上下文中的 `task_id`（未设置时返回 `'-'`）。"""
    return task_id_var.get()


class _TaskIdFilter(logging.Filter):
    """自动为每条日志记录注入当前上下文的 `task_id` 字段。"""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "task_id"):
            record.task_id = task_id_var.get()
        return True


class _KvFormatter(logging.Formatter):
    """单行 key=value 格式化器，便于开发期在终端快速追踪 `task_id`。"""

    def format(self, record: logging.LogRecord) -> str:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created))
        task_id = getattr(record, "task_id", "-")
        msg = record.getMessage().replace("\r", " ").replace("\n", " ")
        line = (
            f"ts={ts} level={record.levelname} logger={record.name} "
            f'task_id={task_id} msg="{msg}"'
        )
        if record.exc_info:
            exc_text = self.formatException(record.exc_info).replace("\n", " | ")
            line = f'{line} exc="{exc_text}"'
        return line


class _JsonFormatter(logging.Formatter):
    """单行 JSON 格式化器，便于日志聚合检索。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "task_id": getattr(record, "task_id", "-"),
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(
    level: str = "INFO",
    fmt: Literal["kv", "json"] = "kv",
) -> None:
    """配置根日志器与单行结构化格式（幂等替换自定义 handler）。"""
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(resolved_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(resolved_level)
    handler.addFilter(_TaskIdFilter())
    handler.setFormatter(_JsonFormatter() if fmt == "json" else _KvFormatter())

    # 替换已有 StreamHandler，避免重复输出
    root.handlers.clear()
    root.addHandler(handler)
