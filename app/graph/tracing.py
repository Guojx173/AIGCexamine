"""LangGraph 节点可观测性装饰器 `@traced`（对齐 SPEC §6.3/D8 与 ARCHITECTURE §6.3/§7.2）。

职责：
1. 在节点执行前后通过 `config["configurable"]["ctx"].emit` 按序推送 `node_start` 与 `node_end`；
2. 记录单调时钟耗时 `elapsed_ms` 与起始时间 `started_at`，向状态写入 `trace: [NodeTrace]`；
3. 捕获业务/工具异常（不向外抛崩整图），转为写入 `errors` 与 `trace(status="error")` 后正常返回；
4. 支持 `NodeSkipped` 控制流信号（对齐 SPEC §5.6 / A6：记录 `status="skipped"` 且不写 `errors`）；
5. 锁定包装签名为双参 `(state, config)`，规避 `__wrapped__` 穿透丢 `config`（T30 坑点 3）。
"""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.graph.context import get_ctx
from app.graph.state import ForensicState
from app.schemas import NodeName, NodeStatusType, NodeTrace

SummarizeFn = Callable[[Mapping[str, Any]], Mapping[str, Any]]
WrappedNodeFn = Callable[[ForensicState, RunnableConfig], Awaitable[dict[str, Any]]]


class NodeSkipped(Exception):
    """节点主动跳过执行信号（用于 A6 `VLM_MODE=off` 等非错误跳过分支，不写入 `errors`）。"""

    def __init__(self, updates: Mapping[str, Any] | None = None, reason: str = "") -> None:
        super().__init__(reason)
        self.updates: dict[str, Any] = dict(updates) if updates is not None else {}
        self.reason: str = reason


def _accepts_two_positional_args(fn: Callable[..., Any]) -> bool:
    """检查被装饰节点函数是否可接收 `(state, config)` 两个位置参数。"""
    params = list(inspect.signature(fn).parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


def traced(
    name: NodeName | str,
    summarize: SummarizeFn | None = None,
) -> Callable[[Callable[..., Awaitable[Mapping[str, Any] | None]]], WrappedNodeFn]:
    """包装异步图节点，统一管理 SSE 节点级事件发射、耗时追踪与异常降级落账（SPEC §6.3）。"""
    node_name = NodeName(name)

    def decorator(
        fn: Callable[..., Awaitable[Mapping[str, Any] | None]],
    ) -> WrappedNodeFn:
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"@traced 仅支持 async 异步节点函数，收到同步函数: {fn!r}")

        takes_config = _accepts_two_positional_args(fn)

        async def wrapper(
            state: ForensicState,
            config: RunnableConfig,
        ) -> dict[str, Any]:
            emit = get_ctx(config).emit
            started_at = time.time()
            t0 = time.perf_counter()

            emit("node_start", {"node": node_name.value})

            status: NodeStatusType
            err: str | None
            try:
                raw_out = await (fn(state, config) if takes_config else fn(state))
                out: dict[str, Any] = dict(raw_out) if raw_out is not None else {}
                status = "ok"
                err = None
            except NodeSkipped as skip_exc:
                out = dict(skip_exc.updates)
                status = "skipped"
                err = None
            except Exception as exc:
                status = "error"
                err = f"{type(exc).__name__}: {exc}"
                out = {
                    "errors": [
                        {
                            "node": node_name.value,
                            "type": type(exc).__name__,
                            "message": str(exc),
                        }
                    ]
                }

            ms = max(0, int((time.perf_counter() - t0) * 1000))
            trace_entry = NodeTrace(
                node=node_name,
                status=status,
                started_at=started_at,
                elapsed_ms=ms,
                error=err,
            )
            prior_trace = list(out.get("trace", ()))
            out["trace"] = [*prior_trace, trace_entry]

            summary_payload = (
                dict(summarize(out)) if (status == "ok" and summarize is not None) else {}
            )
            emit(
                "node_end",
                {
                    "node": node_name.value,
                    "status": status,
                    "elapsed_ms": ms,
                    "summary": summary_payload,
                    "error": err,
                },
            )
            return out

        wrapper_sig = inspect.signature(wrapper)
        wrapper_annotations = dict(wrapper.__annotations__)
        functools.wraps(fn)(wrapper)
        # 显式固定包装后的 __signature__ 与 __annotations__ 为 (state, config: RunnableConfig)，
        # 确保 langgraph==1.3.0 稳定识别并注入 config
        wrapper.__signature__ = wrapper_sig  # type: ignore[attr-defined]
        wrapper.__annotations__ = wrapper_annotations
        return wrapper

    return decorator
