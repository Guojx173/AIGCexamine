"""LangGraph 运行时依赖注入上下文（对齐 ARCHITECTURE A4 与 SPEC D7/D8）。

通过 `config["configurable"]["ctx"]` 向各图节点零拷贝透传事件发射回调、模型实例、
GPU 并发信号量、SQLite 仓储与配置快照，不引入外部 DI 框架。
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from app.config import Settings
from app.schemas import EventType, LocalModelResult
from app.tools.vlm import VLMClient

EmitCallback = Callable[[EventType, dict[str, Any]], None]


def _noop_emit(event_type: EventType, payload: dict[str, Any]) -> None:
    """默认空事件回调（供无需事件订阅的最小化离线单测或静默调用兜底）。"""
    _ = (event_type, payload)


@runtime_checkable
class ClassifierProtocol(Protocol):
    """本地视觉分类器最小调用契约（同时兼容 `LocalClassifier` 与测试替身 `FakeClassifier`）。"""

    def predict(self, path: str | Path) -> LocalModelResult:
        """对本地图像执行推理并返回 `LocalModelResult`。"""


@runtime_checkable
class DetectionRepoProtocol(Protocol):
    """检测记录仓储最小读取契约（兼容 `app.db` 仓储与测试内存替身，避免强绑定具体实现）。"""

    def find_cached(
        self,
        image_sha256: str,
        force_deep: bool,
        pipeline_version: str,
    ) -> dict[str, Any] | None:
        """查询同一 `(image_sha256, force_deep, pipeline_version)` 且未降级的成功缓存记录。"""


@dataclass(slots=True)
class RunContext:
    """单次/常驻图执行依赖上下文（A4）。

    字段说明：
    - `emit`: 节点与服务层事件发射回调（推送 `node_start` / `node_end` / `route_decision` 等）；
    - `classifier`: 本地分类器实例（`LocalClassifier` 或 `FakeClassifier`）；
    - `vlm`: 云端视觉模型客户端（`LiveVLM` / `MockVLM` / `ReplayVLM` / `OffVLM` / `FailingVLM`）；
    - `gpu_sem`: 串行化 GPU 推理访问的异步信号量（D7，默认 `Semaphore(1)`）；
    - `repo`: SQLite 检测记录仓储实例（未配置或 `use_cache=False` 时跳过查缓存）；
    - `settings`: 全局运行配置实例；
    - `use_cache`: 是否启用缓存查询（A7：离线评测传 `False`）；
    - `started_perf`: 外层 `time.perf_counter()` 起始时间戳（供缓存命中计算墙钟 `total_ms`）。
    """

    emit: EmitCallback = _noop_emit
    classifier: ClassifierProtocol | None = None
    vlm: VLMClient | None = None
    gpu_sem: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))
    repo: DetectionRepoProtocol | None = None
    settings: Settings = field(default_factory=Settings)
    use_cache: bool = True
    started_perf: float | None = None


def make_runnable_config(ctx: RunContext) -> dict[str, dict[str, RunContext]]:
    """构造传入 `graph.ainvoke(state, config=...)` 的标准 `configurable.ctx` 字典。"""
    return {"configurable": {"ctx": ctx}}


def get_ctx(config: Mapping[str, Any] | None) -> RunContext:
    """从 LangGraph 节点 `config` 参数中安全提取 `configurable.ctx`（对齐 T30 spike）。"""
    if not isinstance(config, Mapping):
        raise RuntimeError("LangGraph 节点未收到有效的 config 映射，无法读取 configurable.ctx")

    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping) or "ctx" not in configurable:
        raise RuntimeError(
            "config['configurable']['ctx'] 缺失，请通过 make_runnable_config(ctx) 注入"
        )

    ctx = configurable["ctx"]
    if ctx is None:
        raise RuntimeError("config['configurable']['ctx'] 不能为 None")
    return ctx  # type: ignore[no-any-return]
