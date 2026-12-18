"""LangGraph 图状态定义（见 SPEC 5.1 与 ARCHITECTURE A1）。

仅定义 ForensicState TypedDict，全部 Pydantic 领域模型统一从 app.schemas 导入。
"""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal, TypedDict

from app.schemas import (
    ArtifactRef,
    ImageInfo,
    LocalModelResult,
    MetadataResult,
    NodeTrace,
    VLMResult,
)


class ForensicState(TypedDict, total=False):
    """鉴伪状态机共享状态。

    规则：
    1. 并行节点只写各自独占的 key；多节点共写的 key（artifacts/errors/trace）使用 add reducer。
    2. 工具失败不抛出：写入 errors，对应结果 key 保持 None。
    3. verdict 只由 synthesizer 或 intake（缓存命中回填）写入。
    """

    # ---- 输入（API/CLI 写入，之后只读）----
    task_id: str
    image_path: str
    image_sha256: str
    force_deep: bool
    cfg: dict[str, Any]  # PipelineConfig 快照字典，保证可复现

    # ---- intake ----
    image_info: ImageInfo
    cache_hit: bool

    # ---- 快路径（两个并行节点各写各的 key，无冲突）----
    metadata_result: MetadataResult | None
    local_result: LocalModelResult | None

    # ---- router ----
    route: Literal["short_circuit", "deep"]
    route_reason: str  # 例如 "local fake_prob=0.97 >= hi(0.92)"

    # ---- 深路径（并行；artifacts 用 reducer 追加）----
    artifacts: Annotated[list[ArtifactRef], add]
    vlm_result: VLMResult | None

    # ---- synthesizer（唯一写入者，缓存命中时由 intake 回填）----
    verdict: dict[str, Any] | None  # 对应 SPEC 6.4 Result schema
    degraded: bool

    # ---- 可观测性（所有节点追加）----
    errors: Annotated[list[dict[str, Any]], add]  # {"node", "type", "message"}
    trace: Annotated[list[NodeTrace], add]
