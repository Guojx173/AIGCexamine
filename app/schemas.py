"""领域模型、SSE 事件 payload 与最终结果 schema（叶子层，见 ARCHITECTURE A1）。

本模块严禁 import fastapi、starlette、langgraph、app.graph、app.services 或 app.api。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 通用类型别名与节点名枚举（前后端共用，见 SPEC 6.3）
# ---------------------------------------------------------------------------

LabelType = Literal["real", "fake", "uncertain"]
RouteType = Literal["short_circuit", "deep"]
PrecisionType = Literal["fp32", "fp16"]
PromptVariantType = Literal["blind", "informed"]
NodeStatusType = Literal["ok", "error", "skipped"]
ArtifactKindType = Literal["ela_heatmap", "fft_spectrum"]
EventType = Literal[
    "task_started",
    "node_start",
    "node_end",
    "route_decision",
    "final",
    "error",
]


class NodeName(StrEnum):
    """LangGraph 7 个固定节点名枚举（前后端与 SSE 事件共用，不得随意改名）。"""

    INTAKE = "intake"
    METADATA_TOOL = "metadata_tool"
    LOCAL_CLASSIFIER = "local_classifier"
    ROUTER = "router"
    ARTIFACT_TOOL = "artifact_tool"
    VLM_REVIEW = "vlm_review"
    SYNTHESIZER = "synthesizer"


# ---------------------------------------------------------------------------
# SPEC 5.1 领域模型（工具产出与节点追踪）
# ---------------------------------------------------------------------------


class ImageInfo(BaseModel):
    """输入图像基础元信息（由 intake 节点填充）。"""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    format: str  # JPEG / PNG / WEBP
    mode: str
    size_bytes: int = Field(ge=0)


class MetadataResult(BaseModel):
    """EXIF 与 PNG text chunk 提取结果（由 metadata_tool 产出）。"""

    has_exif: bool
    camera_make_model: str | None = None
    software: str | None = None
    # 命中即为硬证据，例如 "png_chunk:parameters"、"png_chunk:prompt"、"software:Midjourney"
    generator_trace: str | None = None
    c2pa: Literal["ai_generated", "camera_signed", "absent", "unavailable"] | None = None
    # 软证据文字，仅展示不计分
    notes: list[str] = Field(default_factory=list)


class LocalModelResult(BaseModel):
    """本地视觉分类器推理结果（由 local_classifier 产出）。"""

    model_id: str
    # [0, 1]，“伪造”类原始概率；未校准
    fake_prob: float = Field(ge=0.0, le=1.0)
    device: str  # cuda / cpu
    precision: PrecisionType
    latency_ms: int = Field(ge=0)


class ArtifactRef(BaseModel):
    """ELA / FFT 证据图引用（由 artifact_tool 产出，仅展示不计分）。"""

    kind: ArtifactKindType
    path: str  # 本地文件路径
    url: str  # /artifacts/{task_id}/ela.png
    note: str  # 例如 "ELA 对重压缩图可靠性有限"


class VLMFinding(BaseModel):
    """VLM 视觉审查单条发现项。"""

    category: Literal["lighting", "hands", "text", "texture", "geometry", "other"]
    description: str
    severity: Literal["low", "medium", "high"]


class VLMResult(BaseModel):
    """云端 VLM 结构化审查结果（由 vlm_review 产出）。"""

    model: str
    prompt_variant: PromptVariantType
    # [0, 1]，越大越像 AI 生成
    suspicion: float = Field(ge=0.0, le=1.0)
    findings: list[VLMFinding] = Field(default_factory=list)
    summary: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: int = Field(ge=0)


class NodeTrace(BaseModel):
    """单个节点的执行追踪记录（由 @traced 装饰器追加）。"""

    node: NodeName
    status: NodeStatusType
    started_at: float  # epoch seconds
    elapsed_ms: int = Field(ge=0)
    error: str | None = None


# ---------------------------------------------------------------------------
# SPEC 5.4 确定性融合结果
# ---------------------------------------------------------------------------


class Fusion(BaseModel):
    """规则融合函数 fuse() 的确定性输出。"""

    fake_score: float = Field(ge=0.0, le=1.0)
    label: LabelType
    degraded: bool


# ---------------------------------------------------------------------------
# SPEC 6.4 Result schema（final.result 与 GET /detections/{id} 共用）
# ---------------------------------------------------------------------------


class MetadataScore(BaseModel):
    """结果中的元数据摘要。"""

    has_exif: bool
    generator_trace: str | None = None


class LocalModelScore(BaseModel):
    """结果中的本地模型打分摘要。"""

    model_id: str
    fake_prob: float = Field(ge=0.0, le=1.0)
    latency_ms: int = Field(ge=0)
    precision: PrecisionType


class VLMScore(BaseModel):
    """结果中的 VLM 审查摘要。"""

    model: str
    suspicion: float = Field(ge=0.0, le=1.0)
    prompt_variant: PromptVariantType


class ScoresBreakdown(BaseModel):
    """各路检测信号的分数拆解；未执行或失败的分支为 None。"""

    metadata: MetadataScore | None = None
    local_model: LocalModelScore | None = None
    vlm: VLMScore | None = None


class ReasonItem(BaseModel):
    """单条可解释理由。"""

    source: Literal["metadata", "local_model", "vlm", "system"]
    text: str
    weight: float = Field(ge=0.0, le=1.0)


class EvidenceItem(BaseModel):
    """对外展示的可视化证据图条目。"""

    type: ArtifactKindType
    url: str
    note: str


class CostInfo(BaseModel):
    """单次检测的 VLM 调用与成本统计。"""

    vlm_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    est_cost_usd: float = Field(default=0.0, ge=0.0)


class TimingInfo(BaseModel):
    """整体与分节点耗时（毫秒）。"""

    total_ms: int = Field(ge=0)
    per_node_ms: dict[str, int] = Field(default_factory=dict)


class DetectionResult(BaseModel):
    """最终检测结果模型，严格对齐 SPEC 6.4。"""

    task_id: str
    label: LabelType
    fake_score: float = Field(ge=0.0, le=1.0)
    # max(fake_score, 1 - fake_score)，未校准，非真实概率
    confidence: float = Field(ge=0.0, le=1.0)
    route: RouteType
    route_reason: str
    cache_hit: bool
    degraded: bool
    scores: ScoresBreakdown
    reasons: list[ReasonItem] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    report: str
    cost: CostInfo
    timing: TimingInfo
    pipeline_version: str


# 与 SPEC 6.4 命名保持一致的简短别名
Result = DetectionResult


# ---------------------------------------------------------------------------
# SPEC 6.3 SSE 事件 payload 模型
# ---------------------------------------------------------------------------


class BaseEventPayload(BaseModel):
    """所有 SSE 事件 data 共享的信封字段。"""

    seq: int = Field(ge=0)
    task_id: str
    ts: float


class TaskStartedEvent(BaseEventPayload):
    """event: task_started 的数据体。"""

    image_sha256: str
    force_deep: bool
    pipeline_version: str


class NodeStartEvent(BaseEventPayload):
    """event: node_start 的数据体。"""

    node: NodeName


class NodeEndEvent(BaseEventPayload):
    """event: node_end 的数据体。"""

    node: NodeName
    status: NodeStatusType
    elapsed_ms: int = Field(ge=0)
    summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class RouteThresholds(BaseModel):
    """路由决策事件附带的阈值快照。"""

    hi: float = Field(ge=0.0, le=1.0)
    lo: float = Field(ge=0.0, le=1.0)


class RouteDecisionEvent(BaseEventPayload):
    """event: route_decision 的数据体。"""

    route: RouteType
    reason: str
    thresholds: RouteThresholds
    skipped_nodes: list[NodeName] = Field(default_factory=list)


class FinalEvent(BaseEventPayload):
    """event: final 的数据体。"""

    result: DetectionResult


class ErrorEvent(BaseEventPayload):
    """event: error 的数据体。"""

    code: str
    message: str
