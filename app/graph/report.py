"""检测结果与报告模板组装纯函数模块（对齐 SPEC §6.4 与 ARCHITECTURE A13/§6.3）。

本模块严禁包含任何 IO、网络、数据库、工具层或 Web/LangGraph 框架导入。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from app.graph.fusion import confidence
from app.schemas import (
    ArtifactRef,
    CostInfo,
    DetectionResult,
    EvidenceItem,
    Fusion,
    LocalModelResult,
    LocalModelScore,
    MetadataResult,
    MetadataScore,
    NodeTrace,
    ReasonItem,
    RouteType,
    ScoresBreakdown,
    TimingInfo,
    VLMFinding,
    VLMResult,
    VLMScore,
)

_SEVERITY_RANK: dict[str, int] = {"high": 0, "medium": 1, "low": 2}


class ReportConfigProtocol(Protocol):
    """`build_result()` 所需的最小配置契约（兼容 `PipelineConfig`）。"""

    @property
    def hi(self) -> float: ...

    @property
    def lo(self) -> float: ...

    @property
    def w_local(self) -> float: ...

    @property
    def w_vlm(self) -> float: ...

    @property
    def price_in(self) -> float: ...

    @property
    def price_out(self) -> float: ...


def _pick_primary_finding(findings: Sequence[VLMFinding]) -> VLMFinding | None:
    """按严重程度 `high > medium > low` 选出最具代表性的 VLM 发现项。"""
    if not findings:
        return None
    return min(findings, key=lambda item: _SEVERITY_RANK.get(item.severity, 99))


def _build_reasons(
    *,
    fusion: Fusion,
    cfg: ReportConfigProtocol,
    metadata_result: MetadataResult | None,
    local_result: LocalModelResult | None,
    vlm_result: VLMResult | None,
) -> list[ReasonItem]:
    """按各信息来源生成可解释理由列表（metadata 权重固定为 0）。"""
    reasons: list[ReasonItem] = []

    has_hard_trace = bool(metadata_result is not None and metadata_result.generator_trace)
    if local_result is not None and vlm_result is not None and not has_hard_trace:
        eff_w_local, eff_w_vlm = cfg.w_local, cfg.w_vlm
    elif local_result is not None and not has_hard_trace:
        eff_w_local, eff_w_vlm = 1.0, 0.0
    elif vlm_result is not None and not has_hard_trace:
        eff_w_local, eff_w_vlm = 0.0, 1.0
    else:
        eff_w_local, eff_w_vlm = 0.0, 0.0

    if local_result is not None:
        prob = local_result.fake_prob
        if prob >= cfg.hi:
            local_text = f"本地检测器给出高伪造概率 {prob:.2f}（>= {cfg.hi:.2f}）"
        elif prob <= cfg.lo:
            local_text = f"本地检测器给出低伪造概率 {prob:.2f}（<= {cfg.lo:.2f}）"
        else:
            local_text = f"本地检测器给出伪造概率 {prob:.2f}，处于模糊区间"
        reasons.append(
            ReasonItem(source="local_model", text=local_text, weight=eff_w_local)
        )

    if vlm_result is not None:
        primary = _pick_primary_finding(vlm_result.findings)
        if primary is not None:
            vlm_text = f"[{primary.category}/{primary.severity}] {primary.description}"
        else:
            vlm_text = vlm_result.summary
        reasons.append(ReasonItem(source="vlm", text=vlm_text, weight=eff_w_vlm))

    if metadata_result is not None:
        if metadata_result.generator_trace:
            meta_text = f"发现生成器硬证据：{metadata_result.generator_trace}"
        elif metadata_result.has_exif:
            cam = metadata_result.camera_make_model or "未知相机"
            meta_text = f"未发现生成器痕迹；存在 EXIF（{cam}，可伪造，不作判据）"
        else:
            meta_text = "未发现生成器痕迹；无 EXIF（社交平台常见，不作判据）"
        reasons.append(ReasonItem(source="metadata", text=meta_text, weight=0.0))

    if fusion.degraded:
        reasons.append(
            ReasonItem(
                source="system",
                text="部分检测分支不可用或已跳过，已触发降级策略",
                weight=0.0,
            )
        )

    return reasons


def _build_report_text(
    *,
    fusion: Fusion,
    route: RouteType,
    route_reason: str,
    metadata_result: MetadataResult | None,
    vlm_result: VLMResult | None,
) -> str:
    """使用确定性模板拼装可读中文结论报告（D5：不额外调用 LLM）。"""
    if fusion.label == "fake":
        verdict_cn = "疑似 AI 生成"
    elif fusion.label == "real":
        verdict_cn = "倾向真实拍摄"
    else:
        verdict_cn = "结果存疑，建议人工复核"

    conf = confidence(fusion.fake_score)
    parts = [
        f"综合结论：{verdict_cn}（伪造分 {fusion.fake_score:.2f}，置信度 {conf:.2f}）。",
        f"路由路径：{route}（{route_reason}）。",
    ]
    if metadata_result is not None and metadata_result.generator_trace:
        parts.append(f"命中元数据硬证据：{metadata_result.generator_trace}。")
    if fusion.degraded:
        parts.append("注意：部分检测分支降级，结论仅基于可用信号。")
    if vlm_result is not None and vlm_result.summary:
        parts.append(f"视觉审查摘要：{vlm_result.summary}")
    return "".join(parts)


def _build_cost(vlm_result: VLMResult | None, cfg: ReportConfigProtocol) -> CostInfo:
    """汇总 VLM 调用次数、token 用量与估算成本（USD）。"""
    if vlm_result is None:
        return CostInfo(vlm_calls=0, input_tokens=0, output_tokens=0, est_cost_usd=0.0)

    est_cost = (
        vlm_result.input_tokens * cfg.price_in + vlm_result.output_tokens * cfg.price_out
    ) / 1_000_000.0
    return CostInfo(
        vlm_calls=1,
        input_tokens=vlm_result.input_tokens,
        output_tokens=vlm_result.output_tokens,
        est_cost_usd=round(est_cost, 8),
    )


def build_timing(
    trace: Sequence[NodeTrace],
    *,
    total_ms: int | None = None,
) -> TimingInfo:
    """从节点 trace 汇总各内层节点耗时，并支持注入外层端到端真实墙钟总耗时。

    - `per_node_ms`：由 `@traced` 产出的 `trace` 同源汇总各节点自身耗时；
    - `total_ms`：优先采用外层传入的真实墙钟总耗时（兼容并行扇出、A10 缓存命中与评测回放），
      未传入时以 `sum(per_node_ms.values())` 兜底。
    """
    per_node_ms: dict[str, int] = {}
    for item in trace:
        node_key = item.node.value if hasattr(item.node, "value") else str(item.node)
        per_node_ms[node_key] = per_node_ms.get(node_key, 0) + item.elapsed_ms
    resolved_total_ms = sum(per_node_ms.values()) if total_ms is None else total_ms
    return TimingInfo(total_ms=resolved_total_ms, per_node_ms=per_node_ms)


def build_result(
    *,
    task_id: str,
    fusion: Fusion,
    route: RouteType,
    route_reason: str,
    pipeline_version: str,
    cfg: ReportConfigProtocol,
    metadata_result: MetadataResult | None = None,
    local_result: LocalModelResult | None = None,
    vlm_result: VLMResult | None = None,
    artifacts: Sequence[ArtifactRef] = (),
    trace: Sequence[NodeTrace] = (),
    total_ms: int | None = None,
    cache_hit: bool = False,
) -> DetectionResult:
    """组装最终 `DetectionResult`（严格对齐 SPEC §6.4 与 ARCHITECTURE A13）。"""
    scores = ScoresBreakdown(
        metadata=(
            MetadataScore(
                has_exif=metadata_result.has_exif,
                generator_trace=metadata_result.generator_trace,
            )
            if metadata_result is not None
            else None
        ),
        local_model=(
            LocalModelScore(
                model_id=local_result.model_id,
                fake_prob=local_result.fake_prob,
                latency_ms=local_result.latency_ms,
                precision=local_result.precision,
            )
            if local_result is not None
            else None
        ),
        vlm=(
            VLMScore(
                model=vlm_result.model,
                suspicion=vlm_result.suspicion,
                prompt_variant=vlm_result.prompt_variant,
            )
            if vlm_result is not None
            else None
        ),
    )

    evidence = (
        []
        if route == "short_circuit"
        else [EvidenceItem(type=a.kind, url=a.url, note=a.note) for a in artifacts]
    )

    reasons = _build_reasons(
        fusion=fusion,
        cfg=cfg,
        metadata_result=metadata_result,
        local_result=local_result,
        vlm_result=vlm_result,
    )
    report_text = _build_report_text(
        fusion=fusion,
        route=route,
        route_reason=route_reason,
        metadata_result=metadata_result,
        vlm_result=vlm_result,
    )

    return DetectionResult(
        task_id=task_id,
        label=fusion.label,
        fake_score=fusion.fake_score,
        confidence=confidence(fusion.fake_score),
        route=route,
        route_reason=route_reason,
        cache_hit=cache_hit,
        degraded=fusion.degraded,
        scores=scores,
        reasons=reasons,
        evidence=evidence,
        report=report_text,
        cost=_build_cost(vlm_result, cfg),
        timing=build_timing(trace, total_ms=total_ms),
        pipeline_version=pipeline_version,
    )
