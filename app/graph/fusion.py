"""路由决策与规则融合纯函数模块（对齐 SPEC §5.3/§5.4 与 ARCHITECTURE §6.3）。

本模块严禁包含任何 IO、网络、数据库、工具层或 Web/LangGraph 框架导入。
"""

from __future__ import annotations

from typing import Protocol

from app.schemas import (
    Fusion,
    LabelType,
    LocalModelResult,
    MetadataResult,
    RouteType,
    VLMResult,
)


class FusionConfigProtocol(Protocol):
    """`fuse()` 所需的最小配置契约（兼容 `PipelineConfig` 及等价只读配置对象）。"""

    @property
    def w_local(self) -> float: ...

    @property
    def w_vlm(self) -> float: ...

    @property
    def label_fake_ge(self) -> float: ...

    @property
    def label_real_le(self) -> float: ...


def confidence(fake_score: float) -> float:
    """计算未校准置信度 `max(fake_score, 1 - fake_score)`（SPEC §5.4）。"""
    clamped = min(1.0, max(0.0, float(fake_score)))
    return max(clamped, 1.0 - clamped)


def decide_route( 
    meta: MetadataResult | None,
    local: LocalModelResult | None,
    force_deep: bool,
    hi: float,
    lo: float,
) -> tuple[RouteType, str]:
    """根据元数据硬证据、强制深度开关与本地模型概率决定路由路径（SPEC §5.3）。"""
    if meta is not None and meta.generator_trace:
        return "short_circuit", f"metadata hard evidence: {meta.generator_trace}"
    if force_deep:
        return "deep", "user requested deep forensics"
    if local is None:
        return "deep", "local classifier unavailable"

    p = local.fake_prob
    if p >= hi:
        return "short_circuit", f"local fake_prob={p:.2f} >= hi({hi})"
    if p <= lo:
        return "short_circuit", f"local fake_prob={p:.2f} <= lo({lo})"
    return "deep", f"local fake_prob={p:.2f} in ambiguous range ({lo}, {hi})"


def fuse(
    meta: MetadataResult | None,
    local: LocalModelResult | None,
    vlm: VLMResult | None,
    route: RouteType,
    cfg: FusionConfigProtocol,
) -> Fusion:
    """确定性融合各分支检测信号并输出最终标签与降级标记（SPEC §5.4）。"""
    # 1) 元数据硬证据直接判定伪造
    if meta is not None and meta.generator_trace:
        return Fusion(fake_score=0.99, label="fake", degraded=False)

    # 2) 快路径 / 深路径分数计算
    if route == "short_circuit":
        if local is not None:
            score = local.fake_prob
            degraded = False
        elif vlm is not None:
            score = vlm.suspicion
            degraded = True
        else:
            return Fusion(fake_score=0.5, label="uncertain", degraded=True)
    else:  # deep
        if local is not None and vlm is not None:
            score = cfg.w_local * local.fake_prob + cfg.w_vlm * vlm.suspicion
            degraded = False
        elif local is not None:
            # VLM 失败或 VLM_MODE=off 走降级路径
            score = local.fake_prob
            degraded = True
        elif vlm is not None:
            # 本地分类器失败走降级路径
            score = vlm.suspicion
            degraded = True
        else:
            # 全部模型分支均失败
            return Fusion(fake_score=0.5, label="uncertain", degraded=True)

    # 取小数点后 5 位消除 IEEE 754 二进制浮点尾数漂移（如 0.6*0.59 + 0.4*0.74 = 0.6499999999999999）
    clamped_score = round(min(1.0, max(0.0, float(score))), 5)
    label: LabelType
    if clamped_score >= cfg.label_fake_ge:
        label = "fake"
    elif clamped_score <= cfg.label_real_le:
        label = "real"
    else:
        label = "uncertain"

    return Fusion(fake_score=clamped_score, label=label, degraded=degraded)
