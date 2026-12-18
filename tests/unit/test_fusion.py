"""`app.graph.fusion` 表驱动单元测试（T32，对齐 ARCHITECTURE.md §9 与 SPEC.md §5.3/§5.4）。

覆盖全部路由与融合分支、阈值临界值、降级组合及 A9/D10 阈值嵌套不变量，全程纯内存离线执行。
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.config import PipelineConfig
from app.graph.fusion import confidence, decide_route, fuse
from app.schemas import (
    LabelType,
    LocalModelResult,
    MetadataResult,
    RouteType,
    VLMFinding,
    VLMResult,
)


def _cfg(
    *,
    hi: float = 0.92,
    lo: float = 0.08,
    w_local: float = 0.6,
    w_vlm: float = 0.4,
    label_fake_ge: float = 0.65,
    label_real_le: float = 0.35,
) -> PipelineConfig:
    return PipelineConfig(
        hi=hi,
        lo=lo,
        w_local=w_local,
        w_vlm=w_vlm,
        label_fake_ge=label_fake_ge,
        label_real_le=label_real_le,
    )


def _meta(
    *,
    trace: str | None = None,
    has_exif: bool = False,
    camera: str | None = None,
) -> MetadataResult:
    return MetadataResult(
        has_exif=has_exif,
        camera_make_model=camera,
        generator_trace=trace,
    )


def _local(prob: float) -> LocalModelResult:
    return LocalModelResult(
        model_id="Organika/sdxl-detector",
        fake_prob=prob,
        device="cuda",
        precision="fp16",
        latency_ms=50,
    )


def _vlm(suspicion: float) -> VLMResult:
    return VLMResult(
        model="qwen3-vl-plus",
        prompt_variant="blind",
        suspicion=suspicion,
        findings=[VLMFinding(category="texture", description="纹理异常", severity="medium")],
        summary="存在生成伪影",
        input_tokens=1200,
        output_tokens=180,
        latency_ms=4200,
    )


@dataclass(frozen=True)
class RouteCase:
    """`decide_route` 表驱动测试样例。"""

    case_id: str
    meta: MetadataResult | None
    local_prob: float | None
    force_deep: bool
    expected_route: RouteType
    expected_reason_substr: str
    hi: float = 0.92
    lo: float = 0.08


ROUTE_CASES: tuple[RouteCase, ...] = (
    RouteCase(
        case_id="hard_evidence_png_chunk_overrides_low_prob",
        meta=_meta(trace="png_chunk:parameters"),
        local_prob=0.05,
        force_deep=False,
        expected_route="short_circuit",
        expected_reason_substr="metadata hard evidence: png_chunk:parameters",
    ),
    RouteCase(
        case_id="hard_evidence_overrides_force_deep_and_missing_local",
        meta=_meta(trace="software:Midjourney"),
        local_prob=None,
        force_deep=True,
        expected_route="short_circuit",
        expected_reason_substr="metadata hard evidence: software:Midjourney",
    ),
    RouteCase(
        case_id="force_deep_overrides_high_local_prob",
        meta=_meta(),
        local_prob=0.99,
        force_deep=True,
        expected_route="deep",
        expected_reason_substr="user requested deep forensics",
    ),
    RouteCase(
        case_id="camera_soft_exif_does_not_short_circuit_when_force_deep",
        meta=_meta(has_exif=True, camera="Canon EOS R5"),
        local_prob=0.01,
        force_deep=True,
        expected_route="deep",
        expected_reason_substr="user requested deep forensics",
    ),
    RouteCase(
        case_id="local_none_routes_to_deep",
        meta=_meta(),
        local_prob=None,
        force_deep=False,
        expected_route="deep",
        expected_reason_substr="local classifier unavailable",
    ),
    RouteCase(
        case_id="meta_none_and_local_none_routes_to_deep",
        meta=None,
        local_prob=None,
        force_deep=False,
        expected_route="deep",
        expected_reason_substr="local classifier unavailable",
    ),
    RouteCase(
        case_id="local_prob_at_hi_boundary_short_circuits",
        meta=_meta(),
        local_prob=0.92,
        force_deep=False,
        expected_route="short_circuit",
        expected_reason_substr=">= hi(0.92)",
    ),
    RouteCase(
        case_id="local_prob_above_hi_short_circuits",
        meta=_meta(),
        local_prob=0.99,
        force_deep=False,
        expected_route="short_circuit",
        expected_reason_substr=">= hi(0.92)",
    ),
    RouteCase(
        case_id="local_prob_at_lo_boundary_short_circuits",
        meta=_meta(),
        local_prob=0.08,
        force_deep=False,
        expected_route="short_circuit",
        expected_reason_substr="<= lo(0.08)",
    ),
    RouteCase(
        case_id="local_prob_below_lo_short_circuits",
        meta=_meta(),
        local_prob=0.01,
        force_deep=False,
        expected_route="short_circuit",
        expected_reason_substr="<= lo(0.08)",
    ),
    RouteCase(
        case_id="ambiguous_just_above_lo_routes_to_deep",
        meta=_meta(),
        local_prob=0.0801,
        force_deep=False,
        expected_route="deep",
        expected_reason_substr="in ambiguous range (0.08, 0.92)",
    ),
    RouteCase(
        case_id="ambiguous_just_below_hi_routes_to_deep",
        meta=_meta(),
        local_prob=0.9199,
        force_deep=False,
        expected_route="deep",
        expected_reason_substr="in ambiguous range (0.08, 0.92)",
    ),
)


@pytest.mark.parametrize("case", ROUTE_CASES, ids=[c.case_id for c in ROUTE_CASES])
def test_decide_route_table(case: RouteCase) -> None:
    """表驱动验证 `decide_route` 全部优先级与阈值边界。"""
    local_res = _local(case.local_prob) if case.local_prob is not None else None
    route, reason = decide_route(
        case.meta,
        local_res,
        force_deep=case.force_deep,
        hi=case.hi,
        lo=case.lo,
    )
    assert route == case.expected_route
    assert case.expected_reason_substr in reason


@dataclass(frozen=True)
class FuseCase:
    """`fuse` 表驱动测试样例。"""

    case_id: str
    meta: MetadataResult | None
    local_prob: float | None
    vlm_suspicion: float | None
    route: RouteType
    expected_score: float
    expected_label: LabelType
    expected_degraded: bool


FUSE_CASES: tuple[FuseCase, ...] = (
    # 1) 硬证据分支
    FuseCase(
        case_id="hard_evidence_short_circuit",
        meta=_meta(trace="png_chunk:parameters"),
        local_prob=0.10,
        vlm_suspicion=None,
        route="short_circuit",
        expected_score=0.99,
        expected_label="fake",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="hard_evidence_overrides_low_scores_on_deep",
        meta=_meta(trace="png_chunk:workflow"),
        local_prob=0.02,
        vlm_suspicion=0.05,
        route="deep",
        expected_score=0.99,
        expected_label="fake",
        expected_degraded=False,
    ),
    # 2) short_circuit 快路径分支（含防御性降级）
    FuseCase(
        case_id="short_circuit_fake_at_hi_boundary",
        meta=_meta(),
        local_prob=0.92,
        vlm_suspicion=None,
        route="short_circuit",
        expected_score=0.92,
        expected_label="fake",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="short_circuit_real_at_lo_boundary",
        meta=_meta(has_exif=True, camera="SONY ILCE-7M3"),
        local_prob=0.08,
        vlm_suspicion=None,
        route="short_circuit",
        expected_score=0.08,
        expected_label="real",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="short_circuit_defensive_local_none_with_vlm",
        meta=_meta(),
        local_prob=None,
        vlm_suspicion=0.80,
        route="short_circuit",
        expected_score=0.80,
        expected_label="fake",
        expected_degraded=True,
    ),
    FuseCase(
        case_id="short_circuit_defensive_both_none",
        meta=None,
        local_prob=None,
        vlm_suspicion=None,
        route="short_circuit",
        expected_score=0.50,
        expected_label="uncertain",
        expected_degraded=True,
    ),
    # 3) deep 两路齐全：覆盖 fake / uncertain / real 及精确标签临界值（0.65 / 0.35）
    FuseCase(
        case_id="deep_both_present_spec_6_4_weighted_fake",
        meta=_meta(),
        local_prob=0.55,
        vlm_suspicion=0.88,
        route="deep",
        expected_score=0.682,
        expected_label="fake",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="deep_both_present_exact_fake_boundary_0_65",
        meta=_meta(),
        local_prob=0.65,
        vlm_suspicion=0.65,
        route="deep",
        expected_score=0.65,
        expected_label="fake",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="deep_both_present_ieee754_drift_at_fake_boundary_0_65",
        meta=_meta(),
        local_prob=0.59,
        vlm_suspicion=0.74,
        route="deep",
        expected_score=0.65,
        expected_label="fake",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="deep_both_present_just_below_fake_boundary_uncertain",
        meta=_meta(),
        local_prob=0.64,
        vlm_suspicion=0.65,
        route="deep",
        expected_score=0.644,
        expected_label="uncertain",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="deep_both_present_mid_uncertain_0_50",
        meta=_meta(),
        local_prob=0.50,
        vlm_suspicion=0.50,
        route="deep",
        expected_score=0.50,
        expected_label="uncertain",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="deep_both_present_just_above_real_boundary_uncertain",
        meta=_meta(),
        local_prob=0.36,
        vlm_suspicion=0.35,
        route="deep",
        expected_score=0.356,
        expected_label="uncertain",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="deep_both_present_exact_real_boundary_0_35",
        meta=_meta(),
        local_prob=0.25,
        vlm_suspicion=0.50,
        route="deep",
        expected_score=0.35,
        expected_label="real",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="deep_both_present_ieee754_drift_at_real_boundary_0_35",
        meta=_meta(),
        local_prob=0.05,
        vlm_suspicion=0.80,
        route="deep",
        expected_score=0.35,
        expected_label="real",
        expected_degraded=False,
    ),
    FuseCase(
        case_id="deep_both_present_clearly_real",
        meta=_meta(),
        local_prob=0.15,
        vlm_suspicion=0.10,
        route="deep",
        expected_score=0.13,
        expected_label="real",
        expected_degraded=False,
    ),
    # 4) deep 仅 local（VLM 失败或 VLM_MODE=off 降级）
    FuseCase(
        case_id="deep_only_local_fake_at_boundary_degraded",
        meta=_meta(),
        local_prob=0.65,
        vlm_suspicion=None,
        route="deep",
        expected_score=0.65,
        expected_label="fake",
        expected_degraded=True,
    ),
    FuseCase(
        case_id="deep_only_local_uncertain_degraded",
        meta=_meta(),
        local_prob=0.50,
        vlm_suspicion=None,
        route="deep",
        expected_score=0.50,
        expected_label="uncertain",
        expected_degraded=True,
    ),
    FuseCase(
        case_id="deep_only_local_real_at_boundary_degraded",
        meta=_meta(),
        local_prob=0.35,
        vlm_suspicion=None,
        route="deep",
        expected_score=0.35,
        expected_label="real",
        expected_degraded=True,
    ),
    # 5) deep 仅 vlm（本地分类器失败降级）
    FuseCase(
        case_id="deep_only_vlm_fake_degraded",
        meta=_meta(),
        local_prob=None,
        vlm_suspicion=0.85,
        route="deep",
        expected_score=0.85,
        expected_label="fake",
        expected_degraded=True,
    ),
    FuseCase(
        case_id="deep_only_vlm_real_degraded",
        meta=_meta(),
        local_prob=None,
        vlm_suspicion=0.20,
        route="deep",
        expected_score=0.20,
        expected_label="real",
        expected_degraded=True,
    ),
    # 6) deep 两路全部失败
    FuseCase(
        case_id="deep_both_none_returns_0_5_uncertain_degraded",
        meta=_meta(),
        local_prob=None,
        vlm_suspicion=None,
        route="deep",
        expected_score=0.50,
        expected_label="uncertain",
        expected_degraded=True,
    ),
)


@pytest.mark.parametrize("case", FUSE_CASES, ids=[c.case_id for c in FUSE_CASES])
def test_fuse_table(case: FuseCase) -> None:
    """表驱动验证 `fuse` 的硬证据、快路径、深路径加权融合、三类降级及三种标签边界。"""
    cfg = _cfg()
    local_res = _local(case.local_prob) if case.local_prob is not None else None
    vlm_res = _vlm(case.vlm_suspicion) if case.vlm_suspicion is not None else None

    result = fuse(case.meta, local_res, vlm_res, case.route, cfg)
    assert result.fake_score == pytest.approx(case.expected_score)
    assert result.label == case.expected_label
    assert result.degraded is case.expected_degraded


@pytest.mark.parametrize(
    ("fake_score", "expected_conf"),
    [
        (0.0, 1.0),
        (0.15, 0.85),
        (0.35, 0.65),
        (0.50, 0.50),
        (0.65, 0.65),
        (0.87, 0.87),
        (1.0, 1.0),
        (-0.25, 1.0),
        (1.25, 1.0),
    ],
)
def test_confidence_table(fake_score: float, expected_conf: float) -> None:
    """表驱动验证 `confidence()` 对称公式与越界输入钳制。"""
    assert confidence(fake_score) == pytest.approx(expected_conf)


@pytest.mark.parametrize(
    ("lo", "hi"),
    [
        (0.02, 0.75),
        (0.08, 0.92),
        (0.25, 0.75),
        (0.25, 0.97),
    ],
)
def test_a9_d10_short_circuit_never_produces_uncertain(lo: float, hi: float) -> None:
    """验证 SPEC D10 / ARCHITECTURE A9：满足阈值嵌套时，short_circuit 结论绝不会是 uncertain。"""
    cfg = _cfg(lo=lo, hi=hi, label_real_le=0.35, label_fake_ge=0.65)
    for prob in (0.0, lo, hi, 1.0):
        local_res = _local(prob)
        route, _ = decide_route(_meta(), local_res, force_deep=False, hi=cfg.hi, lo=cfg.lo)
        assert route == "short_circuit"
        fusion = fuse(_meta(), local_res, None, route, cfg)
        assert fusion.label in {"real", "fake"}
        assert fusion.degraded is False
