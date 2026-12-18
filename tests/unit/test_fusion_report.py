"""`app.graph.report` 报告组装纯函数及纯函数模块零 IO 导入测试（T31）。

路由与融合规则的表驱动测试已集中于 `tests/unit/test_fusion.py`（T32）。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import PipelineConfig
from app.graph.fusion import decide_route, fuse
from app.graph.report import build_result, build_timing
from app.schemas import (
    ArtifactRef,
    DetectionResult,
    LocalModelResult,
    MetadataResult,
    NodeName,
    NodeTrace,
    Result,
    VLMFinding,
    VLMResult,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_cfg() -> PipelineConfig:
    return PipelineConfig(
        hi=0.92,
        lo=0.08,
        w_local=0.6,
        w_vlm=0.4,
        label_fake_ge=0.65,
        label_real_le=0.35,
        prompt_variant="blind",
        price_in=1.0,
        price_out=2.0,
    )


def _local(prob: float) -> LocalModelResult:
    return LocalModelResult(
        model_id="Organika/sdxl-detector",
        fake_prob=prob,
        device="cuda",
        precision="fp16",
        latency_ms=87,
    )


def _vlm(suspicion: float, findings: list[VLMFinding] | None = None) -> VLMResult:
    return VLMResult(
        model="qwen3-vl-plus",
        prompt_variant="blind",
        suspicion=suspicion,
        findings=(
            [VLMFinding(category="hands", description="右手呈现六指畸形", severity="high")]
            if findings is None
            else findings
        ),
        summary="手部结构存在明显畸形",
        input_tokens=1450,
        output_tokens=210,
        latency_ms=5900,
    )


def test_build_result_matches_spec_6_4_example() -> None:
    """对 SPEC §6.4 示例输入组装 Result，并验证字段结构与 round-trip 一致性。"""
    cfg = _default_cfg()
    meta = MetadataResult(has_exif=False, generator_trace=None)
    local_res = _local(0.55)
    vlm_res = _vlm(0.88)

    route, route_reason = decide_route(meta, local_res, force_deep=False, hi=cfg.hi, lo=cfg.lo)
    assert route == "deep"

    fusion = fuse(meta, local_res, vlm_res, route, cfg)
    assert fusion.label == "fake"
    assert fusion.fake_score == pytest.approx(0.6 * 0.55 + 0.4 * 0.88)

    artifacts = [
        ArtifactRef(
            kind="ela_heatmap",
            path="data/artifacts/01JTEST/ela.png",
            url="/artifacts/01JTEST/ela.png",
            note="ELA 对重压缩图可靠性有限",
        ),
        ArtifactRef(
            kind="fft_spectrum",
            path="data/artifacts/01JTEST/fft.png",
            url="/artifacts/01JTEST/fft.png",
            note="仅供参考，不参与打分",
        ),
    ]
    trace = [
        NodeTrace(node=NodeName.INTAKE, status="ok", started_at=1.0, elapsed_ms=12),
        NodeTrace(node=NodeName.METADATA_TOOL, status="ok", started_at=2.0, elapsed_ms=5),
        NodeTrace(node=NodeName.LOCAL_CLASSIFIER, status="ok", started_at=2.0, elapsed_ms=87),
        NodeTrace(node=NodeName.ROUTER, status="ok", started_at=3.0, elapsed_ms=1),
        NodeTrace(node=NodeName.ARTIFACT_TOOL, status="ok", started_at=3.1, elapsed_ms=310),
        NodeTrace(node=NodeName.VLM_REVIEW, status="ok", started_at=3.1, elapsed_ms=5900),
        NodeTrace(node=NodeName.SYNTHESIZER, status="ok", started_at=9.0, elapsed_ms=3),
    ]

    result = build_result(
        task_id="01JTEST",
        fusion=fusion,
        route=route,
        route_reason=route_reason,
        pipeline_version="v0.1+8a3f2c",
        cfg=cfg,
        metadata_result=meta,
        local_result=local_res,
        vlm_result=vlm_res,
        artifacts=artifacts,
        trace=trace,
        total_ms=6420,
        cache_hit=False,
    )

    assert isinstance(result, Result)
    payload = result.model_dump(mode="json")
    assert set(payload.keys()) == set(DetectionResult.model_fields.keys())
    assert payload["label"] == "fake"
    assert payload["route"] == "deep"
    assert payload["degraded"] is False
    assert payload["scores"]["metadata"] == {"has_exif": False, "generator_trace": None}
    assert payload["scores"]["local_model"]["fake_prob"] == 0.55
    assert payload["scores"]["vlm"]["suspicion"] == 0.88
    assert len(payload["evidence"]) == 2
    assert any(r["source"] == "vlm" and "[hands/high]" in r["text"] for r in payload["reasons"])
    assert any(r["source"] == "metadata" and r["weight"] == 0.0 for r in payload["reasons"])
    assert payload["cost"]["vlm_calls"] == 1
    assert payload["cost"]["input_tokens"] == 1450
    assert payload["cost"]["output_tokens"] == 210
    assert payload["timing"]["total_ms"] == 6420
    assert payload["timing"]["per_node_ms"] == {
        "intake": 12,
        "metadata_tool": 5,
        "local_classifier": 87,
        "router": 1,
        "artifact_tool": 310,
        "vlm_review": 5900,
        "synthesizer": 3,
    }
    assert Result.model_validate(payload) == result


def test_build_timing_per_node_ms_and_wall_clock_total() -> None:
    """独立验证各内层节点用时汇总（per_node_ms）与外层真实墙钟总耗时（total_ms）衔接。"""
    deep_trace = [
        NodeTrace(node=NodeName.INTAKE, status="ok", started_at=10.0, elapsed_ms=12),
        NodeTrace(node=NodeName.METADATA_TOOL, status="ok", started_at=10.02, elapsed_ms=5),
        NodeTrace(node=NodeName.LOCAL_CLASSIFIER, status="ok", started_at=10.02, elapsed_ms=87),
        NodeTrace(node=NodeName.ROUTER, status="ok", started_at=10.11, elapsed_ms=1),
        NodeTrace(node=NodeName.ARTIFACT_TOOL, status="ok", started_at=10.12, elapsed_ms=310),
        NodeTrace(
            node=NodeName.VLM_REVIEW,
            status="error",
            started_at=10.12,
            elapsed_ms=5900,
            error="VLMError: timeout",
        ),
        NodeTrace(node=NodeName.SYNTHESIZER, status="ok", started_at=16.03, elapsed_ms=3),
    ]

    # 1) 外层传入真实墙钟总耗时（并行扇出 + 图调度开销，不同于单节点线性累加和 6318）
    wall_timing = build_timing(deep_trace, total_ms=6025)
    assert wall_timing.total_ms == 6025
    assert wall_timing.per_node_ms == {
        "intake": 12,
        "metadata_tool": 5,
        "local_classifier": 87,
        "router": 1,
        "artifact_tool": 310,
        "vlm_review": 5900,
        "synthesizer": 3,
    }

    # 2) 未传 total_ms 时，回退为各内层节点耗时之和；同名节点出现多次时自动累加
    fallback_timing = build_timing(
        [
            *deep_trace,
            NodeTrace(node=NodeName.VLM_REVIEW, status="skipped", started_at=16.1, elapsed_ms=2),
        ]
    )
    assert fallback_timing.per_node_ms["vlm_review"] == 5902
    assert fallback_timing.total_ms == 6320

    # 3) A10 缓存命中 / 空 trace 场景：外层墙钟耗时独立生效
    cache_hit_timing = build_timing(
        [NodeTrace(node=NodeName.INTAKE, status="ok", started_at=20.0, elapsed_ms=4)],
        total_ms=7,
    )
    assert cache_hit_timing.total_ms == 7
    assert cache_hit_timing.per_node_ms == {"intake": 4}

    empty_timing = build_timing((), total_ms=0)
    assert empty_timing.total_ms == 0
    assert empty_timing.per_node_ms == {}

    # 4) 非法负数墙钟耗时应触发 schema 校验异常
    with pytest.raises(ValidationError):
        build_timing((), total_ms=-1)


def test_build_result_short_circuit_omits_vlm_and_evidence() -> None:
    """short_circuit 路径下 vlm 为 None、evidence 为空列表且成本为 0。"""
    cfg = _default_cfg()
    meta = MetadataResult(has_exif=False, generator_trace="png_chunk:parameters")
    local_res = _local(0.96)
    route, reason = decide_route(meta, local_res, force_deep=False, hi=cfg.hi, lo=cfg.lo)
    fusion = fuse(meta, local_res, None, route, cfg)

    result = build_result(
        task_id="01JFAST",
        fusion=fusion,
        route=route,
        route_reason=reason,
        pipeline_version="v0.1+8a3f2c",
        cfg=cfg,
        metadata_result=meta,
        local_result=local_res,
    )
    assert result.scores.vlm is None
    assert result.evidence == []
    assert result.cost.vlm_calls == 0
    assert result.cost.est_cost_usd == 0.0


def test_build_result_degraded_and_finding_priority() -> None:
    """验证降级时追加 system 理由，且 VLM 多条 finding 按 high > medium > low 择优展示。"""
    cfg = _default_cfg()
    meta = MetadataResult(has_exif=True, camera_make_model="Canon EOS R5")

    # 1) 降级分支（VLM 缺失）
    degraded_fusion = fuse(meta, _local(0.50), None, "deep", cfg)
    degraded_res = build_result(
        task_id="01JDEG",
        fusion=degraded_fusion,
        route="deep",
        route_reason="local fake_prob=0.50 in ambiguous range (0.08, 0.92)",
        pipeline_version="v0.1+8a3f2c",
        cfg=cfg,
        metadata_result=meta,
        local_result=_local(0.50),
        vlm_result=None,
    )
    assert degraded_res.degraded is True
    assert any(r.source == "system" and r.weight == 0.0 for r in degraded_res.reasons)
    assert any("Canon EOS R5" in r.text for r in degraded_res.reasons if r.source == "metadata")

    # 2) VLM 多条 finding 优先级排序
    multi_vlm = _vlm(
        0.75,
        findings=[
            VLMFinding(category="lighting", description="阴影轻微不一致", severity="low"),
            VLMFinding(category="text", description="招牌文字乱码", severity="high"),
            VLMFinding(category="geometry", description="透视略歪", severity="medium"),
        ],
    )
    ok_fusion = fuse(meta, _local(0.60), multi_vlm, "deep", cfg)
    ok_res = build_result(
        task_id="01JPRI",
        fusion=ok_fusion,
        route="deep",
        route_reason="local fake_prob=0.60 in ambiguous range (0.08, 0.92)",
        pipeline_version="v0.1+8a3f2c",
        cfg=cfg,
        metadata_result=meta,
        local_result=_local(0.60),
        vlm_result=multi_vlm,
    )
    vlm_reasons = [r for r in ok_res.reasons if r.source == "vlm"]
    assert len(vlm_reasons) == 1
    assert vlm_reasons[0].text == "[text/high] 招牌文字乱码"


def test_fusion_and_report_have_no_io_or_framework_imports() -> None:
    """AST 校验 fusion.py 与 report.py 不包含任何 IO/网络/推理/Web 框架导入。"""
    banned = {
        "os",
        "pathlib",
        "io",
        "shutil",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "httpx",
        "openai",
        "PIL",
        "torch",
        "sqlite3",
        "tempfile",
        "glob",
        "fastapi",
        "starlette",
        "langgraph",
    }
    for rel in ("app/graph/fusion.py", "app/graph/report.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & banned), f"{rel} 存在禁止导入: {imported & banned}"
