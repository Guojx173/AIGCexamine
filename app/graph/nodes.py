"""LangGraph 七个核心鉴伪节点实现（对齐 SPEC §5.2/§6.3/§6.4 与 ARCHITECTURE §5.1/§6.3）。

节点读写契约（严格遵守单写者与并行无冲突原则）：
1. `intake`:
   - 读: `image_path`, `image_sha256`, `force_deep`, `cfg`（命中回填时读 `task_id`）
   - 写: `image_info`, `cache_hit`，以及缓存命中时按 A10 回填的 `verdict`
2. `metadata_tool`:
   - 读: `image_path`
   - 写: `metadata_result`
3. `local_classifier`:
   - 读: `image_path`
   - 写: `local_result`（严格先获取 `ctx.gpu_sem`，再进入 `asyncio.to_thread`）
4. `router`:
   - 读: `metadata_result`, `local_result`, `force_deep`, `cfg`
   - 写: `route`, `route_reason`（并在节点体内部额外发出 `route_decision` 事件，A12）
5. `artifact_tool`:
   - 读: `image_path`, `task_id`
   - 写: `artifacts`
6. `vlm_review`:
   - 读: `image_path`, `image_sha256`, `cfg`
   - 写: `vlm_result`（`VLM_MODE=off` / `OffVLM` 时抛 `NodeSkipped` 写 `None` 且不计 `errors`）
7. `synthesizer`:
   - 读: `task_id`, `metadata_result`, `local_result`, `vlm_result`, `route`, `route_reason`,
        `artifacts`, `trace`, `cfg`
   - 写: `verdict`, `degraded`
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from app.config import PipelineConfig, Settings, pipeline_version
from app.graph.context import RunContext, get_ctx
from app.graph.fusion import decide_route, fuse
from app.graph.report import build_result
from app.graph.state import ForensicState
from app.graph.tracing import NodeSkipped, traced
from app.schemas import (
    ArtifactRef,
    CostInfo,
    DetectionResult,
    ImageInfo,
    LocalModelResult,
    MetadataResult,
    NodeName,
    NodeTrace,
    RouteType,
    TimingInfo,
    VLMResult,
)
from app.tools import artifacts, images, metadata
from app.tools.vlm import VLMError

logger = logging.getLogger(__name__)

__all__ = [
    "intake",
    "metadata_tool",
    "local_classifier",
    "router",
    "artifact_tool",
    "vlm_review",
    "synthesizer",
]


# ---------------------------------------------------------------------------
# 内部纯辅助与序列化转换函数
# ---------------------------------------------------------------------------


def _resolve_pipeline_config(state: ForensicState, ctx: RunContext) -> PipelineConfig:
    """优先从 `state['cfg']` 重建不可变 `PipelineConfig` 快照，未提供时从 `ctx.settings` 导出。"""
    raw_cfg = state.get("cfg")
    if raw_cfg is not None:
        return PipelineConfig.from_dict(raw_cfg)
    return ctx.settings.to_pipeline_config()


def _effective_pipeline_version(settings: Settings, p_cfg: PipelineConfig) -> str:
    """结合 `ctx.settings` 模型标识与本次 `PipelineConfig` 快照计算 `pipeline_version`（A5）。"""
    synced = settings.model_copy(
        update={
            "router_hi": p_cfg.hi,
            "router_lo": p_cfg.lo,
            "fuse_w_local": p_cfg.w_local,
            "fuse_w_vlm": p_cfg.w_vlm,
            "label_fake_ge": p_cfg.label_fake_ge,
            "label_real_le": p_cfg.label_real_le,
            "vlm_prompt_variant": p_cfg.prompt_variant,
            "vlm_price_in_per_m": p_cfg.price_in,
            "vlm_price_out_per_m": p_cfg.price_out,
        }
    )
    return pipeline_version(synced)


def _extract_cached_result(cached_row: Mapping[str, Any]) -> DetectionResult | None:
    """校验并提取仓储返回的缓存结果对象；历史 JSON 损坏时记 warning 并回退为未命中。"""
    raw_result = cached_row.get("result")
    if raw_result is None:
        raw_json = cached_row.get("result_json")
        if isinstance(raw_json, str) and raw_json.strip():
            try:
                raw_result = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                logger.warning("缓存记录 result_json 解析失败，按未命中回退重算: %s", exc)
                return None

    if raw_result is None:
        return None

    try:
        if isinstance(raw_result, DetectionResult):
            return raw_result
        return DetectionResult.model_validate(raw_result)
    except ValidationError as exc:
        logger.warning("缓存记录 result 未通过 schema 校验，按未命中回退重算: %s", exc)
        return None


def _backfill_cached_verdict(
    orig: DetectionResult,
    *,
    task_id: str,
    intake_ms: int,
    total_ms: int,
) -> dict[str, Any]:
    """按 ARCHITECTURE A10 / SPEC §6.4 规范回填缓存命中的 `verdict` 字典。

    - `task_id` 替换为本次任务 ID，`cache_hit=True`；
    - `timing` 替换为本次实际耗时，`cost` 清零（本次未发起任何 VLM 调用）；
    - `evidence` 继续指向原任务的证据图 URL，`route` / `reasons` / `report` 等原样沿用。
    """
    backfilled = orig.model_copy(
        update={
            "task_id": task_id,
            "cache_hit": True,
            "cost": CostInfo(vlm_calls=0, input_tokens=0, output_tokens=0, est_cost_usd=0.0),
            "timing": TimingInfo(
                total_ms=total_ms,
                per_node_ms={NodeName.INTAKE.value: intake_ms},
            ),
        },
        deep=True,
    )
    return backfilled.model_dump(mode="json")


def _generate_artifacts(
    image_path: str | Path,
    out_dir: Path,
    task_id: str,
) -> list[ArtifactRef]:
    """在工作线程中顺序生成 ELA 热力图与 FFT 频谱图（仅展示不计分，D3）。"""
    ela_ref = artifacts.make_ela(image_path, out_dir, task_id=task_id)
    fft_ref = artifacts.make_fft(image_path, out_dir, task_id=task_id)
    return [ela_ref, fft_ref]


# ---------------------------------------------------------------------------
# SPEC §6.3 `node_end.summary` 摘要提取器
# ---------------------------------------------------------------------------


def _summarize_intake(out: Mapping[str, Any]) -> dict[str, Any]:
    info: ImageInfo = out["image_info"]
    return {
        "cache_hit": out["cache_hit"],
        "width": info.width,
        "height": info.height,
        "format": info.format,
    }


def _summarize_metadata_tool(out: Mapping[str, Any]) -> dict[str, Any]:
    res: MetadataResult = out["metadata_result"]
    return {
        "has_exif": res.has_exif,
        "generator_trace": res.generator_trace,
    }


def _summarize_local_classifier(out: Mapping[str, Any]) -> dict[str, Any]:
    res: LocalModelResult = out["local_result"]
    return {
        "fake_prob": res.fake_prob,
        "device": res.device,
        "precision": res.precision,
    }


def _summarize_router(out: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "route": out["route"],
        "reason": out["route_reason"],
    }


def _summarize_artifact_tool(out: Mapping[str, Any]) -> dict[str, Any]:
    refs: list[ArtifactRef] = out.get("artifacts", [])
    return {
        "artifacts": [ref.kind for ref in refs],
    }


def _summarize_vlm_review(out: Mapping[str, Any]) -> dict[str, Any]:
    res: VLMResult = out["vlm_result"]
    return {
        "suspicion": res.suspicion,
        "n_findings": len(res.findings),
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
    }


def _summarize_synthesizer(out: Mapping[str, Any]) -> dict[str, Any]:
    verdict: Mapping[str, Any] = out["verdict"]
    return {
        "label": verdict["label"],
        "fake_score": verdict["fake_score"],
        "degraded": out["degraded"],
    }


# ---------------------------------------------------------------------------
# 7 个 LangGraph 图节点（统一双参签名 `(state, config)`，由 `@traced` 包装）
# ---------------------------------------------------------------------------


@traced(NodeName.INTAKE, summarize=_summarize_intake)
async def intake(
    state: ForensicState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """入口节点：安全解码提取图像基础信息，并在启用缓存时按 `(sha256, force_deep, pv)` 查库回填。"""
    t0 = time.perf_counter()
    ctx = get_ctx(config)
    image_path = state["image_path"]
    p_cfg = _resolve_pipeline_config(state, ctx)

    image_info = await asyncio.to_thread(
        images.get_image_info,
        image_path,
        max_side=ctx.settings.max_image_side,
    )

    image_sha256 = (state.get("image_sha256") or "").strip().lower()
    force_deep = bool(state.get("force_deep", False))

    if ctx.use_cache and ctx.repo is not None and image_sha256:
        pv = _effective_pipeline_version(ctx.settings, p_cfg)
        cached_row = await asyncio.to_thread(
            ctx.repo.find_cached,
            image_sha256,
            force_deep,
            pv,
        )
        if cached_row is not None:
            orig_result = _extract_cached_result(cached_row)
            if orig_result is not None:
                now_perf = time.perf_counter()
                intake_ms = max(0, int((now_perf - t0) * 1000))
                total_ms = (
                    max(intake_ms, int((now_perf - ctx.started_perf) * 1000))
                    if ctx.started_perf is not None
                    else intake_ms
                )
                verdict = _backfill_cached_verdict(
                    orig_result,
                    task_id=state.get("task_id", ""),
                    intake_ms=intake_ms,
                    total_ms=total_ms,
                )
                return {
                    "image_info": image_info,
                    "cache_hit": True,
                    "verdict": verdict,
                }

    return {
        "image_info": image_info,
        "cache_hit": False,
    }


@traced(NodeName.METADATA_TOOL, summarize=_summarize_metadata_tool)
async def metadata_tool(
    state: ForensicState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """快路径分支 1：在工作线程中读取 EXIF 与 PNG text chunk 并匹配生成器硬证据表。"""
    _ = get_ctx(config)
    res = await asyncio.to_thread(metadata.extract, state["image_path"])
    return {"metadata_result": res}


@traced(NodeName.LOCAL_CLASSIFIER, summarize=_summarize_local_classifier)
async def local_classifier(
    state: ForensicState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """快路径分支 2：先获取 GPU 异步信号量，再通过 `to_thread` 执行本地分类器推理（D7）。"""
    ctx = get_ctx(config)
    if ctx.classifier is None:
        raise RuntimeError("RunContext.classifier 未配置，无法执行本地分类器推理")

    image_path = state["image_path"]
    async with ctx.gpu_sem:
        res = await asyncio.to_thread(ctx.classifier.predict, image_path)
    return {"local_result": res}


@traced(NodeName.ROUTER, summarize=_summarize_router)
async def router(
    state: ForensicState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """置信度路由节点：调用 `decide_route()` 并在 `node_end` 前额外发射 `route_decision`（A12）。"""
    ctx = get_ctx(config)
    p_cfg = _resolve_pipeline_config(state, ctx)

    route, reason = decide_route(
        meta=state.get("metadata_result"),
        local=state.get("local_result"),
        force_deep=bool(state.get("force_deep", False)),
        hi=p_cfg.hi,
        lo=p_cfg.lo,
    )

    skipped_nodes = (
        [NodeName.ARTIFACT_TOOL.value, NodeName.VLM_REVIEW.value]
        if route == "short_circuit"
        else []
    )
    ctx.emit(
        "route_decision",
        {
            "route": route,
            "reason": reason,
            "thresholds": {"hi": p_cfg.hi, "lo": p_cfg.lo},
            "skipped_nodes": skipped_nodes,
        },
    )

    return {
        "route": route,
        "route_reason": reason,
    }


@traced(NodeName.ARTIFACT_TOOL, summarize=_summarize_artifact_tool)
async def artifact_tool(
    state: ForensicState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """深路径分支 1：在工作线程中生成 ELA 热力图与 FFT 频谱图至 `data/artifacts/{task_id}/`。"""
    ctx = get_ctx(config)
    task_id = state["task_id"]
    if not task_id:
        raise ValueError("task_id 不能为空，无法定位证据图输出目录")

    out_dir = ctx.settings.artifacts_dir / task_id
    refs = await asyncio.to_thread(_generate_artifacts, state["image_path"], out_dir, task_id)
    return {"artifacts": refs}


@traced(NodeName.VLM_REVIEW, summarize=_summarize_vlm_review)
async def vlm_review(
    state: ForensicState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """深路径分支 2：调用云端 VLM；`VLM_MODE=off`（返回 `None`）时标 `skipped` 且不计错误（A6）。"""
    ctx = get_ctx(config)
    _ = _resolve_pipeline_config(state, ctx)

    if ctx.vlm is None:
        if ctx.settings.vlm_mode == "off":
            raise NodeSkipped(updates={"vlm_result": None}, reason="VLM_MODE=off")
        raise VLMError("RunContext.vlm 未配置，无法执行云端 VLM 审查")

    res = await ctx.vlm.review(
        state["image_path"],
        sha256=state.get("image_sha256"),
    )
    if res is None:
        raise NodeSkipped(updates={"vlm_result": None}, reason="VLM_MODE=off")

    return {"vlm_result": res}


@traced(NodeName.SYNTHESIZER, summarize=_summarize_synthesizer)
async def synthesizer(
    state: ForensicState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """汇合裁决节点：调用 `fuse()` 与 `build_result()` 生成 `verdict` 与 `degraded`（A13）。"""
    t0 = time.perf_counter()
    started_at = time.time()
    ctx = get_ctx(config)
    p_cfg = _resolve_pipeline_config(state, ctx)
    pv = _effective_pipeline_version(ctx.settings, p_cfg)

    meta = state.get("metadata_result")
    local = state.get("local_result")
    vlm = state.get("vlm_result")
    route: RouteType = state.get("route") or "deep"
    route_reason = state.get("route_reason") or "fallback to deep route"

    fusion = fuse(
        meta=meta,
        local=local,
        vlm=vlm,
        route=route,
        cfg=p_cfg,
    )

    now_perf = time.perf_counter()
    synth_ms = max(0, int((now_perf - t0) * 1000))
    trace_for_report = [
        *state.get("trace", ()),
        NodeTrace(
            node=NodeName.SYNTHESIZER,
            status="ok",
            started_at=started_at,
            elapsed_ms=synth_ms,
            error=None,
        ),
    ]
    wall_total_ms = (
        max(0, int((now_perf - ctx.started_perf) * 1000))
        if ctx.started_perf is not None
        else None
    )

    result = build_result(
        task_id=state["task_id"],
        fusion=fusion,
        route=route,
        route_reason=route_reason,
        pipeline_version=pv,
        cfg=p_cfg,
        metadata_result=meta,
        local_result=local,
        vlm_result=vlm,
        artifacts=state.get("artifacts", ()),
        trace=trace_for_report,
        total_ms=wall_total_ms,
        cache_hit=False,
    )

    return {
        "verdict": result.model_dump(mode="json"),
        "degraded": fusion.degraded,
    }
