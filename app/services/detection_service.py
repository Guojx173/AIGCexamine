"""单次鉴伪检测服务编排核心（Services 层，对齐 SPEC §6.3/§7 与 ARCHITECTURE §6.4/A7）。

职责：
1. 生成或沿用 `task_id`（26 位 ULID），隔离构造单次运行的 `RunContext` 副本（不污染常驻上下文）；
2. 当 `use_cache=True` 且存在仓储时，跑图前落库 `status="running"`；
3. 发射 `task_started` 事件，随后调用编译后的 LangGraph 状态机执行鉴伪流程；
4. 校验 `verdict`：成功时先落库 `status="succeeded"`（含 `degraded` 与 `result_json`）再发 `final`；
5. 图执行崩溃或未产出合法 `verdict` 时，先落库 `status="failed"` 再发 `error(code="INTERNAL")`，
   并向上抛出 `DetectionError`。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from ulid import ULID

from app.config import PipelineConfig, Settings, pipeline_version
from app.graph.builder import build_graph
from app.graph.context import RunContext, make_runnable_config
from app.graph.state import ForensicState
from app.schemas import DetectionResult

logger = logging.getLogger(__name__)

__all__ = ["DetectionError", "run_detection"]


class DetectionError(RuntimeError):
    """鉴伪检测流程执行失败或未产生有效结论时抛出的服务层统一异常。"""


@lru_cache(maxsize=1)
def _get_default_graph() -> Any:
    """懒编译并缓存默认 LangGraph 状态机实例，避免重复构建开销。"""
    return build_graph()


def _resolve_pipeline_config(
    settings: Settings,
    cfg: PipelineConfig | Mapping[str, Any] | None,
) -> PipelineConfig:
    """解析单次任务的不可变 `PipelineConfig` 快照。"""
    if isinstance(cfg, PipelineConfig):
        return cfg
    if isinstance(cfg, Mapping):
        return PipelineConfig.from_dict(dict(cfg))
    return settings.to_pipeline_config()


def _effective_pipeline_version(settings: Settings, p_cfg: PipelineConfig) -> str:
    """结合模型配置与当前 `PipelineConfig` 快照计算 `pipeline_version`（A5）。"""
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


async def run_detection(
    ctx: RunContext,
    image_path: str | Path,
    sha256: str,
    force_deep: bool = False,
    task_id: str | None = None,
    use_cache: bool | None = None,
    *,
    graph: Any | None = None,
    cfg: PipelineConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """执行一次完整的图像鉴伪编排（供 FastAPI、CLI 与离线评测共用，A2/A7）。"""
    resolved_task_id = task_id.strip() if (task_id and task_id.strip()) else str(ULID())
    resolved_sha256 = sha256.strip().lower()
    resolved_force_deep = bool(force_deep)
    effective_use_cache = ctx.use_cache if use_cache is None else bool(use_cache)
    started_perf = ctx.started_perf if ctx.started_perf is not None else time.perf_counter()

    # 构造单次运行上下文副本，避免并发请求互相篡改共享 RunContext 实例
    run_ctx = replace(
        ctx,
        use_cache=effective_use_cache,
        started_perf=started_perf,
    )

    p_cfg = _resolve_pipeline_config(run_ctx.settings, cfg)
    pv = _effective_pipeline_version(run_ctx.settings, p_cfg)
    repo: Any = run_ctx.repo
    should_persist = effective_use_cache and repo is not None

    if should_persist and hasattr(repo, "insert"):
        await asyncio.to_thread(
            repo.insert,
            task_id=resolved_task_id,
            image_sha256=resolved_sha256,
            pipeline_version=pv,
            force_deep=resolved_force_deep,
            status="running",
        )

    run_ctx.emit(
        "task_started",
        {
            "image_sha256": resolved_sha256,
            "force_deep": resolved_force_deep,
            "pipeline_version": pv,
        },
    )

    target_graph = graph if graph is not None else _get_default_graph()
    initial_state: ForensicState = {
        "task_id": resolved_task_id,
        "image_path": str(image_path),
        "image_sha256": resolved_sha256,
        "force_deep": resolved_force_deep,
        "cfg": p_cfg.to_dict(),
    }

    try:
        final_state = await target_graph.ainvoke(
            initial_state,
            config=make_runnable_config(run_ctx),
        )
        raw_verdict = final_state.get("verdict") if isinstance(final_state, Mapping) else None
        if raw_verdict is None:
            raise DetectionError("图执行结束但未产生 verdict")

        try:
            validated = DetectionResult.model_validate(raw_verdict)
        except ValidationError as val_exc:
            raise DetectionError(f"图产出的 verdict 未通过 schema 校验: {val_exc}") from val_exc

        verdict = validated.model_dump(mode="json")

        if should_persist and hasattr(repo, "update"):
            await asyncio.to_thread(
                repo.update,
                resolved_task_id,
                status="succeeded",
                result=verdict,
            )

        run_ctx.emit("final", {"result": verdict})
        return verdict
    except Exception as exc:
        error_message = (
            str(exc) if isinstance(exc, DetectionError) else f"{type(exc).__name__}: {exc}"
        )
        if should_persist and hasattr(repo, "update"):
            try:
                await asyncio.to_thread(
                    repo.update,
                    resolved_task_id,
                    status="failed",
                    error=error_message,
                )
            except Exception as db_exc:
                logger.warning(
                    "更新检测任务失败状态写库异常 (task_id=%s): %s",
                    resolved_task_id,
                    db_exc,
                )

        run_ctx.emit(
            "error",
            {
                "code": "INTERNAL",
                "message": error_message,
            },
        )
        if isinstance(exc, DetectionError):
            raise
        raise DetectionError(error_message) from exc
