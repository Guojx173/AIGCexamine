"""FastAPI 应用入口与 lifespan 装配（Entry 层，对齐 SPEC §6.1 与 ARCHITECTURE §5.1）。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.errors import register_error_handlers
from app.api.routes import router as detections_router
from app.api.sse import router as sse_router
from app.config import Settings, pipeline_version
from app.db import DetectionRepository
from app.graph.builder import build_graph
from app.logging_setup import setup_logging
from app.services.task_manager import TaskManager
from app.tools.local_classifier import LocalClassifier
from app.tools.vlm import VLMClient, build_vlm_client

logger = logging.getLogger(__name__)

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH: Path = STATIC_DIR / "index.html"

__all__ = ["app", "create_app"]


def create_app(
    *,
    settings: Settings | None = None,
    classifier: Any | None = None,
    vlm: VLMClient | None = None,
    repo: DetectionRepository | None = None,
    task_manager: TaskManager | None = None,
    graph: Any | None = None,
    skip_warmup: bool = False,
) -> FastAPI:
    """构造并装配 FastAPI 应用实例；支持通过参数注入测试替身（FakeClassifier/MockVLM 等）。"""
    resolved_settings = settings or Settings()
    # 确保静态挂载目录在挂载前已存在
    resolved_settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    resolved_settings.uploads_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def _lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        setup_logging(resolved_settings.log_level, resolved_settings.log_format)
        pv = pipeline_version(resolved_settings)
        logger.info(
            "正在启动 AIGC 图像鉴伪服务 pipeline_version=%s vlm_mode=%s",
            pv,
            resolved_settings.vlm_mode,
        )

        # 1) 初始化目录与 SQLite 仓储
        resolved_settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        resolved_settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
        active_repo = repo or DetectionRepository(resolved_settings.db_path)
        active_repo.init()

        # 2) 加载本地分类器并预热（加载失败直接抛出，实现 SPEC §5.6 启动即失败）
        if classifier is not None:
            active_classifier = classifier
        else:
            try:
                active_classifier = LocalClassifier.from_settings(resolved_settings).load()
                if not skip_warmup and hasattr(active_classifier, "warmup"):
                    active_classifier.warmup()
            except Exception as exc:
                logger.error("本地分类器启动加载失败，服务拒绝启动: %s", exc)
                raise

        # 3) 构造 VLM 客户端、GPU 信号量、编译图与 TaskManager
        active_vlm = vlm if vlm is not None else build_vlm_client(resolved_settings)
        gpu_sem = asyncio.Semaphore(1)
        active_graph = graph if graph is not None else build_graph()
        active_tm = task_manager or TaskManager.from_settings(resolved_settings)
        active_tm.start_cleanup()

        fastapi_app.state.settings = resolved_settings
        fastapi_app.state.repo = active_repo
        fastapi_app.state.classifier = active_classifier
        fastapi_app.state.vlm = active_vlm
        fastapi_app.state.gpu_sem = gpu_sem
        fastapi_app.state.graph = active_graph
        fastapi_app.state.task_manager = active_tm
        fastapi_app.state.pipeline_version = pv

        logger.info(
            "服务启动就绪 model_id=%s device=%s precision=%s",
            getattr(active_classifier, "model_id", resolved_settings.local_model_id),
            getattr(active_classifier, "device", resolved_settings.local_device),
            getattr(active_classifier, "precision", resolved_settings.local_precision),
        )
        try:
            yield
        finally:
            await active_tm.stop_cleanup()
            logger.info("AIGC 图像鉴伪服务已优雅关闭")

    fastapi_app = FastAPI(
        title="AIGC 图像鉴伪 Agent",
        version="0.1.0",
        lifespan=_lifespan,
    )

    register_error_handlers(fastapi_app)
    fastapi_app.include_router(detections_router)
    fastapi_app.include_router(sse_router)

    fastapi_app.mount(
        "/artifacts",
        StaticFiles(directory=str(resolved_settings.artifacts_dir)),
        name="artifacts",
    )

    @fastapi_app.get("/healthz", tags=["system"])
    async def healthz() -> dict[str, Any]:
        """就绪探针，返回模型、设备、精度、流水线版本与 VLM 运行模式。"""
        clf = fastapi_app.state.classifier
        cfg: Settings = fastapi_app.state.settings
        return {
            "status": "ok",
            "model_id": getattr(clf, "model_id", cfg.local_model_id),
            "device": getattr(clf, "device", cfg.local_device),
            "precision": getattr(clf, "precision", cfg.local_precision),
            "pipeline_version": fastapi_app.state.pipeline_version,
            "vlm_mode": cfg.vlm_mode,
        }

    @fastapi_app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        """返回单页可视化演示前端。"""
        return FileResponse(INDEX_HTML_PATH, media_type="text/html; charset=utf-8")

    return fastapi_app


app = create_app()
