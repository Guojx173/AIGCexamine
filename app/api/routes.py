"""检测任务创建与状态查询路由（Entry 层，对齐 SPEC §6.1/§6.2 与 ARCHITECTURE §6.5/A14）。"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import time
from pathlib import Path
from typing import Annotated, Any, Final

from fastapi import APIRouter, File, Form, Request, UploadFile, status
from PIL import Image, UnidentifiedImageError

from app.api.errors import APIError
from app.config import Settings
from app.graph.context import RunContext
from app.logging_setup import set_task_id
from app.services.detection_service import DetectionError, run_detection
from app.services.task_manager import TaskManager, TaskRun

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["detections"])

_READ_CHUNK_BYTES: Final[int] = 64 * 1024
_MAX_IMAGE_PIXELS: Final[int] = 64_000_000

_ALLOWED_MIME_TYPES: Final[frozenset[str]] = frozenset(
    {"image/jpeg", "image/png", "image/webp"}
)
_FORMAT_TO_EXT: Final[dict[str, str]] = {
    "JPEG": "jpg",
    "PNG": "png",
    "WEBP": "webp",
}


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """分块流式读取上传字节，一旦超过 `max_bytes` 立即中断并返回 413。"""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise APIError(
                code="FILE_TOO_LARGE",
                http_status=status.HTTP_413_CONTENT_TOO_LARGE,
                message=f"uploaded file exceeds limit ({max_bytes // (1024 * 1024)} MB)",
            )
        chunks.append(chunk)

    if total == 0:
        raise APIError(
            code="INVALID_IMAGE",
            http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
            message="uploaded file is empty",
        )
    return b"".join(chunks)


def _validate_image_bytes(raw: bytes, max_side: int) -> str:
    """在后台线程中校验图片格式（A14）、可解码性（verify）与尺寸上限，返回规范后缀。"""
    Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS

    # 1) 打开并校验真实格式 + 完整性（verify 会消耗底层文件流，后续需重新打开）
    try:
        with Image.open(io.BytesIO(raw)) as img:
            fmt = (img.format or "").upper()
            if fmt not in _FORMAT_TO_EXT:
                raise APIError(
                    code="UNSUPPORTED_MEDIA_TYPE",
                    http_status=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    message="only jpeg/png/webp are supported",
                )
            img.verify()
    except APIError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise APIError(
            code="INVALID_IMAGE",
            http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
            message=f"corrupted or unreadable image: {exc}",
        ) from exc

    # 2) 重新打开读取尺寸并触发完整像素解码校验，防止截断流漏网
    try:
        with Image.open(io.BytesIO(raw)) as img2:
            width, height = img2.size
            if width <= 0 or height <= 0:
                raise APIError(
                    code="INVALID_IMAGE",
                    http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    message="invalid image dimensions",
                )
            if max(width, height) > max_side:
                raise APIError(
                    code="INVALID_IMAGE",
                    http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    message=f"image side {max(width, height)}px exceeds limit ({max_side}px)",
                )
            img2.load()
    except APIError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise APIError(
            code="INVALID_IMAGE",
            http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
            message=f"image decode failed: {exc}",
        ) from exc

    return _FORMAT_TO_EXT[fmt]


def _persist_upload_atomic(uploads_dir: Path, sha256: str, ext: str, raw: bytes) -> Path:
    """按 `data/uploads/{sha256}.{ext}` 原子落盘上传原图（相同内容幂等复用）。"""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    target = uploads_dir / f"{sha256}.{ext}"
    if target.exists():
        return target

    tmp_path = uploads_dir / f".{sha256}.{ext}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        tmp_path.write_bytes(raw)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


async def _run_background_detection(
    *,
    task_run: TaskRun,
    ctx: RunContext,
    image_path: Path,
    sha256: str,
    force_deep: bool,
    graph: Any,
) -> None:
    """在后台协程中执行 `run_detection`，确保异常被记录且 `TaskRun` 最终正确收尾。"""
    set_task_id(task_run.task_id)
    try:
        await run_detection(
            ctx,
            image_path=image_path,
            sha256=sha256,
            force_deep=force_deep,
            task_id=task_run.task_id,
            use_cache=True,
            graph=graph,
        )
    except DetectionError as exc:
        logger.warning("检测任务执行失败 task_id=%s err=%s", task_run.task_id, exc)
    except Exception as exc:
        logger.exception("后台检测任务出现未预期异常 task_id=%s err=%s", task_run.task_id, exc)
        if not task_run.done:
            task_run.emit(
                "error",
                {"code": "INTERNAL", "message": f"{type(exc).__name__}: {exc}"},
            )
    finally:
        task_run.mark_done()
        set_task_id(None)


@router.post("/detections", status_code=status.HTTP_202_ACCEPTED)
async def create_detection(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    force_deep: Annotated[bool, Form()] = False,
) -> dict[str, Any]:
    """接收上传图片，完成 A14/大小/完整性/尺寸校验后异步派发鉴伪检测任务并返回 202。"""
    settings: Settings = request.app.state.settings
    task_manager: TaskManager = request.app.state.task_manager
    max_bytes = settings.max_upload_mb * 1024 * 1024

    # 1) 分块流式计数读取，超限立即返回 413
    raw_bytes = await _read_upload_limited(file, max_bytes)

    # 2) 请求头 MIME 校验（A14 前半段）
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in _ALLOWED_MIME_TYPES:
        raise APIError(
            code="UNSUPPORTED_MEDIA_TYPE",
            http_status=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            message="only jpeg/png/webp are supported",
        )

    # 3) Pillow 格式校验（A14 后半段）+ verify + 长边上限
    ext = await asyncio.to_thread(_validate_image_bytes, raw_bytes, settings.max_image_side)

    # 4) 计算 sha256 并落盘
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    image_path = await asyncio.to_thread(
        _persist_upload_atomic,
        settings.uploads_dir,
        sha256,
        ext,
        raw_bytes,
    )

    # 5) 创建 TaskRun 并异步启动检测协程（强引用挂载到 task_run.runner）
    pv: str = request.app.state.pipeline_version
    task_run = task_manager.create(
        image_sha256=sha256,
        force_deep=force_deep,
        pipeline_version=pv,
    )

    ctx = RunContext(
        emit=task_run.emit,
        classifier=request.app.state.classifier,
        vlm=request.app.state.vlm,
        gpu_sem=request.app.state.gpu_sem,
        repo=request.app.state.repo,
        settings=settings,
        use_cache=True,
        started_perf=time.perf_counter(),
    )

    task_run.runner = asyncio.create_task(
        _run_background_detection(
            task_run=task_run,
            ctx=ctx,
            image_path=image_path,
            sha256=sha256,
            force_deep=force_deep,
            graph=request.app.state.graph,
        ),
        name=f"detection-{task_run.task_id}",
    )

    return {
        "task_id": task_run.task_id,
        "status": "queued",
        "events_url": f"/api/v1/detections/{task_run.task_id}/events",
        "result_url": f"/api/v1/detections/{task_run.task_id}",
    }


@router.get("/detections/{task_id}")
async def get_detection(request: Request, task_id: str) -> dict[str, Any]:
    """查询单个检测任务状态与结果（优先查内存 TaskManager，再回退 SQLite 仓储）。"""
    task_manager: TaskManager = request.app.state.task_manager
    run = task_manager.get(task_id)
    if run is not None:
        return run.to_status_dict()

    repo = request.app.state.repo
    if repo is not None:
        record = await asyncio.to_thread(repo.get, task_id)
        if record is not None:
            return record

    raise APIError(
        code="TASK_NOT_FOUND",
        http_status=status.HTTP_404_NOT_FOUND,
        message=f"task not found: {task_id}",
    )
