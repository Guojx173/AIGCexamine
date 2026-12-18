"""`app.services.detection_service::run_detection` 服务编排离线单元测试（T36）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app import db
from app.config import Settings, pipeline_version
from app.graph.context import RunContext
from app.schemas import (
    DetectionResult,
    ErrorEvent,
    EventType,
    FinalEvent,
    TaskStartedEvent,
)
from app.services.detection_service import DetectionError, run_detection
from app.tools import images
from app.tools.vlm import MockVLM
from tests.conftest import FailingVLM, FakeClassifier


class _CrashingGraph:
    """在 ainvoke 时直接抛异常的图替身，用于验证图崩溃时的异常落库与 error 事件。"""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def ainvoke(self, state: Any, config: Any = None) -> dict[str, Any]:
        _ = (state, config)
        raise self._exc


class _EmptyVerdictGraph:
    """正常返回但缺少 verdict 的图替身，用于验证无 verdict 兜底失败路径。"""

    async def ainvoke(self, state: Any, config: Any = None) -> dict[str, Any]:
        _ = (state, config)
        return {"cache_hit": False}


async def test_run_detection_success_persists_before_final_and_hits_cache_on_second_run(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
) -> None:
    """正常路径先落库再发 final，且第二次相同检测命中缓存仍发出完整事件与落库。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)
    pv = pipeline_version(test_settings)

    events1: list[tuple[EventType, dict[str, Any]]] = []
    db_status_at_final: str | None = None

    def _emit1(et: EventType, payload: dict[str, Any]) -> None:
        nonlocal db_status_at_final
        events1.append((et, payload))
        if et == "final":
            row = repo.get("01J_SVC_FIRST")
            db_status_at_final = row["status"] if row is not None else None

    ctx = RunContext(
        emit=_emit1,
        classifier=FakeClassifier(fake_prob=0.96, device="cuda", precision="fp16"),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    verdict1 = await run_detection(
        ctx,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_SVC_FIRST",
    )

    # 先落库后发 final
    assert db_status_at_final == "succeeded"
    assert events1[0][0] == "task_started"
    assert events1[-1][0] == "final"
    assert "route_decision" in [et for et, _ in events1]

    TaskStartedEvent.model_validate(
        {"seq": 0, "task_id": "01J_SVC_FIRST", "ts": 1.0, **events1[0][1]}
    )
    FinalEvent.model_validate(
        {"seq": len(events1) - 1, "task_id": "01J_SVC_FIRST", "ts": 2.0, **events1[-1][1]}
    )
    assert events1[0][1]["pipeline_version"] == pv
    assert verdict1["task_id"] == "01J_SVC_FIRST"
    assert verdict1["cache_hit"] is False
    assert verdict1["degraded"] is False

    # 第二次检测相同图片：命中缓存，仍发 task_started -> intake -> final 且新记录入库
    events2: list[tuple[EventType, dict[str, Any]]] = []
    ctx2 = RunContext(
        emit=lambda et, payload: events2.append((et, payload)),
        classifier=FakeClassifier(fake_prob=0.96),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )
    verdict2 = await run_detection(
        ctx2,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_SVC_SECOND",
    )

    assert verdict2["task_id"] == "01J_SVC_SECOND"
    assert verdict2["cache_hit"] is True
    assert [et for et, _ in events2] == ["task_started", "node_start", "node_end", "final"]
    assert events2[-1][1]["result"]["cache_hit"] is True
    row2 = repo.get("01J_SVC_SECOND")
    assert row2 is not None
    assert row2["status"] == "succeeded"
    assert row2["result"]["cache_hit"] is True


async def test_run_detection_degraded_persists_as_succeeded_but_skips_future_cache(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    failing_vlm: FailingVLM,
) -> None:
    """VLM 失败降级时落库 status='succeeded' 且 degraded=True，后续同键请求不命中缓存。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)

    events1: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events1.append((et, payload)),
        classifier=FakeClassifier(fake_prob=0.55),
        vlm=failing_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    verdict1 = await run_detection(
        ctx,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_SVC_DEG_1",
    )
    assert verdict1["degraded"] is True
    assert events1[-1][0] == "final"

    row = repo.get("01J_SVC_DEG_1")
    assert row is not None
    assert row["status"] == "succeeded"
    assert row["degraded"] is True

    # 降级记录不进缓存：第二次仍重跑全流程且 cache_hit=False
    events2: list[tuple[EventType, dict[str, Any]]] = []
    ctx2 = RunContext(
        emit=lambda et, payload: events2.append((et, payload)),
        classifier=FakeClassifier(fake_prob=0.55),
        vlm=MockVLM(test_settings),
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )
    verdict2 = await run_detection(
        ctx2,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_SVC_DEG_2",
    )
    assert verdict2["cache_hit"] is False
    assert verdict2["degraded"] is False


async def test_run_detection_use_cache_false_skips_db_read_and_write(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
) -> None:
    """use_cache=False（A7 评测模式）不命中已有缓存，也不向 detections 表写入任何记录。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)

    warm_ctx = RunContext(
        classifier=FakeClassifier(fake_prob=0.96),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )
    await run_detection(
        warm_ctx,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_WARM_CACHE",
    )
    assert repo.get("01J_WARM_CACHE") is not None

    eval_ctx = RunContext(
        classifier=FakeClassifier(fake_prob=0.96),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,  # 故意保持 True，验证参数 use_cache=False 覆盖并保持原 ctx 不变
    )
    eval_verdict = await run_detection(
        eval_ctx,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_EVAL_NOCACHE",
        use_cache=False,
    )

    assert eval_verdict["cache_hit"] is False
    assert repo.get("01J_EVAL_NOCACHE") is None
    assert eval_ctx.use_cache is True


async def test_run_detection_graph_crash_emits_error_and_marks_db_failed(
    rgb_jpeg_img: Path,
    test_settings: Settings,
) -> None:
    """图崩溃时先更新数据库 status='failed'，再发出 error(code='INTERNAL') 事件并抛异常。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)

    events: list[tuple[EventType, dict[str, Any]]] = []
    db_row_at_error: dict[str, Any] | None = None

    def _emit(et: EventType, payload: dict[str, Any]) -> None:
        nonlocal db_row_at_error
        events.append((et, payload))
        if et == "error":
            db_row_at_error = repo.get("01J_SVC_CRASH")

    ctx = RunContext(
        emit=_emit,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    with pytest.raises(DetectionError, match="boom in graph"):
        await run_detection(
            ctx,
            rgb_jpeg_img,
            sha,
            task_id="01J_SVC_CRASH",
            graph=_CrashingGraph(RuntimeError("boom in graph")),
        )

    assert [et for et, _ in events] == ["task_started", "error"]
    err_event = ErrorEvent.model_validate(
        {"seq": 1, "task_id": "01J_SVC_CRASH", "ts": 2.0, **events[1][1]}
    )
    assert err_event.code == "INTERNAL"
    assert "boom in graph" in err_event.message

    assert db_row_at_error is not None
    assert db_row_at_error["status"] == "failed"
    assert db_row_at_error["finished_at"] is not None
    assert db_row_at_error["error"] is not None
    assert "boom in graph" in db_row_at_error["error"]


async def test_run_detection_missing_verdict_emits_error_and_marks_db_failed(
    rgb_jpeg_img: Path,
    test_settings: Settings,
) -> None:
    """图正常结束但未产出 verdict 时，同样落库 status='failed' 并发出 error(code='INTERNAL')。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)
    events: list[tuple[EventType, dict[str, Any]]] = []

    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    with pytest.raises(DetectionError, match="verdict"):
        await run_detection(
            ctx,
            rgb_jpeg_img,
            sha,
            task_id="01J_SVC_EMPTY",
            graph=_EmptyVerdictGraph(),
        )

    assert [et for et, _ in events] == ["task_started", "error"]
    assert events[1][1]["code"] == "INTERNAL"
    row = repo.get("01J_SVC_EMPTY")
    assert row is not None
    assert row["status"] == "failed"
    assert row["error"] is not None


async def test_run_detection_auto_generates_ulid_when_task_id_omitted(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
) -> None:
    """省略 task_id 时自动生成 26 位 ULID，并保持返回 verdict 与数据库主键一致。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)

    ctx = RunContext(
        classifier=FakeClassifier(fake_prob=0.95),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )
    verdict = await run_detection(ctx, rgb_jpeg_img, sha)
    parsed = DetectionResult.model_validate(verdict)

    assert len(parsed.task_id) == 26
    row = repo.get(parsed.task_id)
    assert row is not None
    assert row["status"] == "succeeded"
