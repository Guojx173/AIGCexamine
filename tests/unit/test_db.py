"""`app.db` SQLite 仓储离线单元测试（T40，对齐 SPEC.md §7 与 ARCHITECTURE A3）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app import db
from app.config import Settings, pipeline_version
from app.db import DetectionRepository
from app.graph.context import DetectionRepoProtocol
from app.schemas import (
    CostInfo,
    DetectionResult,
    LocalModelScore,
    MetadataScore,
    ReasonItem,
    ScoresBreakdown,
    TimingInfo,
)

EXPECTED_DETECTION_COLUMNS = (
    "task_id",
    "image_sha256",
    "force_deep",
    "pipeline_version",
    "status",
    "label",
    "fake_score",
    "route",
    "degraded",
    "result_json",
    "error",
    "created_at",
    "finished_at",
)


def _make_result(
    *,
    task_id: str = "01JDBTEST0000000000000001",
    label: str = "fake",
    fake_score: float = 0.96,
    route: str = "short_circuit",
    degraded: bool = False,
    pv: str = "v0.1+abc123",
) -> DetectionResult:
    return DetectionResult(
        task_id=task_id,
        label=label,  # type: ignore[arg-type]
        fake_score=fake_score,
        confidence=max(fake_score, 1.0 - fake_score),
        route=route,  # type: ignore[arg-type]
        route_reason="local fake_prob=0.96 >= hi(0.92)",
        cache_hit=False,
        degraded=degraded,
        scores=ScoresBreakdown(
            metadata=MetadataScore(has_exif=False, generator_trace=None),
            local_model=LocalModelScore(
                model_id="Organika/sdxl-detector",
                fake_prob=fake_score,
                latency_ms=42,
                precision="fp16",
            ),
            vlm=None,
        ),
        reasons=[
            ReasonItem(
                source="local_model",
                text="本地检测器给出高伪造概率 0.96",
                weight=0.6,
            )
        ],
        evidence=[],
        report="综合结论：疑似 AI 生成（0.96，未校准）。",
        cost=CostInfo(),
        timing=TimingInfo(total_ms=55, per_node_ms={"intake": 5, "local_classifier": 42}),
        pipeline_version=pv,
    )


def test_init_creates_tables_index_feedback_and_enables_wal(tmp_path: Path) -> None:
    """验证建表列结构、idx_cache 索引、feedback 空表、WAL 模式及 RunContext 协议兼容。"""
    settings = Settings(data_dir=tmp_path / "custom_data")
    repo = DetectionRepository(settings)
    assert isinstance(repo, DetectionRepoProtocol)

    mode = repo.init()
    assert mode == "wal"
    assert settings.db_path.is_file()

    conn = sqlite3.connect(settings.db_path)
    try:
        persisted_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(persisted_mode).lower() == "wal"

        objects = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'index')"
            ).fetchall()
        }
        assert objects.get("detections") == "table"
        assert objects.get("feedback") == "table"
        assert objects.get("idx_cache") == "index"

        cols = tuple(
            row[1] for row in conn.execute("PRAGMA table_info(detections);").fetchall()
        )
        assert cols == EXPECTED_DETECTION_COLUMNS

        feedback_count = conn.execute("SELECT COUNT(*) FROM feedback;").fetchone()[0]
        assert feedback_count == 0
    finally:
        conn.close()


def test_insert_update_get_list_and_missing_boundaries(tmp_path: Path) -> None:
    """覆盖增改查、分页排序、UTF-8 JSON 非转义落盘及不存在记录边界返回。"""
    repo = DetectionRepository(tmp_path / "app.db")
    repo.init()

    assert repo.get("missing_id") is None
    assert repo.update("missing_id", status="failed", error="boom") is None
    assert repo.list() == []

    inserted = repo.insert(
        task_id="01JTASK_1",
        image_sha256="sha_1",
        force_deep=False,
        pipeline_version="v0.1+111111",
        status="running",
        created_at=1000.0,
    )
    assert inserted["status"] == "running"
    assert inserted["force_deep"] is False
    assert inserted["finished_at"] is None
    assert inserted["result"] is None

    res_model = _make_result(task_id="01JTASK_1", pv="v0.1+111111")
    updated = repo.update("01JTASK_1", status="succeeded", result=res_model)
    assert updated is not None
    assert updated["status"] == "succeeded"
    assert updated["label"] == "fake"
    assert updated["fake_score"] == pytest.approx(0.96)
    assert updated["route"] == "short_circuit"
    assert updated["degraded"] is False
    assert updated["finished_at"] is not None
    # 验证 ensure_ascii=False：中文直接可读而非 \uXXXX 转义
    assert "疑似 AI 生成" in updated["result_json"]
    assert DetectionResult.model_validate(updated["result"]) == res_model

    # 验证直接传普通 dict 作为 result 同样可正常序列化写入 result_json 列
    updated_from_dict = repo.update("01JTASK_1", result=res_model.model_dump(mode="json"))
    assert updated_from_dict is not None
    assert DetectionResult.model_validate(updated_from_dict["result"]) == res_model

    # 插入另外两条记录验证创建时间倒序与分页
    repo.insert(
        task_id="01JTASK_2",
        image_sha256="sha_2",
        pipeline_version="v0.1+111111",
        status="failed",
        error="INTERNAL: boom",
        created_at=2000.0,
    )
    repo.insert(
        task_id="01JTASK_3",
        image_sha256="sha_3",
        pipeline_version="v0.1+111111",
        status="queued",
        created_at=3000.0,
    )

    page1 = repo.list(limit=2, offset=0)
    page2 = repo.list(limit=2, offset=2)
    assert [r["task_id"] for r in page1] == ["01JTASK_3", "01JTASK_2"]
    assert [r["task_id"] for r in page2] == ["01JTASK_1"]
    assert repo.list(limit=10, offset=99) == []

    with pytest.raises(ValueError, match="非法检测任务状态"):
        repo.insert(
            task_id="bad",
            image_sha256="sha",
            pipeline_version="v0.1+111111",
            status="unknown_status",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="limit"):
        repo.list(limit=-1)
    with pytest.raises(ValueError, match="offset"):
        repo.list(offset=-1)


def test_find_cached_hits_valid_record_and_isolates_force_deep_and_status(tmp_path: Path) -> None:
    """正常成功且未降级的记录可命中缓存，但不同 force_deep 或非 succeeded 状态不串扰。"""
    repo = DetectionRepository(tmp_path / "app.db")
    repo.init()

    pv = "v0.1+8a3f2c"
    sha = "deadbeef" * 8
    good_res = _make_result(task_id="01JGOOD", degraded=False, pv=pv)
    repo.insert(
        task_id="01JGOOD",
        image_sha256=sha,
        force_deep=False,
        pipeline_version=pv,
        status="succeeded",
        result=good_res,
    )
    # 同一张图处于 running 状态的 force_deep=True 任务不应命中缓存
    repo.insert(
        task_id="01JRUNNING",
        image_sha256=sha,
        force_deep=True,
        pipeline_version=pv,
        status="running",
    )

    hit = repo.find_cached(sha, force_deep=False, pipeline_version=pv)
    assert hit is not None
    assert hit["task_id"] == "01JGOOD"
    assert hit["degraded"] is False
    assert DetectionResult.model_validate(hit["result"]) == good_res

    assert repo.find_cached(sha, force_deep=True, pipeline_version=pv) is None
    assert repo.find_cached("other_sha", force_deep=False, pipeline_version=pv) is None


def test_degraded_result_never_hits_cache(tmp_path: Path) -> None:
    """核心约束（SPEC §7）：降级结果即使 status='succeeded' 也绝不能命中缓存。"""
    repo = DetectionRepository(tmp_path / "app.db")
    repo.init()

    pv = "v0.1+8a3f2c"
    sha = "cafebabe" * 8
    degraded_res = _make_result(
        task_id="01JDEGRADED",
        route="deep",
        degraded=True,
        pv=pv,
    )

    repo.insert(
        task_id="01JDEGRADED",
        image_sha256=sha,
        force_deep=False,
        pipeline_version=pv,
        status="running",
    )
    saved = repo.update("01JDEGRADED", status="succeeded", result=degraded_res)
    assert saved is not None
    assert saved["status"] == "succeeded"
    assert saved["degraded"] is True

    assert repo.find_cached(sha, force_deep=False, pipeline_version=pv) is None


def test_pipeline_version_change_invalidates_cache(tmp_path: Path) -> None:
    """核心约束（SPEC D6 / A5）：影响语义的配置改变使 pipeline_version 变化后，旧缓存自动失效。"""
    repo = DetectionRepository(tmp_path / "app.db")
    repo.init()

    pv_v1 = pipeline_version(Settings(router_hi=0.92, router_lo=0.08))
    pv_v2 = pipeline_version(Settings(router_hi=0.85, router_lo=0.08))
    assert pv_v1 != pv_v2

    sha = "12345678" * 8
    repo.insert(
        task_id="01JV1",
        image_sha256=sha,
        force_deep=False,
        pipeline_version=pv_v1,
        status="succeeded",
        result=_make_result(task_id="01JV1", degraded=False, pv=pv_v1),
    )

    assert repo.find_cached(sha, force_deep=False, pipeline_version=pv_v1) is not None
    assert repo.find_cached(sha, force_deep=False, pipeline_version=pv_v2) is None


def test_module_level_functions_parity(tmp_path: Path) -> None:
    """验证模块级函数 init / insert / update / find_cached / get / list 与仓储类行为一致。"""
    db_file = tmp_path / "fn_api.db"
    assert db.init(db_file) == "wal"

    pv = "v0.1+fn0001"
    sha = "abcd1234" * 8
    db.insert(
        db_file,
        task_id="01JFN",
        image_sha256=sha,
        force_deep=True,
        pipeline_version=pv,
        status="running",
    )
    assert db.get(db_file, "01JFN") is not None
    assert db.find_cached(db_file, sha, True, pv) is None

    db.update(
        db_file,
        "01JFN",
        status="succeeded",
        result=_make_result(task_id="01JFN", route="deep", degraded=False, pv=pv),
    )
    cached = db.find_cached(db_file, sha, True, pv)
    assert cached is not None
    assert cached["task_id"] == "01JFN"
    assert len(db.list(db_file, limit=10, offset=0)) == 1
