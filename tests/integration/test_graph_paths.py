"""LangGraph 图级 4 条黄金路径、VLM 降级与缓存命中端到端集成测试（T38，零 GPU、零网络）。

通过 `run_detection()` 驱动编译后的完整 7 节点状态机（`build_graph()`），结合
`FakeClassifier`（支持 `monkeypatch` 注入本地分数）、`MockVLM` / `FailingVLM` / `OffVLM`
与临时 SQLite 仓储，端到端验证：
1. 黄金路径 ①：SD PNG 元数据硬证据 → `short_circuit`（跳过深路径，判 `fake`）；
2. 黄金路径 ②：本地高置信（`>= hi` 判 `fake` 与 `<= lo` 判 `real`）→ `short_circuit`；
3. 黄金路径 ③：模糊区间本地分数 → `deep` 并行扇出（ELA/FFT + MockVLM）后汇合裁决；
4. 黄金路径 ④：`force_deep=True` 强制深度取证 → 覆盖高置信本地分数走 `deep`；
5. VLM 故障降级（`FailingVLM`）与 `OffVLM` 跳过分支：`degraded=True` 正常出结果且不入缓存；
6. 精确去重缓存命中：二次检测同一张图 `cache_hit=True`、耗时 `< 100 ms` 且按 A10 回填。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app import db
from app.config import Settings
from app.graph.builder import build_graph
from app.graph.context import RunContext
from app.schemas import DetectionResult, EventType, NodeName
from app.services.detection_service import run_detection
from app.tools import images
from app.tools.vlm import MockVLM, OffVLM
from tests.conftest import FailingVLM, FakeClassifier


def _node_end_events(events: list[tuple[EventType, dict[str, Any]]]) -> list[dict[str, Any]]:
    """从事件序列中提取全部 `node_end` payload。"""
    return [payload for et, payload in events if et == "node_end"]


def _route_decision_events(events: list[tuple[EventType, dict[str, Any]]]) -> list[dict[str, Any]]:
    """从事件序列中提取全部 `route_decision` payload。"""
    return [payload for et, payload in events if et == "route_decision"]


async def test_golden_path_1_sd_png_metadata_hard_evidence_short_circuit(
    sd_parameters_png: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
) -> None:
    """黄金路径 ①：SD PNG 命中元数据硬证据，即便本地分数模糊也直接 short_circuit 判 fake。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(sd_parameters_png)
    graph = build_graph()

    events: list[tuple[EventType, dict[str, Any]]] = []
    clf = FakeClassifier(fake_prob=0.55, device="cuda", precision="fp16")
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        classifier=clf,
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    verdict = await run_detection(
        ctx,
        sd_parameters_png,
        sha,
        force_deep=False,
        task_id="01J_GP1_SD_PNG",
        graph=graph,
    )
    parsed = DetectionResult.model_validate(verdict)

    assert parsed.route == "short_circuit"
    assert "metadata hard evidence: png_chunk:parameters" in parsed.route_reason
    assert parsed.label == "fake"
    assert parsed.fake_score == pytest.approx(0.99)
    assert parsed.degraded is False
    assert parsed.cache_hit is False
    assert parsed.evidence == []
    assert parsed.scores.vlm is None
    assert parsed.cost.vlm_calls == 0

    executed = [p["node"] for p in _node_end_events(events)]
    assert set(executed) == {
        NodeName.INTAKE.value,
        NodeName.METADATA_TOOL.value,
        NodeName.LOCAL_CLASSIFIER.value,
        NodeName.ROUTER.value,
        NodeName.SYNTHESIZER.value,
    }
    assert executed.count(NodeName.SYNTHESIZER.value) == 1
    assert events[0][0] == "task_started"
    assert events[-1][0] == "final"

    rd_list = _route_decision_events(events)
    assert len(rd_list) == 1
    assert rd_list[0]["route"] == "short_circuit"
    assert rd_list[0]["skipped_nodes"] == [NodeName.ARTIFACT_TOOL.value, NodeName.VLM_REVIEW.value]

    row = repo.get("01J_GP1_SD_PNG")
    assert row is not None
    assert row["status"] == "succeeded"
    assert row["degraded"] is False


@pytest.mark.parametrize(
    ("injected_prob", "expected_label", "expected_reason_substr"),
    [
        (0.96, "fake", ">= hi(0.92)"),
        (0.04, "real", "<= lo(0.08)"),
    ],
)
async def test_golden_path_2_local_high_confidence_short_circuit(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
    monkeypatch: pytest.MonkeyPatch,
    injected_prob: float,
    expected_label: str,
    expected_reason_substr: str,
) -> None:
    """黄金路径 ②：通过 monkeypatch 注入本地高置信分数（极高/极低）走 short_circuit 跳过深路径。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)
    graph = build_graph()

    clf = FakeClassifier(fake_prob=0.50, device="cuda", precision="fp16")
    monkeypatch.setattr(clf, "fake_prob", injected_prob)

    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        classifier=clf,
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    task_id = f"01J_GP2_{expected_label.upper()}"
    verdict = await run_detection(
        ctx,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id=task_id,
        graph=graph,
    )
    parsed = DetectionResult.model_validate(verdict)

    assert parsed.route == "short_circuit"
    assert expected_reason_substr in parsed.route_reason
    assert parsed.label == expected_label
    assert parsed.fake_score == pytest.approx(injected_prob)
    assert parsed.degraded is False
    assert parsed.evidence == []
    assert parsed.scores.vlm is None
    assert parsed.cost.vlm_calls == 0

    executed = [p["node"] for p in _node_end_events(events)]
    assert NodeName.ARTIFACT_TOOL.value not in executed
    assert NodeName.VLM_REVIEW.value not in executed
    assert executed.count(NodeName.SYNTHESIZER.value) == 1

    row = repo.get(task_id)
    assert row is not None
    assert row["status"] == "succeeded"
    assert row["label"] == expected_label


async def test_golden_path_3_ambiguous_local_score_deep_path(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """黄金路径 ③：本地分数落入模糊区间 (0.08, 0.92)，扇出 artifact_tool + MockVLM 并汇合融合。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)
    graph = build_graph()

    clf = FakeClassifier(fake_prob=0.10, device="cuda", precision="fp16")
    monkeypatch.setattr(clf, "fake_prob", 0.55)

    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        classifier=clf,
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    verdict = await run_detection(
        ctx,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_GP3_DEEP",
        graph=graph,
    )
    parsed = DetectionResult.model_validate(verdict)

    assert parsed.route == "deep"
    assert "in ambiguous range (0.08, 0.92)" in parsed.route_reason
    assert parsed.degraded is False
    assert parsed.scores.local_model is not None
    assert parsed.scores.local_model.fake_prob == pytest.approx(0.55)
    assert parsed.scores.vlm is not None
    assert parsed.cost.vlm_calls == 1

    expected_score = round(0.6 * 0.55 + 0.4 * parsed.scores.vlm.suspicion, 5)
    assert parsed.fake_score == pytest.approx(expected_score)

    # 证据图已落盘且 URL 指向当前任务目录
    assert [e.type for e in parsed.evidence] == ["ela_heatmap", "fft_spectrum"]
    assert (test_settings.artifacts_dir / "01J_GP3_DEEP" / "ela.png").is_file()
    assert (test_settings.artifacts_dir / "01J_GP3_DEEP" / "fft.png").is_file()

    # 全部 7 个节点均执行，且 synthesizer 严格只执行 1 次
    executed = [p["node"] for p in _node_end_events(events)]
    assert set(executed) == {n.value for n in NodeName}
    assert executed.count(NodeName.SYNTHESIZER.value) == 1
    assert set(parsed.timing.per_node_ms.keys()) == {n.value for n in NodeName}

    rd_list = _route_decision_events(events)
    assert len(rd_list) == 1
    assert rd_list[0]["route"] == "deep"
    assert rd_list[0]["skipped_nodes"] == []


async def test_golden_path_4_force_deep_overrides_high_local_score(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """黄金路径 ④：force_deep=True 时覆盖高置信本地分数 0.97，强制进入深路径取证。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)
    graph = build_graph()

    clf = FakeClassifier(fake_prob=0.50, device="cuda", precision="fp16")
    monkeypatch.setattr(clf, "fake_prob", 0.97)

    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        classifier=clf,
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    verdict = await run_detection(
        ctx,
        rgb_jpeg_img,
        sha,
        force_deep=True,
        task_id="01J_GP4_FORCE_DEEP",
        graph=graph,
    )
    parsed = DetectionResult.model_validate(verdict)

    assert parsed.route == "deep"
    assert parsed.route_reason == "user requested deep forensics"
    assert parsed.degraded is False
    assert parsed.scores.vlm is not None
    assert len(parsed.evidence) == 2
    assert (test_settings.artifacts_dir / "01J_GP4_FORCE_DEEP" / "ela.png").is_file()
    assert (test_settings.artifacts_dir / "01J_GP4_FORCE_DEEP" / "fft.png").is_file()

    executed = [p["node"] for p in _node_end_events(events)]
    assert set(executed) == {n.value for n in NodeName}
    assert executed.count(NodeName.SYNTHESIZER.value) == 1


async def test_vlm_failure_degrades_gracefully_and_does_not_enter_cache(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    failing_vlm: FailingVLM,
    mock_vlm: MockVLM,
) -> None:
    """VLM 失败降级：图不崩溃、仍产出证据图与本地裁决（degraded=True），且降级记录不进缓存。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)
    graph = build_graph()

    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        classifier=FakeClassifier(fake_prob=0.72, device="cuda", precision="fp16"),
        vlm=failing_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    verdict = await run_detection(
        ctx,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_VLM_DEGRADED",
        graph=graph,
    )
    parsed = DetectionResult.model_validate(verdict)

    assert parsed.route == "deep"
    assert parsed.degraded is True
    assert parsed.label == "fake"
    assert parsed.fake_score == pytest.approx(0.72)
    assert parsed.scores.vlm is None
    assert parsed.cost.vlm_calls == 0
    # 并行兄弟节点 artifact_tool 不受 VLM 故障影响
    assert len(parsed.evidence) == 2

    assert events[-1][0] == "final"
    vlm_end = [p for p in _node_end_events(events) if p["node"] == NodeName.VLM_REVIEW.value]
    assert len(vlm_end) == 1
    assert vlm_end[0]["status"] == "error"
    assert vlm_end[0]["error"] is not None

    row = repo.get("01J_VLM_DEGRADED")
    assert row is not None
    assert row["status"] == "succeeded"
    assert row["degraded"] is True

    # 第二次同图检测恢复正常 VLM 后绝不命中降级缓存，必须重跑并得到非降级结果
    ctx_retry = RunContext(
        classifier=FakeClassifier(fake_prob=0.72, device="cuda", precision="fp16"),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )
    verdict2 = await run_detection(
        ctx_retry,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_VLM_RECOVERED",
        graph=graph,
    )
    assert verdict2["cache_hit"] is False
    assert verdict2["degraded"] is False


async def test_vlm_off_mode_marks_skipped_without_errors(
    rgb_jpeg_img: Path,
    test_settings: Settings,
) -> None:
    """VLM_MODE=off（A6 agent_no_vlm 消融）：vlm_review 标记 skipped 且无报错，降级使用本地分数。"""
    off_settings = test_settings.model_copy(update={"vlm_mode": "off"})
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        classifier=FakeClassifier(fake_prob=0.55),
        vlm=OffVLM(),
        settings=off_settings,
        use_cache=False,
    )

    verdict = await run_detection(
        ctx,
        rgb_jpeg_img,
        images.sha256_file(rgb_jpeg_img),
        force_deep=False,
        task_id="01J_VLM_OFF",
        use_cache=False,
    )
    parsed = DetectionResult.model_validate(verdict)

    assert parsed.route == "deep"
    assert parsed.degraded is True
    assert parsed.label == "uncertain"
    assert parsed.scores.vlm is None

    vlm_end = [p for p in _node_end_events(events) if p["node"] == NodeName.VLM_REVIEW.value]
    assert len(vlm_end) == 1
    assert vlm_end[0]["status"] == "skipped"
    assert vlm_end[0]["error"] is None


async def test_cache_hit_under_100ms_and_a10_backfill_end_to_end(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
) -> None:
    """缓存命中端到端验收：二次检测同一图命中缓存 < 100 ms，按 A10 回填且不重跑下游节点。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)
    graph = build_graph()
    clf = FakeClassifier(fake_prob=0.55, device="cuda", precision="fp16")

    # 首次深路径检测并落库
    ctx1 = RunContext(
        classifier=clf,
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )
    verdict1 = await run_detection(
        ctx1,
        rgb_jpeg_img,
        sha,
        force_deep=False,
        task_id="01J_CACHE_ORIG",
        graph=graph,
    )
    parsed1 = DetectionResult.model_validate(verdict1)
    assert parsed1.cache_hit is False
    assert parsed1.route == "deep"
    assert len(clf.calls) == 1

    # 二次检测同一张图：intake 直接命中缓存跳至 END
    events2: list[tuple[EventType, dict[str, Any]]] = []
    ctx2 = RunContext(
        emit=lambda et, payload: events2.append((et, payload)),
        classifier=clf,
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
        task_id="01J_CACHE_HIT_2",
        graph=graph,
    )
    parsed2 = DetectionResult.model_validate(verdict2)

    assert parsed2.task_id == "01J_CACHE_HIT_2"
    assert parsed2.cache_hit is True
    assert parsed2.timing.total_ms < 100
    assert set(parsed2.timing.per_node_ms.keys()) == {NodeName.INTAKE.value}
    assert parsed2.cost.vlm_calls == 0
    assert parsed2.cost.input_tokens == 0
    assert parsed2.cost.output_tokens == 0
    assert parsed2.cost.est_cost_usd == 0.0
    # A10：证据图继续指向原任务 URL，route/reasons/report/label 原样沿用
    assert [e.url for e in parsed2.evidence] == [
        "/artifacts/01J_CACHE_ORIG/ela.png",
        "/artifacts/01J_CACHE_ORIG/fft.png",
    ]
    assert parsed2.route == parsed1.route
    assert parsed2.reasons == parsed1.reasons
    assert parsed2.report == parsed1.report
    assert parsed2.label == parsed1.label
    assert parsed2.fake_score == parsed1.fake_score

    # 下游节点完全未执行，仅 task_started -> node_start(intake) -> node_end(intake) -> final
    assert len(clf.calls) == 1
    assert [et for et, _ in events2] == ["task_started", "node_start", "node_end", "final"]
    assert events2[-1][1]["result"]["cache_hit"] is True
