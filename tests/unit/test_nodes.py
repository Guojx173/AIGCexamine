"""`app.graph.nodes` 七个节点契约、事件时序、并发信号量与缓存回填离线单测（T34）。"""

from __future__ import annotations

import ast
import asyncio
import inspect
import time
from pathlib import Path
from typing import Any

import pytest

from app import db
from app.config import Settings, pipeline_version
from app.graph import nodes
from app.graph.context import RunContext, make_runnable_config
from app.graph.state import ForensicState
from app.schemas import (
    ArtifactRef,
    CostInfo,
    DetectionResult,
    EventType,
    EvidenceItem,
    LocalModelResult,
    LocalModelScore,
    MetadataResult,
    MetadataScore,
    NodeName,
    NodeTrace,
    ReasonItem,
    RouteDecisionEvent,
    ScoresBreakdown,
    TimingInfo,
    VLMFinding,
    VLMResult,
    VLMScore,
)
from app.tools import images
from app.tools.vlm import MockVLM, OffVLM, VLMError
from tests.conftest import FailingVLM, FakeClassifier

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
NODES_FILE: Path = REPO_ROOT / "app" / "graph" / "nodes.py"

# SPEC §5.2 规定的各节点独占写入字段白名单（不含 @traced 统一注入的 trace / errors）
EXPECTED_EXCLUSIVE_KEYS: dict[str, frozenset[str]] = {
    "intake": frozenset({"image_info", "cache_hit", "verdict"}),
    "metadata_tool": frozenset({"metadata_result"}),
    "local_classifier": frozenset({"local_result"}),
    "router": frozenset({"route", "route_reason"}),
    "artifact_tool": frozenset({"artifacts"}),
    "vlm_review": frozenset({"vlm_result"}),
    "synthesizer": frozenset({"verdict", "degraded"}),
}


# ---------------------------------------------------------------------------
# 1) Code Review 清单：签名规范与节点写 Key 边界静态 + 动态核验
# ---------------------------------------------------------------------------


def test_all_seven_nodes_signatures_and_ast_written_keys_checklist() -> None:
    """静态扫描 nodes.py 语法树与函数签名，确保各节点只写 SPEC §5.2 授权的专属 key。"""
    assert set(nodes.__all__) == set(EXPECTED_EXCLUSIVE_KEYS)

    # 1. 检查包装后全部 7 个节点均暴露双参签名 (state, config)，规避 T30 坑点 3
    for fn_name in EXPECTED_EXCLUSIVE_KEYS:
        node_fn = getattr(nodes, fn_name)
        sig = inspect.signature(node_fn)
        assert len(sig.parameters) == 2, f"{fn_name} 必须暴露 (state, config) 双参签名"

    # 2. 并行组写 key 互不相交（规避 T30 坑点 2 InvalidUpdateError）
    assert EXPECTED_EXCLUSIVE_KEYS["metadata_tool"].isdisjoint(
        EXPECTED_EXCLUSIVE_KEYS["local_classifier"]
    )
    assert EXPECTED_EXCLUSIVE_KEYS["artifact_tool"].isdisjoint(
        EXPECTED_EXCLUSIVE_KEYS["vlm_review"]
    )

    # 3. AST 扫描每个 async def 节点体内的所有 return 字典与 NodeSkipped(updates=...) 字典键
    tree = ast.parse(NODES_FILE.read_text(encoding="utf-8"), filename="app/graph/nodes.py")
    async_funcs: dict[str, ast.AsyncFunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
    }
    assert set(EXPECTED_EXCLUSIVE_KEYS).issubset(async_funcs)

    for fn_name, allowed_keys in EXPECTED_EXCLUSIVE_KEYS.items():
        fn_ast = async_funcs[fn_name]
        observed_keys: set[str] = set()

        for child in ast.walk(fn_ast):
            if isinstance(child, ast.Return) and isinstance(child.value, ast.Dict):
                for k in child.value.keys:
                    assert isinstance(k, ast.Constant) and isinstance(k.value, str)
                    observed_keys.add(k.value)
            elif (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "NodeSkipped"
            ):
                for kw in child.keywords:
                    if kw.arg == "updates" and isinstance(kw.value, ast.Dict):
                        for k in kw.value.keys:
                            assert isinstance(k, ast.Constant) and isinstance(k.value, str)
                            observed_keys.add(k.value)

        assert observed_keys, f"节点 {fn_name} 未检测到任何写状态字典"
        illegal = observed_keys - allowed_keys
        assert not illegal, f"节点 {fn_name} 越权写入了非自身负责的 key: {illegal}"
        assert observed_keys == allowed_keys, (
            f"节点 {fn_name} 实际写入键集合 {observed_keys} 与 SPEC §5.2 {set(allowed_keys)} 不一致"
        )


# ---------------------------------------------------------------------------
# 2) intake：解码、未命中、A10 缓存命中回填、use_cache=False 与降级记录隔离
# ---------------------------------------------------------------------------


def _make_sample_cached_result(
    *,
    orig_task_id: str,
    pv: str,
) -> DetectionResult:
    """构造带完整深路径开销、耗时与证据图 URL 的历史成功结果，用于验证 A10 回填。"""
    return DetectionResult(
        task_id=orig_task_id,
        label="fake",
        fake_score=0.682,
        confidence=0.682,
        route="deep",
        route_reason="local fake_prob=0.55 in ambiguous range (0.08, 0.92)",
        cache_hit=False,
        degraded=False,
        scores=ScoresBreakdown(
            metadata=MetadataScore(has_exif=False, generator_trace=None),
            local_model=LocalModelScore(
                model_id="Organika/sdxl-detector",
                fake_prob=0.55,
                latency_ms=87,
                precision="fp16",
            ),
            vlm=VLMScore(model="qwen3-vl-plus", suspicion=0.88, prompt_variant="blind"),
        ),
        reasons=[
            ReasonItem(
                source="local_model",
                text="本地检测器给出伪造概率 0.55，处于模糊区间",
                weight=0.6,
            ),
            ReasonItem(source="vlm", text="[hands/high] 右手呈现六指畸形", weight=0.4),
            ReasonItem(
                source="metadata",
                text="未发现生成器痕迹；无 EXIF（社交平台常见，不作判据）",
                weight=0.0,
            ),
        ],
        evidence=[
            EvidenceItem(
                type="ela_heatmap",
                url=f"/artifacts/{orig_task_id}/ela.png",
                note="ELA 对重压缩图可靠性有限",
            ),
            EvidenceItem(
                type="fft_spectrum",
                url=f"/artifacts/{orig_task_id}/fft.png",
                note="仅供参考，不参与打分",
            ),
        ],
        report="综合结论：疑似 AI 生成（0.68，未校准）。",
        cost=CostInfo(vlm_calls=1, input_tokens=1450, output_tokens=210, est_cost_usd=0.0021),
        timing=TimingInfo(
            total_ms=6420,
            per_node_ms={
                "intake": 12,
                "metadata_tool": 5,
                "local_classifier": 87,
                "router": 1,
                "artifact_tool": 310,
                "vlm_review": 5900,
                "synthesizer": 3,
            },
        ),
        pipeline_version=pv,
    )


async def test_intake_cache_miss_writes_only_image_info_and_cache_hit(
    rgb_jpeg_img: Path,
    test_settings: Settings,
) -> None:
    """缓存未命中时：intake 只写 image_info 与 cache_hit=False，并发出标准 summary。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        repo=repo,
        settings=test_settings,
        use_cache=True,
    )

    sha = images.sha256_file(rgb_jpeg_img)
    state: ForensicState = {
        "task_id": "01J_MISS_001",
        "image_path": str(rgb_jpeg_img),
        "image_sha256": sha,
        "force_deep": False,
        "cfg": test_settings.to_pipeline_config().to_dict(),
    }

    out = await nodes.intake(state, make_runnable_config(ctx))

    assert set(out.keys()) == {"image_info", "cache_hit", "trace"}
    assert out["cache_hit"] is False
    assert "verdict" not in out
    assert out["image_info"].width == 320
    assert out["image_info"].height == 240
    assert out["image_info"].format == "JPEG"

    assert [et for et, _ in events] == ["node_start", "node_end"]
    assert events[1][1]["summary"] == {
        "cache_hit": False,
        "width": 320,
        "height": 240,
        "format": "JPEG",
    }


async def test_intake_cache_hit_backfills_verdict_per_a10_and_respects_use_cache_flag(
    rgb_jpeg_img: Path,
    test_settings: Settings,
) -> None:
    """缓存命中时严格按 A10 回填 task_id/cache_hit/timing/cost=0 并保留原任务证据图 URL 与结论。"""
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    pv = pipeline_version(test_settings)
    sha = images.sha256_file(rgb_jpeg_img)

    orig_res = _make_sample_cached_result(orig_task_id="01J_ORIG_TASK", pv=pv)
    repo.insert(
        task_id="01J_ORIG_TASK",
        image_sha256=sha,
        pipeline_version=pv,
        force_deep=False,
        status="succeeded",
        degraded=False,
        result=orig_res,
    )

    events: list[tuple[EventType, dict[str, Any]]] = []
    t_outer = time.perf_counter() - 0.015  # 模拟外层启动已过去约 15ms
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        repo=repo,
        settings=test_settings,
        use_cache=True,
        started_perf=t_outer,
    )
    state: ForensicState = {
        "task_id": "01J_HIT_NEW_TASK",
        "image_path": str(rgb_jpeg_img),
        "image_sha256": sha,
        "force_deep": False,
        "cfg": test_settings.to_pipeline_config().to_dict(),
    }

    out = await nodes.intake(state, make_runnable_config(ctx))

    assert set(out.keys()) == {"image_info", "cache_hit", "verdict", "trace"}
    assert out["cache_hit"] is True
    assert events[1][1]["summary"]["cache_hit"] is True

    verdict = out["verdict"]
    validated = DetectionResult.model_validate(verdict)
    assert validated.task_id == "01J_HIT_NEW_TASK"
    assert validated.cache_hit is True
    # A10：本次未调用 VLM，cost 必须全量清零
    assert validated.cost == CostInfo(
        vlm_calls=0,
        input_tokens=0,
        output_tokens=0,
        est_cost_usd=0.0,
    )
    # A10：timing 使用本次实际墙钟耗时，绝不沿用历史 6420ms 与 7 节点明细
    assert set(validated.timing.per_node_ms.keys()) == {"intake"}
    assert 10 <= validated.timing.total_ms < 1000
    assert validated.timing.total_ms >= validated.timing.per_node_ms["intake"]
    # A10：evidence 继续指向原任务的证据图 URL；route / reasons / report / scores 原样沿用
    assert [e.url for e in validated.evidence] == [
        "/artifacts/01J_ORIG_TASK/ela.png",
        "/artifacts/01J_ORIG_TASK/fft.png",
    ]
    assert validated.route == orig_res.route
    assert validated.route_reason == orig_res.route_reason
    assert validated.reasons == orig_res.reasons
    assert validated.report == orig_res.report
    assert validated.label == orig_res.label
    assert validated.fake_score == orig_res.fake_score

    # A7：当 use_cache=False 时（离线评测模式），即使库中有同键记录也绝不命中缓存
    no_cache_ctx = RunContext(repo=repo, settings=test_settings, use_cache=False)
    miss_out = await nodes.intake(state, make_runnable_config(no_cache_ctx))
    assert set(miss_out.keys()) == {"image_info", "cache_hit", "trace"}
    assert miss_out["cache_hit"] is False
    assert "verdict" not in miss_out


# ---------------------------------------------------------------------------
# 3) metadata_tool：硬证据提取与故障容错
# ---------------------------------------------------------------------------


async def test_metadata_tool_extracts_sd_trace_and_handles_missing_file(
    sd_parameters_png: Path,
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    """metadata_tool 正常时只写 metadata_result；文件损坏/缺失时转写 errors 且不抛异常。"""
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        settings=test_settings,
    )

    out = await nodes.metadata_tool(
        {"image_path": str(sd_parameters_png)},
        make_runnable_config(ctx),
    )
    assert set(out.keys()) == {"metadata_result", "trace"}
    assert out["metadata_result"].generator_trace == "png_chunk:parameters"
    assert events[1][1]["summary"] == {
        "has_exif": False,
        "generator_trace": "png_chunk:parameters",
    }

    err_out = await nodes.metadata_tool(
        {"image_path": str(tmp_path / "missing.png")},
        make_runnable_config(ctx),
    )
    assert set(err_out.keys()) == {"errors", "trace"}
    assert "metadata_result" not in err_out
    assert err_out["trace"][0].status == "error"


# ---------------------------------------------------------------------------
# 4) local_classifier：先取 GPU 信号量再 to_thread，以及并发串行保护
# ---------------------------------------------------------------------------


async def test_local_classifier_acquires_semaphore_before_to_thread_and_serializes(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """严格验证 local_classifier 先获取 gpu_sem 再调用 asyncio.to_thread，且并发调用严格串行。"""
    step_log: list[str] = []

    class _TrackingSemaphore:
        def __init__(self) -> None:
            self._inner = asyncio.Semaphore(1)

        async def __aenter__(self) -> None:
            await self._inner.__aenter__()
            step_log.append("sem_acquired")

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            step_log.append("sem_released")
            await self._inner.__aexit__(exc_type, exc, tb)

    orig_to_thread = asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        step_log.append("to_thread_enter")
        try:
            return await orig_to_thread(func, *args, **kwargs)
        finally:
            step_log.append("to_thread_exit")

    monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)

    events: list[tuple[EventType, dict[str, Any]]] = []
    single_clf = FakeClassifier(fake_prob=0.93, device="cuda", precision="fp16")
    tracking_ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        classifier=single_clf,
        gpu_sem=_TrackingSemaphore(),  # type: ignore[arg-type]
        settings=test_settings,
    )

    out = await nodes.local_classifier(
        {"image_path": str(rgb_jpeg_img)},
        make_runnable_config(tracking_ctx),
    )
    assert step_log == ["sem_acquired", "to_thread_enter", "to_thread_exit", "sem_released"]
    assert set(out.keys()) == {"local_result", "trace"}
    assert out["local_result"].fake_prob == 0.93
    assert events[1][1]["summary"] == {
        "fake_prob": 0.93,
        "device": "cuda",
        "precision": "fp16",
    }

    # 恢复原生 to_thread，并发启动 5 个推理任务，验证 Semaphore(1) 强制 max_concurrent_calls == 1
    monkeypatch.setattr(asyncio, "to_thread", orig_to_thread)
    concurrent_clf = FakeClassifier(fake_prob=0.42, delay_s=0.015)
    shared_ctx = RunContext(
        classifier=concurrent_clf,
        gpu_sem=asyncio.Semaphore(1),
        settings=test_settings,
    )
    cfg = make_runnable_config(shared_ctx)
    results = await asyncio.gather(
        *(nodes.local_classifier({"image_path": str(rgb_jpeg_img)}, cfg) for _ in range(5))
    )
    assert len(results) == 5
    assert concurrent_clf.max_concurrent_calls == 1
    assert len(concurrent_clf.calls) == 5

    # 异常释放测试：推理抛错时被 @traced 转为 errors，且信号量正常释放不死锁
    failing_clf = FakeClassifier(error=RuntimeError("cuda oom even after fallback"))
    fail_ctx = RunContext(classifier=failing_clf, settings=test_settings)
    err_out = await nodes.local_classifier(
        {"image_path": str(rgb_jpeg_img)},
        make_runnable_config(fail_ctx),
    )
    assert set(err_out.keys()) == {"errors", "trace"}
    assert "local_result" not in err_out
    assert not fail_ctx.gpu_sem.locked()


# ---------------------------------------------------------------------------
# 5) router：路由决策与额外发射 route_decision 事件（A12）
# ---------------------------------------------------------------------------


async def test_router_emits_route_decision_between_start_and_end_for_both_routes(
    test_settings: Settings,
) -> None:
    """验证 router 在 node_start 与 node_end 之间额外发出合规的 route_decision 事件。"""
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        settings=test_settings,
    )
    cfg_dict = test_settings.to_pipeline_config().to_dict()

    # 1) 快路径 short_circuit
    sc_state: ForensicState = {
        "metadata_result": MetadataResult(has_exif=False, generator_trace=None),
        "local_result": LocalModelResult(
            model_id="fake",
            fake_prob=0.97,
            device="cuda",
            precision="fp16",
            latency_ms=10,
        ),
        "force_deep": False,
        "cfg": cfg_dict,
    }
    sc_out = await nodes.router(sc_state, make_runnable_config(ctx))

    assert set(sc_out.keys()) == {"route", "route_reason", "trace"}
    assert sc_out["route"] == "short_circuit"
    assert [et for et, _ in events] == ["node_start", "route_decision", "node_end"]

    rd_payload = events[1][1]
    validated_rd = RouteDecisionEvent.model_validate(
        {"seq": 1, "task_id": "01J_ROUTER", "ts": 1733650000.0, **rd_payload}
    )
    assert validated_rd.route == "short_circuit"
    assert validated_rd.thresholds.hi == 0.92
    assert validated_rd.thresholds.lo == 0.08
    assert validated_rd.skipped_nodes == [NodeName.ARTIFACT_TOOL, NodeName.VLM_REVIEW]
    assert events[2][1]["summary"] == {
        "route": "short_circuit",
        "reason": sc_out["route_reason"],
    }

    # 2) 深路径 deep（模糊区间）
    events.clear()
    deep_state: ForensicState = {
        "metadata_result": MetadataResult(has_exif=False, generator_trace=None),
        "local_result": LocalModelResult(
            model_id="fake",
            fake_prob=0.55,
            device="cuda",
            precision="fp16",
            latency_ms=10,
        ),
        "force_deep": False,
        "cfg": cfg_dict,
    }
    deep_out = await nodes.router(deep_state, make_runnable_config(ctx))

    assert set(deep_out.keys()) == {"route", "route_reason", "trace"}
    assert deep_out["route"] == "deep"
    assert [et for et, _ in events] == ["node_start", "route_decision", "node_end"]
    assert events[1][1]["route"] == "deep"
    assert events[1][1]["skipped_nodes"] == []


# ---------------------------------------------------------------------------
# 6) artifact_tool：ELA / FFT 证据图生成与失败隔离
# ---------------------------------------------------------------------------


async def test_artifact_tool_generates_ela_and_fft_and_isolates_errors(
    rgb_jpeg_img: Path,
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    """artifact_tool 将 ela.png/fft.png 写入 artifacts_dir/{task_id}/，只写 artifacts key。"""
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        settings=test_settings,
    )

    out = await nodes.artifact_tool(
        {"task_id": "01J_ART_001", "image_path": str(rgb_jpeg_img)},
        make_runnable_config(ctx),
    )
    assert set(out.keys()) == {"artifacts", "trace"}
    refs: list[ArtifactRef] = out["artifacts"]
    assert [r.kind for r in refs] == ["ela_heatmap", "fft_spectrum"]
    assert [r.url for r in refs] == [
        "/artifacts/01J_ART_001/ela.png",
        "/artifacts/01J_ART_001/fft.png",
    ]
    for ref in refs:
        assert Path(ref.path).is_file()
    assert events[1][1]["summary"] == {"artifacts": ["ela_heatmap", "fft_spectrum"]}

    err_out = await nodes.artifact_tool(
        {"task_id": "01J_ART_ERR", "image_path": str(tmp_path / "no_such.jpg")},
        make_runnable_config(ctx),
    )
    assert set(err_out.keys()) == {"errors", "trace"}
    assert "artifacts" not in err_out


# ---------------------------------------------------------------------------
# 7) vlm_review：正常审查、OffVLM 跳过（A6）与 VLMError 降级落账（SPEC §5.6）
# ---------------------------------------------------------------------------


async def test_vlm_review_mock_ok_off_skipped_and_failing_error(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
    failing_vlm: FailingVLM,
) -> None:
    """验证 vlm_review 三种标准分支：Mock 正常返回、OffVLM 标 skipped 无 errors、失败写 errors。"""
    sha = images.sha256_file(rgb_jpeg_img)
    base_state: ForensicState = {
        "image_path": str(rgb_jpeg_img),
        "image_sha256": sha,
        "cfg": test_settings.to_pipeline_config().to_dict(),
    }

    # 1) 正常返回（MockVLM）
    ok_events: list[tuple[EventType, dict[str, Any]]] = []
    ok_ctx = RunContext(
        emit=lambda et, payload: ok_events.append((et, payload)),
        vlm=mock_vlm,
        settings=test_settings,
    )
    ok_out = await nodes.vlm_review(base_state, make_runnable_config(ok_ctx))
    assert set(ok_out.keys()) == {"vlm_result", "trace"}
    assert isinstance(ok_out["vlm_result"], VLMResult)
    assert set(ok_events[1][1]["summary"].keys()) == {
        "suspicion",
        "n_findings",
        "input_tokens",
        "output_tokens",
    }

    # 2) VLM_MODE=off / OffVLM -> status='skipped'，vlm_result=None，不写 errors（A6）
    skip_events: list[tuple[EventType, dict[str, Any]]] = []
    off_settings = test_settings.model_copy(update={"vlm_mode": "off"})
    skip_ctx = RunContext(
        emit=lambda et, payload: skip_events.append((et, payload)),
        vlm=OffVLM(),
        settings=off_settings,
    )
    skip_out = await nodes.vlm_review(base_state, make_runnable_config(skip_ctx))
    assert set(skip_out.keys()) == {"vlm_result", "trace"}
    assert skip_out["vlm_result"] is None
    assert "errors" not in skip_out
    assert skip_out["trace"][0].status == "skipped"
    assert skip_events[1][1]["status"] == "skipped"
    assert skip_events[1][1]["summary"] == {}

    # 3) VLMError -> status='error'，写 errors，不写 vlm_result（保持 None）
    err_ctx = RunContext(vlm=failing_vlm, settings=test_settings)
    err_out = await nodes.vlm_review(base_state, make_runnable_config(err_ctx))
    assert set(err_out.keys()) == {"errors", "trace"}
    assert "vlm_result" not in err_out
    assert err_out["errors"][0]["type"] == VLMError.__name__
    assert err_out["trace"][0].status == "error"


# ---------------------------------------------------------------------------
# 8) synthesizer：融合 + 报告组装、节点耗时汇总与缺失分支降级
# ---------------------------------------------------------------------------


async def test_synthesizer_builds_full_result_and_handles_vlm_degradation(
    test_settings: Settings,
) -> None:
    """验证 synthesizer 只写 verdict 与 degraded，汇总含自身的 per_node_ms，并正确处理降级。"""
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        settings=test_settings,
        started_perf=time.perf_counter() - 0.05,
    )
    cfg_dict = test_settings.to_pipeline_config().to_dict()
    prior_traces = [
        NodeTrace(node=NodeName.INTAKE, status="ok", started_at=1.0, elapsed_ms=8),
        NodeTrace(node=NodeName.METADATA_TOOL, status="ok", started_at=1.0, elapsed_ms=4),
        NodeTrace(node=NodeName.LOCAL_CLASSIFIER, status="ok", started_at=1.0, elapsed_ms=35),
        NodeTrace(node=NodeName.ROUTER, status="ok", started_at=1.0, elapsed_ms=1),
        NodeTrace(node=NodeName.ARTIFACT_TOOL, status="ok", started_at=1.0, elapsed_ms=22),
        NodeTrace(node=NodeName.VLM_REVIEW, status="ok", started_at=1.0, elapsed_ms=120),
    ]
    vlm_res = VLMResult(
        model="qwen3-vl-plus",
        prompt_variant="blind",
        suspicion=0.88,
        findings=[VLMFinding(category="hands", description="右手呈现六指畸形", severity="high")],
        summary="手部结构存在显著生成伪影。",
        input_tokens=1450,
        output_tokens=210,
        latency_ms=120,
    )

    deep_state: ForensicState = {
        "task_id": "01J_SYNTH_OK",
        "route": "deep",
        "route_reason": "local fake_prob=0.55 in ambiguous range (0.08, 0.92)",
        "cfg": cfg_dict,
        "metadata_result": MetadataResult(has_exif=False, generator_trace=None),
        "local_result": LocalModelResult(
            model_id="Organika/sdxl-detector",
            fake_prob=0.55,
            device="cuda",
            precision="fp16",
            latency_ms=35,
        ),
        "vlm_result": vlm_res,
        "artifacts": [
            ArtifactRef(
                kind="ela_heatmap",
                path="data/artifacts/01J_SYNTH_OK/ela.png",
                url="/artifacts/01J_SYNTH_OK/ela.png",
                note="ELA 对重压缩图可靠性有限",
            )
        ],
        "trace": prior_traces,
    }

    out = await nodes.synthesizer(deep_state, make_runnable_config(ctx))

    assert set(out.keys()) == {"verdict", "degraded", "trace"}
    assert out["degraded"] is False
    parsed = DetectionResult.model_validate(out["verdict"])
    assert parsed.label == "fake"
    assert parsed.fake_score == pytest.approx(0.682)
    assert parsed.degraded is False
    assert "synthesizer" in parsed.timing.per_node_ms
    assert "vlm_review" in parsed.timing.per_node_ms
    assert events[1][1]["summary"] == {
        "label": "fake",
        "fake_score": 0.682,
        "degraded": False,
    }

    # VLM 缺失降级（vlm_result=None）
    degraded_state: ForensicState = {**deep_state, "vlm_result": None}
    deg_out = await nodes.synthesizer(degraded_state, make_runnable_config(ctx))
    assert set(deg_out.keys()) == {"verdict", "degraded", "trace"}
    assert deg_out["degraded"] is True
    assert deg_out["verdict"]["degraded"] is True
    assert deg_out["verdict"]["label"] == "uncertain"
    assert deg_out["verdict"]["fake_score"] == pytest.approx(0.55)
