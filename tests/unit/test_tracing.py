"""`app.graph.context` 与 `app.graph.tracing` 离线单元测试（T33）。"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

import pytest

from app.config import Settings
from app.graph.context import (
    ClassifierProtocol,
    DetectionRepoProtocol,
    RunContext,
    get_ctx,
    make_runnable_config,
)
from app.graph.report import build_timing
from app.graph.state import ForensicState
from app.graph.tracing import NodeSkipped, traced
from app.schemas import EventType, NodeName, NodeTrace
from app.tools.vlm import MockVLM, VLMError
from tests.conftest import FailingVLM, FakeClassifier


class _FakeRepo:
    """最小内存仓储替身，用于验证 `DetectionRepoProtocol` 结构化兼容。"""

    def find_cached(
        self,
        image_sha256: str,
        force_deep: bool,
        pipeline_version: str,
    ) -> dict[str, Any] | None:
        _ = (image_sha256, force_deep, pipeline_version)
        return None


def test_run_context_defaults_protocols_and_config_extraction() -> None:
    """验证 RunContext 默认构造、协议匹配、零拷贝引用提取及缺失 config 报错。"""
    default_ctx = RunContext()
    default_ctx.emit("node_start", {"node": "intake"})  # 默认空回调安全不报错
    assert default_ctx.use_cache is True
    assert default_ctx.started_perf is None
    assert isinstance(default_ctx.gpu_sem, asyncio.Semaphore)

    classifier = FakeClassifier(fake_prob=0.8)
    repo = _FakeRepo()
    vlm = MockVLM()
    assert isinstance(classifier, ClassifierProtocol)
    assert isinstance(repo, DetectionRepoProtocol)

    ctx = RunContext(
        classifier=classifier,
        vlm=vlm,
        repo=repo,
        settings=Settings(),
        use_cache=False,
        started_perf=123.456,
    )
    cfg = make_runnable_config(ctx)
    extracted = get_ctx(cfg)
    assert extracted is ctx
    assert extracted.use_cache is False
    assert extracted.started_perf == 123.456

    for bad_cfg in (None, {}, {"configurable": {}}, {"configurable": {"ctx": None}}):
        with pytest.raises(RuntimeError):
            get_ctx(bad_cfg)  # type: ignore[arg-type]


async def test_traced_normal_execution_emits_start_then_end_and_records_trace() -> None:
    """正常路径：按序发出 node_start -> node_end，记录 trace(status='ok') 并提取 summary。"""
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(emit=lambda et, payload: events.append((et, payload)))
    cfg = make_runnable_config(ctx)

    @traced(
        NodeName.LOCAL_CLASSIFIER,
        summarize=lambda out: {
            "fake_prob": out["fake_prob"],
            "device": "cpu",
            "precision": "fp32",
        },
    )
    async def fake_local_node(state: ForensicState, config: dict[str, Any]) -> dict[str, Any]:
        assert get_ctx(config) is ctx
        await asyncio.sleep(0.005)
        return {"fake_prob": 0.91, "task_echo": state.get("task_id")}

    out = await fake_local_node({"task_id": "01J_TRACE_OK"}, cfg)

    assert out["fake_prob"] == 0.91
    assert out["task_echo"] == "01J_TRACE_OK"
    assert "errors" not in out

    assert len(out["trace"]) == 1
    trace_item: NodeTrace = out["trace"][0]
    assert trace_item.node == NodeName.LOCAL_CLASSIFIER
    assert trace_item.status == "ok"
    assert trace_item.error is None
    assert trace_item.elapsed_ms >= 0
    assert trace_item.started_at > 0

    assert [et for et, _ in events] == ["node_start", "node_end"]
    assert events[0][1] == {"node": "local_classifier"}
    assert events[1][1] == {
        "node": "local_classifier",
        "status": "ok",
        "elapsed_ms": trace_item.elapsed_ms,
        "summary": {"fake_prob": 0.91, "device": "cpu", "precision": "fp32"},
        "error": None,
    }


async def test_traced_preserves_inner_route_decision_event_ordering() -> None:
    """节点内部额外发射 route_decision 时（A12），顺序严格为 start -> route_decision -> end。"""
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(emit=lambda et, payload: events.append((et, payload)))

    @traced("router", summarize=lambda out: {"route": out["route"], "reason": out["route_reason"]})
    async def router_node(state: ForensicState, config: dict[str, Any]) -> dict[str, Any]:
        _ = state
        get_ctx(config).emit("route_decision", {"route": "short_circuit"})
        return {"route": "short_circuit", "route_reason": "local fake_prob=0.97 >= hi(0.92)"}

    await router_node({}, make_runnable_config(ctx))
    assert [et for et, _ in events] == ["node_start", "route_decision", "node_end"]


async def test_traced_catches_exception_writes_errors_and_emits_start_end() -> None:
    """异常路径：吞并异常不崩溃，写入 errors 与 trace(status='error')，emit 依次收到 start、end。"""
    events: list[tuple[EventType, dict[str, Any]]] = []
    failing_vlm = FailingVLM("upstream 503 after retry")
    ctx = RunContext(
        emit=lambda et, payload: events.append((et, payload)),
        vlm=failing_vlm,
    )
    summarize_called = False

    def _should_not_run(out: Any) -> dict[str, Any]:
        nonlocal summarize_called
        summarize_called = True
        return {"suspicion": out["vlm_result"].suspicion}

    @traced(NodeName.VLM_REVIEW, summarize=_should_not_run)
    async def vlm_node(state: ForensicState, config: dict[str, Any]) -> dict[str, Any]:
        vlm = get_ctx(config).vlm
        assert vlm is not None
        res = await vlm.review(state["image_path"])
        return {"vlm_result": res}

    out = await vlm_node({"image_path": "dummy.jpg"}, make_runnable_config(ctx))

    assert summarize_called is False
    assert "vlm_result" not in out
    assert out["errors"] == [
        {
            "node": "vlm_review",
            "type": VLMError.__name__,
            "message": "upstream 503 after retry",
        }
    ]
    assert len(out["trace"]) == 1
    trace_item: NodeTrace = out["trace"][0]
    assert trace_item.node == NodeName.VLM_REVIEW
    assert trace_item.status == "error"
    assert trace_item.error == "VLMError: upstream 503 after retry"

    assert [et for et, _ in events] == ["node_start", "node_end"]
    assert events[0][1] == {"node": "vlm_review"}
    assert events[1][1] == {
        "node": "vlm_review",
        "status": "error",
        "elapsed_ms": trace_item.elapsed_ms,
        "summary": {},
        "error": "VLMError: upstream 503 after retry",
    }


async def test_traced_node_skipped_marks_skipped_without_errors() -> None:
    """跳过路径（A6）：记录 trace(status='skipped') 且不写 errors，按序发 start -> end。"""
    events: list[tuple[EventType, dict[str, Any]]] = []
    ctx = RunContext(emit=lambda et, payload: events.append((et, payload)))

    @traced(
        NodeName.VLM_REVIEW,
        summarize=lambda out: {"suspicion": out["vlm_result"].suspicion},
    )
    async def off_vlm_node(state: ForensicState, config: dict[str, Any]) -> dict[str, Any]:
        _ = (state, config)
        raise NodeSkipped(updates={"vlm_result": None}, reason="VLM_MODE=off")

    out = await off_vlm_node({}, make_runnable_config(ctx))

    assert out["vlm_result"] is None
    assert "errors" not in out
    assert len(out["trace"]) == 1
    assert out["trace"][0].status == "skipped"
    assert out["trace"][0].error is None

    assert [et for et, _ in events] == ["node_start", "node_end"]
    assert events[1][1]["status"] == "skipped"
    assert events[1][1]["summary"] == {}
    assert events[1][1]["error"] is None


async def test_traced_signature_lock_and_report_timing_integration() -> None:
    """验证单参节点包装后仍暴露双参签名（规避 T30 坑点 3），且 trace 与 build_timing 无缝衔接。"""

    @traced("intake", summarize=lambda _: {"cache_hit": False})
    async def single_arg_intake(state: ForensicState) -> dict[str, Any]:
        _ = state
        return {"cache_hit": False}

    sig = inspect.signature(single_arg_intake)
    assert len(sig.parameters) == 2

    ctx = RunContext()
    cfg = make_runnable_config(ctx)
    out = await single_arg_intake({}, cfg)

    timing = build_timing(out["trace"], total_ms=25)
    assert timing.total_ms == 25
    assert "intake" in timing.per_node_ms


def test_traced_rejects_invalid_node_name_or_sync_function() -> None:
    """装饰期即拦截非法节点名与非协程同步函数。"""
    with pytest.raises(ValueError):
        traced("not_a_valid_node_name")

    with pytest.raises(TypeError, match="async"):

        @traced(NodeName.INTAKE)
        def sync_fn(state: ForensicState, config: dict[str, Any]) -> dict[str, Any]:  # type: ignore[arg-type]
            _ = (state, config)
            return {}
