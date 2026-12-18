"""`app.services.task_manager` 任务缓冲、重放续传与 TTL 清理离线单元测试（T50）。"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from app.config import Settings
from app.schemas import (
    DetectionResult,
    ErrorEvent,
    FinalEvent,
    NodeEndEvent,
    NodeStartEvent,
    RouteDecisionEvent,
    TaskStartedEvent,
)
from app.services.task_manager import (
    TaskManager,
    TaskNotFoundError,
    TaskRun,
)
from tests.unit.test_schemas import SPEC_6_4_EXAMPLE_JSON


class _FakeClock:
    """可控单调测试时钟，用于零延迟确定性验证 TTL 边界。"""

    def __init__(self, initial: float = 1_733_650_000.0) -> None:
        self.now: float = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


async def _collect_stream(
    aiter: Any,
    *,
    delay_per_item_s: float = 0.0,
) -> list[dict[str, Any]]:
    """消费整个异步事件生成器并返回收到的事件列表。"""
    collected: list[dict[str, Any]] = []
    async for item in aiter:
        collected.append(item)
        if delay_per_item_s > 0.0:
            await asyncio.sleep(delay_per_item_s)
    return collected


async def test_task_run_core_fields_and_t02_schema_envelopes() -> None:
    """验证 TaskRun 核心字段（buffer/events、seq、Condition、done）及 T02 事件信封补全。"""
    clock = _FakeClock(1_733_650_000.5)
    manager = TaskManager(clock=clock)
    run = manager.create("01J_T50_SCHEMA")

    assert isinstance(run, TaskRun)
    assert run.events == []
    assert run.buffer is run.events
    assert run.next_seq == 0
    assert run.done is False
    assert isinstance(run.cond, asyncio.Condition)
    assert run.finished_at is None
    assert run.status == "queued"

    # 故意在 payload 中混入伪造的 seq/task_id/ts，确认会被权威信封覆盖
    ev0 = run.emit(
        "task_started",
        {
            "seq": 999,
            "task_id": "SPOOFED",
            "ts": 0.0,
            "image_sha256": "ab12cd34",
            "force_deep": False,
            "pipeline_version": "v0.1+8a3f2c",
        },
    )
    assert run.status == "running"
    assert ev0["seq"] == 0
    assert ev0["event"] == "task_started"
    TaskStartedEvent.model_validate(ev0["data"])
    assert ev0["data"]["seq"] == 0
    assert ev0["data"]["task_id"] == "01J_T50_SCHEMA"
    assert ev0["data"]["ts"] == 1_733_650_000.5

    clock.advance(0.05)
    ev1 = run.emit("node_start", {"node": "local_classifier"})
    NodeStartEvent.model_validate(ev1["data"])

    clock.advance(0.08)
    ev2 = run.emit(
        "node_end",
        {
            "node": "local_classifier",
            "status": "ok",
            "elapsed_ms": 80,
            "summary": {"fake_prob": 0.97, "device": "cuda", "precision": "fp16"},
            "error": None,
        },
    )
    NodeEndEvent.model_validate(ev2["data"])

    clock.advance(0.01)
    ev3 = run.emit(
        "route_decision",
        {
            "route": "short_circuit",
            "reason": "local fake_prob=0.97 >= hi(0.92)",
            "thresholds": {"hi": 0.92, "lo": 0.08},
            "skipped_nodes": ["artifact_tool", "vlm_review"],
        },
    )
    RouteDecisionEvent.model_validate(ev3["data"])

    clock.advance(0.02)
    sample_result = DetectionResult.model_validate_json(SPEC_6_4_EXAMPLE_JSON)
    ev4 = run.emit("final", {"result": sample_result})
    FinalEvent.model_validate(ev4["data"])

    assert [e["seq"] for e in run.events] == [0, 1, 2, 3, 4]
    assert run.next_seq == 5
    assert run.done is True
    assert run.status == "succeeded"
    assert run.finished_at == clock.now
    assert run.result is not None
    assert run.result["label"] == "fake"


async def test_late_subscriber_catches_up_buffered_and_live_events() -> None:
    """晚订阅补齐测试（运行中晚连接 + 结束后晚连接均能完整按序补齐全部事件）。"""
    manager = TaskManager()
    run = manager.create("01J_T50_LATE")

    # 1) 订阅者尚未连接前先发射 3 条事件
    run.emit(
        "task_started",
        {"image_sha256": "deadbeef", "force_deep": False, "pipeline_version": "v0.1+111111"},
    )
    run.emit("node_start", {"node": "intake"})
    run.emit(
        "node_end",
        {"node": "intake", "status": "ok", "elapsed_ms": 5, "summary": {}, "error": None},
    )
    assert run.done is False

    # 2) 运行中途启动晚订阅者：应立即补齐 seq=0,1,2 并继续等待后续事件
    consumer_task = asyncio.create_task(
        _collect_stream(manager.subscribe("01J_T50_LATE"))
    )
    await asyncio.sleep(0.01)
    assert not consumer_task.done()

    # 3) 继续发射实时事件并以 error 终态收尾
    run.emit("node_start", {"node": "router"})
    await asyncio.sleep(0)
    run.emit("error", {"code": "INTERNAL", "message": "simulated graph crash"})
    ErrorEvent.model_validate(run.events[-1]["data"])

    received = await asyncio.wait_for(consumer_task, timeout=1.0)
    assert [item["seq"] for item in received] == [0, 1, 2, 3, 4]
    assert [item["event"] for item in received] == [
        "task_started",
        "node_start",
        "node_end",
        "node_start",
        "error",
    ]

    # 4) 任务彻底 done 之后再次发起晚订阅：仍应完整补齐 0..4 并立即退出不阻塞
    post_done_received = await asyncio.wait_for(
        _collect_stream(run.subscribe()),
        timeout=1.0,
    )
    assert [item["seq"] for item in post_done_received] == [0, 1, 2, 3, 4]


async def test_subscribe_after_seq_resumes_from_next_event_including_zero() -> None:
    """after_seq 续传测试：覆盖 after_seq=0（falsy 边界）、中途续传、末尾空续传与负数回退。"""
    manager = TaskManager()
    run = manager.create("01J_T50_RESUME")

    run.emit(
        "task_started",
        {"image_sha256": "aa00", "force_deep": True, "pipeline_version": "v0.1+222222"},
    )
    run.emit("node_start", {"node": "intake"})
    run.emit(
        "node_end",
        {"node": "intake", "status": "ok", "elapsed_ms": 4, "summary": {}, "error": None},
    )

    # A) after_seq=0 必须严格跳过 seq=0，从 seq=1 开始续传（绝不能因 0 为 falsy 重推 seq=0）
    sub_after_zero = asyncio.create_task(_collect_stream(run.subscribe(after_seq=0)))
    # B) after_seq=1 从 seq=2 开始续传
    sub_after_one = asyncio.create_task(
        _collect_stream(manager.subscribe("01J_T50_RESUME", after_seq=1))
    )
    # C) after_seq=2 当前已无未读缓冲，应挂起等待 seq=3+
    sub_at_tip = asyncio.create_task(_collect_stream(run.subscribe(after_seq=2)))
    await asyncio.sleep(0.01)
    assert not sub_at_tip.done()

    # 追加后续实时事件并结束
    run.emit("node_start", {"node": "metadata_tool"})
    run.emit(
        "node_end",
        {"node": "metadata_tool", "status": "ok", "elapsed_ms": 3, "summary": {}, "error": None},
    )
    run.mark_done()

    res_zero, res_one, res_tip = await asyncio.wait_for(
        asyncio.gather(sub_after_zero, sub_after_one, sub_at_tip),
        timeout=1.0,
    )
    assert [e["seq"] for e in res_zero] == [1, 2, 3, 4]
    assert [e["seq"] for e in res_one] == [2, 3, 4]
    assert [e["seq"] for e in res_tip] == [3, 4]

    # D) done 之后携带最新/超界 after_seq 重连：应返回空列表并立即结束
    assert await asyncio.wait_for(_collect_stream(run.subscribe(after_seq=4)), timeout=1.0) == []
    assert await asyncio.wait_for(_collect_stream(run.subscribe(after_seq=99)), timeout=1.0) == []

    # E) after_seq=-1 与 None 等价，从 seq=0 完整重放
    res_neg = await asyncio.wait_for(_collect_stream(run.subscribe(after_seq=-1)), timeout=1.0)
    assert [e["seq"] for e in res_neg] == [0, 1, 2, 3, 4]


async def test_subscribers_exit_cleanly_on_mark_done_and_support_concurrent_consumers() -> None:
    """验证 done 后所有等待中的并发订阅者（含慢消费者）均完整收齐事件并自动退出。"""
    clock = _FakeClock(1_733_660_000.0)
    manager = TaskManager(clock=clock)
    run = manager.create("01J_T50_DONE")

    # 三个并发消费者：快消费者、带消费延迟的慢消费者、以及稍后带 after_seq 加入的消费者
    fast_sub = asyncio.create_task(_collect_stream(run.subscribe()))
    slow_sub = asyncio.create_task(_collect_stream(run.subscribe(), delay_per_item_s=0.01))
    await asyncio.sleep(0.01)

    run.emit("node_start", {"node": "intake"})
    run.emit(
        "node_end",
        {"node": "intake", "status": "ok", "elapsed_ms": 2, "summary": {}, "error": None},
    )
    await asyncio.sleep(0.005)

    # 显式调用 mark_done（不发 final 事件）也必须唤醒全部订阅者使其正常退出
    clock.advance(1.5)
    run.mark_done()
    first_finished_at = run.finished_at
    assert run.done is True
    assert first_finished_at == 1_733_660_001.5

    # mark_done 幂等：重复调用不篡改首次 finished_at
    clock.advance(10.0)
    run.mark_done()
    assert run.finished_at == first_finished_at

    fast_events, slow_events = await asyncio.wait_for(
        asyncio.gather(fast_sub, slow_sub),
        timeout=1.0,
    )
    assert [e["seq"] for e in fast_events] == [0, 1]
    assert [e["seq"] for e in slow_events] == [0, 1]

    # 修改某个订阅者拿到的 data 字典不应污染 TaskRun 内部缓存
    fast_events[0]["data"]["node"] = "MUTATED"
    assert run.events[0]["data"]["node"] == "intake"

    # done 之后禁止继续 emit
    with pytest.raises(RuntimeError, match="done"):
        run.emit("node_start", {"node": "router"})


async def test_ttl_cleanup_evicts_only_expired_finished_tasks() -> None:
    """确定性时钟验证：过期已完成任务被清理，未超期已完成任务与长时间运行中任务均保留。"""
    clock = _FakeClock(1_000_000.0)
    manager = TaskManager(ttl_s=600.0, sweep_interval_s=60.0, clock=clock)

    expired_run = manager.create("01J_EXPIRED")
    fresh_done_run = manager.create("01J_FRESH_DONE")
    long_running_run = manager.create("01J_STILL_RUNNING")

    # t = 1_000_000: expired_run 完成；long_running_run 启动但未结束
    expired_run.emit("error", {"code": "INTERNAL", "message": "fail early"})
    long_running_run.emit("node_start", {"node": "vlm_review"})

    # t = 1_000_300 (+300s): fresh_done_run 完成
    clock.advance(300.0)
    fresh_done_run.emit(
        "final",
        {"result": json.loads(SPEC_6_4_EXAMPLE_JSON)},
    )

    # t = 1_000_600 (+600s 恰好等于 TTL 边界，尚未超过 600s): 均不应被清理
    clock.advance(300.0)
    assert manager.cleanup_expired() == []
    assert len(manager) == 3

    # t = 1_000_600.1 (+600.1s > 600s):
    # - expired_run 已完成 600.1s -> 必须被清理
    # - fresh_done_run 仅完成 300.1s -> 必须保留
    # - long_running_run 虽已创建 600.1s 但 done=False -> 绝不能被误删
    clock.advance(0.1)
    removed = manager.cleanup_expired()
    assert removed == ["01J_EXPIRED"]
    assert "01J_EXPIRED" not in manager
    assert manager.get("01J_EXPIRED") is None
    with pytest.raises(TaskNotFoundError):
        manager.subscribe("01J_EXPIRED")

    assert manager.get("01J_FRESH_DONE") is fresh_done_run
    assert manager.get("01J_STILL_RUNNING") is long_running_run
    assert len(manager) == 2


async def test_background_ttl_cleanup_coroutine_runs_and_stops_cleanly() -> None:
    """真实异步清理协程测试：周期扫描自动清理过期任务，且支持 lifespan 启停与上下文管理。"""
    # Windows Python 3.11 默认 monotonic 时钟粒度约 15.625ms，间隔取 >= 25ms 以确保真实挂起等待
    manager = TaskManager(ttl_s=0.05, sweep_interval_s=0.025)

    async with manager:
        assert manager.is_cleanup_running is True
        cleanup_task = manager.start_cleanup()
        # start_cleanup 幂等：重复调用返回同一个 Task
        assert manager.start_cleanup() is cleanup_task

        done_run = manager.create("01J_BG_EXPIRE")
        active_run = manager.create("01J_BG_ACTIVE")
        done_run.mark_done()
        active_run.emit("node_start", {"node": "intake"})

        # 按真实单调墙钟等待超过 ttl_s + 若干次 sweep_interval_s（上限 1.5s）
        deadline = time.perf_counter() + 1.5
        while time.perf_counter() < deadline:
            if manager.get("01J_BG_EXPIRE") is None:
                break
            await asyncio.sleep(0.025)

        assert manager.get("01J_BG_EXPIRE") is None
        assert manager.get("01J_BG_ACTIVE") is active_run

    assert manager.is_cleanup_running is False
    # 重复 stop_cleanup / aclose 幂等无异常
    await manager.aclose()


async def test_task_manager_validation_ulid_generation_and_thread_guard(
    test_settings: Settings,
) -> None:
    """验证 ULID 自动生成、from_settings 构造、参数校验及跨线程调用 emit 拦截。"""
    with pytest.raises(ValueError, match="ttl_s"):
        TaskManager(ttl_s=0)
    with pytest.raises(ValueError, match="sweep_interval_s"):
        TaskManager(sweep_interval_s=-1)

    mgr = TaskManager.from_settings(test_settings)
    assert mgr.ttl_s == float(test_settings.task_ttl_s)

    auto_run = mgr.create()
    assert len(auto_run.task_id) == 26
    assert auto_run.task_id in mgr
    assert auto_run.to_status_dict()["status"] == "queued"

    with pytest.raises(ValueError, match="已存在"):
        mgr.create(auto_run.task_id)

    with pytest.raises(ValueError, match="非法 SSE 事件类型"):
        auto_run.emit("unknown_event", {})  # type: ignore[arg-type]

    # ARCHITECTURE §6.4：emit / mark_done 只允许在事件循环线程中同步调用，工作线程调用必须抛错
    with pytest.raises(RuntimeError, match="事件循环"):
        await asyncio.to_thread(auto_run.emit, "node_start", {"node": "intake"})

    with pytest.raises(RuntimeError, match="事件循环"):
        await asyncio.to_thread(auto_run.mark_done)
