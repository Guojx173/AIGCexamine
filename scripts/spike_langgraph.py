"""T30 LangGraph 并行扇出与双入边汇合最小空壳实测脚本（Spike）。

仅使用最简空壳拓扑（1 个路由入口 router + 3 个核心测试节点 a / b / synthesizer），
在当前锁定环境（langgraph==1.3.0）下实测：
1. 双入边共存：条件边直连 synthesizer 与 [a, b] 汇合到 synthesizer 共存时的执行次数与状态合并；
2. 上下文透传：configurable.ctx 携带不可序列化/不可 deepcopy 对象（Semaphore、回调、sqlite3）；
3. 条件边并行扇出：add_conditional_edges 返回 ["a", "b"] 时的真实并发重叠与异速分支汇合屏障；
4. T35 坑点实测：无 path_map 导致 draw_mermaid() 丢边、共写非 reducer key、wraps 签名穿透。
"""

from __future__ import annotations

import asyncio
import functools
import importlib.metadata
import sqlite3
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph


class SpikeState(TypedDict, total=False):
    """最简空壳状态定义（对齐 SPEC 5.1 独占字段与 Annotated[..., add] 聚合字段约定）。"""

    route: Literal["short_circuit", "deep"]
    fail_b: bool
    a_val: str | None
    b_val: str | None
    degraded: bool
    artifacts: Annotated[list[str], add]
    errors: Annotated[list[dict[str, str]], add]
    trace: Annotated[list[str], add]
    verdict: dict[str, Any] | None


@dataclass
class NonSerializableCtx:
    """模拟 ARCHITECTURE A4 的 RunContext，内含不可 JSON/pickle/deepcopy 的运行时对象。"""

    emit: Callable[[str, dict[str, Any]], None]
    gpu_sem: asyncio.Semaphore
    sqlite_conn: sqlite3.Connection


def traced_shell(name: str) -> Callable[..., Any]:
    """复刻 SPEC 6.3 的 @traced 节点装饰器（捕获节点异常写入 errors，透传 configurable.ctx）。"""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        async def wrapper(state: SpikeState, config):  # noqa: ANN001 - 实测无注解 config 参数注入
            ctx: NonSerializableCtx = config["configurable"]["ctx"]
            t0 = time.perf_counter()
            ctx.emit("node_start", {"node": name})
            try:
                out = await fn(state, config)
                status, err = "ok", None
            except Exception as exc:
                out = {
                    "errors": [{"node": name, "type": type(exc).__name__, "message": str(exc)}]
                }
                status, err = "error", f"{type(exc).__name__}: {exc}"
            ms = int((time.perf_counter() - t0) * 1000)
            out["trace"] = [f"{name}:{status}:{ms}ms"]
            ctx.emit("node_end", {"node": name, "status": status, "elapsed_ms": ms, "error": err})
            return out

        return wrapper

    return deco


async def run_minimal_topology_tests() -> None:
    """在 1 入口路由 (router) + 3 核心节点 (a, b, synthesizer) 空壳图上实测 3 项核心行为。"""
    print("=" * 84)
    print("[1] Environment & Locked Package Versions")
    print(f"  Python              : {sys.version.split()[0]}")
    pkgs = ("langgraph", "langchain-core", "langgraph-prebuilt", "langgraph-checkpoint", "pydantic")
    for pkg in pkgs:
        print(f"  {pkg:20s}: {importlib.metadata.version(pkg)}")

    events: list[tuple[float, str, dict[str, Any]]] = []
    counts: dict[str, int] = {"router": 0, "a": 0, "b": 0, "synthesizer": 0}
    windows: dict[str, tuple[float, float]] = {}
    seen_ctx_ids: list[int] = []
    t_origin = time.perf_counter()

    conn = sqlite3.connect(":memory:")
    ctx = NonSerializableCtx(
        emit=lambda ev, payload: events.append((time.perf_counter() - t_origin, ev, payload)),
        gpu_sem=asyncio.Semaphore(1),
        sqlite_conn=conn,
    )
    expected_ctx_id = id(ctx)

    @traced_shell("router")
    async def router(state: SpikeState, config) -> dict[str, Any]:  # noqa: ANN001
        counts["router"] += 1
        c: NonSerializableCtx = config["configurable"]["ctx"]
        seen_ctx_ids.append(id(c))
        c.emit("route_decision", {"route": state["route"]})
        return {"route": state["route"]}

    @traced_shell("a")
    async def node_a(state: SpikeState, config: RunnableConfig) -> dict[str, Any]:
        counts["a"] += 1
        c: NonSerializableCtx = config["configurable"]["ctx"]
        seen_ctx_ids.append(id(c))
        assert c.sqlite_conn.execute("SELECT 1").fetchone() == (1,)
        t_s = time.perf_counter() - t_origin
        await asyncio.sleep(0.12)  # 模拟较快分支 (~120ms)
        t_e = time.perf_counter() - t_origin
        windows["a"] = (t_s, t_e)
        return {"a_val": "ok_from_a", "artifacts": ["ela.png", "fft.png"]}

    @traced_shell("b")
    async def node_b(state: SpikeState, config: RunnableConfig) -> dict[str, Any]:
        counts["b"] += 1
        c: NonSerializableCtx = config["configurable"]["ctx"]
        seen_ctx_ids.append(id(c))
        async with c.gpu_sem:
            await asyncio.sleep(0.01)
        t_s = time.perf_counter() - t_origin
        if state.get("fail_b"):
            await asyncio.sleep(0.05)
            raise TimeoutError("simulated VLM timeout")
        await asyncio.sleep(0.22)  # 模拟较慢分支 (~220ms，与 a 异速)
        t_e = time.perf_counter() - t_origin
        windows["b"] = (t_s, t_e)
        return {"b_val": "ok_from_b"}

    @traced_shell("synthesizer")
    async def synthesizer(state: SpikeState, config) -> dict[str, Any]:  # noqa: ANN001
        counts["synthesizer"] += 1
        c: NonSerializableCtx = config["configurable"]["ctx"]
        seen_ctx_ids.append(id(c))
        degraded = state.get("route") == "deep" and state.get("b_val") is None
        return {
            "degraded": degraded,
            "verdict": {
                "route": state.get("route"),
                "a_val": state.get("a_val"),
                "b_val": state.get("b_val"),
                "artifacts": list(state.get("artifacts", [])),
                "degraded": degraded,
            },
        }

    # 构建最小空壳图：条件边直连 synthesizer 与 [a, b] 汇合到 synthesizer 共存
    builder = StateGraph(SpikeState)
    builder.add_node("router", router)
    builder.add_node("a", node_a)
    builder.add_node("b", node_b)
    builder.add_node("synthesizer", synthesizer)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        lambda s: "synthesizer" if s["route"] == "short_circuit" else ["a", "b"],
        ["synthesizer", "a", "b"],
    )
    builder.add_edge(["a", "b"], "synthesizer")
    builder.add_edge("synthesizer", END)

    graph = builder.compile()

    def reset_probe() -> None:
        nonlocal t_origin
        events.clear()
        windows.clear()
        seen_ctx_ids.clear()
        for key in counts:
            counts[key] = 0
        t_origin = time.perf_counter()

    # ---- Test 1: 快路径 short_circuit ----
    print("\n" + "=" * 84)
    print("[2] Test 1: Dual Incoming Edges — Fast Path (route='short_circuit')")
    reset_probe()
    res_fast = await graph.ainvoke(
        {"route": "short_circuit"},
        config={"configurable": {"ctx": ctx}},
    )
    fast_ms = (time.perf_counter() - t_origin) * 1000
    print(f"  Wall-clock     : {fast_ms:.1f} ms")
    print(f"  Call counts    : {counts}")
    print(f"  Verdict        : {res_fast.get('verdict')}")
    print(f"  Trace reducer  : {res_fast.get('trace')}")
    same_fast = all(x == expected_ctx_id for x in seen_ctx_ids)
    print(f"  Ctx identity   : all_same={same_fast} (checked={len(seen_ctx_ids)})")
    print("  Event order    :")
    for rel_s, ev, payload in events:
        print(f"    +{rel_s * 1000:6.1f}ms | {ev:14s} | {payload}")
    assert counts == {"router": 1, "a": 0, "b": 0, "synthesizer": 1}

    # ---- Test 2: 深路径 deep (异速并行扇出 + 汇合屏障) ----
    print("\n" + "=" * 84)
    print("[3] Test 2: Conditional Fan-out ['a', 'b'] & Barrier Join — Deep Path (route='deep')")
    reset_probe()
    res_deep = await graph.ainvoke(
        {"route": "deep"},
        config={"configurable": {"ctx": ctx}},
    )
    deep_ms = (time.perf_counter() - t_origin) * 1000
    a_s, a_e = windows["a"]
    b_s, b_e = windows["b"]
    overlap_ms = (min(a_e, b_e) - max(a_s, b_s)) * 1000
    print(f"  Wall-clock     : {deep_ms:.1f} ms (serial sum ~350 ms vs parallel max ~230 ms)")
    print(
        f"  Exec windows   : a=[{a_s * 1000:.1f}ms, {a_e * 1000:.1f}ms], "
        f"b=[{b_s * 1000:.1f}ms, {b_e * 1000:.1f}ms]"
    )
    print(f"  Overlap        : {overlap_ms:.1f} ms (true concurrent fan-out={overlap_ms > 80.0})")
    print(f"  Call counts    : {counts}")
    print(f"  Verdict        : {res_deep.get('verdict')}")
    print(f"  Trace reducer  : {res_deep.get('trace')}")
    same_deep = all(x == expected_ctx_id for x in seen_ctx_ids)
    print(f"  Ctx identity   : all_same={same_deep} (checked={len(seen_ctx_ids)})")
    print("  Event order    :")
    for rel_s, ev, payload in events:
        print(f"    +{rel_s * 1000:6.1f}ms | {ev:14s} | {payload}")
    assert counts == {"router": 1, "a": 1, "b": 1, "synthesizer": 1}
    assert overlap_ms > 80.0
    assert res_deep["verdict"]["a_val"] == "ok_from_a"
    assert res_deep["verdict"]["b_val"] == "ok_from_b"

    # ---- Test 3: 深路径分支 b 异常降级时汇合屏障是否正常放行 ----
    print("\n" + "=" * 84)
    print("[4] Test 3: Deep Path with Branch 'b' Exception Caught by @traced (Degraded Join)")
    reset_probe()
    res_deg = await graph.ainvoke(
        {"route": "deep", "fail_b": True},
        config={"configurable": {"ctx": ctx}},
    )
    print(f"  Call counts    : {counts}")
    print(f"  Verdict        : {res_deg.get('verdict')}")
    print(f"  Errors reducer : {res_deg.get('errors')}")
    print(f"  Trace reducer  : {res_deg.get('trace')}")
    assert counts == {"router": 1, "a": 1, "b": 1, "synthesizer": 1}
    assert res_deg["verdict"]["degraded"] is True

    conn.close()


async def run_t35_pitfall_demos() -> None:
    """在同一 4 节点空壳结构上实测复现 T35 图构建需规避的 3 个写法坑点。"""
    print("\n" + "=" * 84)
    print("[5] Pitfall Demo A: draw_mermaid() Without path_map vs With path_map")
    for use_path_map in (False, True):
        gm = StateGraph(SpikeState)
        for name in ("router", "a", "b", "synthesizer"):
            gm.add_node(name, lambda s: {})
        gm.add_edge(START, "router")
        if use_path_map:
            gm.add_conditional_edges(
                "router",
                lambda s: "synthesizer" if s.get("route") == "short_circuit" else ["a", "b"],
                ["synthesizer", "a", "b"],
            )
        else:
            gm.add_conditional_edges(
                "router",
                lambda s: "synthesizer" if s.get("route") == "short_circuit" else ["a", "b"],
            )
        gm.add_edge(["a", "b"], "synthesizer")
        gm.add_edge("synthesizer", END)
        print(f"  --- use_path_map={use_path_map} ---")
        for line in gm.compile().get_graph().draw_mermaid().strip().splitlines():
            if "-->" in line or "-.->" in line:
                print(f"    {line.strip()}")

    print("\n" + "=" * 84)
    print("[6] Pitfall Demo B: Parallel Nodes Writing Same Non-Reducer Key")
    gc = StateGraph(SpikeState)
    gc.add_node("router", lambda s: {})
    gc.add_node("a", lambda s: {"degraded": False})
    gc.add_node("b", lambda s: {"degraded": False})
    gc.add_node("synthesizer", lambda s: {})
    gc.add_edge(START, "router")
    gc.add_conditional_edges("router", lambda s: ["a", "b"], ["a", "b"])
    gc.add_edge(["a", "b"], "synthesizer")
    gc.add_edge("synthesizer", END)
    try:
        await gc.compile().ainvoke({"route": "deep"})
    except Exception as exc:
        first_line = str(exc).splitlines()[0]
        print(f"  Caught expected error -> {type(exc).__name__}: {first_line}")

    print("\n" + "=" * 84)
    print("[7] Pitfall Demo C: @functools.wraps on @traced Wrapping Single-Arg Node Hides 'config'")

    def bad_traced(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        async def wrapper(state: SpikeState, config: RunnableConfig) -> dict[str, Any]:
            _ = config["configurable"]["ctx"]
            return await fn(state)

        return wrapper

    @bad_traced
    async def single_arg_node(state: SpikeState) -> dict[str, Any]:
        return {"a_val": "x"}

    gw = StateGraph(SpikeState)
    gw.add_node("a", single_arg_node)
    gw.add_edge(START, "a")
    gw.add_edge("a", END)
    try:
        await gw.compile().ainvoke({}, config={"configurable": {"ctx": "dummy"}})
    except Exception as exc:
        print(f"  Caught expected error -> {type(exc).__name__}: {exc}")


async def main() -> None:
    """执行 T30 Spike 全部实测并输出汇总结论。"""
    await run_minimal_topology_tests()
    await run_t35_pitfall_demos()
    print("\n" + "=" * 84)
    print("[CONCLUSION] SPEC 5.3 PARALLEL TOPOLOGY VERIFIED ON langgraph==1.3.0 (NO PLAN B).")


if __name__ == "__main__":
    asyncio.run(main())
