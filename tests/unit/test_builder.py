"""`app.graph.builder` 图编译、Mermaid 拓扑导出与真实图级路径离线单元测试（T35）。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app import db
from app.config import Settings, pipeline_version
from app.graph.builder import build_graph, export_mermaid
from app.graph.context import RunContext, make_runnable_config
from app.graph.state import ForensicState
from app.schemas import DetectionResult, EventType, NodeName, NodeTrace
from app.tools import images
from app.tools.vlm import MockVLM
from tests.conftest import FakeClassifier


def test_build_graph_compiles_and_registers_all_seven_nodes() -> None:
    """验证 build_graph() 编译成功，且注册了全部 7 个节点与起止哨兵节点。"""
    compiled = build_graph()
    graph_repr = compiled.get_graph()

    expected_nodes = {
        "__start__",
        "__end__",
        *(node.value for node in NodeName),
    }
    assert expected_nodes.issubset(set(graph_repr.nodes.keys()))


def test_export_mermaid_matches_spec_4_1_topology() -> None:
    """验证导出的 Mermaid 拓扑与 SPEC §4.1 完全一致（含 12 条边，无条件边剪枝丢边）。"""
    compiled = build_graph()
    mermaid_text = export_mermaid(compiled)
    assert mermaid_text.strip()
    assert "graph " in mermaid_text

    # 归一化提取 Mermaid 边行，校验 SPEC §4.1 全部 12 条有向边
    edge_lines = {
        line.strip().rstrip(";")
        for line in mermaid_text.splitlines()
        if "-->" in line or "-.->" in line
    }
    expected_edges = {
        "__start__ --> intake",
        "intake -.-> __end__",
        "intake -.-> metadata_tool",
        "intake -.-> local_classifier",
        "metadata_tool --> router",
        "local_classifier --> router",
        "router -.-> synthesizer",
        "router -.-> artifact_tool",
        "router -.-> vlm_review",
        "artifact_tool --> synthesizer",
        "vlm_review --> synthesizer",
        "synthesizer --> __end__",
    }
    assert expected_edges.issubset(edge_lines), (
        f"Mermaid 缺少 SPEC §4.1 预期边: {expected_edges - edge_lines}"
    )


async def test_compiled_graph_executes_short_circuit_deep_and_cache_hit_paths(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
) -> None:
    """复用同一编译后图实例运行快路径、深路径与缓存命中三条链路，验证路由、汇合与回填。"""
    compiled = build_graph()
    repo = db.DetectionRepository(test_settings.db_path)
    repo.init()
    sha = images.sha256_file(rgb_jpeg_img)
    cfg_dict = test_settings.to_pipeline_config().to_dict()
    pv = pipeline_version(test_settings)

    # 1) 快路径 short_circuit（高置信 fake_prob=0.96，跳过 artifact_tool 与 vlm_review）
    sc_events: list[tuple[EventType, dict[str, Any]]] = []
    sc_ctx = RunContext(
        emit=lambda et, payload: sc_events.append((et, payload)),
        classifier=FakeClassifier(fake_prob=0.96, device="cuda", precision="fp16"),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
        started_perf=time.perf_counter(),
    )
    sc_state: ForensicState = {
        "task_id": "01J_BUILDER_SC",
        "image_path": str(rgb_jpeg_img),
        "image_sha256": sha,
        "force_deep": False,
        "cfg": cfg_dict,
    }
    sc_out = await compiled.ainvoke(sc_state, config=make_runnable_config(sc_ctx))

    sc_traces: list[NodeTrace] = sc_out["trace"]
    sc_nodes = [t.node for t in sc_traces]
    assert set(sc_nodes) == {
        NodeName.INTAKE,
        NodeName.METADATA_TOOL,
        NodeName.LOCAL_CLASSIFIER,
        NodeName.ROUTER,
        NodeName.SYNTHESIZER,
    }
    assert sc_nodes.count(NodeName.SYNTHESIZER) == 1
    assert NodeName.ARTIFACT_TOOL not in sc_nodes
    assert NodeName.VLM_REVIEW not in sc_nodes

    sc_verdict = DetectionResult.model_validate(sc_out["verdict"])
    assert sc_verdict.label == "fake"
    assert sc_verdict.route == "short_circuit"
    assert sc_verdict.evidence == []
    assert any(et == "route_decision" for et, _ in sc_events)

    # 2) 深路径 deep（模糊概率 0.55，扇出 artifact_tool + vlm_review 后汇合到 synthesizer）
    deep_ctx = RunContext(
        classifier=FakeClassifier(fake_prob=0.55, device="cuda", precision="fp16"),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
        started_perf=time.perf_counter(),
    )
    deep_state: ForensicState = {
        "task_id": "01J_BUILDER_DEEP",
        "image_path": str(rgb_jpeg_img),
        "image_sha256": sha,
        "force_deep": False,
        "cfg": cfg_dict,
    }
    deep_out = await compiled.ainvoke(deep_state, config=make_runnable_config(deep_ctx))

    deep_traces: list[NodeTrace] = deep_out["trace"]
    deep_nodes = [t.node for t in deep_traces]
    assert set(deep_nodes) == set(NodeName)
    assert deep_nodes.count(NodeName.SYNTHESIZER) == 1

    deep_verdict = DetectionResult.model_validate(deep_out["verdict"])
    assert deep_verdict.route == "deep"
    assert len(deep_verdict.evidence) == 2
    assert deep_verdict.scores.vlm is not None

    # 3) 缓存命中 cache_hit（将深路径未降级成功记录入库，同键再跑图仅执行 intake 直达 END）
    repo.insert(
        task_id=deep_verdict.task_id,
        image_sha256=sha,
        pipeline_version=pv,
        force_deep=False,
        status="succeeded",
        degraded=deep_verdict.degraded,
        result=deep_verdict,
    )

    hit_ctx = RunContext(
        classifier=FakeClassifier(fake_prob=0.55),
        vlm=mock_vlm,
        repo=repo,
        settings=test_settings,
        use_cache=True,
        started_perf=time.perf_counter(),
    )
    hit_state: ForensicState = {
        "task_id": "01J_BUILDER_HIT",
        "image_path": str(rgb_jpeg_img),
        "image_sha256": sha,
        "force_deep": False,
        "cfg": cfg_dict,
    }
    hit_out = await compiled.ainvoke(hit_state, config=make_runnable_config(hit_ctx))

    hit_traces: list[NodeTrace] = hit_out["trace"]
    assert len(hit_traces) == 1
    assert hit_traces[0].node == NodeName.INTAKE
    assert hit_out["cache_hit"] is True

    hit_verdict = DetectionResult.model_validate(hit_out["verdict"])
    assert hit_verdict.task_id == "01J_BUILDER_HIT"
    assert hit_verdict.cache_hit is True
    assert hit_verdict.cost.vlm_calls == 0
    assert hit_verdict.cost.est_cost_usd == 0.0
    assert [e.url for e in hit_verdict.evidence] == [e.url for e in deep_verdict.evidence]
