"""LangGraph 鉴伪状态机图构建模块（对齐 SPEC §4.1/§5.3 与 T30 Spike 结论）。

拓扑结构（正式采用并行扇出与屏障汇合方案，未启用 Plan B 串行降级）：
- `START -> intake`
- `intake` 条件扇出：`cache_hit=True -> END`，否则并行扇出 `[metadata_tool, local_classifier]`
- `[metadata_tool, local_classifier] -> router`（列表入参屏障汇合，T30 坑点 4）
- `router` 条件扇出：`short_circuit -> synthesizer`，否则并行扇出 `[artifact_tool, vlm_review]`
- `[artifact_tool, vlm_review] -> synthesizer`（列表入参屏障汇合，T30 坑点 4）
- `synthesizer -> END`
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.graph import nodes
from app.graph.state import ForensicState
from app.schemas import NodeName

__all__ = ["build_graph", "export_mermaid"]


def _route_after_intake(state: ForensicState) -> str | list[str]:
    """入口路由：缓存命中时直达 END，未命中时并行扇出至元数据与本地分类器节点。"""
    if state.get("cache_hit"):
        return END
    return [NodeName.METADATA_TOOL.value, NodeName.LOCAL_CLASSIFIER.value]


def _route_after_router(state: ForensicState) -> str | list[str]:
    """置信度路由：快路径直达 synthesizer，深路径并行扇出至证据图生成与 VLM 审查节点。"""
    if state.get("route") == "short_circuit":
        return NodeName.SYNTHESIZER.value
    return [NodeName.ARTIFACT_TOOL.value, NodeName.VLM_REVIEW.value]


def build_graph() -> Any:
    """构建并编译鉴伪 LangGraph 状态机（编译一次后可跨请求安全复用）。"""
    g = StateGraph(ForensicState)

    # 注册全部 7 个固定节点
    g.add_node(NodeName.INTAKE.value, nodes.intake)
    g.add_node(NodeName.METADATA_TOOL.value, nodes.metadata_tool)
    g.add_node(NodeName.LOCAL_CLASSIFIER.value, nodes.local_classifier)
    g.add_node(NodeName.ROUTER.value, nodes.router)
    g.add_node(NodeName.ARTIFACT_TOOL.value, nodes.artifact_tool)
    g.add_node(NodeName.VLM_REVIEW.value, nodes.vlm_review)
    g.add_node(NodeName.SYNTHESIZER.value, nodes.synthesizer)

    # 按 SPEC §5.3 与 T30 规范连边（条件边显式传入第 3 个参数 path_map，防 draw_mermaid 丢边）
    g.add_edge(START, NodeName.INTAKE.value)
    g.add_conditional_edges(
        NodeName.INTAKE.value,
        _route_after_intake,
        [END, NodeName.METADATA_TOOL.value, NodeName.LOCAL_CLASSIFIER.value],
    )
    g.add_edge(
        [NodeName.METADATA_TOOL.value, NodeName.LOCAL_CLASSIFIER.value],
        NodeName.ROUTER.value,
    )
    g.add_conditional_edges(
        NodeName.ROUTER.value,
        _route_after_router,
        [
            NodeName.SYNTHESIZER.value,
            NodeName.ARTIFACT_TOOL.value,
            NodeName.VLM_REVIEW.value,
        ],
    )
    g.add_edge(
        [NodeName.ARTIFACT_TOOL.value, NodeName.VLM_REVIEW.value],
        NodeName.SYNTHESIZER.value,
    )
    g.add_edge(NodeName.SYNTHESIZER.value, END)

    return g.compile()


def export_mermaid(graph: Any | None = None) -> str:
    """导出编译后状态机的 Mermaid 拓扑图字符串。"""
    compiled = graph if graph is not None else build_graph()
    return str(compiled.get_graph().draw_mermaid())


if __name__ == "__main__":
    print(export_mermaid())
