"""领域模型（app/schemas.py）与图状态（app/graph/state.py）单元测试。"""

from __future__ import annotations

import ast
import json
from operator import add
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

from app.graph.state import ForensicState
from app.schemas import (
    DetectionResult,
    ErrorEvent,
    FinalEvent,
    Fusion,
    NodeEndEvent,
    NodeName,
    NodeStartEvent,
    Result,
    RouteDecisionEvent,
    TaskStartedEvent,
)

# SPEC 6.4 完整示例 JSON
SPEC_6_4_EXAMPLE_JSON = """
{
  "task_id": "01J...",
  "label": "fake",
  "fake_score": 0.682,
  "confidence": 0.682,
  "route": "deep",
  "route_reason": "local fake_prob=0.55 in ambiguous range (0.08, 0.92)",
  "cache_hit": false,
  "degraded": false,
  "scores": {
    "metadata": {"has_exif": false, "generator_trace": null},
    "local_model": {"model_id": "…", "fake_prob": 0.55, "latency_ms": 87, "precision": "fp16"},
    "vlm": {"model": "…", "suspicion": 0.88, "prompt_variant": "blind"}
  },
  "reasons": [
    {"source": "local_model", "text": "本地检测器给出伪造概率 0.55，处于模糊区间", "weight": 0.6},
    {"source": "vlm", "text": "[hands/high] 右手呈现六指畸形", "weight": 0.4},
    {
      "source": "metadata",
      "text": "未发现生成器痕迹；无 EXIF（社交平台常见，不作判据）",
      "weight": 0
    }
  ],
  "evidence": [
    {"type": "ela_heatmap", "url": "/artifacts/01J.../ela.png", "note": "ELA 对重压缩图可靠性有限"},
    {"type": "fft_spectrum", "url": "/artifacts/01J.../fft.png", "note": "仅供参考，不参与打分"}
  ],
  "report": "综合结论：疑似 AI 生成（0.68，未校准）。…",
  "cost": {"vlm_calls": 1, "input_tokens": 1450, "output_tokens": 210, "est_cost_usd": 0.0021},
  "timing": {
    "total_ms": 6420,
    "per_node_ms": {
      "intake": 12,
      "metadata_tool": 5,
      "local_classifier": 87,
      "router": 1,
      "artifact_tool": 310,
      "vlm_review": 5900,
      "synthesizer": 3
    }
  },
  "pipeline_version": "v0.1+8a3f2c"
}
"""


def test_result_roundtrip_with_spec_6_4_example() -> None:
    """Result 模型应完整通过 SPEC 6.4 示例 JSON 的反序列化与序列化 round-trip 校验。"""
    expected_dict = json.loads(SPEC_6_4_EXAMPLE_JSON)

    parsed = Result.model_validate_json(SPEC_6_4_EXAMPLE_JSON)
    assert isinstance(parsed, DetectionResult)
    assert parsed.model_dump(mode="json") == expected_dict

    reparsed = Result.model_validate_json(parsed.model_dump_json())
    assert reparsed == parsed


def test_result_short_circuit_allows_null_vlm_and_empty_evidence() -> None:
    """short_circuit 路径下允许 vlm=null、evidence=[] 且 est_cost_usd=0。"""
    payload = json.loads(SPEC_6_4_EXAMPLE_JSON)
    payload["route"] = "short_circuit"
    payload["scores"]["vlm"] = None
    payload["evidence"] = []
    payload["cost"] = {
        "vlm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "est_cost_usd": 0,
    }

    parsed = Result.model_validate(payload)
    assert parsed.scores.vlm is None
    assert parsed.evidence == []
    assert parsed.cost.est_cost_usd == 0.0


def test_sse_event_payloads_and_node_enum() -> None:
    """校验 SPEC 6.3 的节点名枚举与全部 6 种 SSE 事件 payload 模型。"""
    assert [n.value for n in NodeName] == [
        "intake",
        "metadata_tool",
        "local_classifier",
        "router",
        "artifact_tool",
        "vlm_review",
        "synthesizer",
    ]

    started = TaskStartedEvent.model_validate(
        {
            "seq": 0,
            "task_id": "01J...",
            "ts": 1733650000.123,
            "image_sha256": "ab12...",
            "force_deep": False,
            "pipeline_version": "v0.1+8a3f2c",
        }
    )
    assert started.seq == 0

    node_start = NodeStartEvent.model_validate(
        {"seq": 1, "task_id": "01J...", "ts": 1733650000.150, "node": "local_classifier"}
    )
    assert node_start.node is NodeName.LOCAL_CLASSIFIER

    node_end = NodeEndEvent.model_validate(
        {
            "seq": 2,
            "task_id": "01J...",
            "ts": 1733650000.240,
            "node": "local_classifier",
            "status": "ok",
            "elapsed_ms": 87,
            "summary": {"fake_prob": 0.97, "device": "cuda", "precision": "fp16"},
            "error": None,
        }
    )
    assert node_end.elapsed_ms == 87

    route_dec = RouteDecisionEvent.model_validate(
        {
            "seq": 5,
            "task_id": "01J...",
            "ts": 1733650000.250,
            "route": "short_circuit",
            "reason": "local fake_prob=0.97 >= hi(0.92)",
            "thresholds": {"hi": 0.92, "lo": 0.08},
            "skipped_nodes": ["artifact_tool", "vlm_review"],
        }
    )
    assert route_dec.skipped_nodes == [NodeName.ARTIFACT_TOOL, NodeName.VLM_REVIEW]

    final_ev = FinalEvent.model_validate(
        {
            "seq": 9,
            "task_id": "01J...",
            "ts": 1733650000.300,
            "result": json.loads(SPEC_6_4_EXAMPLE_JSON),
        }
    )
    assert final_ev.result.label == "fake"

    err_ev = ErrorEvent.model_validate(
        {
            "seq": 4,
            "task_id": "01J...",
            "ts": 1733650000.260,
            "code": "INTERNAL",
            "message": "graph execution failed",
        }
    )
    assert err_ev.code == "INTERNAL"

    fusion = Fusion(fake_score=0.99, label="fake", degraded=False)
    assert fusion.label == "fake"


def test_forensic_state_reducers() -> None:
    """验证 ForensicState 中多节点共写字段均带 operator.add reducer。"""
    hints = get_type_hints(ForensicState, include_extras=True)
    for key in ("artifacts", "errors", "trace"):
        ann = hints[key]
        assert get_origin(ann) is not None
        assert add in get_args(ann), f"ForensicState.{key} 缺少 operator.add reducer"


def test_leaf_modules_have_no_forbidden_imports() -> None:
    """确认叶子层 app/config.py 与 app/schemas.py 不反向依赖上层或框架。"""
    forbidden_roots = {"fastapi", "starlette", "langgraph"}
    forbidden_app_prefixes = ("app.graph", "app.services", "app.api")
    repo_root = Path(__file__).resolve().parents[2]

    for rel_path in ("app/config.py", "app/schemas.py"):
        source = (repo_root / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, f"{rel_path} 禁止导入 {alias.name}"
                    assert not alias.name.startswith(forbidden_app_prefixes), (
                        f"{rel_path} 禁止导入 {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"{rel_path} 禁止导入 {node.module}"
                assert not node.module.startswith(forbidden_app_prefixes), (
                    f"{rel_path} 禁止导入 {node.module}"
                )
