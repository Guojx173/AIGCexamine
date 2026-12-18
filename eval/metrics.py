"""离线评测指标计算模块（对齐 SPEC §8.4 与 ARCHITECTURE §10）。

提供：
- 95% Wilson 置信区间（手写，无 statsmodels 依赖）；
- Accuracy / Precision / Recall / F1（fake 为正类），提供“仅已判定”与“uncertain 计错”双口径；
- abstain rate、degraded rate、VLM 调用率、单图平均成本与相对 `vlm_only` 降幅；
- 整体与按路径（`short_circuit` / `deep`）的延迟 p50 / p95；
- 按 `group` 与 `source` 分组明细，以及差异 < 3pt 自动显著性标注。
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "SIGNIFICANCE_THRESHOLD_PT",
    "compare_modes",
    "compute_grouped_metrics",
    "compute_mode_metrics",
    "percentile",
    "wilson_ci",
]

SIGNIFICANCE_THRESHOLD_PT: float = 0.03
_Z_95: float = 1.959963984540054


def wilson_ci(successes: int, total: int, z: float = _Z_95) -> tuple[float, float]:
    """计算二项比例的 95% Wilson 置信区间，返回 `(low, high)`（均截断在 `[0, 1]`）。"""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def percentile(values: Sequence[float], q: float) -> float:
    """线性插值计算百分位数（`q` ∈ `[0, 100]`），空序列返回 `0.0`。"""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


def _is_vlm_called(rec: Mapping[str, Any]) -> bool:
    if int(rec.get("in_tokens") or 0) > 0 or int(rec.get("out_tokens") or 0) > 0:
        return True
    return rec.get("vlm_suspicion") is not None


def compute_mode_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """对同一模式下的全部 `per_sample` 记录计算 SPEC §8.4 全部核心指标。"""
    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "decided": 0,
            "abstained": 0,
            "abstain_rate": 0.0,
            "correct": 0,
            "acc_all": 0.0,
            "acc_all_ci95": (0.0, 0.0),
            "acc_decided": 0.0,
            "acc_decided_ci95": (0.0, 0.0),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "degraded_rate": 0.0,
            "vlm_call_rate": 0.0,
            "avg_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "by_route_latency": {},
            "has_recorded_latency": False,
        }

    decided = 0
    abstained = 0
    correct = 0
    tp = fp = fn = tn = 0
    degraded_cnt = 0
    vlm_called_cnt = 0
    total_cost = 0.0
    latencies: list[float] = []
    route_latencies: dict[str, list[float]] = defaultdict(list)
    has_recorded = False

    for rec in records:
        label = str(rec.get("label", ""))
        pred = str(rec.get("pred", "uncertain"))

        if pred == "uncertain":
            abstained += 1
            if label == "fake":
                fn += 1
        else:
            decided += 1
            if pred == label:
                correct += 1
            if label == "fake" and pred == "fake":
                tp += 1
            elif label == "real" and pred == "fake":
                fp += 1
            elif label == "fake" and pred == "real":
                fn += 1
            elif label == "real" and pred == "real":
                tn += 1

        if bool(rec.get("degraded", False)):
            degraded_cnt += 1
        if _is_vlm_called(rec):
            vlm_called_cnt += 1
        total_cost += float(rec.get("cost_usd") or 0.0)

        lat = float(rec.get("latency_ms") or 0.0)
        latencies.append(lat)
        route = str(rec.get("route") or "unknown")
        route_latencies[route].append(lat)
        if str(rec.get("latency_kind") or "") == "recorded":
            has_recorded = True

    acc_all = correct / total
    acc_decided = (correct / decided) if decided > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    by_route_latency = {
        route_name: {
            "count": len(vals),
            "p50_ms": percentile(vals, 50),
            "p95_ms": percentile(vals, 95),
        }
        for route_name, vals in sorted(route_latencies.items())
    }

    return {
        "total": total,
        "decided": decided,
        "abstained": abstained,
        "abstain_rate": round(abstained / total, 4),
        "correct": correct,
        "acc_all": round(acc_all, 4),
        "acc_all_ci95": wilson_ci(correct, total),
        "acc_decided": round(acc_decided, 4),
        "acc_decided_ci95": wilson_ci(correct, decided),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "degraded_rate": round(degraded_cnt / total, 4),
        "vlm_call_rate": round(vlm_called_cnt / total, 4),
        "avg_cost_usd": round(total_cost / total, 6),
        "total_cost_usd": round(total_cost, 6),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "by_route_latency": by_route_latency,
        "has_recorded_latency": has_recorded,
    }


def compute_grouped_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
) -> dict[str, dict[str, Any]]:
    """按 `group` 或 `source` 分组计算指标字典。"""
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[str(rec.get(group_key, "unknown"))].append(rec)
    return {k: compute_mode_metrics(v) for k, v in sorted(buckets.items())}


def compare_modes(
    metrics_by_mode: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """计算模式间对比信息：相对 `vlm_only` 的成本降幅与 3pt 显著性校验。"""
    vlm_only_cost = float(metrics_by_mode.get("vlm_only", {}).get("avg_cost_usd") or 0.0)
    cost_reduction: dict[str, float | None] = {}
    for mode, m in metrics_by_mode.items():
        cur = float(m.get("avg_cost_usd") or 0.0)
        if vlm_only_cost > 0:
            cost_reduction[mode] = round((vlm_only_cost - cur) / vlm_only_cost, 4)
        else:
            cost_reduction[mode] = None

    pairwise_notes: list[str] = []
    mode_names = list(metrics_by_mode.keys())
    if "agent" in metrics_by_mode:
        agent_acc = float(metrics_by_mode["agent"]["acc_all"])
        for baseline in ("local_only", "vlm_only", "agent_no_vlm"):
            if baseline not in metrics_by_mode:
                continue
            base_acc = float(metrics_by_mode[baseline]["acc_all"])
            diff = agent_acc - base_acc
            tag = "显著" if abs(diff) >= SIGNIFICANCE_THRESHOLD_PT else "不显著（差异 < 3pt）"
            pairwise_notes.append(
                f"`agent` vs `{baseline}`（uncertain 计错口径）："
                f"{agent_acc:.2%} vs {base_acc:.2%}（Δ={diff:+.2%}，{tag}）"
            )

    return {
        "modes": mode_names,
        "cost_reduction_vs_vlm_only": cost_reduction,
        "pairwise_notes": pairwise_notes,
    }
