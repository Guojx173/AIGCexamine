"""离线评测 Markdown 报告渲染器（产出 `summary.md`，对齐 SPEC §8.4）。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from eval.metrics import compare_modes, compute_grouped_metrics, compute_mode_metrics

__all__ = ["render_summary_markdown"]


def _pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _ci_str(ci: tuple[float, float]) -> str:
    return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def render_summary_markdown(
    records: Sequence[Mapping[str, Any]],
    config_meta: Mapping[str, Any],
) -> str:
    """将全量 `per_sample` 记录与运行元数据渲染为完整的 `summary.md`。"""
    by_mode: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        by_mode[str(rec.get("mode", "unknown"))].append(rec)

    ordered_modes = [
        m for m in ("local_only", "vlm_only", "agent_no_vlm", "agent") if m in by_mode
    ]
    for m in sorted(by_mode.keys()):
        if m not in ordered_modes:
            ordered_modes.append(m)

    metrics_by_mode = {m: compute_mode_metrics(by_mode[m]) for m in ordered_modes}
    comp = compare_modes(metrics_by_mode)

    lines: list[str] = [
        f"# 离线评测报告（split: `{config_meta.get('split', 'dev')}`）",
        "",
        f"- 时间戳：`{config_meta.get('timestamp', '-')}`",
        f"- `pipeline_version`：`{config_meta.get('pipeline_version', '-')}`",
        f"- Git SHA：`{config_meta.get('git_sha', 'unknown')}`"
        + ("（⚠️ working tree dirty）" if config_meta.get("git_dirty") else ""),
        f"- VLM 模式：`{config_meta.get('vlm_mode', '-')}`",
        f"- 流水线配置：`{config_meta.get('pipeline_config', {})}`",
        "",
        "## 1. 模式总览对比",
        "",
        (
            "| Mode | N | Acc(全量/计错) | 95% Wilson CI | Acc(仅已判定) | Abstain "
            "| Precision | Recall | F1 | VLM 调用率 | 单图成本(USD) | 成本降幅 | p50 / p95 (ms) |"
        ),
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for m in ordered_modes:
        mt = metrics_by_mode[m]
        red = comp["cost_reduction_vs_vlm_only"].get(m)
        red_str = f"{red * 100:+.1f}%" if red is not None else "-"
        lat_tag = " (recorded)" if mt["has_recorded_latency"] else ""
        lines.append(
            f"| `{m}` | {mt['total']} | {_pct(mt['acc_all'])} | {_ci_str(mt['acc_all_ci95'])} | "
            f"{_pct(mt['acc_decided'])} | {_pct(mt['abstain_rate'])} | "
            f"{_pct(mt['precision'])} | {_pct(mt['recall'])} | {mt['f1']:.4f} | "
            f"{_pct(mt['vlm_call_rate'])} | ${mt['avg_cost_usd']:.5f} | {red_str} | "
            f"{mt['latency_p50_ms']:.0f} / {mt['latency_p95_ms']:.0f}{lat_tag} |"
        )

    if comp["pairwise_notes"]:
        lines.extend(["", "### 显著性对比（阈值：3pt）", ""])
        for note in comp["pairwise_notes"]:
            lines.append(f"- {note}")

    # 分路径延迟
    lines.extend(["", "## 2. 分路径延迟明细", ""])
    lines.append("| Mode | Route | Count | p50 (ms) | p95 (ms) |")
    lines.append("|---|---|---:|---:|---:|")
    for m in ordered_modes:
        mt = metrics_by_mode[m]
        for r_name, r_stat in mt["by_route_latency"].items():
            lines.append(
                f"| `{m}` | `{r_name}` | {r_stat['count']} | "
                f"{r_stat['p50_ms']:.0f} | {r_stat['p95_ms']:.0f} |"
            )

    # 按 group 拆分
    lines.extend(["", "## 3. 按扰动分组（group）拆分", ""])
    lines.append("| Mode | Group | N | Acc(全量) | Acc(已判定) | Abstain | F1 | VLM 调用率 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for m in ordered_modes:
        grouped = compute_grouped_metrics(by_mode[m], group_key="group")
        for g_name, gm in grouped.items():
            lines.append(
                f"| `{m}` | `{g_name}` | {gm['total']} | {_pct(gm['acc_all'])} | "
                f"{_pct(gm['acc_decided'])} | {_pct(gm['abstain_rate'])} | "
                f"{gm['f1']:.4f} | {_pct(gm['vlm_call_rate'])} |"
            )

    # 按 source 拆分
    lines.extend(["", "## 4. 按来源/生成器（source）拆分", ""])
    lines.append("| Mode | Source | N | Acc(全量) | Abstain | F1 | VLM 调用率 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for m in ordered_modes:
        grouped = compute_grouped_metrics(by_mode[m], group_key="source")
        for s_name, sm in grouped.items():
            lines.append(
                f"| `{m}` | `{s_name}` | {sm['total']} | {_pct(sm['acc_all'])} | "
                f"{_pct(sm['abstain_rate'])} | {sm['f1']:.4f} | {_pct(sm['vlm_call_rate'])} |"
            )

    lines.append("")
    return "\n".join(lines)
