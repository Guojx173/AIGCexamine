"""离线阈值与融合权重网格扫描（`python -m eval.sweep`，对齐 SPEC §8.4 与 ARCHITECTURE A8）。

核心原理（A8）：
直接读取 `per_sample.jsonl` 中记录的 `local_fake_prob`、`vlm_suspicion` 与 `generator_trace`，
离线回放纯函数 `app.graph.fusion.decide_route()` 与 `fuse()`，零 GPU / 零 API 成本地在
`lo × hi`（5×4）× `w_local/w_vlm` 网格上搜索最优路由阈值与融合权重，输出 `sweep.csv` 与图。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.config import PipelineConfig  # noqa: E402
from app.graph.fusion import decide_route, fuse  # noqa: E402
from app.schemas import LocalModelResult, MetadataResult, VLMResult  # noqa: E402
from eval.metrics import compute_mode_metrics  # noqa: E402

DEFAULT_LO_GRID: tuple[float, ...] = (0.02, 0.05, 0.08, 0.15, 0.25)
DEFAULT_HI_GRID: tuple[float, ...] = (0.75, 0.85, 0.92, 0.97)
DEFAULT_W_LOCAL_GRID: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)

__all__ = [
    "DEFAULT_HI_GRID",
    "DEFAULT_LO_GRID",
    "DEFAULT_W_LOCAL_GRID",
    "SampleSignals",
    "extract_signals",
    "plot_pareto",
    "run_sweep",
    "select_best_point",
]


@dataclass(frozen=True, slots=True)
class SampleSignals:
    """单张样本用于离线回放 `decide_route` / `fuse` 的全部底层信号。"""

    id: str
    label: str
    group: str
    source: str
    split: str
    local_fake_prob: float | None
    vlm_suspicion: float | None
    generator_trace: str | None


def _find_latest_per_sample(results_root: Path, split: str) -> Path:
    """在 `eval/results/` 下查找最新的对应 `split` 的 `per_sample.jsonl`。"""
    if not results_root.exists():
        raise FileNotFoundError(f"评测结果目录不存在: {results_root}")
    candidates = sorted(results_root.glob("*/per_sample.jsonl"), reverse=True)
    for path in candidates:
        cfg_path = path.parent / "config.json"
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if cfg.get("split") == split:
                    return path
            except Exception:
                continue
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"在 {results_root} 下未找到任何 per_sample.jsonl")


def extract_signals(jsonl_path: str | Path, *, split: str = "dev") -> list[SampleSignals]:
    """从 `per_sample.jsonl` 按样本 `id` 合并 `local_fake_prob`、`vlm_suspicion` 与硬证据。"""
    merged: dict[str, dict[str, Any]] = {}
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if split != "all" and rec.get("split") != split:
                continue
            sid = str(rec["id"])
            entry = merged.setdefault(
                sid,
                {
                    "id": sid,
                    "label": str(rec["label"]),
                    "group": str(rec.get("group", "")),
                    "source": str(rec.get("source", "")),
                    "split": str(rec.get("split", split)),
                    "local_fake_prob": None,
                    "vlm_suspicion": None,
                    "generator_trace": None,
                },
            )
            if entry["local_fake_prob"] is None and rec.get("local_fake_prob") is not None:
                entry["local_fake_prob"] = float(rec["local_fake_prob"])
            if entry["vlm_suspicion"] is None and rec.get("vlm_suspicion") is not None:
                entry["vlm_suspicion"] = float(rec["vlm_suspicion"])
            if entry["generator_trace"] is None and rec.get("generator_trace"):
                entry["generator_trace"] = str(rec["generator_trace"])

    return [SampleSignals(**v) for v in merged.values()]


def _replay_one_config(
    signals: Sequence[SampleSignals],
    *,
    lo: float,
    hi: float,
    w_local: float,
    label_fake_ge: float = 0.65,
    label_real_le: float = 0.35,
) -> dict[str, Any]:
    """用纯函数 `decide_route` + `fuse` 在单组 `(lo, hi, w_local)` 上离线回放全部样本。"""
    w_vlm = round(1.0 - w_local, 4)
    p_cfg = PipelineConfig(
        hi=hi,
        lo=lo,
        w_local=w_local,
        w_vlm=w_vlm,
        label_fake_ge=label_fake_ge,
        label_real_le=label_real_le,
    )

    replayed: list[dict[str, Any]] = []
    for sig in signals:
        meta = MetadataResult(has_exif=False, generator_trace=sig.generator_trace)
        local_obj = (
            LocalModelResult(
                model_id="replay",
                fake_prob=sig.local_fake_prob,
                device="cuda",
                precision="fp16",
                latency_ms=0,
            )
            if sig.local_fake_prob is not None
            else None
        )
        route, _reason = decide_route(meta, local_obj, force_deep=False, hi=hi, lo=lo)

        vlm_obj: VLMResult | None = None
        vlm_called = False
        if route == "deep" and sig.vlm_suspicion is not None:
            vlm_called = True
            vlm_obj = VLMResult(
                model="replay",
                prompt_variant="blind",
                suspicion=sig.vlm_suspicion,
                findings=[],
                summary="replay",
                input_tokens=1,
                output_tokens=1,
                latency_ms=0,
            )

        fusion = fuse(meta, local_obj, vlm_obj, route, p_cfg)
        replayed.append(
            {
                "id": sig.id,
                "label": sig.label,
                "group": sig.group,
                "source": sig.source,
                "split": sig.split,
                "mode": "agent",
                "pred": fusion.label,
                "fake_score": fusion.fake_score,
                "route": route,
                "degraded": fusion.degraded,
                "local_fake_prob": sig.local_fake_prob,
                "vlm_suspicion": sig.vlm_suspicion if vlm_called else None,
                "generator_trace": sig.generator_trace,
                "latency_ms": 0,
                "latency_kind": "recorded",
                "in_tokens": 1 if vlm_called else 0,
                "out_tokens": 1 if vlm_called else 0,
                "cost_usd": 0.0,
            }
        )

    mt = compute_mode_metrics(replayed)
    return {
        "lo": lo,
        "hi": hi,
        "w_local": w_local,
        "w_vlm": w_vlm,
        "acc_all": mt["acc_all"],
        "acc_decided": mt["acc_decided"],
        "abstain_rate": mt["abstain_rate"],
        "precision": mt["precision"],
        "recall": mt["recall"],
        "f1": mt["f1"],
        "vlm_call_rate": mt["vlm_call_rate"],
        "degraded_rate": mt["degraded_rate"],
    }


def run_sweep(
    signals: Sequence[SampleSignals],
    *,
    lo_grid: Sequence[float] = DEFAULT_LO_GRID,
    hi_grid: Sequence[float] = DEFAULT_HI_GRID,
    w_local_grid: Sequence[float] = DEFAULT_W_LOCAL_GRID,
) -> list[dict[str, Any]]:
    """在全网格上离线回放并返回全部结果行。"""
    rows: list[dict[str, Any]] = []
    for w_local in w_local_grid:
        for lo in lo_grid:
            for hi in hi_grid:
                rows.append(_replay_one_config(signals, lo=lo, hi=hi, w_local=w_local))
    return rows


def select_best_point(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """选出综合最优参数：优先 F1/Acc 最高，接近（<=0.5pt）时优先低 VLM 调用率与低 abstain。"""
    if not rows:
        raise ValueError("sweep 结果为空")
    max_f1 = max(r["f1"] for r in rows)
    near_top = [r for r in rows if (max_f1 - r["f1"]) <= 0.005]
    near_top.sort(
        key=lambda r: (
            -round(r["f1"], 4),
            -round(r["acc_all"], 4),
            round(r["vlm_call_rate"], 4),
            round(r["abstain_rate"], 4),
        )
    )
    return near_top[0]


def _pareto_frontier(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """计算（最小化 `vlm_call_rate`、最大化 `acc_all`）的 Pareto 前沿点。"""
    ordered = sorted(rows, key=lambda r: (r["vlm_call_rate"], -r["acc_all"]))
    frontier: list[dict[str, Any]] = []
    best_acc = -1.0
    for row in ordered:
        if row["acc_all"] > best_acc + 1e-9:
            frontier.append(row)
            best_acc = row["acc_all"]
    return frontier


def plot_pareto(
    rows: Sequence[dict[str, Any]],
    selected: dict[str, Any],
    out_path: str | Path,
) -> None:
    """绘制 VLM 调用率 — 准确率 Pareto 图，并高亮选定点与 Pareto 前沿。"""
    best_w = selected["w_local"]
    same_w_rows = [r for r in rows if r["w_local"] == best_w]
    frontier = _pareto_frontier(rows)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=140)
    ax.scatter(
        [r["vlm_call_rate"] * 100 for r in rows],
        [r["acc_all"] * 100 for r in rows],
        c="#94a3b8",
        alpha=0.35,
        s=28,
        label="All grid points (lo x hi x w)",
    )
    ax.scatter(
        [r["vlm_call_rate"] * 100 for r in same_w_rows],
        [r["acc_all"] * 100 for r in same_w_rows],
        c="#2563eb",
        alpha=0.85,
        s=48,
        label=f"5x4 thresholds (w_local={best_w:.1f}, w_vlm={1 - best_w:.1f})",
    )
    ax.plot(
        [r["vlm_call_rate"] * 100 for r in frontier],
        [r["acc_all"] * 100 for r in frontier],
        color="#16a34a",
        linewidth=2.0,
        linestyle="--",
        label="Pareto frontier",
    )
    ax.scatter(
        [selected["vlm_call_rate"] * 100],
        [selected["acc_all"] * 100],
        c="#dc2626",
        marker="*",
        s=260,
        zorder=5,
        label=(
            f"Selected: lo={selected['lo']}, hi={selected['hi']}, "
            f"w=({selected['w_local']}/{selected['w_vlm']})\n"
            f"Acc={selected['acc_all'] * 100:.2f}%, F1={selected['f1']:.4f}, "
            f"VLM={selected['vlm_call_rate'] * 100:.1f}%"
        ),
    )

    ax.set_xlabel("VLM Call Rate (%)")
    ax.set_ylabel("Accuracy - uncertain counted wrong (%)")
    ax.set_title("AIGC Forensic Agent: VLM Call Rate vs Accuracy (Dev Sweep)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="离线阈值与融合权重网格扫描（A8）")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument(
        "--per-sample",
        default=None,
        help="per_sample.jsonl 路径（默认自动取 eval/results 下最新对应 split 的文件）",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="sweep.csv 与 pareto.png 输出目录（默认与 per_sample.jsonl 同目录）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    jsonl_path = (
        Path(args.per_sample)
        if args.per_sample
        else _find_latest_per_sample(Path("eval/results"), args.split)
    )
    out_dir = Path(args.out_dir) if args.out_dir else jsonl_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    signals = extract_signals(jsonl_path, split=args.split)
    if not signals:
        raise RuntimeError(f"未在 {jsonl_path} 中提取到任何样本信号")

    rows = run_sweep(signals)
    selected = select_best_point(rows)

    csv_path = out_dir / "sweep.csv"
    fieldnames = [
        "lo",
        "hi",
        "w_local",
        "w_vlm",
        "acc_all",
        "acc_decided",
        "abstain_rate",
        "precision",
        "recall",
        "f1",
        "vlm_call_rate",
        "degraded_rate",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    pareto_path = out_dir / "pareto.png"
    plot_pareto(rows, selected, pareto_path)

    top10 = sorted(
        rows,
        key=lambda r: (-r["f1"], -r["acc_all"], r["vlm_call_rate"]),
    )[:10]
    print(f"[sweep] 样本数={len(signals)} 网格组合数={len(rows)} 来源={jsonl_path}")
    print("[sweep] Top 10 组合（按 F1 -> Acc -> 低 VLM 调用率排序）：")
    for idx, r in enumerate(top10, start=1):
        print(
            f"  #{idx:02d} lo={r['lo']:<4} hi={r['hi']:<4} "
            f"w=({r['w_local']:.1f}/{r['w_vlm']:.1f}) | "
            f"F1={r['f1']:.4f} Acc={r['acc_all'] * 100:.2f}% "
            f"DecidedAcc={r['acc_decided'] * 100:.2f}% "
            f"Abstain={r['abstain_rate'] * 100:.1f}% "
            f"VLM={r['vlm_call_rate'] * 100:.1f}%"
        )
    print(
        f"[sweep] 推荐选定点: ROUTER_LO={selected['lo']}, ROUTER_HI={selected['hi']}, "
        f"FUSE_W_LOCAL={selected['w_local']}, FUSE_W_VLM={selected['w_vlm']} "
        f"(F1={selected['f1']:.4f}, Acc={selected['acc_all'] * 100:.2f}%, "
        f"VLM调用率={selected['vlm_call_rate'] * 100:.1f}%)"
    )
    print(f"  - sweep.csv : {csv_path}")
    print(f"  - pareto.png: {pareto_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
