"""离线评测指标与离线回放扫描的手算小样本对拍测试（T62/T63）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.metrics import compare_modes, compute_mode_metrics, percentile, wilson_ci
from eval.report import render_summary_markdown
from eval.sweep import SampleSignals, plot_pareto, run_sweep, select_best_point


def test_metrics_hand_calculated_sample() -> None:
    """用 5 条手算样本对拍 Acc(双口径)、P/R/F1、abstain、Wilson CI、成本与延迟分位数。"""
    records = [
        # TP: fake -> fake
        {
            "label": "fake",
            "pred": "fake",
            "group": "clean",
            "source": "Midjourney",
            "mode": "agent",
            "route": "deep",
            "degraded": False,
            "vlm_suspicion": 0.9,
            "in_tokens": 1000,
            "out_tokens": 200,
            "cost_usd": 0.002,
            "latency_ms": 500,
            "latency_kind": "recorded",
        },
        # FP: real -> fake
        {
            "label": "real",
            "pred": "fake",
            "group": "clean",
            "source": "Canon",
            "mode": "agent",
            "route": "short_circuit",
            "degraded": False,
            "vlm_suspicion": None,
            "in_tokens": 0,
            "out_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 60,
            "latency_kind": "measured",
        },
        # TN: real -> real
        {
            "label": "real",
            "pred": "real",
            "group": "jpeg_q70",
            "source": "Canon",
            "mode": "agent",
            "route": "short_circuit",
            "degraded": False,
            "vlm_suspicion": None,
            "in_tokens": 0,
            "out_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 50,
            "latency_kind": "measured",
        },
        # FN: fake -> real
        {
            "label": "fake",
            "pred": "real",
            "group": "jpeg_q70",
            "source": "SD",
            "mode": "agent",
            "route": "short_circuit",
            "degraded": False,
            "vlm_suspicion": None,
            "in_tokens": 0,
            "out_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 70,
            "latency_kind": "measured",
        },
        # Abstain (fake -> uncertain，计入 FN 与 abstain)
        {
            "label": "fake",
            "pred": "uncertain",
            "group": "crop80",
            "source": "SD",
            "mode": "agent",
            "route": "deep",
            "degraded": True,
            "vlm_suspicion": None,
            "in_tokens": 0,
            "out_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 100,
            "latency_kind": "measured",
        },
    ]

    mt = compute_mode_metrics(records)
    assert mt["total"] == 5
    assert mt["decided"] == 4
    assert mt["abstained"] == 1
    assert mt["abstain_rate"] == pytest.approx(0.2)
    # correct = TP(1) + TN(1) = 2
    assert mt["acc_all"] == pytest.approx(0.4)
    assert mt["acc_decided"] == pytest.approx(0.5)
    # TP=1, FP=1, FN=2 -> P=0.5, R=1/3, F1=0.4
    assert mt["precision"] == pytest.approx(0.5)
    assert mt["recall"] == pytest.approx(1 / 3, abs=1e-4)
    assert mt["f1"] == pytest.approx(0.4)
    assert mt["vlm_call_rate"] == pytest.approx(0.2)
    assert mt["degraded_rate"] == pytest.approx(0.2)
    assert mt["avg_cost_usd"] == pytest.approx(0.0004)
    assert mt["latency_p50_ms"] == pytest.approx(70.0)
    assert mt["has_recorded_latency"] is True

    lo, hi = wilson_ci(2, 5)
    assert 0.10 < lo < 0.4 < hi < 0.80
    assert percentile([10, 20, 30, 40], 50) == pytest.approx(25.0)

    # 验证差异 < 3pt 自动标注“不显著”
    comp = compare_modes(
        {
            "agent": {"acc_all": 0.81, "avg_cost_usd": 0.001},
            "vlm_only": {"acc_all": 0.80, "avg_cost_usd": 0.004},
        }
    )
    assert comp["cost_reduction_vs_vlm_only"]["agent"] == pytest.approx(0.75)
    assert any("不显著" in note for note in comp["pairwise_notes"])

    md = render_summary_markdown(records, {"split": "dev", "pipeline_version": "v0.1+test"})
    assert "模式总览对比" in md
    assert "recorded" in md


def test_offline_sweep_and_pareto_plot(tmp_path: Path) -> None:
    """验证离线回放 sweep 与 Pareto 绘图全流程无网络/GPU 依赖。"""
    signals = [
        SampleSignals("s1", "fake", "clean", "MJ", "dev", 0.96, 0.95, None),
        SampleSignals("s2", "fake", "clean", "SD", "dev", 0.20, 0.92, None),
        SampleSignals("s3", "real", "clean", "Canon", "dev", 0.04, 0.10, None),
        SampleSignals("s4", "real", "jpeg_q70", "Nikon", "dev", 0.60, 0.12, None),
    ]
    rows = run_sweep(signals, lo_grid=(0.05, 0.15), hi_grid=(0.85, 0.92), w_local_grid=(0.3, 0.6))
    assert len(rows) == 8
    best = select_best_point(rows)
    # s2(local=0.20, vlm=0.92) 和 s4(local=0.60, vlm=0.12) 在 w_local=0.3 时都能全部判对
    assert best["w_local"] == 0.3
    assert best["acc_all"] == pytest.approx(1.0)

    out_png = tmp_path / "pareto.png"
    plot_pareto(rows, best, out_png)
    assert out_png.exists() and out_png.stat().st_size > 1000
