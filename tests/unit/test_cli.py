"""`app.cli` 命令行独立鉴伪入口离线单元测试（T37，零 GPU、零网络）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import cli
from app.config import Settings
from app.schemas import DetectionResult
from app.tools.vlm import MockVLM
from tests.conftest import FakeClassifier


def test_cli_four_sample_routes_print_route_and_reason(
    sd_parameters_png: Path,
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证四类验收样本均走对路径并在终端打印 route 与 reason（SPEC Phase 2）。"""
    # ① SD PNG（元数据硬证据） -> short_circuit
    rc1 = cli.main(
        ["detect", str(sd_parameters_png), "--no-cache"],
        settings=test_settings,
        classifier=FakeClassifier(fake_prob=0.55),
        vlm=mock_vlm,
    )
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert "route            : short_circuit" in out1
    assert "metadata hard evidence: png_chunk:parameters" in out1
    assert "[event #0] task_started" in out1
    assert "route_decision |" in out1

    # ② 本地高置信（fake_prob=0.96 >= hi=0.92） -> short_circuit
    rc2 = cli.main(
        ["detect", str(rgb_jpeg_img), "--no-cache"],
        settings=test_settings,
        classifier=FakeClassifier(fake_prob=0.96, device="cuda", precision="fp16"),
        vlm=mock_vlm,
    )
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert "route            : short_circuit" in out2
    assert "local fake_prob=0.96 >= hi(0.92)" in out2

    # ③ 模糊区间（fake_prob=0.55 ∈ (0.08, 0.92)） -> deep
    rc3 = cli.main(
        ["detect", str(rgb_jpeg_img), "--no-cache"],
        settings=test_settings,
        classifier=FakeClassifier(fake_prob=0.55, device="cuda", precision="fp16"),
        vlm=mock_vlm,
    )
    out3 = capsys.readouterr().out
    assert rc3 == 0
    assert "route            : deep" in out3
    assert "in ambiguous range (0.08, 0.92)" in out3

    # ④ 强制 --deep（即使本地高置信 0.96 仍走 deep） -> deep
    rc4 = cli.main(
        ["detect", str(rgb_jpeg_img), "--deep", "--no-cache"],
        settings=test_settings,
        classifier=FakeClassifier(fake_prob=0.96, device="cuda", precision="fp16"),
        vlm=mock_vlm,
    )
    out4 = capsys.readouterr().out
    assert rc4 == 0
    assert "route            : deep" in out4
    assert "user requested deep forensics" in out4


def test_cli_live_mode_empty_api_key_degrades_gracefully(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """live 模式且 VLM_API_KEY 为空时仍能正常出结果，且 degraded=True（无真实网络调用）。"""
    live_no_key = test_settings.model_copy(update={"vlm_mode": "live", "vlm_api_key": ""})

    rc = cli.main(
        ["detect", str(rgb_jpeg_img), "--deep", "--no-cache", "--json"],
        settings=live_no_key,
        classifier=FakeClassifier(fake_prob=0.72),
    )
    captured = capsys.readouterr()

    assert rc == 0
    result = DetectionResult.model_validate_json(captured.out)
    assert result.route == "deep"
    assert result.degraded is True
    assert result.label == "fake"
    assert result.scores.vlm is None
    # --json 模式下单行事件流输出至 stderr，保持 stdout 为纯净 JSON
    assert "task_started" in captured.err
    assert "final" in captured.err


def test_cli_second_run_hits_cache_under_100ms_and_skips_classifier(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """第二次检测同一张图时 cache_hit=True、耗时 < 100 ms，且不重复调用本地分类器。"""
    clf = FakeClassifier(fake_prob=0.96, device="cuda", precision="fp16")

    rc1 = cli.main(
        ["detect", str(rgb_jpeg_img), "--json", "--quiet"],
        settings=test_settings,
        classifier=clf,
        vlm=mock_vlm,
    )
    res1 = DetectionResult.model_validate_json(capsys.readouterr().out)
    assert rc1 == 0
    assert res1.cache_hit is False
    assert len(clf.calls) == 1

    rc2 = cli.main(
        ["detect", str(rgb_jpeg_img), "--json", "--quiet"],
        settings=test_settings,
        classifier=clf,
        vlm=mock_vlm,
    )
    res2 = DetectionResult.model_validate_json(capsys.readouterr().out)
    assert rc2 == 0
    assert res2.cache_hit is True
    assert res2.timing.total_ms < 100
    assert res2.task_id != res1.task_id
    assert len(clf.calls) == 1  # 缓存命中未触发 local_classifier


def test_cli_no_cache_flag_bypasses_existing_cache(
    rgb_jpeg_img: Path,
    test_settings: Settings,
    mock_vlm: MockVLM,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """传入 --no-cache 时即使已有缓存记录仍走完整图流程，cache_hit=False。"""
    clf = FakeClassifier(fake_prob=0.96)

    assert (
        cli.main(
            ["detect", str(rgb_jpeg_img), "--json", "--quiet"],
            settings=test_settings,
            classifier=clf,
            vlm=mock_vlm,
        )
        == 0
    )
    _ = capsys.readouterr()

    rc = cli.main(
        ["detect", str(rgb_jpeg_img), "--no-cache", "--json", "--quiet"],
        settings=test_settings,
        classifier=clf,
        vlm=mock_vlm,
    )
    res = DetectionResult.model_validate_json(capsys.readouterr().out)
    assert rc == 0
    assert res.cache_hit is False
    assert len(clf.calls) == 2


def test_cli_missing_or_invalid_image_returns_nonzero(
    tmp_path: Path,
    test_settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """不存在或损坏的图像路径应返回退出码 1 并在 stderr 打印明确错误。"""
    rc = cli.main(
        ["detect", str(tmp_path / "does_not_exist.jpg")],
        settings=test_settings,
        classifier=FakeClassifier(fake_prob=0.5),
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "[ERROR]" in captured.err
