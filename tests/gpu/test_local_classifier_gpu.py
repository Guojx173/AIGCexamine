"""本地分类器（app/tools/local_classifier.py）真 GPU 推理与资源基线测试。"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
from PIL import Image

from app.schemas import LocalModelResult
from app.tools.images import (
    ImageDecodeError,
    ImageNotFoundError,
    UnsupportedImageFormatError,
    sha256_file,
)
from app.tools.local_classifier import (
    DEFAULT_LOCAL_FAKE_LABEL,
    DEFAULT_LOCAL_MODEL_ID,
    ClassifierConfigError,
    ClassifierNotLoadedError,
    LocalClassifier,
    benchmark_classifier,
    main,
)

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_DIR = REPO_ROOT / "data" / "eval" / "raw" / "smoke"
REAL_SAMPLE = SMOKE_DIR / "real" / "real_01_canon5d4.jpg"
AI_JPEG_SAMPLE = SMOKE_DIR / "ai" / "ai_01_midjourney.jpg"
AI_PNG_SAMPLE = SMOKE_DIR / "ai" / "ai_03_midjourney.png"
AI_WEBP_SAMPLE = SMOKE_DIR / "ai" / "ai_11_dalle3.webp"

MAX_LATENCY_P50_MS = 300.0
MAX_PEAK_VRAM_BYTES = 4 * (1024**3)  # 4 GiB


@pytest.fixture(scope="module")
def cuda_classifier() -> LocalClassifier:
    """模块级共享 CUDA FP16 分类器实例，避免重复加载大模型权重。"""
    assert torch.cuda.is_available(), "运行 @pytest.mark.gpu 测试需要可用的 NVIDIA CUDA 设备"
    clf = LocalClassifier().load()
    clf.warmup(REAL_SAMPLE, steps=2)
    return clf


@pytest.mark.gpu
def test_gpu_is_available() -> None:
    """确认当前测试环境具备可用的 NVIDIA CUDA 设备。"""
    assert torch.cuda.is_available() is True


@pytest.mark.gpu
def test_cuda_fp16_inference_output_schema_and_immutability(
    cuda_classifier: LocalClassifier,
) -> None:
    """验证 CUDA FP16 推理输出符合 LocalModelResult 契约，且绝不修改输入原图。"""
    assert cuda_classifier.is_loaded is True
    assert cuda_classifier.model_id == DEFAULT_LOCAL_MODEL_ID
    assert cuda_classifier.fake_label == DEFAULT_LOCAL_FAKE_LABEL
    assert cuda_classifier.fake_idx == 0
    assert cuda_classifier.id2label == {0: "artificial", 1: "human"}
    assert cuda_classifier.device == "cuda"
    assert cuda_classifier.precision == "fp16"

    samples = [
        (REAL_SAMPLE, False),
        (AI_JPEG_SAMPLE, True),
        (AI_PNG_SAMPLE, True),
        (AI_WEBP_SAMPLE, True),
    ]
    for sample_path, expected_fake in samples:
        assert sample_path.is_file(), f"缺少烟雾测试样本: {sample_path}"
        before_sha = sha256_file(sample_path)

        res = cuda_classifier.predict(sample_path)
        after_sha = sha256_file(sample_path)

        assert after_sha == before_sha, f"原图字节不应被修改: {sample_path}"
        assert isinstance(res, LocalModelResult)
        assert res.model_id == DEFAULT_LOCAL_MODEL_ID
        assert res.device == "cuda"
        assert res.precision == "fp16"
        assert math.isfinite(res.fake_prob)
        assert 0.0 <= res.fake_prob <= 1.0
        assert res.latency_ms >= 0
        if expected_fake:
            assert res.fake_prob > 0.8
        else:
            assert res.fake_prob < 0.2


@pytest.mark.gpu
def test_various_color_modes_rgba_grayscale_and_tiny_images(
    cuda_classifier: LocalClassifier,
    tmp_path: Path,
) -> None:
    """验证 RGBA 透明通道、灰度 L 模式与 1x1 极小图均能正常安全解码并完成推理。"""
    rgba_path = tmp_path / "rgba.png"
    Image.new("RGBA", (256, 256), (120, 60, 200, 128)).save(rgba_path, format="PNG")

    gray_path = tmp_path / "gray.png"
    Image.new("L", (128, 128), 180).save(gray_path, format="PNG")

    tiny_path = tmp_path / "tiny.jpg"
    Image.new("RGB", (1, 1), (42, 99, 210)).save(tiny_path, format="JPEG")

    for img_path in (rgba_path, gray_path, tiny_path):
        res = cuda_classifier.predict(img_path)
        assert isinstance(res, LocalModelResult)
        assert res.device == "cuda"
        assert res.precision == "fp16"
        assert 0.0 <= res.fake_prob <= 1.0


@pytest.mark.gpu
def test_invalid_inputs_and_misconfiguration_raise_clear_errors(
    cuda_classifier: LocalClassifier,
    tmp_path: Path,
) -> None:
    """不存在路径、损坏图像、不支持格式及非法模型配置均须抛出明确的分类异常。"""
    with pytest.raises(ImageNotFoundError):
        cuda_classifier.predict(tmp_path / "not_exists.jpg")

    with pytest.raises(ImageNotFoundError):
        cuda_classifier.predict(tmp_path)

    empty_file = tmp_path / "empty.jpg"
    empty_file.write_bytes(b"")
    with pytest.raises(ImageDecodeError):
        cuda_classifier.predict(empty_file)

    corrupted_file = tmp_path / "corrupted.png"
    corrupted_file.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted-payload-bytes")
    with pytest.raises(ImageDecodeError):
        cuda_classifier.predict(corrupted_file)

    bmp_file = tmp_path / "sample.bmp"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(bmp_file, format="BMP")
    with pytest.raises(UnsupportedImageFormatError):
        cuda_classifier.predict(bmp_file)

    # 未调用 load() 直接调用 predict()
    unloaded = LocalClassifier()
    with pytest.raises(ClassifierNotLoadedError):
        unloaded.predict(REAL_SAMPLE)

    # 非法 precision / device 参数
    with pytest.raises(ClassifierConfigError):
        LocalClassifier(precision="int8")
    with pytest.raises(ClassifierConfigError):
        LocalClassifier(device="npu")

    # LOCAL_FAKE_LABEL 与模型 config.id2label 不匹配时，启动加载期即失败
    bad_label_clf = LocalClassifier(fake_label="nonexistent_fake_label")
    with pytest.raises(ClassifierConfigError, match="id2label"):
        bad_label_clf.load()


@pytest.mark.gpu
def test_cpu_fallback_modes_and_runtime_recovery(
    cuda_classifier: LocalClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证指定 CPU、CUDA 不可用以及运行期 CUDA 故障时的 CPU（fp32）平滑回退。"""
    cuda_res = cuda_classifier.predict(AI_JPEG_SAMPLE)

    # 1) 显式指定 device='cpu'（即使请求 fp16 也自动降为 fp32）
    cpu_clf = LocalClassifier(device="cpu", precision="fp16").load()
    assert cpu_clf.device == "cpu"
    assert cpu_clf.precision == "fp32"
    cpu_res = cpu_clf.predict(AI_JPEG_SAMPLE)
    assert cpu_res.device == "cpu"
    assert cpu_res.precision == "fp32"
    assert 0.0 <= cpu_res.fake_prob <= 1.0
    assert abs(cpu_res.fake_prob - cuda_res.fake_prob) < 0.02

    # 2) 请求 device='cuda' 但 torch.cuda.is_available() 为 False 时平滑回退至 CPU
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    no_cuda_clf = LocalClassifier(device="cuda", precision="fp16")
    target_dev, target_prec = no_cuda_clf._select_runtime_target()
    assert target_dev.type == "cpu"
    assert target_prec == "fp32"
    monkeypatch.undo()

    # 3) 运行期 CUDA 前向推理抛出异常时，自动回退至 CPU (fp32) 重试一次并成功返回
    fault_clf = LocalClassifier(device="cuda", precision="fp16").load()
    assert fault_clf.device == "cuda"
    original_model = fault_clf._model
    original_forward = original_model.forward
    call_count = {"n": 0}

    def flaky_forward(*args: object, **kwargs: object) -> object:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("simulated CUDA runtime failure")
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(original_model, "forward", flaky_forward)
    recovered_res = fault_clf.predict(REAL_SAMPLE)
    assert call_count["n"] == 2
    assert recovered_res.device == "cpu"
    assert recovered_res.precision == "fp32"
    assert 0.0 <= recovered_res.fake_prob <= 1.0


@pytest.mark.gpu
def test_latency_p50_and_peak_vram_within_budget(cuda_classifier: LocalClassifier) -> None:
    """验证预热后单图推理 p50 < 300 ms 且 CUDA 峰值显存 < 4 GB。"""
    summary = benchmark_classifier(
        cuda_classifier,
        [REAL_SAMPLE],
        warmup_runs=3,
        runs=15,
    )
    assert cuda_classifier.device == "cuda"
    assert cuda_classifier.precision == "fp16"
    assert summary.measured_runs == 15
    assert summary.p50_ms < MAX_LATENCY_P50_MS, (
        f"单图推理 p50={summary.p50_ms:.2f} ms 超过预算 {MAX_LATENCY_P50_MS} ms"
    )
    assert 0 < summary.peak_vram_bytes < MAX_PEAK_VRAM_BYTES, (
        f"CUDA 峰值显存 {summary.peak_vram_mb:.2f} MB 超出 (0, 4096 MB) 合理范围"
    )


@pytest.mark.gpu
def test_cli_main_entrypoint(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """验证 `python -m app.tools.local_classifier` CLI 入口正常输出与异常退出码。"""
    rc = main([str(REAL_SAMPLE), "--warmup", "2", "--runs", "5"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "device=cuda" in captured.out
    assert "fake_prob=" in captured.out
    assert "p50=" in captured.out
    assert "peak_vram=" in captured.out

    bad_rc = main([str(tmp_path / "missing_image.jpg")])
    bad_captured = capsys.readouterr()
    assert bad_rc == 1
    assert "ImageNotFoundError" in bad_captured.err


@pytest.mark.gpu
def test_local_classifier_respects_leaf_layer_imports() -> None:
    """app/tools/local_classifier.py 作为叶子层，不得导入 Web/Graph/服务层模块。"""
    target = REPO_ROOT / "app" / "tools" / "local_classifier.py"
    tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    forbidden_roots = {"fastapi", "starlette", "langgraph"}
    forbidden_prefixes = ("app.graph", "app.services", "app.api")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
                assert not alias.name.startswith(forbidden_prefixes)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots
            assert not node.module.startswith(forbidden_prefixes)
