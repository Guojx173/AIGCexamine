"""全局 pytest 公共夹具与跨阶段测试替身（对齐 ARCHITECTURE.md §9 与 T23/T38/T55）。

提供：
1. 程序化测试图像生成函数与 `tmp_path` fixture（零网络、零外部二进制依赖）：
   - `rgb_jpeg_img`：标准无 EXIF 双色块 RGB JPEG（320x240）；
   - `tiny_1x1_png`：`1x1` 极小 RGB PNG；
   - `grayscale_png`：灰度（`L` 模式）PNG；
   - `rgba_png`：带透明与不透明区域的 `RGBA` PNG；
   - `sd_parameters_png`：带 Stable Diffusion WebUI `parameters` tEXt chunk 的 PNG；
   - `camera_exif_jpeg`：带相机 `Make` / `Model` / `Software` EXIF 的 JPEG；
   - `large_rgb_png`：超 2048px 长边大图（2600x1400，用于缩放与证据图降采样测试）；
   - `oversized_side_png`：超 `MAX_IMAGE_SIDE`（8001x32）边界测试图。
2. 跨阶段共用替身（供单测、T38 图级黄金路径集成测试、T55 API 并发测试复用）：
   - `FakeClassifier`：可配置 `fake_prob`（及延迟/并发计数/预设异常），
     `predict()` 返回合法 `LocalModelResult`；
   - `FailingVLM`：符合 `VLMClient` 协议，`review()` 固定抛出 `VLMError`；
   - 配套 fixture：`test_settings`、`fake_classifier`、`fake_classifier_factory`、
     `failing_vlm`、`mock_vlm`。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest
from PIL import Image, PngImagePlugin

from app.config import Settings
from app.schemas import LocalModelResult, PrecisionType, VLMResult
from app.tools.vlm import MockVLM, VLMError

# ---------------------------------------------------------------------------
# 跨阶段共用测试替身（FakeClassifier / FailingVLM）
# ---------------------------------------------------------------------------


class FakeClassifier:
    """本地视觉分类器测试替身（零 GPU、零真实权重，供单测及 T38/T55 复用）。"""

    def __init__(
        self,
        fake_prob: float = 0.5,
        *,
        model_id: str = "fake-local-detector",
        device: str = "cpu",
        precision: PrecisionType = "fp32",
        latency_ms: int = 5,
        delay_s: float = 0.0,
        error: Exception | None = None,
        per_path_probs: dict[str, float] | None = None,
    ) -> None:
        if not (0.0 <= fake_prob <= 1.0):
            raise ValueError(f"fake_prob 必须在 [0.0, 1.0] 范围内，当前为 {fake_prob}")
        if latency_ms < 0:
            raise ValueError(f"latency_ms 不能为负数，当前为 {latency_ms}")
        if delay_s < 0.0:
            raise ValueError(f"delay_s 不能为负数，当前为 {delay_s}")

        self.fake_prob: float = float(fake_prob)
        self.model_id: str = model_id
        self.device: str = device
        self.precision: PrecisionType = precision
        self.latency_ms: int = latency_ms
        self.delay_s: float = delay_s
        self.error: Exception | None = error
        self.per_path_probs: dict[str, float] = dict(per_path_probs or {})
        self.is_loaded: bool = True

        self._lock = threading.Lock()
        self._active_calls: int = 0
        self.max_concurrent_calls: int = 0
        self.calls: list[Path] = []

    def load(self) -> FakeClassifier:
        """与 `LocalClassifier.load()` 接口对齐的空加载方法。"""
        self.is_loaded = True
        return self

    def warmup(self, image_path: str | Path | None = None, *, steps: int = 2) -> None:
        """与 `LocalClassifier.warmup()` 接口对齐的空预热方法。"""
        _ = (image_path, steps)
        if not self.is_loaded:
            raise RuntimeError("FakeClassifier 尚未加载")

    def predict(self, path: str | Path) -> LocalModelResult:
        """记录调用、跟踪最大并发度并返回合法的 `LocalModelResult`。"""
        if not self.is_loaded:
            raise RuntimeError("FakeClassifier 尚未加载")

        target = Path(path)
        with self._lock:
            self.calls.append(target)
            self._active_calls += 1
            if self._active_calls > self.max_concurrent_calls:
                self.max_concurrent_calls = self._active_calls

        try:
            if self.delay_s > 0.0:
                time.sleep(self.delay_s)
            if self.error is not None:
                raise self.error

            prob = self.fake_prob
            if self.per_path_probs:
                if str(target) in self.per_path_probs:
                    prob = self.per_path_probs[str(target)]
                elif target.name in self.per_path_probs:
                    prob = self.per_path_probs[target.name]

            return LocalModelResult(
                model_id=self.model_id,
                fake_prob=prob,
                device=self.device,
                precision=self.precision,
                latency_ms=self.latency_ms,
            )
        finally:
            with self._lock:
                self._active_calls -= 1


class FailingVLM:
    """固定抛出 `VLMError` 的 VLM 客户端替身，严格符合 `VLMClient` 协议。"""

    mode: Literal["live"] = "live"

    def __init__(self, message: str = "simulated VLM failure") -> None:
        self.message: str = message
        self.calls: list[tuple[Path, str | None]] = []

    async def review(
        self,
        path: str | Path,
        sha256: str | None = None,
    ) -> VLMResult:
        """记录调用参数并固定抛出 `VLMError`，用于验证节点异常捕获与降级路径。"""
        self.calls.append((Path(path), sha256))
        raise VLMError(self.message)

    async def aclose(self) -> None:
        """与 `LiveVLM.aclose()` 保持兼容的空关闭方法。"""
        return None


# ---------------------------------------------------------------------------
# 程序化测试样本构造辅助函数
# ---------------------------------------------------------------------------


def create_rgb_jpeg(path: Path, size: tuple[int, int] = (320, 240)) -> Path:
    """生成带局部色块对比的标准无 EXIF RGB JPEG。"""
    img = Image.new("RGB", size, (45, 125, 205))
    patch_w = max(1, size[0] // 3)
    patch_h = max(1, size[1] // 3)
    img.paste(Image.new("RGB", (patch_w, patch_h), (235, 70, 55)), (patch_w // 2, patch_h // 2))
    img.save(path, format="JPEG", quality=90)
    return path


def create_tiny_1x1_png(path: Path) -> Path:
    """生成 1x1 极小尺寸 RGB PNG。"""
    Image.new("RGB", (1, 1), (128, 64, 192)).save(path, format="PNG")
    return path


def create_grayscale_png(path: Path, size: tuple[int, int] = (128, 96)) -> Path:
    """生成 L 模式灰度 PNG（含双灰度阶避免全常数极端退化）。"""
    img = Image.new("L", size, 90)
    img.paste(210, (0, 0, max(1, size[0] // 2), max(1, size[1] // 2)))
    img.save(path, format="PNG")
    return path


def create_rgba_png(path: Path, size: tuple[int, int] = (160, 120)) -> Path:
    """生成同时含全透明背景与不透明前景块的 RGBA PNG。"""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    img.paste((220, 45, 60, 255), (20, 15, max(21, size[0] - 20), max(16, size[1] - 15)))
    img.save(path, format="PNG")
    return path


def create_sd_parameters_png(path: Path, size: tuple[int, int] = (128, 128)) -> Path:
    """生成携带 Stable Diffusion WebUI `parameters` tEXt chunk 硬证据的 PNG。"""
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text(
        "parameters",
        "masterpiece, best quality, futuristic city skyline\n"
        "Negative prompt: blurry, lowres\n"
        "Steps: 25, Sampler: Euler a, CFG scale: 7, Seed: 42, Size: 512x512",
    )
    Image.new("RGB", size, (80, 110, 175)).save(path, format="PNG", pnginfo=png_info)
    return path


def create_camera_exif_jpeg(path: Path, size: tuple[int, int] = (240, 180)) -> Path:
    """生成携带真实相机品牌与型号（Make / Model / Software）EXIF 的 JPEG。"""
    img = Image.new("RGB", size, (70, 140, 95))
    exif = img.getexif()
    exif[0x010F] = "Canon"  # Make
    exif[0x0110] = "Canon EOS R6"  # Model
    exif[0x0131] = "Firmware Version 1.8.1"  # Software
    img.save(path, format="JPEG", quality=94, exif=exif.tobytes())
    return path


def create_large_rgb_png(path: Path, size: tuple[int, int] = (2600, 1400)) -> Path:
    """生成长边超过 2048px（但 <= MAX_IMAGE_SIDE=8000）的大尺寸 RGB PNG。"""
    img = Image.new("RGB", size, (60, 130, 190))
    img.paste(Image.new("RGB", (400, 300), (230, 160, 50)), (200, 200))
    img.save(path, format="PNG")
    return path


def create_oversized_side_png(path: Path, size: tuple[int, int] = (8001, 32)) -> Path:
    """生成长边超过默认 `MAX_IMAGE_SIDE=8000`（总像素极小、生成极快）的超限测试 PNG。"""
    Image.new("RGB", size, (100, 100, 100)).save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# pytest 夹具定义
# ---------------------------------------------------------------------------


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """与本地 `.env` 隔离的确定性测试配置，数据目录指向 `tmp_path/data`。"""
    return Settings(_env_file=None, data_dir=tmp_path / "data", vlm_mode="mock")


@pytest.fixture
def fake_classifier() -> FakeClassifier:
    """默认 `fake_prob=0.5` 的本地分类器替身夹具。"""
    return FakeClassifier(fake_prob=0.5)


@pytest.fixture
def fake_classifier_factory() -> Callable[..., FakeClassifier]:
    """按需构造自定义 `fake_prob` / 延迟 / 异常的 `FakeClassifier` 工厂夹具。"""

    def _factory(fake_prob: float = 0.5, **kwargs: object) -> FakeClassifier:
        return FakeClassifier(fake_prob=fake_prob, **kwargs)  # type: ignore[arg-type]

    return _factory


@pytest.fixture
def failing_vlm() -> FailingVLM:
    """固定抛出 `VLMError` 的 VLM 替身夹具。"""
    return FailingVLM()


@pytest.fixture
def mock_vlm(test_settings: Settings) -> MockVLM:
    """基于隔离测试配置的确定性 `MockVLM` 夹具。"""
    return MockVLM(test_settings)


@pytest.fixture
def rgb_jpeg_img(tmp_path: Path) -> Path:
    """程序化生成的标准无 EXIF RGB JPEG（320x240）。"""
    return create_rgb_jpeg(tmp_path / "sample_rgb.jpg")


@pytest.fixture
def tiny_1x1_png(tmp_path: Path) -> Path:
    """程序化生成的 `1x1` 极小 RGB PNG。"""
    return create_tiny_1x1_png(tmp_path / "tiny_1x1.png")


@pytest.fixture
def grayscale_png(tmp_path: Path) -> Path:
    """程序化生成的 `L` 模式灰度 PNG。"""
    return create_grayscale_png(tmp_path / "grayscale.png")


@pytest.fixture
def rgba_png(tmp_path: Path) -> Path:
    """程序化生成的带 Alpha 透明通道 `RGBA` PNG。"""
    return create_rgba_png(tmp_path / "rgba_alpha.png")


@pytest.fixture
def sd_parameters_png(tmp_path: Path) -> Path:
    """程序化生成的带 Stable Diffusion `parameters` chunk 的 PNG。"""
    return create_sd_parameters_png(tmp_path / "sd_parameters.png")


@pytest.fixture
def camera_exif_jpeg(tmp_path: Path) -> Path:
    """程序化生成的带相机 Make/Model EXIF 的 JPEG。"""
    return create_camera_exif_jpeg(tmp_path / "camera_exif.jpg")


@pytest.fixture
def large_rgb_png(tmp_path: Path) -> Path:
    """程序化生成的长边 > 2048px 大尺寸 RGB PNG（2600x1400）。"""
    return create_large_rgb_png(tmp_path / "large_2600x1400.png")


@pytest.fixture
def oversized_side_png(tmp_path: Path) -> Path:
    """程序化生成的长边 > 8000px 超限边界 PNG（8001x32）。"""
    return create_oversized_side_png(tmp_path / "oversized_8001x32.png")
