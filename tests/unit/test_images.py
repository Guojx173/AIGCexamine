"""图像基础工具（app/tools/images.py）单元测试。"""

from __future__ import annotations

import ast
import hashlib
import io
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from app.schemas import ImageInfo, LocalModelResult
from app.tools.images import (
    DEFAULT_MAX_IMAGE_PIXELS,
    ImageDecodeError,
    ImageNotFoundError,
    UnsupportedImageFormatError,
    downscale_for_vlm,
    get_image_info,
    open_safe,
    sha256_file,
)


def _save_image(path: Path, size: tuple[int, int], mode: str, fmt: str, color: object) -> Path:
    """在临时目录生成标准测试图像。"""
    img = Image.new(mode, size, color)
    img.save(path, format=fmt)
    return path


def test_sha256_file_streaming_and_missing(tmp_path: Path) -> None:
    """sha256_file 应支持小分块流式计算且与标准 hashlib 结果一致，缺失路径抛异常。"""
    payload = b"AIGCexamine-stream-hash-" * 500
    target = tmp_path / "sample.bin"
    target.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert sha256_file(target) == expected
    assert sha256_file(target, chunk_size=32) == expected

    with pytest.raises(ImageNotFoundError):
        sha256_file(tmp_path / "does_not_exist.jpg")

    with pytest.raises(ImageNotFoundError):
        sha256_file(tmp_path)


@pytest.mark.parametrize(
    ("filename", "fmt"),
    [
        ("sample.jpg", "JPEG"),
        ("sample.png", "PNG"),
        ("sample.webp", "WEBP"),
    ],
)
def test_open_safe_decodes_supported_formats(tmp_path: Path, filename: str, fmt: str) -> None:
    """open_safe 应正常解码 JPEG / PNG / WEBP，并启用 MAX_IMAGE_PIXELS 防护。"""
    assert Image.MAX_IMAGE_PIXELS == DEFAULT_MAX_IMAGE_PIXELS

    path = _save_image(tmp_path / filename, (320, 240), "RGB", fmt, (40, 120, 200))
    img = open_safe(path)
    try:
        assert img.format == fmt
        assert img.size == (320, 240)
        assert img.mode == "RGB"
    finally:
        img.close()

    info = get_image_info(path)
    assert isinstance(info, ImageInfo)
    assert info.width == 320
    assert info.height == 240
    assert info.format == fmt
    assert info.size_bytes == path.stat().st_size


def test_open_safe_rejects_unsupported_and_corrupted_files(tmp_path: Path) -> None:
    """非支持格式、空文件、随机损坏字节、截断 JPEG 及不存在路径均须抛出明确异常。"""
    bmp_path = _save_image(tmp_path / "unsupported.bmp", (64, 64), "RGB", "BMP", (10, 20, 30))
    with pytest.raises(UnsupportedImageFormatError):
        open_safe(bmp_path)

    empty_path = tmp_path / "empty.jpg"
    empty_path.write_bytes(b"")
    with pytest.raises(ImageDecodeError):
        open_safe(empty_path)

    garbage_path = tmp_path / "garbage.png"
    garbage_path.write_bytes(b"not-a-valid-image-payload-1234567890")
    with pytest.raises(ImageDecodeError):
        open_safe(garbage_path)

    # 构造合法头但像素流被截断的损坏 JPEG
    valid_jpeg = _save_image(tmp_path / "valid.jpg", (512, 512), "RGB", "JPEG", (180, 90, 45))
    raw_bytes = valid_jpeg.read_bytes()
    truncated_path = tmp_path / "truncated.jpg"
    truncated_path.write_bytes(raw_bytes[: max(32, len(raw_bytes) // 3)])
    with pytest.raises(ImageDecodeError):
        open_safe(truncated_path)

    with pytest.raises(ImageNotFoundError):
        open_safe(tmp_path / "missing.webp")


def test_open_safe_enforces_pixel_bomb_and_max_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超过 Image.MAX_IMAGE_PIXELS、max_pixels 或 max_side 上限时必须抛出 ImageDecodeError。"""
    img_path = _save_image(tmp_path / "big.png", (300, 200), "RGB", "PNG", (50, 60, 70))

    with pytest.raises(ImageDecodeError):
        open_safe(img_path, max_pixels=10_000)

    with pytest.raises(ImageDecodeError):
        open_safe(img_path, max_side=250)

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10_000)
    with pytest.raises(ImageDecodeError):
        open_safe(img_path)


@pytest.mark.parametrize(
    ("orig_size", "expected_size"),
    [
        ((2400, 1200), (1024, 512)),  # 横图等比缩小，长边 <= 1024
        ((900, 1800), (512, 1024)),  # 竖图等比缩小，长边 <= 1024
        ((640, 480), (640, 480)),  # 小图不放大
        ((1024, 768), (1024, 768)),  # 恰好等于上限，不放大不缩小
    ],
)
def test_downscale_for_vlm_resize_bounds_and_no_upscale(
    tmp_path: Path,
    orig_size: tuple[int, int],
    expected_size: tuple[int, int],
) -> None:
    """downscale_for_vlm 应将长边限制在 <= 1024，且原图更小时保持原尺寸。"""
    src = _save_image(tmp_path / "src.png", orig_size, "RGB", "PNG", (30, 160, 220))
    before_hash = sha256_file(src)

    jpeg_bytes = downscale_for_vlm(src, max_side=1024, q=85)
    after_hash = sha256_file(src)
    assert after_hash == before_hash

    with Image.open(io.BytesIO(jpeg_bytes)) as out:
        assert out.format == "JPEG"
        assert out.mode == "RGB"
        assert out.size == expected_size
        assert max(out.size) <= 1024


def test_downscale_for_vlm_applies_exif_orientation_and_keeps_original(tmp_path: Path) -> None:
    """downscale_for_vlm 须执行 EXIF 方向校正，且 open_safe 与原图保持原始方向与哈希不变。"""
    # 构造 400x200 非对称图像：上半纯红、下半纯蓝，并写入 EXIF Orientation=6（顺时针旋转 90°）
    raw = Image.new("RGB", (400, 200), (220, 20, 20))
    raw.paste(Image.new("RGB", (400, 100), (20, 20, 220)), (0, 100))

    exif = raw.getexif()
    exif[0x0112] = 6  # Orientation: Rotate 90 CW
    src = tmp_path / "rotated.jpg"
    raw.save(src, format="JPEG", quality=95, exif=exif.tobytes())

    before_hash = sha256_file(src)

    # open_safe 保留原图方向（供本地分类器使用）
    opened = open_safe(src)
    try:
        assert opened.size == (400, 200)
    finally:
        opened.close()

    # downscale_for_vlm 应顺时针旋转 90° -> 200x400，且原上半红色落到右半、原下半蓝色落到左半
    jpeg_bytes = downscale_for_vlm(src, max_side=1024, q=85)
    with Image.open(io.BytesIO(jpeg_bytes)) as out:
        assert out.format == "JPEG"
        assert out.size == (200, 400)
        assert out.getexif().get(0x0112) is None
        right_px = out.getpixel((175, 200))
        left_px = out.getpixel((25, 200))
        assert right_px[0] > 180 and right_px[2] < 80
        assert left_px[2] > 180 and left_px[0] < 80

    assert sha256_file(src) == before_hash


@pytest.mark.parametrize(
    ("filename", "mode", "fmt"),
    [
        ("alpha.png", "RGBA", "PNG"),
        ("gray_alpha.png", "LA", "PNG"),
        ("gray.png", "L", "PNG"),
        ("alpha.webp", "RGBA", "WEBP"),
    ],
)
def test_downscale_for_vlm_handles_alpha_and_non_rgb_modes(
    tmp_path: Path, filename: str, mode: str, fmt: str
) -> None:
    """RGBA / LA / L / 带透明通道的 WEBP 均应无损兼容转码为 RGB JPEG，且原图 SHA-256 不变。"""
    src = tmp_path / filename
    if mode == "RGBA":
        img = Image.new("RGBA", (1500, 750), (0, 0, 0, 0))
        img.paste((220, 30, 30, 255), (0, 0, 500, 750))
    elif mode == "LA":
        img = Image.new("LA", (600, 400), (120, 0))
        img.paste((200, 255), (0, 0, 200, 400))
    else:
        img = Image.new("L", (600, 400), 128)
    img.save(src, format=fmt)

    before_hash = sha256_file(src)
    jpeg_bytes = downscale_for_vlm(src, max_side=1024, q=85)

    with Image.open(io.BytesIO(jpeg_bytes)) as out:
        assert out.format == "JPEG"
        assert out.mode == "RGB"
        assert max(out.size) <= 1024
        if mode == "RGBA":
            # 透明区域应合成到白色背景上，而非黑色
            bg_px = out.getpixel((out.width - 10, out.height // 2))
            assert bg_px[0] > 230 and bg_px[1] > 230 and bg_px[2] > 230

    assert sha256_file(src) == before_hash


def test_downscale_for_vlm_handles_palette_transparency_png(tmp_path: Path) -> None:
    """带 transparency 的调色板 P 模式 PNG 应可正常转码为 RGB JPEG。"""
    rgba = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    rgba.paste((20, 180, 60, 255), (50, 50, 200, 200))
    paletted = rgba.convert("P", palette=Image.Palette.ADAPTIVE)
    src = tmp_path / "palette_alpha.png"
    paletted.save(src, format="PNG", transparency=0)

    before_hash = sha256_file(src)
    jpeg_bytes = downscale_for_vlm(src, max_side=1024, q=85)
    with Image.open(io.BytesIO(jpeg_bytes)) as out:
        assert out.format == "JPEG"
        assert out.mode == "RGB"
        assert out.size == (400, 300)
    assert sha256_file(src) == before_hash


def test_downscale_for_vlm_validates_args(tmp_path: Path) -> None:
    """非法 max_side 或 JPEG quality 参数应抛出 ValueError。"""
    src = _save_image(tmp_path / "ok.jpg", (100, 100), "RGB", "JPEG", (10, 10, 10))
    with pytest.raises(ValueError, match="max_side"):
        downscale_for_vlm(src, max_side=0)
    with pytest.raises(ValueError, match="q"):
        downscale_for_vlm(src, q=0)
    with pytest.raises(ValueError, match="q"):
        downscale_for_vlm(src, q=101)


def test_images_module_respects_leaf_layer_imports() -> None:
    """app/tools/images.py 作为叶子层，不得反向依赖上层或 Web/Graph 框架。"""
    repo_root = Path(__file__).resolve().parents[2]
    target = repo_root / "app/tools/images.py"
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


def test_conftest_image_fixtures_and_fake_classifier(
    rgb_jpeg_img: Path,
    tiny_1x1_png: Path,
    grayscale_png: Path,
    rgba_png: Path,
    oversized_side_png: Path,
    fake_classifier_factory: Callable[..., object],
) -> None:
    """验证 conftest.py 程序化图像夹具与 FakeClassifier 替身返回合法契约模型。"""
    assert get_image_info(rgb_jpeg_img).format == "JPEG"
    assert get_image_info(tiny_1x1_png).width == 1
    assert get_image_info(grayscale_png).mode == "L"
    assert get_image_info(rgba_png).mode == "RGBA"

    with pytest.raises(ImageDecodeError, match="超过上限"):
        open_safe(oversized_side_png, max_side=8000)

    clf_hi = fake_classifier_factory(0.96, model_id="fake-sdxl", precision="fp16", device="cuda")
    res_hi = clf_hi.predict(rgb_jpeg_img)  # type: ignore[attr-defined]
    assert isinstance(res_hi, LocalModelResult)
    assert res_hi.fake_prob == pytest.approx(0.96)
    assert res_hi.model_id == "fake-sdxl"
    assert res_hi.precision == "fp16"
    assert res_hi.device == "cuda"
    assert clf_hi.calls == [rgb_jpeg_img]  # type: ignore[attr-defined]

    with pytest.raises(ValueError, match="fake_prob"):
        fake_classifier_factory(1.5)

