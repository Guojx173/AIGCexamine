"""ELA 与 FFT 证据图生成工具（app/tools/artifacts.py）单元测试。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from PIL import Image

from app.schemas import ArtifactRef
from app.tools.artifacts import (
    DEFAULT_ARTIFACT_MAX_SIDE,
    ELA_NOTE,
    FFT_NOTE,
    make_ela,
    make_fft,
)
from app.tools.images import (
    ImageDecodeError,
    ImageNotFoundError,
    UnsupportedImageFormatError,
    sha256_file,
)


def _assert_readable_png(path: Path, expected_size: tuple[int, int] | None = None) -> None:
    """校验生成文件存在、可读且为有效 RGB PNG。"""
    assert path.is_file()
    with Image.open(path) as img:
        img.load()
        assert img.format == "PNG"
        assert img.mode == "RGB"
        if expected_size is not None:
            assert img.size == expected_size


def test_make_ela_and_fft_standard_image_and_immutability(tmp_path: Path) -> None:
    """常规 RGB 图像应自动创建目录并生成可读的 ela.png / fft.png，且不修改原图。"""
    src = tmp_path / "sample.jpg"
    img = Image.new("RGB", (320, 240), (40, 120, 200))
    img.paste(Image.new("RGB", (80, 80), (240, 50, 50)), (60, 60))
    img.save(src, format="JPEG", quality=88)

    before_sha = sha256_file(src)
    out_dir = tmp_path / "artifacts" / "01JTESTTASKID"

    ela_ref = make_ela(src, out_dir)
    fft_ref = make_fft(src, out_dir)

    assert sha256_file(src) == before_sha

    assert isinstance(ela_ref, ArtifactRef)
    assert ela_ref.kind == "ela_heatmap"
    assert ela_ref.path == str(out_dir / "ela.png")
    assert ela_ref.url == "/artifacts/01JTESTTASKID/ela.png"
    assert ela_ref.note == ELA_NOTE
    _assert_readable_png(Path(ela_ref.path), expected_size=(320, 240))

    assert isinstance(fft_ref, ArtifactRef)
    assert fft_ref.kind == "fft_spectrum"
    assert fft_ref.path == str(out_dir / "fft.png")
    assert fft_ref.url == "/artifacts/01JTESTTASKID/fft.png"
    assert fft_ref.note == FFT_NOTE
    _assert_readable_png(Path(fft_ref.path), expected_size=(320, 240))


def test_make_ela_and_fft_handle_1x1_tiny_image(tmp_path: Path) -> None:
    """1x1 极小图在归一化与 FFT 对数变换时不得出现除零或维度崩溃。"""
    src = tmp_path / "tiny.png"
    Image.new("RGB", (1, 1), (128, 64, 32)).save(src, format="PNG")
    out_dir = tmp_path / "task_tiny"

    ela_ref = make_ela(src, out_dir)
    fft_ref = make_fft(src, out_dir)

    _assert_readable_png(Path(ela_ref.path), expected_size=(1, 1))
    _assert_readable_png(Path(fft_ref.path), expected_size=(1, 1))


def test_make_ela_and_fft_downscale_large_image_without_oom(tmp_path: Path) -> None:
    """高分辨率大图应在内存中先缩放到长边 <= 2048 后再生成证据图，且不修改原图。"""
    src = tmp_path / "large.png"
    Image.new("RGB", (3200, 1600), (90, 140, 210)).save(src, format="PNG")
    before_sha = sha256_file(src)
    out_dir = tmp_path / "task_large"

    ela_ref = make_ela(src, out_dir)
    fft_ref = make_fft(src, out_dir)

    assert sha256_file(src) == before_sha
    _assert_readable_png(
        Path(ela_ref.path),
        expected_size=(DEFAULT_ARTIFACT_MAX_SIDE, DEFAULT_ARTIFACT_MAX_SIDE // 2),
    )
    _assert_readable_png(
        Path(fft_ref.path),
        expected_size=(DEFAULT_ARTIFACT_MAX_SIDE, DEFAULT_ARTIFACT_MAX_SIDE // 2),
    )


@pytest.mark.parametrize(
    ("filename", "mode", "fmt"),
    [
        ("gray.png", "L", "PNG"),
        ("rgba.png", "RGBA", "PNG"),
        ("la.png", "LA", "PNG"),
        ("rgba.webp", "RGBA", "WEBP"),
    ],
)
def test_make_ela_and_fft_handle_grayscale_and_alpha_modes(
    tmp_path: Path,
    filename: str,
    mode: str,
    fmt: str,
) -> None:
    """灰度图与带 Alpha 通道的 PNG/WEBP 均应正确转 RGB 后生成证据图。"""
    src = tmp_path / filename
    if mode == "RGBA":
        img = Image.new("RGBA", (200, 150), (0, 0, 0, 0))
        img.paste((220, 40, 40, 255), (20, 20, 120, 120))
    elif mode == "LA":
        img = Image.new("LA", (200, 150), (100, 0))
        img.paste((220, 255), (20, 20, 120, 120))
    else:
        img = Image.new("L", (200, 150), 160)
    img.save(src, format=fmt)

    out_dir = tmp_path / f"task_{mode.lower()}"
    ela_ref = make_ela(src, out_dir)
    fft_ref = make_fft(src, out_dir)

    _assert_readable_png(Path(ela_ref.path), expected_size=(200, 150))
    _assert_readable_png(Path(fft_ref.path), expected_size=(200, 150))


def test_make_ela_and_fft_handle_palette_transparency_png(tmp_path: Path) -> None:
    """带 transparency 的调色板 P 模式 PNG 应可安全生成 ELA 与 FFT 证据图。"""
    rgba = Image.new("RGBA", (160, 120), (0, 0, 0, 0))
    rgba.paste((30, 180, 90, 255), (20, 20, 100, 100))
    paletted = rgba.convert("P", palette=Image.Palette.ADAPTIVE)
    src = tmp_path / "palette_alpha.png"
    paletted.save(src, format="PNG", transparency=0)

    out_dir = tmp_path / "task_palette"
    ela_ref = make_ela(src, out_dir)
    fft_ref = make_fft(src, out_dir)

    _assert_readable_png(Path(ela_ref.path), expected_size=(160, 120))
    _assert_readable_png(Path(fft_ref.path), expected_size=(160, 120))


def test_make_ela_and_fft_error_handling_and_pixel_bomb_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """损坏/缺失/不支持格式/越界像素炸弹与非法参数均须抛出明确异常。"""
    out_dir = tmp_path / "task_err"

    with pytest.raises(ImageNotFoundError):
        make_ela(tmp_path / "missing.jpg", out_dir)

    corrupted = tmp_path / "corrupted.png"
    corrupted.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted-bytes")
    with pytest.raises(ImageDecodeError):
        make_fft(corrupted, out_dir)

    bmp = tmp_path / "unsupported.bmp"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(bmp, format="BMP")
    with pytest.raises(UnsupportedImageFormatError):
        make_ela(bmp, out_dir)

    valid = tmp_path / "valid.png"
    Image.new("RGB", (300, 200), (10, 20, 30)).save(valid, format="PNG")
    with pytest.raises(ValueError, match="quality"):
        make_ela(valid, out_dir, quality=101)
    with pytest.raises(ValueError, match="max_side"):
        make_fft(valid, out_dir, max_side=0)

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10_000)
    with pytest.raises(ImageDecodeError):
        make_ela(valid, out_dir)


def test_artifacts_module_respects_leaf_layer_imports() -> None:
    """app/tools/artifacts.py 作为叶子层，不得反向依赖上层或 Web/Graph 框架。"""
    repo_root = Path(__file__).resolve().parents[2]
    target = repo_root / "app/tools/artifacts.py"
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


def test_conftest_artifact_fixtures(
    tmp_path: Path,
    tiny_1x1_png: Path,
    grayscale_png: Path,
    rgba_png: Path,
    large_rgb_png: Path,
) -> None:
    """验证 conftest.py 的 1x1、灰度、RGBA 与超大图公共夹具均可平滑生成 ELA/FFT 证据图。"""
    cases = [
        ("tiny", tiny_1x1_png, (1, 1)),
        ("gray", grayscale_png, (128, 96)),
        ("rgba", rgba_png, (160, 120)),
        ("large", large_rgb_png, (DEFAULT_ARTIFACT_MAX_SIDE, 1103)),
    ]
    for label, sample_path, expected_size in cases:
        out_dir = tmp_path / f"fixture_{label}"
        ela_ref = make_ela(sample_path, out_dir)
        fft_ref = make_fft(sample_path, out_dir)
        _assert_readable_png(Path(ela_ref.path), expected_size=expected_size)
        _assert_readable_png(Path(fft_ref.path), expected_size=expected_size)

