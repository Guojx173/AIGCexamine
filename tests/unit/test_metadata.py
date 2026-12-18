"""元数据提取工具（app/tools/metadata.py）单元测试。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from app.schemas import MetadataResult
from app.tools.images import (
    ImageDecodeError,
    ImageNotFoundError,
    UnsupportedImageFormatError,
    sha256_file,
)
from app.tools.metadata import GENERATOR_TRACE_RULES, extract


def test_generator_trace_rules_is_non_empty_and_covers_core_traces() -> None:
    """GENERATOR_TRACE_RULES 常量表应至少覆盖 SD WebUI parameters、ComfyUI 及主流生成器。"""
    assert isinstance(GENERATOR_TRACE_RULES, tuple)
    assert len(GENERATOR_TRACE_RULES) >= 10
    labels = {rule.label for rule in GENERATOR_TRACE_RULES}
    expected_labels = {
        "parameters",
        "prompt",
        "workflow",
        "Midjourney",
        "DALL-E",
        "Stable Diffusion",
    }
    assert expected_labels <= labels


@pytest.mark.parametrize(
    ("chunk_key", "chunk_val", "expected_trace"),
    [
        ("parameters", "masterpiece, 1girl\nSteps: 20, Sampler: Euler a", "png_chunk:parameters"),
        ("prompt", '{"3": {"class_type": "KSampler"}}', "png_chunk:prompt"),
        ("workflow", '{"nodes": []}', "png_chunk:workflow"),
    ],
)
def test_extract_png_generator_chunks_and_immutability(
    tmp_path: Path,
    chunk_key: str,
    chunk_val: str,
    expected_trace: str,
) -> None:
    """含 SD WebUI parameters 或 ComfyUI prompt/workflow 的 PNG 应命中对应硬证据且不改原图。"""
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text(chunk_key, chunk_val)
    target = tmp_path / f"{chunk_key}.png"
    Image.new("RGB", (64, 64), (30, 80, 140)).save(target, format="PNG", pnginfo=png_info)

    before_sha = sha256_file(target)
    res = extract(target)
    after_sha = sha256_file(target)

    assert after_sha == before_sha
    assert isinstance(res, MetadataResult)
    assert res.has_exif is False
    assert res.generator_trace == expected_trace
    assert any(expected_trace in note for note in res.notes)


def test_extract_png_itxt_chunk_keyword(tmp_path: Path) -> None:
    """PNG iTXt 国际文本块中包含生成器关键词时也应识别出 generator_trace。"""
    png_info = PngImagePlugin.PngInfo()
    png_info.add_itxt("Description", "Created with Stable Diffusion XL")
    target = tmp_path / "itxt_sd.png"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(target, format="PNG", pnginfo=png_info)

    res = extract(target)
    assert res.generator_trace == "png_text:Stable Diffusion"


def test_extract_camera_exif_from_constructed_and_real_jpeg(tmp_path: Path) -> None:
    """含相机 EXIF 的 JPEG 应正确提取相机型号，不重复品牌前缀，且不触发生成器硬证据。"""
    img = Image.new("RGB", (128, 96), (50, 100, 150))
    exif = img.getexif()
    exif[0x010F] = "Google"  # Make
    exif[0x0110] = "Pixel 8 Pro"  # Model
    exif[0x0131] = "HDR+ 1.0"  # Software
    target = tmp_path / "camera.jpg"
    img.save(target, format="JPEG", quality=95, exif=exif.tobytes())

    before_sha = sha256_file(target)
    res = extract(target)
    assert sha256_file(target) == before_sha

    assert res.has_exif is True
    assert res.camera_make_model == "Google Pixel 8 Pro"
    assert res.software == "HDR+ 1.0"
    assert res.generator_trace is None
    assert any("Google Pixel 8 Pro" in note for note in res.notes)

    # 若仓库内存在烟雾集真实单反照片，补充验证 Make 已包含于 Model 时的去重效果
    real_canon = (
        Path(__file__).resolve().parents[2] / "data/eval/raw/smoke/real/real_01_canon5d4.jpg"
    )
    if real_canon.is_file():
        canon_res = extract(real_canon)
        assert canon_res.has_exif is True
        assert canon_res.camera_make_model == "Canon EOS 5D Mark IV"
        assert canon_res.generator_trace is None


def test_extract_exif_software_and_description_generator_traces(tmp_path: Path) -> None:
    """EXIF Software 或 ImageDescription 命中生成器关键词时应返回对应 trace。"""
    img1 = Image.new("RGB", (64, 64), (200, 100, 50))
    exif1 = img1.getexif()
    exif1[0x0131] = "Midjourney v6.1"
    p1 = tmp_path / "mj.jpg"
    img1.save(p1, format="JPEG", exif=exif1.tobytes())

    res1 = extract(p1)
    assert res1.has_exif is True
    assert res1.software == "Midjourney v6.1"
    assert res1.generator_trace == "software:Midjourney"

    img2 = Image.new("RGB", (64, 64), (50, 200, 100))
    exif2 = img2.getexif()
    exif2[0x010E] = "Generated with DALL-E 3"
    p2 = tmp_path / "dalle.jpg"
    img2.save(p2, format="JPEG", exif=exif2.tobytes())

    res2 = extract(p2)
    assert res2.has_exif is True
    assert res2.generator_trace == "exif:DALL-E"


@pytest.mark.parametrize(
    ("filename", "fmt"),
    [
        ("no_exif.jpg", "JPEG"),
        ("no_exif.png", "PNG"),
        ("no_exif.webp", "WEBP"),
    ],
)
def test_extract_without_exif_returns_none_gracefully(
    tmp_path: Path,
    filename: str,
    fmt: str,
) -> None:
    """无 EXIF 的图像不应报错，应返回 has_exif=False、generator_trace=None 与软证据提示。"""
    target = tmp_path / filename
    Image.new("RGB", (64, 64), (10, 20, 30)).save(target, format=fmt)

    res = extract(target)
    assert res.has_exif is False
    assert res.camera_make_model is None
    assert res.software is None
    assert res.generator_trace is None
    assert any("无 EXIF" in note for note in res.notes)


def test_extract_raises_on_invalid_or_corrupted_inputs(tmp_path: Path) -> None:
    """缺失路径、不支持格式与损坏图片应抛出明确的 ImageToolError 子类异常。"""
    with pytest.raises(ImageNotFoundError):
        extract(tmp_path / "missing.jpg")

    bmp_path = tmp_path / "unsupported.bmp"
    Image.new("RGB", (32, 32), (0, 0, 0)).save(bmp_path, format="BMP")
    with pytest.raises(UnsupportedImageFormatError):
        extract(bmp_path)

    corrupted = tmp_path / "corrupted.png"
    corrupted.write_bytes(b"\x89PNG\r\n\x1a\nbad-bytes")
    with pytest.raises(ImageDecodeError):
        extract(corrupted)


def test_metadata_module_respects_leaf_layer_imports() -> None:
    """app/tools/metadata.py 作为叶子层，不得反向依赖上层或 Web/Graph 框架。"""
    repo_root = Path(__file__).resolve().parents[2]
    target = repo_root / "app/tools/metadata.py"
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


def test_conftest_metadata_fixtures(
    sd_parameters_png: Path,
    camera_exif_jpeg: Path,
    rgb_jpeg_img: Path,
) -> None:
    """验证 conftest.py 中 SD parameters PNG、相机 EXIF JPEG 与无 EXIF JPEG 公共夹具。"""
    sd_res = extract(sd_parameters_png)
    assert sd_res.generator_trace == "png_chunk:parameters"

    cam_res = extract(camera_exif_jpeg)
    assert cam_res.has_exif is True
    assert cam_res.camera_make_model == "Canon EOS R6"
    assert cam_res.generator_trace is None

    clean_res = extract(rgb_jpeg_img)
    assert clean_res.has_exif is False
    assert clean_res.generator_trace is None

