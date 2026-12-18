"""图像基础工具模块（叶子层，严禁依赖 Web/Graph/服务层框架）。

提供：
- `sha256_file`：流式计算文件 SHA-256 哈希；
- `open_safe`：启用像素炸弹防护并校验 JPEG/PNG/WEBP 解码完整性，返回原图副本（不做 EXIF 旋转，
  满足 ARCHITECTURE §6.2 与 D9“送给本地模型的是原图”约定）；
- `get_image_info`：提取对齐 `app.schemas.ImageInfo` 的图像基础元信息；
- `to_rgb`：将任意颜色模式（含透明通道或调色板）安全转为独立 RGB 图像副本；
- `load_oriented_rgb`：安全解码原图、执行 EXIF 方向校正、按需等比缩小长边并转为 RGB；
- `downscale_for_vlm`：EXIF 方向校正、长边等比缩放至 <= max_side（不放大）、转码为 RGB JPEG 字节流，
  绝不修改磁盘原图。
"""

from __future__ import annotations

import hashlib
import io
import warnings
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from app.schemas import ImageInfo

# 与 SPEC 6.2 / ARCHITECTURE §8 的 MAX_IMAGE_SIDE=8000 对齐，防止超大像素解压炸弹
DEFAULT_MAX_IMAGE_PIXELS: int = 8000 * 8000
Image.MAX_IMAGE_PIXELS = DEFAULT_MAX_IMAGE_PIXELS

# SPEC 6.2 允许的图像格式集合
SUPPORTED_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP"})

_HASH_CHUNK_SIZE: int = 64 * 1024


class ImageToolError(ValueError):
    """图像基础工具异常基类。"""


class ImageNotFoundError(ImageToolError, FileNotFoundError):
    """图像文件不存在或路径不是常规文件。"""


class UnsupportedImageFormatError(ImageToolError):
    """图像格式不在允许集合（JPEG / PNG / WEBP）内。"""


class ImageDecodeError(ImageToolError):
    """图像损坏、无法解码或超过像素安全上限。"""


def _ensure_existing_file(path: str | Path) -> Path:
    """校验路径存在且为普通文件。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageNotFoundError(f"图像文件不存在或不是常规文件: {file_path}")
    return file_path


def sha256_file(path: str | Path, *, chunk_size: int = _HASH_CHUNK_SIZE) -> str:
    """流式计算文件的 SHA-256 十六进制摘要（小写），不将整文件一次性读入内存。"""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须为正整数，当前为 {chunk_size}")
    file_path = _ensure_existing_file(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as fp:
        while chunk := fp.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def open_safe(
    path: str | Path,
    *,
    max_side: int | None = None,
    max_pixels: int | None = None,
    allowed_formats: frozenset[str] = SUPPORTED_FORMATS,
) -> Image.Image:
    """安全解码 JPEG / PNG / WEBP 图像，返回与磁盘句柄解耦的原始 `Image.Image` 对象。

    关键约束：
    - 强制启用 `Image.MAX_IMAGE_PIXELS` 防像素炸弹；
    - 先 `verify()` 再重新打开并 `load()`，捕获截断与损坏载荷；
    - 不执行 EXIF 方向旋转、不修改磁盘原图（保留原始像素供本地检测器使用）。
    """
    if max_side is not None and max_side <= 0:
        raise ValueError(f"max_side 必须为正整数，当前为 {max_side}")
    if max_pixels is not None and max_pixels <= 0:
        raise ValueError(f"max_pixels 必须为正整数，当前为 {max_pixels}")

    file_path = _ensure_existing_file(path)
    effective_max_pixels = (
        max_pixels
        if max_pixels is not None
        else (Image.MAX_IMAGE_PIXELS or DEFAULT_MAX_IMAGE_PIXELS)
    )
    normalized_formats = frozenset(fmt.upper() for fmt in allowed_formats)

    # 第一步：打开、校验格式与像素上限并执行 verify()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(file_path) as probe:
                fmt = (probe.format or "").upper()
                if fmt not in normalized_formats:
                    allowed_str = ", ".join(sorted(normalized_formats))
                    raise UnsupportedImageFormatError(
                        f"不支持的图像格式: {fmt or 'UNKNOWN'}（仅支持 {allowed_str}）"
                    )
                width, height = probe.size
                if width <= 0 or height <= 0:
                    raise ImageDecodeError(f"图像尺寸非法: {width}x{height}")
                if width * height > effective_max_pixels:
                    raise ImageDecodeError(
                        f"图像总像素 {width * height} 超过安全上限 {effective_max_pixels}"
                    )
                if max_side is not None and max(width, height) > max_side:
                    raise ImageDecodeError(
                        f"图像长边 {max(width, height)}px 超过上限 {max_side}px"
                    )
                probe.verify()
    except ImageToolError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageDecodeError(f"触发像素炸弹防护: {exc}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageDecodeError(f"图像损坏或无法解码 ({file_path.name}): {exc}") from exc

    # 第二步：verify() 后按 Pillow 规范重新打开并完整 load()，再复制以释放文件句柄
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(file_path) as opened:
                opened.load()
                img_format = (opened.format or fmt).upper()
                detached = opened.copy()
                detached.format = img_format
                return detached
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageDecodeError(f"触发像素炸弹防护: {exc}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageDecodeError(f"图像像素流解码失败 ({file_path.name}): {exc}") from exc


def get_image_info(path: str | Path, *, max_side: int | None = None) -> ImageInfo:
    """安全读取图像基础元信息并返回 `app.schemas.ImageInfo`。"""
    file_path = _ensure_existing_file(path)
    img = open_safe(file_path, max_side=max_side)
    try:
        width, height = img.size
        return ImageInfo(
            width=width,
            height=height,
            format=(img.format or "UNKNOWN").upper(),
            mode=img.mode,
            size_bytes=file_path.stat().st_size,
        )
    finally:
        img.close()


def to_rgb(img: Image.Image) -> Image.Image:
    """将任意颜色模式（含 RGBA / LA / 带透明度的调色板 P / 灰度 L / CMYK）安全转为独立 RGB 副本。"""
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if img.mode != "RGB":
        return img.convert("RGB")
    return img.copy()


def load_oriented_rgb(path: str | Path, *, max_side: int | None = None) -> Image.Image:
    """安全解码图像、校正 EXIF 方向、按需将长边等比缩小至 <= max_side（不放大）并转为 RGB。"""
    if max_side is not None and max_side <= 0:
        raise ValueError(f"max_side 必须为正整数，当前为 {max_side}")

    with open_safe(path) as raw_img:
        transposed = ImageOps.exif_transpose(raw_img)
        if max_side is not None and max(transposed.size) > max_side:
            # thumbnail 仅缩小不放大，严格保证长边 <= max_side 且保持宽高比
            resized = transposed.copy()
            resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        else:
            resized = transposed
        return to_rgb(resized)


def downscale_for_vlm(path: str | Path, max_side: int = 1024, q: int = 85) -> bytes:
    """生成送往 VLM 的规范化 JPEG 副本（EXIF 方向校正 + 长边 <= max_side + RGB JPEG）。

    - 原图长边 <= max_side 时保持原尺寸，不放大；
    - 仅在内存中完成缩放与编码，绝不修改磁盘原图文件。
    """
    if max_side <= 0:
        raise ValueError(f"max_side 必须为正整数，当前为 {max_side}")
    if not (1 <= q <= 100):
        raise ValueError(f"JPEG 质量参数 q 必须在 [1, 100] 范围内，当前为 {q}")

    with load_oriented_rgb(path, max_side=max_side) as rgb_img:
        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=q, optimize=True)
        return buf.getvalue()
