"""图像元数据与生成器痕迹提取工具模块（叶子层，严禁反向依赖 Web/Graph/服务层框架）。

提供：
- `GENERATOR_TRACE_RULES`：声明式生成器元数据痕迹规则常量表（覆盖 PNG text chunk 键与
  EXIF/文本关键词）；
- `extract(path)`：安全读取 EXIF（IFD0 / ExifIFD）与 PNG tEXt/zTXt/iTXt 元数据，提取相机型号、
  软件标识与 `generator_trace` 硬证据；缺失 EXIF 时不报错并返回合法 `MetadataResult`，绝不修改原图。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import ExifTags, Image

from app.schemas import MetadataResult
from app.tools.images import open_safe

# 常用 EXIF 标签 ID（对齐 TIFF / EXIF 2.3 标准）
_TAG_IMAGE_DESCRIPTION = 0x010E
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_SOFTWARE = 0x0131
_TAG_ARTIST = 0x013B
_TAG_COPYRIGHT = 0x8298
_TAG_USER_COMMENT = 0x9286

_EXIF_TEXT_FIELDS: tuple[tuple[str, int], ...] = (
    ("software", _TAG_SOFTWARE),
    ("description", _TAG_IMAGE_DESCRIPTION),
    ("artist", _TAG_ARTIST),
    ("copyright", _TAG_COPYRIGHT),
)

# PNG info 中属于编码/展示属性而非文本元数据的常规键
_PNG_NON_TEXT_KEYS: frozenset[str] = frozenset(
    {
        "icc_profile",
        "exif",
        "xmp",
        "XML:com.adobe.xmp",
        "dpi",
        "gamma",
        "chromaticity",
        "srgb",
        "transparency",
        "interlace",
        "aspect",
        "loop",
        "duration",
        "background",
    }
)


@dataclass(frozen=True)
class GeneratorTraceRule:
    """单条生成器元数据痕迹匹配规则。"""

    label: str
    kind: Literal["png_key", "keyword"]
    pattern: str
    regex: re.Pattern[str] | None = None


def _kw(label: str, pattern: str) -> GeneratorTraceRule:
    """构造大小写无关的文本关键词匹配规则。"""
    return GeneratorTraceRule(
        label=label,
        kind="keyword",
        pattern=pattern,
        regex=re.compile(pattern, re.IGNORECASE),
    )


# 声明式生成器元数据痕迹常量表（对齐 SPEC 3.2 与 ARCHITECTURE §6.2）
GENERATOR_TRACE_RULES: tuple[GeneratorTraceRule, ...] = (
    # 1) PNG text chunk 专用键（命中即返回 "png_chunk:<key>"）
    GeneratorTraceRule(label="parameters", kind="png_key", pattern="parameters"),
    GeneratorTraceRule(label="prompt", kind="png_key", pattern="prompt"),
    GeneratorTraceRule(label="workflow", kind="png_key", pattern="workflow"),
    GeneratorTraceRule(label="sd-metadata", kind="png_key", pattern="sd-metadata"),
    GeneratorTraceRule(label="invokeai_metadata", kind="png_key", pattern="invokeai_metadata"),
    GeneratorTraceRule(label="Dream", kind="png_key", pattern="dream"),
    # 2) 软件名 / 描述 / 文本块中的生成器关键词
    _kw("Midjourney", r"\bmidjourney\b"),
    _kw("DALL-E", r"\bdall[\s·\-_]?e(?:\s*\d+)?\b"),
    _kw("Stable Diffusion", r"\bstable[\s\-_]?diffusion\b"),
    _kw("Automatic1111", r"\bautomatic1111\b"),
    _kw("ComfyUI", r"\bcomfyui\b"),
    _kw("InvokeAI", r"\binvokeai\b"),
    _kw("NovelAI", r"\bnovelai\b"),
    _kw("Firefly", r"\b(?:adobe\s+)?firefly\b"),
    _kw("DreamStudio", r"\bdreamstudio\b"),
    _kw("SDXL", r"\bsdxl\b"),
)


def _clean_text(value: Any) -> str | None:
    """将 EXIF / PNG 字段值安全规范化为可读字符串，解码失败或空白则返回 None。"""
    if value is None:
        return None
    if isinstance(value, bytes):
        # EXIF UserComment 前 8 字节通常为编码头（ASCII\0\0\0 / UNICODE\0）
        raw = value
        for prefix, encoding in (
            (b"ASCII\x00\x00\x00", "ascii"),
            (b"UNICODE\x00", "utf-16"),
            (b"JIS\x00\x00\x00\x00\x00", "shift_jis"),
        ):
            if raw.startswith(prefix):
                raw = raw[len(prefix) :]
                text = raw.decode(encoding, errors="ignore")
                break
        else:
            text = raw.decode("utf-8", errors="ignore")
    elif isinstance(value, str):
        text = value
    else:
        return None

    cleaned = text.replace("\x00", " ").strip()
    return cleaned if cleaned else None


def _format_camera_make_model(make: str | None, model: str | None) -> str | None:
    """合并相机品牌与型号，避免出现 'Canon Canon EOS 5D Mark IV' 重复前缀。"""
    if make and model:
        if model.lower().startswith(make.lower()):
            return model
        return f"{make} {model}"
    return model or make


def _extract_exif_fields(img: Image.Image) -> tuple[bool, dict[int, str]]:
    """安全提取图像 EXIF 字段（含 IFD0 与 ExifIFD），单个标签损坏时不抛出异常。"""
    try:
        exif = img.getexif()
    except Exception:
        return False, {}

    if not exif:
        return False, {}

    fields: dict[int, str] = {}
    for tag_id, val in exif.items():
        text = _clean_text(val)
        if text:
            fields[int(tag_id)] = text

    # 补充读取 ExifIFD（如 UserComment 0x9286）
    try:
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        if isinstance(exif_ifd, dict):
            user_comment = _clean_text(exif_ifd.get(_TAG_USER_COMMENT))
            if user_comment:
                fields[_TAG_USER_COMMENT] = user_comment
    except Exception:
        pass

    return True, fields


def _extract_png_text_chunks(img: Image.Image) -> dict[str, str]:
    """提取 PNG tEXt / zTXt / iTXt 文本元数据键值。"""
    chunks: dict[str, str] = {}
    info = getattr(img, "info", None)
    if not isinstance(info, dict):
        return chunks

    for key, val in info.items():
        if not isinstance(key, str) or key in _PNG_NON_TEXT_KEYS:
            continue
        text = _clean_text(val)
        if text is not None:
            chunks[key] = text
    return chunks


def _match_generator_trace(
    exif_fields: dict[int, str],
    png_chunks: dict[str, str],
) -> str | None:
    """按 `GENERATOR_TRACE_RULES` 顺序匹配生成器硬证据标识。"""
    lower_png_keys = {k.lower(): k for k in png_chunks}

    # 1) 优先匹配 PNG text chunk 专用键
    for rule in GENERATOR_TRACE_RULES:
        if rule.kind != "png_key":
            continue
        matched_key = lower_png_keys.get(rule.pattern.lower())
        if matched_key is not None and png_chunks[matched_key]:
            return f"png_chunk:{rule.label}"

    # 2) 匹配 EXIF 文本字段（Software / ImageDescription / Artist / Copyright / UserComment）
    exif_sources: list[tuple[str, str]] = []
    for source_name, tag_id in _EXIF_TEXT_FIELDS:
        if tag_id in exif_fields:
            exif_sources.append((source_name, exif_fields[tag_id]))
    if _TAG_USER_COMMENT in exif_fields:
        exif_sources.append(("exif", exif_fields[_TAG_USER_COMMENT]))

    for rule in GENERATOR_TRACE_RULES:
        if rule.kind != "keyword" or rule.regex is None:
            continue
        for source_name, text in exif_sources:
            if rule.regex.search(text):
                prefix = "software" if source_name == "software" else "exif"
                return f"{prefix}:{rule.label}"

    # 3) 匹配 PNG 通用文本块内容（如 Comment / Description / Software）
    for rule in GENERATOR_TRACE_RULES:
        if rule.kind != "keyword" or rule.regex is None:
            continue
        for key, text in png_chunks.items():
            if rule.regex.search(text):
                prefix = "software" if key.lower() == "software" else "png_text"
                return f"{prefix}:{rule.label}"

    return None


def extract(path: str | Path) -> MetadataResult:
    """安全提取图像 EXIF 与 PNG text chunk 元数据，返回对齐 `app.schemas.MetadataResult` 的结果。

    约束：
    - 复用 `app.tools.images.open_safe` 安全解码原图，绝不修改磁盘原图文件；
    - 缺失 EXIF 时不报错，`has_exif=False`、`generator_trace=None`，并写入软证据说明（D2）；
    - 文件不存在、格式不支持或像素流损坏时，透传 `ImageToolError` 子类异常。
    """
    with open_safe(path) as img:
        has_exif, exif_fields = _extract_exif_fields(img)
        png_chunks = _extract_png_text_chunks(img) if (img.format or "").upper() == "PNG" else {}

    camera_make_model = _format_camera_make_model(
        exif_fields.get(_TAG_MAKE),
        exif_fields.get(_TAG_MODEL),
    )
    software = exif_fields.get(_TAG_SOFTWARE) or png_chunks.get("Software")
    generator_trace = _match_generator_trace(exif_fields, png_chunks)

    notes: list[str] = []
    if generator_trace:
        notes.append(f"命中生成器元数据硬证据: {generator_trace}")
    if has_exif:
        if camera_make_model:
            notes.append(f"检测到相机 EXIF: {camera_make_model}（软证据，仅供参考，不作真伪判据）")
        else:
            notes.append("检测到 EXIF 元数据但未包含相机型号（软证据，不作真伪判据）")
    else:
        notes.append("无 EXIF 信息（社交平台常见，不作判据）")

    return MetadataResult(
        has_exif=has_exif,
        camera_make_model=camera_make_model,
        software=software,
        generator_trace=generator_trace,
        c2pa=None,
        notes=notes,
    )
