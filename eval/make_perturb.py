"""离线评测数据集确定性扰动生成脚本（D02，对齐 SPEC.md §8.1 与 ARCHITECTURE.md §2/§10）。

读取 `data/eval/raw/` 下的原始图像，按相对子目录镜像结构确定性生成三组扰动样本至
`data/eval/perturbed/`：
- `jpeg_q70`：保持视觉正向原尺寸，RGB JPEG（quality=70, subsampling=4:2:0, optimize=True）；
- `resize_q75`：宽高纯整数缩至 50%（LANCZOS），RGB JPEG（quality=75, 4:2:0, optimize=True）；
- `crop80`：中心裁剪 80% 区域，无损 RGB PNG（compress_level=6，不叠加有损压缩伪影）。

所有扰动样本均通过 `app.tools.images.load_oriented_rgb` 安全解码、执行 EXIF 方向转正、
白底合成透明通道，并彻底剥离 EXIF 与 PNG 文本块（如 SD `parameters`），绝不修改原图。
"""

from __future__ import annotations

import argparse
import io
import random
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from PIL import Image

from app.tools.images import load_oriented_rgb, sha256_file

PerturbGroup = Literal["jpeg_q70", "resize_q75", "crop80"]

PERTURB_GROUPS: Final[tuple[PerturbGroup, ...]] = ("jpeg_q70", "resize_q75", "crop80")
GROUP_EXTENSIONS: Final[dict[PerturbGroup, str]] = {
    "jpeg_q70": ".jpg",
    "resize_q75": ".jpg",
    "crop80": ".png",
}
SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png", ".webp"})

DEFAULT_RAW_DIR: Final[Path] = Path("data/eval/raw")
DEFAULT_OUT_DIR: Final[Path] = Path("data/eval/perturbed")
DEFAULT_SEED: Final[int] = 42

# 显式固定编码器底层参数，杜绝跨次运行或不同原图模式下的隐式默认值差异
_JPEG_SUBSAMPLING_420: Final[int] = 2
_PNG_COMPRESS_LEVEL: Final[int] = 6


@dataclass(frozen=True)
class PerturbReport:
    """单次扰动生成运行统计与全部输出文件的 SHA-256 哈希快照。"""

    raw_dir: Path
    out_dir: Path
    seed: int
    raw_count: int
    generated_count: int
    per_group_counts: dict[str, int]
    output_hashes: dict[str, str]


def _normalize_exclude_patterns(exclude: Sequence[str]) -> tuple[str, ...]:
    """规范化 `--exclude` 过滤项（支持逗号分隔与反斜杠路径分隔符）。"""
    patterns: list[str] = []
    for raw_item in exclude:
        for token in raw_item.split(","):
            cleaned = token.strip().replace("\\", "/").strip("/")
            if cleaned and cleaned not in patterns:
                patterns.append(cleaned)
    return tuple(patterns)


def _normalize_groups(groups: Sequence[str]) -> tuple[PerturbGroup, ...]:
    """校验并规范化目标扰动组列表（去重且保留请求顺序）。"""
    allowed: set[str] = set(PERTURB_GROUPS)
    normalized: list[PerturbGroup] = []
    for raw_item in groups:
        for token in raw_item.split(","):
            name = token.strip()
            if not name:
                continue
            if name not in allowed:
                allowed_str = ", ".join(PERTURB_GROUPS)
                raise ValueError(f"未知的扰动组 '{name}'（仅支持 {allowed_str}）")
            typed_group = name  # type: ignore[assignment]
            if typed_group not in normalized:
                normalized.append(typed_group)
    if not normalized:
        raise ValueError("至少需要指定一个扰动组")
    return tuple(normalized)


def _is_excluded(rel_path: Path, exclude_patterns: Sequence[str]) -> bool:
    """判断相对 `raw_dir` 的路径是否属于隐藏路径或命中排除规则。"""
    if any(part.startswith(".") for part in rel_path.parts):
        return True
    if not exclude_patterns:
        return False

    rel_posix = rel_path.as_posix()
    dir_parts = rel_path.parent.parts
    for pattern in exclude_patterns:
        if "/" in pattern:
            if rel_posix == pattern or rel_posix.startswith(f"{pattern}/"):
                return True
        elif pattern in dir_parts or rel_path.name == pattern:
            return True
    return False


def discover_raw_images(
    raw_dir: str | Path,
    *,
    exclude: Sequence[str] = (),
) -> list[Path]:
    """递归扫描 `raw_dir` 下所有受支持的原图，按 POSIX 相对路径排序并校验同目录 stem 冲突。"""
    raw_path = Path(raw_dir)
    if not raw_path.exists() or not raw_path.is_dir():
        raise FileNotFoundError(f"原图目录不存在或不是有效目录: {raw_path}")

    exclude_patterns = _normalize_exclude_patterns(exclude)
    candidates: list[tuple[str, Path]] = []

    for file_path in raw_path.rglob("*"):
        if not file_path.is_file():
            continue
        rel_path = file_path.relative_to(raw_path)
        if _is_excluded(rel_path, exclude_patterns):
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        candidates.append((rel_path.as_posix(), file_path))

    # 严格按 POSIX 相对路径字典序排列，彻底消除文件系统遍历顺序不确定性
    candidates.sort(key=lambda item: item[0])

    # 检查同目录下是否存在同 stem 不同后缀（或仅大小写不同）的原图，防止输出覆盖及 D03 base_id 冲突
    seen_stems: dict[tuple[str, str], str] = {}
    ordered_paths: list[Path] = []
    for rel_posix, file_path in candidates:
        rel_obj = Path(rel_posix)
        parent_key = rel_obj.parent.as_posix().lower()
        stem_key = rel_obj.stem.lower()
        conflict_key = (parent_key, stem_key)
        if conflict_key in seen_stems:
            first_rel = seen_stems[conflict_key]
            raise ValueError(
                f"检测到同目录同名原图冲突: '{first_rel}' 与 '{rel_posix}' "
                "将映射到相同的扰动输出文件名与 base_id，请先重命名其中之一"
            )
        seen_stems[conflict_key] = rel_posix
        ordered_paths.append(file_path)

    return ordered_paths


def encode_jpeg_q70(rgb_img: Image.Image) -> bytes:
    """编码 `jpeg_q70` 扰动：保持原尺寸，RGB JPEG quality=70。"""
    buf = io.BytesIO()
    rgb_img.save(
        buf,
        format="JPEG",
        quality=70,
        subsampling=_JPEG_SUBSAMPLING_420,
        optimize=True,
    )
    return buf.getvalue()


def encode_resize_q75(rgb_img: Image.Image) -> bytes:
    """编码 `resize_q75` 扰动：宽高纯整数缩至 50%（LANCZOS），RGB JPEG quality=75。"""
    width, height = rgb_img.size
    new_size = (max(1, width // 2), max(1, height // 2))
    if new_size == (width, height):
        resized = rgb_img
        should_close = False
    else:
        resized = rgb_img.resize(new_size, resample=Image.Resampling.LANCZOS)
        should_close = True

    try:
        buf = io.BytesIO()
        resized.save(
            buf,
            format="JPEG",
            quality=75,
            subsampling=_JPEG_SUBSAMPLING_420,
            optimize=True,
        )
        return buf.getvalue()
    finally:
        if should_close:
            resized.close()


def encode_crop80(rgb_img: Image.Image) -> bytes:
    """编码 `crop80` 扰动：中心裁剪 80% 区域，保存为无损 PNG（不叠加 JPEG 压缩伪影）。"""
    width, height = rgb_img.size
    crop_w = max(1, (width * 8 + 5) // 10)
    crop_h = max(1, (height * 8 + 5) // 10)
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2
    box = (left, top, left + crop_w, top + crop_h)

    with rgb_img.crop(box) as cropped:
        buf = io.BytesIO()
        cropped.save(
            buf,
            format="PNG",
            compress_level=_PNG_COMPRESS_LEVEL,
            optimize=False,
        )
        return buf.getvalue()


def _encode_group(rgb_img: Image.Image, group: PerturbGroup) -> bytes:
    """按扰动组名称分发至对应的确定性编码算子。"""
    if group == "jpeg_q70":
        return encode_jpeg_q70(rgb_img)
    if group == "resize_q75":
        return encode_resize_q75(rgb_img)
    if group == "crop80":
        return encode_crop80(rgb_img)
    raise ValueError(f"不支持的扰动组: {group}")


def generate_perturbations(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    groups: Sequence[str] = PERTURB_GROUPS,
    exclude: Sequence[str] = (),
    seed: int = DEFAULT_SEED,
    clean: bool = True,
) -> PerturbReport:
    """扫描 `raw_dir` 并确定性生成指定扰动组至 `out_dir`，返回生成统计与输出文件 SHA-256。"""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    target_groups = _normalize_groups(groups)

    # 固定局部随机种子（遵循 SPEC §8.1 固定随机种子约定，不污染全局随机状态）
    _rng = random.Random(seed)
    _ = _rng

    raw_images = discover_raw_images(raw_path, exclude=exclude)

    out_path.mkdir(parents=True, exist_ok=True)
    for group in target_groups:
        group_dir = out_path / group
        if clean and group_dir.exists():
            shutil.rmtree(group_dir)
        group_dir.mkdir(parents=True, exist_ok=True)

    per_group_counts: dict[str, int] = {group: 0 for group in target_groups}
    unsorted_hashes: dict[str, str] = {}

    for src_path in raw_images:
        rel_path = src_path.relative_to(raw_path)
        with load_oriented_rgb(src_path) as rgb_img:
            for group in target_groups:
                ext = GROUP_EXTENSIONS[group]
                dst_rel = Path(group) / rel_path.parent / f"{rel_path.stem}{ext}"
                dst_path = out_path / dst_rel
                dst_path.parent.mkdir(parents=True, exist_ok=True)

                payload = _encode_group(rgb_img, group)
                dst_path.write_bytes(payload)

                # 从真实落盘文件读回计算 SHA-256，确保验证的是磁盘产物字节
                unsorted_hashes[dst_rel.as_posix()] = sha256_file(dst_path)
                per_group_counts[group] += 1

    output_hashes = dict(sorted(unsorted_hashes.items(), key=lambda item: item[0]))
    return PerturbReport(
        raw_dir=raw_path,
        out_dir=out_path,
        seed=seed,
        raw_count=len(raw_images),
        generated_count=len(output_hashes),
        per_group_counts=per_group_counts,
        output_hashes=output_hashes,
    )


def verify_determinism(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    groups: Sequence[str] = PERTURB_GROUPS,
    exclude: Sequence[str] = (),
    seed: int = DEFAULT_SEED,
    clean: bool = True,
) -> PerturbReport:
    """连续完整运行两遍扰动生成，断言输出文件集合及每个文件的 SHA-256 哈希 100% 一致。"""
    first = generate_perturbations(
        raw_dir=raw_dir,
        out_dir=out_dir,
        groups=groups,
        exclude=exclude,
        seed=seed,
        clean=clean,
    )
    second = generate_perturbations(
        raw_dir=raw_dir,
        out_dir=out_dir,
        groups=groups,
        exclude=exclude,
        seed=seed,
        clean=clean,
    )

    if first.output_hashes != second.output_hashes:
        all_keys = sorted(set(first.output_hashes) | set(second.output_hashes))
        mismatches: list[str] = []
        for key in all_keys:
            h1 = first.output_hashes.get(key, "<MISSING>")
            h2 = second.output_hashes.get(key, "<MISSING>")
            if h1 != h2:
                mismatches.append(f"{key}: run1={h1} != run2={h2}")
        preview = "; ".join(mismatches[:5])
        raise RuntimeError(
            f"扰动生成确定性校验失败（共 {len(mismatches)} 个文件哈希不一致）: {preview}"
        )

    return second


def _build_arg_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m eval.make_perturb",
        description="读取 data/eval/raw/ 并确定性生成 jpeg_q70、resize_q75、crop80 三组扰动图像。",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"原始图像输入根目录（默认: {DEFAULT_RAW_DIR.as_posix()}）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"扰动图像输出根目录（默认: {DEFAULT_OUT_DIR.as_posix()}）",
    )
    parser.add_argument(
        "--groups",
        type=str,
        default=",".join(PERTURB_GROUPS),
        help="逗号分隔的目标扰动组列表（默认: jpeg_q70,resize_q75,crop80）",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="需排除的子目录或相对路径前缀（可重复传入或逗号分隔，如 --exclude smoke）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"固定随机种子（默认: {DEFAULT_SEED}）",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="生成前不清空目标扰动组子目录中的历史产物",
    )
    parser.add_argument(
        "--verify-determinism",
        action="store_true",
        help="连续完整运行两次并逐文件校验输出 SHA-256 哈希完全一致",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主入口。"""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    clean = not args.no_clean
    groups = [args.groups]

    try:
        if args.verify_determinism:
            report = verify_determinism(
                raw_dir=args.raw_dir,
                out_dir=args.out_dir,
                groups=groups,
                exclude=args.exclude,
                seed=args.seed,
                clean=clean,
            )
        else:
            report = generate_perturbations(
                raw_dir=args.raw_dir,
                out_dir=args.out_dir,
                groups=groups,
                exclude=args.exclude,
                seed=args.seed,
                clean=clean,
            )
    except Exception as exc:
        print(f"[make_perturb] ERROR: {exc}", file=sys.stderr)
        return 1

    group_summary = ", ".join(f"{k}={v}" for k, v in report.per_group_counts.items())
    verify_tag = " [determinism=VERIFIED_2X]" if args.verify_determinism else ""
    print(
        f"[make_perturb] OK raw={report.raw_count} generated={report.generated_count} "
        f"({group_summary}) seed={report.seed} out={report.out_dir.as_posix()}{verify_tag}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
