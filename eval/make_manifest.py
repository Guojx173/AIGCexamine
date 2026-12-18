"""离线评测数据集 manifest 生成脚本（D03，对齐 SPEC.md §8.1 与 PROGRESS.md）。

扫描 `data/eval/raw/` 与 `data/eval/perturbed/`，结合子目录元信息清单（`manifest.csv`）
生成 `data/eval/manifest.csv`，并按 `base_id` 以固定随机种子做 3:7（`dev:test`）分层划分，
严格保证同一 `base_id` 的所有扰动版本落入同一 `split`（防止数据泄漏）。
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final

DEFAULT_RAW_DIR: Final[Path] = Path("data/eval/raw")
DEFAULT_PERTURBED_DIR: Final[Path] = Path("data/eval/perturbed")
DEFAULT_OUT_PATH: Final[Path] = Path("data/eval/manifest.csv")
DEFAULT_DEV_RATIO: Final[float] = 0.3
DEFAULT_SEED: Final[int] = 42

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
PERTURB_GROUPS: Final[tuple[str, ...]] = ("jpeg_q70", "resize_q75", "crop80")
GROUP_EXTENSIONS: Final[dict[str, str]] = {
    "jpeg_q70": ".jpg",
    "resize_q75": ".jpg",
    "crop80": ".png",
}

MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "path",
    "label",
    "source",
    "group",
    "base_id",
    "split",
    "origin_note",
)
REQUIRED_NON_EMPTY_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "path",
    "label",
    "source",
    "group",
    "base_id",
    "split",
)


@dataclass(frozen=True)
class RawMeta:
    """原图元数据。"""

    label: str
    source: str
    origin_note: str


def _normalize_label(raw_label: str) -> str:
    """将子清单中的标签统一规范为 SPEC §8.1 约定的 `real` / `fake`。"""
    cleaned = raw_label.strip().lower()
    if cleaned in {"real", "human"}:
        return "real"
    if cleaned in {"fake", "ai", "artificial", "generated"}:
        return "fake"
    raise ValueError(f"无法识别的样本标签: {raw_label!r}")


def _load_sub_manifests(raw_dir: Path) -> dict[str, RawMeta]:
    """读取 `raw_dir` 下所有子集 `manifest.csv`，按 POSIX 相对路径索引元数据。"""
    meta_by_rel: dict[str, RawMeta] = {}
    for csv_path in sorted(raw_dir.rglob("manifest.csv")):
        subset_dir = csv_path.parent
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel_in_subset = (row.get("relative_path") or "").strip().replace("\\", "/")
                if not rel_in_subset:
                    continue
                full_rel = (subset_dir / rel_in_subset).relative_to(raw_dir).as_posix()
                label = _normalize_label(row.get("label") or "")
                source = (row.get("generator_or_camera") or row.get("source") or "unknown").strip()
                origin_note = (row.get("source") or row.get("origin_note") or "").strip()
                meta_by_rel[full_rel] = RawMeta(
                    label=label,
                    source=source,
                    origin_note=origin_note,
                )
    return meta_by_rel


def _infer_meta_from_path(rel_path: Path) -> RawMeta:
    """当子目录缺少 `manifest.csv` 条目时，基于路径约定兜底推断元数据。"""
    parts_lower = [p.lower() for p in rel_path.parts]
    if "real" in parts_lower:
        label = "real"
    elif "fake" in parts_lower or "ai" in parts_lower:
        label = "fake"
    else:
        raise ValueError(f"无法从路径推断样本标签（缺少 real/fake/ai 目录段）: {rel_path}")
    return RawMeta(label=label, source="unknown", origin_note="")


def _make_base_id(rel_path: Path) -> str:
    """将原图相对路径（去除后缀）转为稳定的唯一 `base_id`。"""
    return "__".join(rel_path.with_suffix("").parts)


def _discover_raw_files(raw_dir: Path) -> list[Path]:
    """按 POSIX 相对路径字典序扫描 `raw_dir` 下的全部原图。"""
    files: list[tuple[str, Path]] = []
    for p in raw_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(raw_dir)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        files.append((rel.as_posix(), p))
    files.sort(key=lambda item: item[0])
    return [item[1] for item in files]


def _assign_splits(
    base_records: list[tuple[str, str]],
    *,
    dev_ratio: float,
    seed: int,
) -> dict[str, str]:
    """按 `label` 分层、按 `base_id` 粒度以固定种子划分 `dev` / `test`。"""
    if not (0.0 < dev_ratio < 1.0):
        raise ValueError(f"dev_ratio 必须在 (0, 1) 之间，收到: {dev_ratio}")

    rng = random.Random(seed)
    by_label: dict[str, list[str]] = defaultdict(list)
    for base_id, label in base_records:
        by_label[label].append(base_id)

    split_map: dict[str, str] = {}
    for label in sorted(by_label.keys()):
        ids = sorted(by_label[label])
        rng.shuffle(ids)
        n_dev = round(len(ids) * dev_ratio)
        n_dev = max(1, min(len(ids) - 1, n_dev)) if len(ids) >= 2 else len(ids)
        for idx, base_id in enumerate(ids):
            split_map[base_id] = "dev" if idx < n_dev else "test"
    return split_map


def _validate_manifest_rows(rows: list[dict[str, str]]) -> None:
    """校验生成结果的必填列非空、唯一性、文件存在性及 `base_id` 同 split 不变量。"""
    if not rows:
        raise AssertionError("manifest 不能为空")

    seen_ids: set[str] = set()
    splits_by_base: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        for col in REQUIRED_NON_EMPTY_COLUMNS:
            if not (row.get(col) or "").strip():
                raise AssertionError(f"必填列 {col!r} 存在空值: {row}")

        row_id = row["id"]
        if row_id in seen_ids:
            raise AssertionError(f"检测到重复样本 id: {row_id}")
        seen_ids.add(row_id)

        path_obj = Path(row["path"])
        if not path_obj.is_file():
            raise AssertionError(f"manifest 指向的文件不存在: {path_obj}")

        splits_by_base[row["base_id"]].add(row["split"])

    for base_id, splits in splits_by_base.items():
        if len(splits) != 1:
            raise AssertionError(
                f"数据泄漏违规：base_id={base_id!r} 出现在多个 split 中: {sorted(splits)}"
            )


def build_manifest(
    raw_dir: Path = DEFAULT_RAW_DIR,
    perturbed_dir: Path = DEFAULT_PERTURBED_DIR,
    out_path: Path = DEFAULT_OUT_PATH,
    *,
    dev_ratio: float = DEFAULT_DEV_RATIO,
    seed: int = DEFAULT_SEED,
    require_perturbed: bool = True,
) -> list[dict[str, str]]:
    """扫描原图与扰动图目录，生成并校验 `data/eval/manifest.csv`。"""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"原图目录不存在: {raw_dir}")

    meta_by_rel = _load_sub_manifests(raw_dir)
    raw_files = _discover_raw_files(raw_dir)
    if not raw_files:
        raise ValueError(f"原图目录下未发现有效图片: {raw_dir}")

    base_entries: list[tuple[str, Path, RawMeta]] = []
    seen_base_ids: set[str] = set()
    for raw_file in raw_files:
        rel = raw_file.relative_to(raw_dir)
        base_id = _make_base_id(rel)
        if base_id in seen_base_ids:
            raise ValueError(f"检测到重复 base_id: {base_id!r} ({rel.as_posix()})")
        seen_base_ids.add(base_id)

        meta = meta_by_rel.get(rel.as_posix()) or _infer_meta_from_path(rel)
        base_entries.append((base_id, raw_file, meta))

    split_map = _assign_splits(
        [(base_id, meta.label) for base_id, _, meta in base_entries],
        dev_ratio=dev_ratio,
        seed=seed,
    )

    rows: list[dict[str, str]] = []
    for base_id, raw_file, meta in base_entries:
        rel = raw_file.relative_to(raw_dir)
        split = split_map[base_id]

        # 1) clean 原图记录
        rows.append(
            {
                "id": f"{base_id}__clean",
                "path": raw_file.as_posix(),
                "label": meta.label,
                "source": meta.source,
                "group": "clean",
                "base_id": base_id,
                "split": split,
                "origin_note": meta.origin_note,
            }
        )

        # 2) 各扰动组记录
        for group in PERTURB_GROUPS:
            ext = GROUP_EXTENSIONS[group]
            pert_path = perturbed_dir / group / rel.with_suffix(ext)
            if not pert_path.is_file():
                if require_perturbed:
                    raise FileNotFoundError(
                        f"缺少扰动图 ({group}): {pert_path}，请先运行 python -m eval.make_perturb"
                    )
                continue
            rows.append(
                {
                    "id": f"{base_id}__{group}",
                    "path": pert_path.as_posix(),
                    "label": meta.label,
                    "source": meta.source,
                    "group": group,
                    "base_id": base_id,
                    "split": split,
                    "origin_note": meta.origin_note,
                }
            )

    _validate_manifest_rows(rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成离线评测 manifest.csv（D03）")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--perturbed-dir", type=Path, default=DEFAULT_PERTURBED_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--dev-ratio", type=float, default=DEFAULT_DEV_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--allow-missing-perturbed",
        action="store_true",
        help="允许部分扰动图缺失（默认严格要求 D02 扰动产物齐备）",
    )
    args = parser.parse_args(argv)

    rows = build_manifest(
        raw_dir=args.raw_dir,
        perturbed_dir=args.perturbed_dir,
        out_path=args.out,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
        require_perturbed=not args.allow_missing_perturbed,
    )
    clean_rows = [r for r in rows if r["group"] == "clean"]
    n_real = sum(1 for r in clean_rows if r["label"] == "real")
    n_fake = sum(1 for r in clean_rows if r["label"] == "fake")
    n_dev = sum(1 for r in clean_rows if r["split"] == "dev")
    n_test = sum(1 for r in clean_rows if r["split"] == "test")
    print(
        f"Manifest written to {args.out.as_posix()}: "
        f"total_rows={len(rows)}, clean={len(clean_rows)} (real={n_real}, fake={n_fake}), "
        f"split_base=(dev={n_dev}, test={n_test})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
