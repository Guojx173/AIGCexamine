"""`eval.make_manifest`（D03）离线单元测试。"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pytest
from PIL import Image

from eval.make_manifest import (
    MANIFEST_COLUMNS,
    _validate_manifest_rows,
    build_manifest,
)
from eval.make_perturb import generate_perturbations


def _create_sample_dataset(tmp_path: Path, n_per_class: int = 10) -> tuple[Path, Path]:
    """在 `tmp_path` 下构造离线测试原图、子清单及对应 D02 扰动图。"""
    raw_dir = tmp_path / "raw"
    pert_dir = tmp_path / "perturbed"
    smoke_real = raw_dir / "smoke" / "real"
    smoke_ai = raw_dir / "smoke" / "ai"
    smoke_real.mkdir(parents=True, exist_ok=True)
    smoke_ai.mkdir(parents=True, exist_ok=True)

    sub_rows: list[dict[str, str]] = []
    for i in range(1, n_per_class + 1):
        real_name = f"real_{i:02d}.jpg"
        real_path = smoke_real / real_name
        Image.new("RGB", (64, 64), color=(i * 10 % 255, 80, 120)).save(real_path, format="JPEG")
        sub_rows.append(
            {
                "relative_path": f"real/{real_name}",
                "label": "real",
                "source": f"https://example.com/real/{i}",
                "generator_or_camera": "Canon EOS R5",
            }
        )

        ai_name = f"ai_{i:02d}.png"
        ai_path = smoke_ai / ai_name
        Image.new("RGB", (64, 64), color=(120, i * 15 % 255, 40)).save(ai_path, format="PNG")
        sub_rows.append(
            {
                "relative_path": f"ai/{ai_name}",
                "label": "ai",
                "source": f"https://example.com/ai/{i}",
                "generator_or_camera": "Midjourney" if i % 2 == 0 else "SDXL",
            }
        )

    sub_manifest = raw_dir / "smoke" / "manifest.csv"
    with sub_manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["relative_path", "label", "source", "generator_or_camera"],
        )
        writer.writeheader()
        writer.writerows(sub_rows)

    generate_perturbations(raw_dir=raw_dir, out_dir=pert_dir, seed=42)
    return raw_dir, pert_dir


def test_build_manifest_schema_and_split_invariants(tmp_path: Path) -> None:
    """验证列名、标签规范化、3:7 分层划分及同 `base_id` 不跨 split 不变量。"""
    raw_dir, pert_dir = _create_sample_dataset(tmp_path, n_per_class=10)
    out_csv = tmp_path / "manifest.csv"

    rows = build_manifest(raw_dir=raw_dir, perturbed_dir=pert_dir, out_path=out_csv, seed=42)
    assert out_csv.is_file()
    assert len(rows) == 20 * 4

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == MANIFEST_COLUMNS
        disk_rows = list(reader)

    assert len(disk_rows) == len(rows)

    splits_by_base: dict[str, set[str]] = defaultdict(set)
    groups_by_base: dict[str, set[str]] = defaultdict(set)
    for row in disk_rows:
        assert row["label"] in {"real", "fake"}
        assert row["split"] in {"dev", "test"}
        assert row["source"] != "unknown"
        assert row["origin_note"].startswith("https://example.com/")
        splits_by_base[row["base_id"]].add(row["split"])
        groups_by_base[row["base_id"]].add(row["group"])

    assert len(splits_by_base) == 20
    assert all(len(splits) == 1 for splits in splits_by_base.values())
    assert all(
        groups == {"clean", "jpeg_q70", "resize_q75", "crop80"}
        for groups in groups_by_base.values()
    )

    clean_rows = [r for r in disk_rows if r["group"] == "clean"]
    dev_real = sum(1 for r in clean_rows if r["label"] == "real" and r["split"] == "dev")
    dev_fake = sum(1 for r in clean_rows if r["label"] == "fake" and r["split"] == "dev")
    assert dev_real == 3
    assert dev_fake == 3


def test_build_manifest_determinism(tmp_path: Path) -> None:
    """相同输入与固定随机种子下，重复生成字节级完全一致。"""
    raw_dir, pert_dir = _create_sample_dataset(tmp_path, n_per_class=5)
    out_a = tmp_path / "manifest_a.csv"
    out_b = tmp_path / "manifest_b.csv"

    build_manifest(raw_dir=raw_dir, perturbed_dir=pert_dir, out_path=out_a, seed=42)
    build_manifest(raw_dir=raw_dir, perturbed_dir=pert_dir, out_path=out_b, seed=42)

    assert out_a.read_bytes() == out_b.read_bytes()


def test_validate_manifest_rows_catches_leakage_and_empty_fields(tmp_path: Path) -> None:
    """显式校验能够拦截跨 split 泄漏、重复 id、必填列空值与缺失文件。"""
    sample_img = tmp_path / "img.jpg"
    sample_img.write_bytes(b"placeholder")

    base_row = {
        "id": "b1__clean",
        "path": sample_img.as_posix(),
        "label": "real",
        "source": "Canon",
        "group": "clean",
        "base_id": "b1",
        "split": "dev",
        "origin_note": "note",
    }

    # 1) 跨 split 泄漏
    leaked_row = {**base_row, "id": "b1__crop80", "group": "crop80", "split": "test"}
    with pytest.raises(AssertionError, match="数据泄漏"):
        _validate_manifest_rows([base_row, leaked_row])

    # 2) 重复 id
    with pytest.raises(AssertionError, match="重复样本 id"):
        _validate_manifest_rows([base_row, dict(base_row)])

    # 3) 必填列空值
    empty_col_row = {**base_row, "source": "   "}
    with pytest.raises(AssertionError, match="必填列"):
        _validate_manifest_rows([empty_col_row])

    # 4) 文件不存在
    missing_file_row = {**base_row, "path": (tmp_path / "missing.jpg").as_posix()}
    with pytest.raises(AssertionError, match="不存在"):
        _validate_manifest_rows([missing_file_row])


def test_build_manifest_missing_perturbed_raises(tmp_path: Path) -> None:
    """缺少扰动产物时默认抛出 FileNotFoundError。"""
    raw_dir = tmp_path / "raw"
    (raw_dir / "real").mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(raw_dir / "real" / "r1.jpg", format="JPEG")

    with pytest.raises(FileNotFoundError, match="缺少扰动图"):
        build_manifest(
            raw_dir=raw_dir,
            perturbed_dir=tmp_path / "perturbed",
            out_path=tmp_path / "manifest.csv",
        )
