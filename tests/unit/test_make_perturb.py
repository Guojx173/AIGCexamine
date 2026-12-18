"""D02 离线评测扰动生成脚本 `eval/make_perturb.py` 单元测试。

覆盖：
1. 三组扰动（`jpeg_q70`、`resize_q75`、`crop80`）的输出格式、精确尺寸及无损裁剪像素一致性；
2. `1x1` 极小尺寸与奇数宽高边界保护；
3. EXIF 旋转校正、RGBA/灰度转 RGB、元数据（相机 EXIF 与 SD `parameters`）剥离及原图只读保护；
4. 重复运行输出文件 SHA-256 哈希 100% 一致性（D02 核心验收标准）；
5. 非图像文件跳过、`--exclude` 子目录过滤、孤儿产物自动清理与同目录同 stem 冲突报错；
6. CLI 入口与 `--verify-determinism` 双跑自检退出码验证。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.tools.images import load_oriented_rgb, sha256_file
from app.tools.metadata import extract as extract_metadata
from eval.make_perturb import (
    PERTURB_GROUPS,
    discover_raw_images,
    generate_perturbations,
    main,
    verify_determinism,
)
from tests.conftest import (
    create_camera_exif_jpeg,
    create_grayscale_png,
    create_rgb_jpeg,
    create_rgba_png,
    create_sd_parameters_png,
    create_tiny_1x1_png,
)


def _create_rotated_exif_jpeg(path: Path, raw_size: tuple[int, int] = (200, 100)) -> Path:
    """构造带 EXIF Orientation=6（顺时针旋转 90°，视觉宽高变为 100x200）的测试 JPEG。"""
    img = Image.new("RGB", raw_size, (30, 60, 90))
    # 左半部分涂成亮橙色，便于验证旋转方向生效
    img.paste(Image.new("RGB", (raw_size[0] // 2, raw_size[1]), (240, 120, 20)), (0, 0))
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation = Rotate 90 CW
    exif[0x010F] = "Sony"
    exif[0x0110] = "ILCE-7M4"
    img.save(path, format="JPEG", quality=95, exif=exif.tobytes())
    return path


def test_three_perturbation_specs_and_lossless_crop80(tmp_path: Path) -> None:
    """验证三组扰动的格式、尺寸公式以及 `crop80` 无损 PNG 与原图中心像素逐点完全一致。"""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "perturbed"
    (raw_dir / "real").mkdir(parents=True)

    # 使用奇数×偶数尺寸（305x210）同时检验整数缩放与中心裁剪算术
    src_png = raw_dir / "real" / "odd_pattern.png"
    rng = np.random.default_rng(12345)
    arr = rng.integers(0, 256, size=(210, 305, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(src_png, format="PNG")

    report = generate_perturbations(raw_dir, out_dir)
    assert report.raw_count == 1
    assert report.generated_count == 3
    assert report.per_group_counts == {"jpeg_q70": 1, "resize_q75": 1, "crop80": 1}

    p_q70 = out_dir / "jpeg_q70" / "real" / "odd_pattern.jpg"
    p_resize = out_dir / "resize_q75" / "real" / "odd_pattern.jpg"
    p_crop = out_dir / "crop80" / "real" / "odd_pattern.png"

    assert p_q70.is_file()
    assert p_resize.is_file()
    assert p_crop.is_file()

    # 1) jpeg_q70: JPEG, 尺寸保持 305x210
    with Image.open(p_q70) as img_q70:
        assert img_q70.format == "JPEG"
        assert img_q70.mode == "RGB"
        assert img_q70.size == (305, 210)

    # 2) resize_q75: JPEG, 宽高各缩 50% -> (305 // 2, 210 // 2) == (152, 105)
    with Image.open(p_resize) as img_resize:
        assert img_resize.format == "JPEG"
        assert img_resize.mode == "RGB"
        assert img_resize.size == (152, 105)

    # 3) crop80: 无损 PNG, 中心 80% -> (244, 168), 像素与原图中心完全一致（零压缩损失）
    expected_w = (305 * 8 + 5) // 10  # 244
    expected_h = (210 * 8 + 5) // 10  # 168
    left = (305 - expected_w) // 2  # 30
    top = (210 - expected_h) // 2  # 21
    expected_crop_arr = arr[top : top + expected_h, left : left + expected_w, :]

    with Image.open(p_crop) as img_crop:
        assert img_crop.format == "PNG"
        assert img_crop.mode == "RGB"
        assert img_crop.size == (expected_w, expected_h)
        actual_crop_arr = np.asarray(img_crop)
        assert np.array_equal(actual_crop_arr, expected_crop_arr)


def test_tiny_1x1_boundary_does_not_collapse(tmp_path: Path) -> None:
    """`1x1` 极小图像在缩放 50% 与裁剪 80% 时均应安全保持 `1x1` 且不报错。"""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "perturbed"
    raw_dir.mkdir(parents=True)
    create_tiny_1x1_png(raw_dir / "tiny.png")

    report = generate_perturbations(raw_dir, out_dir)
    assert report.generated_count == 3

    for rel_posix in report.output_hashes:
        with Image.open(out_dir / rel_posix) as out_img:
            assert out_img.size == (1, 1)
            assert out_img.mode == "RGB"


def test_metadata_stripped_orientation_applied_and_raw_untouched(tmp_path: Path) -> None:
    """验证透明/灰度模式兼容、EXIF 旋转生效、生成器硬证据与相机 EXIF 被彻底剥离，且原图哈希不变。"""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "perturbed"
    (raw_dir / "fake").mkdir(parents=True)
    (raw_dir / "real").mkdir(parents=True)

    sd_png = create_sd_parameters_png(raw_dir / "fake" / "sd_gen.png", size=(160, 120))
    rgba_png = create_rgba_png(raw_dir / "fake" / "alpha.png", size=(160, 120))
    gray_png = create_grayscale_png(raw_dir / "real" / "gray.png", size=(120, 96))
    cam_jpg = create_camera_exif_jpeg(raw_dir / "real" / "canon.jpg", size=(240, 180))
    rot_jpg = _create_rotated_exif_jpeg(raw_dir / "real" / "rotated_90cw.jpg", raw_size=(200, 100))

    raw_files = [sd_png, rgba_png, gray_png, cam_jpg, rot_jpg]
    before_hashes = {p: sha256_file(p) for p in raw_files}

    # 确认原图确实带有生成器硬证据和相机 EXIF
    assert extract_metadata(sd_png).generator_trace == "png_chunk:parameters"
    assert extract_metadata(cam_jpg).has_exif is True

    report = generate_perturbations(raw_dir, out_dir)
    assert report.raw_count == 5
    assert report.generated_count == 15

    # 原图字节必须零改动
    for p, digest in before_hashes.items():
        assert sha256_file(p) == digest

    # 所有扰动产物均不得残留 EXIF 或 PNG 生成器硬证据（防止评测被 metadata 短路）
    for rel_posix in report.output_hashes:
        meta = extract_metadata(out_dir / rel_posix)
        assert meta.generator_trace is None, f"{rel_posix} 不应残留生成器元数据痕迹"
        assert meta.has_exif is False, f"{rel_posix} 不应残留相机 EXIF"

    # EXIF Orientation=6 的 200x100 原图转正后视觉宽高应为 100x200
    with load_oriented_rgb(rot_jpg) as expected_oriented:
        assert expected_oriented.size == (100, 200)
    with Image.open(out_dir / "jpeg_q70" / "real" / "rotated_90cw.jpg") as out_q70:
        assert out_q70.size == (100, 200)
    with Image.open(out_dir / "resize_q75" / "real" / "rotated_90cw.jpg") as out_res:
        assert out_res.size == (50, 100)
    with Image.open(out_dir / "crop80" / "real" / "rotated_90cw.png") as out_crop:
        assert out_crop.size == (80, 160)


def test_repeated_runs_produce_identical_file_hashes(tmp_path: Path) -> None:
    """D02 核心验收：重复完整运行时，所有输出文件的 SHA-256 哈希必须 100% 完全一致。"""
    raw_dir = tmp_path / "raw"
    out_dir_a = tmp_path / "perturbed_same"
    out_dir_b = tmp_path / "perturbed_other"
    (raw_dir / "smoke" / "real").mkdir(parents=True)
    (raw_dir / "smoke" / "ai").mkdir(parents=True)

    create_rgb_jpeg(raw_dir / "smoke" / "real" / "r1.jpg", size=(333, 222))
    create_camera_exif_jpeg(raw_dir / "smoke" / "real" / "r2.jpeg", size=(256, 192))
    create_rgba_png(raw_dir / "smoke" / "ai" / "a1.png", size=(180, 140))
    create_sd_parameters_png(raw_dir / "smoke" / "ai" / "a2.png", size=(200, 200))
    # 额外覆盖 WEBP 输入格式
    webp_path = raw_dir / "smoke" / "ai" / "a3.webp"
    Image.new("RGB", (150, 110), (90, 160, 210)).save(webp_path, format="WEBP", quality=90)

    first = generate_perturbations(raw_dir, out_dir_a, seed=42)
    # 故意修改其中一个输出文件后再重跑，确认第二次是真实重算覆写而非跳过已存在文件
    tampered_rel = next(iter(first.output_hashes))
    (out_dir_a / tampered_rel).write_bytes(b"corrupted-bytes")

    second = generate_perturbations(raw_dir, out_dir_a, seed=42)
    third_other_dir = generate_perturbations(raw_dir, out_dir_b, seed=42)

    assert len(first.output_hashes) == 5 * len(PERTURB_GROUPS)
    assert first.output_hashes == second.output_hashes
    assert first.output_hashes == third_other_dir.output_hashes

    # 逐文件重新读盘校验真实 SHA-256
    for rel_posix, expected_sha in second.output_hashes.items():
        assert sha256_file(out_dir_a / rel_posix) == expected_sha


def test_non_images_exclude_orphan_cleanup_and_stem_conflict(tmp_path: Path) -> None:
    """验证忽略 `.csv`/隐藏文件、`--exclude` 过滤、孤儿文件清理以及同目录同 stem 冲突保护。"""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "perturbed"
    (raw_dir / "real").mkdir(parents=True)
    (raw_dir / "smoke" / "ai").mkdir(parents=True)
    (raw_dir / ".hidden_dir").mkdir(parents=True)

    img_keep = create_rgb_jpeg(raw_dir / "real" / "keep.jpg")
    img_temp = create_rgb_jpeg(raw_dir / "real" / "temp_to_remove.jpg")
    create_rgba_png(raw_dir / "smoke" / "ai" / "smoke_sample.png")
    create_rgb_jpeg(raw_dir / ".hidden_dir" / "secret.jpg")
    create_rgb_jpeg(raw_dir / "real" / ".dotfile.jpg")
    (raw_dir / "smoke" / "manifest.csv").write_text("id,path\n", encoding="utf-8")
    (raw_dir / "README.txt").write_text("notes\n", encoding="utf-8")

    # 1) 默认包含 smoke，但忽略 .csv / .txt / 隐藏文件与隐藏目录
    discovered_all = discover_raw_images(raw_dir)
    assert [p.name for p in discovered_all] == [
        "keep.jpg",
        "temp_to_remove.jpg",
        "smoke_sample.png",
    ]

    # 2) --exclude smoke 排除整个 smoke 子目录
    report_no_smoke = generate_perturbations(raw_dir, out_dir, exclude=["smoke"])
    assert report_no_smoke.raw_count == 2
    assert all("smoke" not in rel for rel in report_no_smoke.output_hashes)
    assert (out_dir / "jpeg_q70" / "real" / "temp_to_remove.jpg").exists()

    # 3) 删除一张原图后重跑（默认 clean=True），旧孤儿扰动文件应被自动清理
    img_temp.unlink()
    assert img_keep.exists()
    report_after_delete = generate_perturbations(raw_dir, out_dir, exclude=["smoke"])
    assert report_after_delete.raw_count == 1
    assert not (out_dir / "jpeg_q70" / "real" / "temp_to_remove.jpg").exists()
    assert not (out_dir / "crop80" / "real" / "temp_to_remove.png").exists()

    # 4) 同目录下同时存在 keep.jpg 与 keep.png 时必须报错，拒绝静默覆盖
    create_rgba_png(raw_dir / "real" / "keep.png")
    with pytest.raises(ValueError, match="同目录同名原图冲突"):
        discover_raw_images(raw_dir, exclude=["smoke"])


def test_cli_main_and_verify_determinism(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证 CLI 参数解析、`--verify-determinism` 成功路径及无效目录错误码。"""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "perturbed"
    (raw_dir / "real").mkdir(parents=True)
    create_rgb_jpeg(raw_dir / "real" / "cli_sample.jpg")

    report = verify_determinism(raw_dir, out_dir)
    assert report.generated_count == 3

    exit_code = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--verify-determinism",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "determinism=VERIFIED_2X" in captured.out

    # 不存在的输入目录应返回非零退出码 1
    bad_code = main(["--raw-dir", str(tmp_path / "non_existent"), "--out-dir", str(out_dir)])
    assert bad_code == 1
