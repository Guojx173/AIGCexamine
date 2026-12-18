"""ELA 与 FFT 证据图生成工具模块（叶子层，严禁反向依赖 Web/Graph/服务层框架）。

提供：
- `make_ela(path, out_dir)`：生成 Error Level Analysis 热力图 `ela.png`；
- `make_fft(path, out_dir)`：生成二维傅里叶对数幅度谱图 `fft.png`；

设计约束（对齐 SPEC §2.1 D3 / §6.4 与 ARCHITECTURE §6.2）：
- 仅用于可视化证据展示，不进入打分；
- 复用 `app.tools.images.open_safe` 安全解码原图（防像素炸弹、捕获损坏/不支持格式、
  绝不修改磁盘原图）；
- 大图先等比缩放至长边 <= 2048px 后再计算，兼容 1x1 极小图、灰度图与带 Alpha 通道的图像。
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from app.schemas import ArtifactRef
from app.tools.images import load_oriented_rgb

# 强制使用无头 Agg 后端，避免无 GUI 环境下初始化窗口报错
matplotlib.use("Agg")

DEFAULT_ARTIFACT_MAX_SIDE: int = 2048
DEFAULT_ELA_QUALITY: int = 90

# 固定展示文案（对齐 SPEC §6.4）
ELA_NOTE: str = "ELA 对重压缩图可靠性有限"
FFT_NOTE: str = "仅供参考，不参与打分"


def _render_heatmap_png(norm_2d: np.ndarray, out_file: Path, *, cmap_name: str) -> None:
    """将 [0, 1] 归一化二维数组着色并保存为 RGB PNG（无 pyplot 全局状态、兼容 1x1 图）。"""
    clipped = np.clip(norm_2d, 0.0, 1.0).astype(np.float32, copy=False)
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(clipped)
    rgb_u8 = np.clip(rgba[..., :3] * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(rgb_u8, mode="RGB").save(out_file, format="PNG")


def make_ela(
    path: str | Path,
    out_dir: str | Path,
    *,
    task_id: str | None = None,
    quality: int = DEFAULT_ELA_QUALITY,
    max_side: int = DEFAULT_ARTIFACT_MAX_SIDE,
) -> ArtifactRef:
    """生成 Error Level Analysis (ELA) 热力图 `ela.png` 并返回 `ArtifactRef`。"""
    if not (1 <= quality <= 100):
        raise ValueError(f"quality 必须在 [1, 100] 范围内，当前为 {quality}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    effective_task_id = task_id if task_id is not None else out_path.name
    target_file = out_path / "ela.png"

    with load_oriented_rgb(path, max_side=max_side) as rgb_img:
        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as recomp_img:
            recomp_rgb = recomp_img.convert("RGB")
            orig_arr = np.asarray(rgb_img, dtype=np.float32)
            recomp_arr = np.asarray(recomp_rgb, dtype=np.float32)

    # 取 RGB 三通道最大绝对误差并做安全归一化（防全零/常数图除零）
    diff_2d = np.max(np.abs(orig_arr - recomp_arr), axis=2)
    max_diff = float(diff_2d.max()) if diff_2d.size > 0 else 0.0
    if max_diff > 1e-6:
        norm_2d = diff_2d / max_diff
    else:
        norm_2d = np.zeros_like(diff_2d, dtype=np.float32)

    _render_heatmap_png(norm_2d, target_file, cmap_name="inferno")

    return ArtifactRef(
        kind="ela_heatmap",
        path=str(target_file),
        url=f"/artifacts/{effective_task_id}/ela.png",
        note=ELA_NOTE,
    )


def make_fft(
    path: str | Path,
    out_dir: str | Path,
    *,
    task_id: str | None = None,
    max_side: int = DEFAULT_ARTIFACT_MAX_SIDE,
) -> ArtifactRef:
    """生成二维傅里叶变换对数幅度谱图 `fft.png` 并返回 `ArtifactRef`。"""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    effective_task_id = task_id if task_id is not None else out_path.name
    target_file = out_path / "fft.png"

    with load_oriented_rgb(path, max_side=max_side) as rgb_img:
        gray_img = rgb_img.convert("L")
        gray_arr = np.asarray(gray_img, dtype=np.float32)

    f_transform = np.fft.fft2(gray_arr)
    f_shifted = np.fft.fftshift(f_transform)
    magnitude = np.log1p(np.abs(f_shifted))

    mag_min = float(magnitude.min()) if magnitude.size > 0 else 0.0
    mag_max = float(magnitude.max()) if magnitude.size > 0 else 0.0
    span = mag_max - mag_min
    if span > 1e-12:
        norm_2d = (magnitude - mag_min) / span
    else:
        norm_2d = np.zeros_like(magnitude, dtype=np.float32)

    _render_heatmap_png(norm_2d, target_file, cmap_name="magma")

    return ArtifactRef(
        kind="fft_spectrum",
        path=str(target_file),
        url=f"/artifacts/{effective_task_id}/fft.png",
        note=FFT_NOTE,
    )
