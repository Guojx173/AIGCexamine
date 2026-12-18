"""本地 AIGC 视觉分类器工具模块（叶子层，严禁反向依赖 Web/Graph/服务层框架）。

职责：
- `LocalClassifier`：加载 Hugging Face 图像分类检测器（默认对齐 T11 选型定案
  `Organika/sdxl-detector`，`LOCAL_FAKE_LABEL=artificial`），显式校验 `config.id2label`
  中的伪造类别下标；CUDA 可用时默认启用 FP16，不可用或指定 CPU 时平滑回退 CPU（FP32），
  运行期 CUDA 前向异常时自动回退 CPU（FP32）重试一次；
- 复用 `app.tools.images.open_safe` 安全解码原图（防像素炸弹、捕获损坏/不支持格式、
  不修改磁盘原图）；
- CLI 入口 `python -m app.tools.local_classifier <image_path> ...`：输出单图 `fake_prob`、`device`、
  `precision`，并统计预热后的 `p50`/`p95` 推理耗时与 CUDA 峰值显存。
"""

from __future__ import annotations

import argparse
import logging
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from app.config import Settings
from app.schemas import LocalModelResult, PrecisionType
from app.tools.images import ImageToolError, open_safe, to_rgb

logger = logging.getLogger(__name__)

# T11 选型定案默认参数（对齐 docs/model_selection.md §5）
DEFAULT_LOCAL_MODEL_ID: str = "Organika/sdxl-detector"
DEFAULT_LOCAL_FAKE_LABEL: str = "artificial"
DEFAULT_LOCAL_PRECISION: PrecisionType = "fp16"
DEFAULT_LOCAL_DEVICE: str = "cuda"

_ALLOWED_PRECISIONS: frozenset[str] = frozenset({"fp16", "fp32"})


class ClassifierError(RuntimeError):
    """本地视觉分类器异常基类。"""


class ClassifierConfigError(ClassifierError, ValueError):
    """本地分类器参数配置非法，或 LOCAL_FAKE_LABEL 与模型 config.id2label 不匹配。"""


class ClassifierNotLoadedError(ClassifierError):
    """未调用 load() 即尝试执行推理或预热。"""


class ClassifierLoadError(ClassifierError):
    """模型权重或图像预处理器加载失败（对应 SPEC 5.6 启动即失败）。"""


class ClassifierInferenceError(ClassifierError):
    """模型前向推理失败（含 CPU 回退重试后仍失败）。"""


def _normalize_id2label(raw_mapping: Any) -> dict[int, str]:
    """将模型 config.id2label 规范化为 `{int: str}` 字典。"""
    if not isinstance(raw_mapping, dict) or not raw_mapping:
        raise ClassifierConfigError(f"模型 config.id2label 缺失或为空: {raw_mapping!r}")
    normalized: dict[int, str] = {}
    try:
        for key, val in raw_mapping.items():
            normalized[int(key)] = str(val)
    except (TypeError, ValueError) as exc:
        raise ClassifierConfigError(
            f"模型 config.id2label 键无法解析为整数下标: {raw_mapping!r}"
        ) from exc
    return dict(sorted(normalized.items()))


def _resolve_fake_index(id2label: dict[int, str], fake_label: str) -> int:
    """从实读 `id2label` 中唯一定位伪造类别下标，严禁硬编码假设下标 1 为 fake。"""
    target = fake_label.strip()
    if not target:
        raise ClassifierConfigError("fake_label 不能为空字符串")

    # 优先精确匹配（去除首尾空白），其次大小写无关唯一匹配
    exact_matches = [idx for idx, label in id2label.items() if label.strip() == target]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        raise ClassifierConfigError(
            f"fake_label={fake_label!r} 在 id2label={id2label} 中命中多个下标: {exact_matches}"
        )

    lower_target = target.lower()
    ci_matches = [idx for idx, label in id2label.items() if label.strip().lower() == lower_target]
    if len(ci_matches) == 1:
        return ci_matches[0]
    if len(ci_matches) > 1:
        raise ClassifierConfigError(
            f"fake_label={fake_label!r}（忽略大小写）在 id2label={id2label} "
            f"中命中多个下标: {ci_matches}"
        )

    raise ClassifierConfigError(
        f"LOCAL_FAKE_LABEL={fake_label!r} 不存在于模型 config.id2label={id2label} 中"
    )


def _validate_requested_device(device: str) -> str:
    """校验并规范化请求的设备标识（仅允许 cpu / cuda / cuda:<index>）。"""
    cleaned = device.strip().lower()
    if cleaned == "cpu" or cleaned == "cuda":
        return cleaned
    if cleaned.startswith("cuda:"):
        suffix = cleaned.split(":", 1)[1]
        if suffix.isdigit():
            return cleaned
    raise ClassifierConfigError(f"不支持的设备配置 device={device!r}（仅支持 'cuda' 或 'cpu'）")


class LocalClassifier:
    """本地视觉分类检测器封装（对齐 ARCHITECTURE §6.2 与 SPEC §5.2/§5.6）。"""

    def __init__(
        self,
        model_id: str | None = None,
        precision: PrecisionType | str | None = None,
        device: str | None = None,
        fake_label: str | None = None,
        *,
        max_image_side: int | None = None,
    ) -> None:
        settings: Settings | None = None
        if (
            model_id is None
            or precision is None
            or device is None
            or fake_label is None
            or max_image_side is None
        ):
            settings = Settings()

        if model_id is None:
            resolved_model_id = (
                (settings.local_model_id.strip() if settings else "") or DEFAULT_LOCAL_MODEL_ID
            )
        else:
            resolved_model_id = model_id.strip()
            if not resolved_model_id:
                raise ClassifierConfigError("model_id 不能为空")

        if fake_label is None:
            resolved_fake_label = (
                (settings.local_fake_label.strip() if settings else "") or DEFAULT_LOCAL_FAKE_LABEL
            )
        else:
            resolved_fake_label = fake_label.strip()
            if not resolved_fake_label:
                raise ClassifierConfigError("fake_label 不能为空")

        raw_precision = (
            precision
            if precision is not None
            else (settings.local_precision if settings else DEFAULT_LOCAL_PRECISION)
        )
        cleaned_precision = str(raw_precision).strip().lower()
        if cleaned_precision not in _ALLOWED_PRECISIONS:
            raise ClassifierConfigError(
                f"不支持的精度配置 precision={raw_precision!r}（仅支持 'fp16' 或 'fp32'）"
            )

        raw_device = (
            device
            if device is not None
            else (settings.local_device if settings else DEFAULT_LOCAL_DEVICE)
        )
        cleaned_device = _validate_requested_device(str(raw_device))

        resolved_max_side = (
            max_image_side
            if max_image_side is not None
            else (settings.max_image_side if settings else 8000)
        )
        if resolved_max_side <= 0:
            raise ClassifierConfigError(f"max_image_side 必须为正整数，当前为 {resolved_max_side}")

        self._model_id: str = resolved_model_id
        self._fake_label: str = resolved_fake_label
        self._requested_precision: PrecisionType = (
            "fp16" if cleaned_precision == "fp16" else "fp32"
        )
        self._requested_device: str = cleaned_device
        self._max_image_side: int = resolved_max_side

        # 运行期实际生效的设备、精度与模型状态（在 load() 后填充）
        self._torch_device: torch.device = torch.device("cpu")
        self._precision: PrecisionType = "fp32"
        self._processor: Any = None
        self._model: Any = None
        self._fake_idx: int | None = None
        self._id2label: dict[int, str] = {}

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> LocalClassifier:
        """从全局 Settings 构造分类器实例（未配置的空字段自动对齐 T11 定案默认值）。"""
        cfg = settings or Settings()
        return cls(
            model_id=cfg.local_model_id.strip() or DEFAULT_LOCAL_MODEL_ID,
            precision=cfg.local_precision,
            device=cfg.local_device,
            fake_label=cfg.local_fake_label.strip() or DEFAULT_LOCAL_FAKE_LABEL,
            max_image_side=cfg.max_image_side,
        )

    @property
    def model_id(self) -> str:
        """Hugging Face 模型标识。"""
        return self._model_id

    @property
    def fake_label(self) -> str:
        """配置中代表 AI 伪造类的标签名称。"""
        return self._fake_label

    @property
    def fake_idx(self) -> int | None:
        """从模型 `config.id2label` 实读定位的伪造类下标（未加载时为 None）。"""
        return self._fake_idx

    @property
    def id2label(self) -> dict[int, str]:
        """已加载模型的 `id2label` 映射副本。"""
        return dict(self._id2label)

    @property
    def device(self) -> str:
        """当前实际生效的推理设备类型（`'cuda'` 或 `'cpu'`）。"""
        return self._torch_device.type

    @property
    def precision(self) -> PrecisionType:
        """当前实际生效的推理精度（`'fp16'` 或 `'fp32'`）。"""
        return self._precision

    @property
    def is_loaded(self) -> bool:
        """模型与预处理器是否已完成加载。"""
        return (
            self._model is not None
            and self._processor is not None
            and self._fake_idx is not None
        )

    def _select_runtime_target(self) -> tuple[torch.device, PrecisionType]:
        """根据请求配置与当前硬件可用性决定实际设备与精度（CUDA 不可用或指定 CPU 时平滑回退）。"""
        if self._requested_device.startswith("cuda"):
            if torch.cuda.is_available():
                return torch.device(self._requested_device), self._requested_precision
            logger.warning(
                "请求设备 %s 但当前 torch.cuda.is_available()=False，平滑回退至 CPU (fp32)",
                self._requested_device,
            )
            return torch.device("cpu"), "fp32"

        if self._requested_precision == "fp16":
            logger.info("CPU 设备不支持高效 FP16 推理，自动使用 fp32 精度")
        return torch.device("cpu"), "fp32"

    def load(self) -> LocalClassifier:
        """加载预处理器与分类模型，校验 `id2label` 中的伪造类映射并迁移至目标设备。"""
        target_device, target_precision = self._select_runtime_target()

        try:
            processor = AutoImageProcessor.from_pretrained(self._model_id)
            model = AutoModelForImageClassification.from_pretrained(self._model_id)
        except ClassifierError:
            raise
        except Exception as exc:
            raise ClassifierLoadError(
                f"加载本地分类模型 {self._model_id!r} 失败: {type(exc).__name__}: {exc}"
            ) from exc

        id2label = _normalize_id2label(getattr(model.config, "id2label", None))
        fake_idx = _resolve_fake_index(id2label, self._fake_label)

        try:
            if target_device.type == "cuda" and target_precision == "fp16":
                model = model.half()
            else:
                model = model.float()
            model = model.to(target_device)
            model.eval()
        except Exception as exc:
            if target_device.type == "cuda":
                logger.warning(
                    "模型迁移至 CUDA (%s) 失败 (%s: %s)，平滑回退至 CPU (fp32)",
                    target_device,
                    type(exc).__name__,
                    exc,
                )
                target_device = torch.device("cpu")
                target_precision = "fp32"
                try:
                    model = model.float().to(target_device)
                    model.eval()
                except Exception as cpu_exc:
                    raise ClassifierLoadError(
                        f"模型回退至 CPU 加载仍失败: {type(cpu_exc).__name__}: {cpu_exc}"
                    ) from cpu_exc
            else:
                raise ClassifierLoadError(
                    f"模型初始化至设备 {target_device} 失败: {type(exc).__name__}: {exc}"
                ) from exc

        self._processor = processor
        self._model = model
        self._id2label = id2label
        self._fake_idx = fake_idx
        self._torch_device = target_device
        self._precision = target_precision
        return self

    def _fallback_to_cpu(self) -> None:
        """运行期 CUDA 故障时将已加载模型切换至 CPU（FP32）。"""
        if self._model is None:
            raise ClassifierNotLoadedError("分类器尚未加载，无法执行 CPU 回退")
        prev_device = self._torch_device
        self._model = self._model.float().to(torch.device("cpu"))
        self._model.eval()
        self._torch_device = torch.device("cpu")
        self._precision = "fp32"
        if prev_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _forward_rgb(self, rgb_img: Image.Image) -> float:
        """对单张 RGB PIL 图像执行预处理与前向推理，返回 [0.0, 1.0] 的伪造类概率。"""
        assert self._processor is not None
        assert self._model is not None
        assert self._fake_idx is not None

        use_fp16 = self._torch_device.type == "cuda" and self._precision == "fp16"
        raw_inputs = self._processor(images=rgb_img, return_tensors="pt")
        prepared_inputs = {
            key: (
                tensor.to(device=self._torch_device, dtype=torch.float16)
                if (use_fp16 and torch.is_floating_point(tensor))
                else tensor.to(device=self._torch_device)
            )
            for key, tensor in raw_inputs.items()
        }

        with torch.inference_mode():
            outputs = self._model(**prepared_inputs)
            logits = outputs.logits
            # Softmax 前统一提升为 float32，防止 FP16 指数溢出并保证数值稳定
            probs = torch.softmax(logits.float(), dim=-1)[0]
            fake_prob = float(probs[self._fake_idx].item())

        if self._torch_device.type == "cuda":
            torch.cuda.synchronize(self._torch_device)

        if not math.isfinite(fake_prob):
            raise RuntimeError(f"模型输出非有限概率值 fake_prob={fake_prob!r}")

        return min(1.0, max(0.0, fake_prob))

    def warmup(self, image_path: str | Path | None = None, *, steps: int = 2) -> None:
        """执行预热推理以初始化算子与显存分配，不计入正式延迟统计。"""
        if not self.is_loaded:
            raise ClassifierNotLoadedError("请先调用 LocalClassifier.load() 后再执行 warmup()")
        if steps <= 0:
            return

        if image_path is not None:
            with open_safe(image_path, max_side=self._max_image_side) as raw_img:
                rgb_img = to_rgb(raw_img)
        else:
            rgb_img = Image.new("RGB", (224, 224), (128, 128, 128))

        for _ in range(steps):
            try:
                _ = self._forward_rgb(rgb_img)
            except Exception as exc:
                if self._torch_device.type == "cuda":
                    logger.warning(
                        "CUDA 预热推理异常 (%s: %s)，平滑回退至 CPU (fp32) 重试",
                        type(exc).__name__,
                        exc,
                    )
                    self._fallback_to_cpu()
                    _ = self._forward_rgb(rgb_img)
                else:
                    raise ClassifierInferenceError(
                        f"本地分类器预热失败: {type(exc).__name__}: {exc}"
                    ) from exc

    def predict(self, path: str | Path) -> LocalModelResult:
        """安全读取原图并执行分类推理，返回对齐 `app.schemas.LocalModelResult` 的结果。

        约束：
        - 复用 `app.tools.images.open_safe` 校验并读取原图（不做 EXIF 旋转，不修改磁盘文件）；
        - 若输入图像缺失、格式不支持或像素流损坏，直接抛出对应的 `ImageToolError` 子类异常；
        - 若在 CUDA 上发生前向推理异常，自动回退至 CPU（fp32）重试一次（SPEC §5.2/§5.6）。
        """
        if not self.is_loaded:
            raise ClassifierNotLoadedError("请先调用 LocalClassifier.load() 后再执行 predict()")

        if self._torch_device.type == "cuda":
            torch.cuda.synchronize(self._torch_device)
        t0 = time.perf_counter()

        # 图像校验与解码错误属于输入异常，直接透传明确报错，不触发 CPU 回退
        with open_safe(path, max_side=self._max_image_side) as raw_img:
            rgb_img = to_rgb(raw_img)

        try:
            fake_prob = self._forward_rgb(rgb_img)
        except ImageToolError:
            raise
        except Exception as cuda_exc:
            if self._torch_device.type == "cuda":
                logger.warning(
                    "CUDA 推理异常 (%s: %s)，回退至 CPU (fp32) 重试一次",
                    type(cuda_exc).__name__,
                    cuda_exc,
                )
                try:
                    self._fallback_to_cpu()
                    fake_prob = self._forward_rgb(rgb_img)
                except Exception as cpu_exc:
                    err_msg = (
                        f"本地分类器推理失败（CPU 回退重试后仍失败）: "
                        f"{type(cpu_exc).__name__}: {cpu_exc}"
                    )
                    raise ClassifierInferenceError(err_msg) from cpu_exc
            else:
                raise ClassifierInferenceError(
                    f"本地分类器 CPU 推理失败: {type(cuda_exc).__name__}: {cuda_exc}"
                ) from cuda_exc

        elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
        return LocalModelResult(
            model_id=self._model_id,
            fake_prob=fake_prob,
            device=self.device,
            precision=self.precision,
            latency_ms=elapsed_ms,
        )


@dataclass(frozen=True)
class BenchmarkSummary:
    """预热后多次推理的延迟分位数与显存峰值汇总。"""

    warmup_runs: int
    measured_runs: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    peak_vram_bytes: int
    results: list[tuple[Path, LocalModelResult]]

    @property
    def peak_vram_mb(self) -> float:
        """CUDA 峰值已分配显存（MiB）。"""
        return self.peak_vram_bytes / (1024.0 * 1024.0)

    @property
    def peak_vram_gb(self) -> float:
        """CUDA 峰值已分配显存（GiB）。"""
        return self.peak_vram_bytes / (1024.0**3)


def _percentile(sorted_vals: list[float], q: float) -> float:
    """线性插值计算分位数（q ∈ [0, 100]），避免在核心工具额外强依赖统计库。"""
    if not sorted_vals:
        raise ValueError("sorted_vals 不能为空")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def benchmark_classifier(
    classifier: LocalClassifier,
    image_paths: list[Path],
    *,
    warmup_runs: int = 3,
    runs: int = 10,
) -> BenchmarkSummary:
    """对已加载的分类器执行预热，并统计多次单图推理的 p50/p95 延迟与 CUDA 峰值显存。"""
    if not image_paths:
        raise ValueError("image_paths 不能为空")
    if warmup_runs < 0:
        raise ValueError(f"warmup_runs 不能为负数，当前为 {warmup_runs}")
    if runs <= 0:
        raise ValueError(f"runs 必须为正整数，当前为 {runs}")
    if not classifier.is_loaded:
        raise ClassifierNotLoadedError("请先调用 classifier.load() 后再执行压测")

    classifier.warmup(image_paths[0], steps=warmup_runs)

    use_cuda_stats = classifier.device == "cuda" and torch.cuda.is_available()
    if use_cuda_stats:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    per_image_latest: dict[Path, LocalModelResult] = {}

    # 单图时按 runs 次重复测量稳态 p50；多图时按 runs 轮遍历全部输入图片
    for _ in range(runs):
        for img_path in image_paths:
            if use_cuda_stats:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = classifier.predict(img_path)
            if classifier.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            precise_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(precise_ms)
            per_image_latest[img_path] = res

    peak_vram_bytes = (
        int(torch.cuda.max_memory_allocated())
        if (classifier.device == "cuda" and torch.cuda.is_available())
        else 0
    )

    sorted_lat = sorted(latencies_ms)
    ordered_results = [(p, per_image_latest[p]) for p in image_paths]
    return BenchmarkSummary(
        warmup_runs=warmup_runs,
        measured_runs=len(latencies_ms),
        p50_ms=statistics.median(sorted_lat),
        p95_ms=_percentile(sorted_lat, 95.0),
        mean_ms=statistics.fmean(sorted_lat),
        min_ms=sorted_lat[0],
        max_ms=sorted_lat[-1],
        peak_vram_bytes=peak_vram_bytes,
        results=ordered_results,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.tools.local_classifier",
        description="本地 AIGC 视觉分类器单图推理与延迟/显存基线压测入口",
    )
    parser.add_argument(
        "images",
        nargs="+",
        help="待检测的一张或多张本地图像路径（支持 JPEG / PNG / WEBP）",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help=f"Hugging Face 模型 ID（默认读取配置或 {DEFAULT_LOCAL_MODEL_ID}）",
    )
    parser.add_argument(
        "--fake-label",
        default=None,
        help=f"id2label 中代表伪造类的标签名（默认读取配置或 {DEFAULT_LOCAL_FAKE_LABEL}）",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default=None,
        help="目标推理设备（默认 cuda，不可用时自动平滑回退 cpu）",
    )
    parser.add_argument(
        "--precision",
        choices=("fp16", "fp32"),
        default=None,
        help="目标推理精度（默认 fp16；CPU 模式下自动使用 fp32）",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="正式计时前的预热推理次数（默认 3）",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="预热后每张图的重复测量轮数（单图默认 10 次，多图默认 1 次）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主函数：加载模型、输出预测分数并打印预热后 p50 耗时与 CUDA 峰值显存。"""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    image_paths = [Path(raw) for raw in args.images]
    effective_runs = args.runs if args.runs is not None else (10 if len(image_paths) == 1 else 1)

    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_load0 = time.perf_counter()
        classifier = LocalClassifier(
            model_id=args.model_id,
            precision=args.precision,
            device=args.device,
            fake_label=args.fake_label,
        ).load()
        load_ms = (time.perf_counter() - t_load0) * 1000.0

        summary = benchmark_classifier(
            classifier,
            image_paths,
            warmup_runs=args.warmup,
            runs=effective_runs,
        )
    except (ImageToolError, ClassifierError, ValueError) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        f"[LocalClassifier] model_id={classifier.model_id} | "
        f"fake_label={classifier.fake_label!r} (fake_idx={classifier.fake_idx}) | "
        f"device={classifier.device} | precision={classifier.precision} | "
        f"load_ms={load_ms:.1f}"
    )
    for img_path, result in summary.results:
        print(
            f"[Predict] path={img_path.as_posix()} | "
            f"fake_prob={result.fake_prob:.6f} | "
            f"device={result.device} | "
            f"precision={result.precision} | "
            f"latency_ms={result.latency_ms}"
        )
    print(
        f"[Benchmark] warmup={summary.warmup_runs} | "
        f"runs={summary.measured_runs} | "
        f"p50={summary.p50_ms:.2f} ms | "
        f"p95={summary.p95_ms:.2f} ms | "
        f"mean={summary.mean_ms:.2f} ms | "
        f"min={summary.min_ms:.2f} ms | "
        f"max={summary.max_ms:.2f} ms | "
        f"peak_vram={summary.peak_vram_mb:.2f} MB ({summary.peak_vram_gb:.4f} GB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
