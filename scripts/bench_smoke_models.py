"""T11 本地 AIGC 视觉检测器选型烟雾集实测脚本。

在 D01 烟雾集（data/eval/raw/smoke/ 全量 24 张原图）上对候选模型执行 CUDA FP16 实跑推理，
从权重配置实读 id2label、输入尺寸与仓库许可证，输出准确率、Real/AI 分数分布、路由区间落点、
单图推理延迟与 GPU 峰值显存，辅助确定 LOCAL_MODEL_ID 与 LOCAL_FAKE_LABEL。
"""

from __future__ import annotations

import csv
import gc
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import HfApi
from transformers import AutoImageProcessor, AutoModelForImageClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.tools.images import open_safe  # noqa: E402

SMOKE_DIR = PROJECT_ROOT / "data" / "eval" / "raw" / "smoke"
MANIFEST_PATH = SMOKE_DIR / "manifest.csv"

# 候选模型列表（涵盖 SigLIP / Swin / ViT 三种主流视觉骨干）
CANDIDATE_MODELS: tuple[str, ...] = (
    "Ateeqq/ai-vs-human-image-detector",
    "Organika/sdxl-detector",
    "dima806/ai_vs_real_image_detection",
)

# 常见的伪造类标签候选集合（小写匹配，用于从实读 id2label 中自动定位并校验伪造类）
FAKE_LABEL_KEYWORDS: frozenset[str] = frozenset(
    {"ai", "artificial", "fake", "synthetic", "generated", "aigc", "deepfake"}
)


@dataclass(frozen=True)
class SmokeSample:
    """烟雾集单条样本元数据。"""

    relative_path: str
    path: Path
    is_fake: bool
    raw_label: str
    generator_or_camera: str
    width: int
    height: int


def load_smoke_samples(manifest_path: Path) -> list[SmokeSample]:
    """从 D01 manifest.csv 加载全量烟雾集样本并校验文件存在。"""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"未找到烟雾集清单: {manifest_path}")

    samples: list[SmokeSample] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rel_path = row["relative_path"].strip()
            raw_label = row["label"].strip().lower()
            if raw_label not in {"real", "ai", "fake"}:
                raise ValueError(f"未知样本标签 {raw_label!r}: {rel_path}")
            full_path = manifest_path.parent / rel_path
            if not full_path.is_file():
                raise FileNotFoundError(f"样本文件缺失: {full_path}")
            samples.append(
                SmokeSample(
                    relative_path=rel_path,
                    path=full_path,
                    is_fake=(raw_label in {"ai", "fake"}),
                    raw_label=raw_label,
                    generator_or_camera=row["generator_or_camera"].strip(),
                    width=int(row["width"]),
                    height=int(row["height"]),
                )
            )
    return samples


def resolve_fake_label(id2label: dict[int, str]) -> tuple[int, str]:
    """从模型配置实读的 id2label 中唯一定位表示伪造/AI生成的类别下标与原始标签名。"""
    matched: list[tuple[int, str]] = []
    for idx, label in sorted(id2label.items()):
        if label.strip().lower() in FAKE_LABEL_KEYWORDS:
            matched.append((int(idx), label))
    if len(matched) != 1:
        raise ValueError(f"无法从 id2label={id2label} 中唯一定位伪造类标签，匹配结果: {matched}")
    return matched[0]


def format_processor_size(processor: object) -> str:
    """提取 AutoImageProcessor 实际生效的输入尺寸描述。"""
    size = getattr(processor, "size", None)
    crop_size = getattr(processor, "crop_size", None)
    parts: list[str] = []
    if isinstance(size, dict):
        parts.append(f"size={dict(size)}")
    elif size is not None:
        parts.append(f"size={size}")
    if crop_size is not None:
        parts.append(f"crop_size={crop_size}")
    return ", ".join(parts) if parts else "unknown"


def summarize_scores(scores: list[float]) -> str:
    """计算分数分布统计量（min / p25 / median / mean±std / p75 / max）。"""
    arr = np.asarray(scores, dtype=np.float64)
    p25, p50, p75 = np.percentile(arr, [25, 50, 75])
    std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    return (
        f"min={arr.min():.4f}, p25={p25:.4f}, median={p50:.4f}, "
        f"mean={arr.mean():.4f}±{std:.4f}, p75={p75:.4f}, max={arr.max():.4f}"
    )


def fetch_repo_metadata(api: HfApi, model_id: str) -> tuple[str, float]:
    """从 Hugging Face Hub 实读模型许可证与 safetensors 权重文件大小（MB）。"""
    info = api.model_info(model_id, files_metadata=True)
    license_name = "unknown"
    if info.card_data and info.card_data.get("license"):
        license_name = str(info.card_data.get("license"))
    else:
        lic_tags = [t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")]
        if lic_tags:
            license_name = lic_tags[0]

    safetensors_bytes = sum(
        (f.size or 0)
        for f in (info.siblings or [])
        if f.rfilename.endswith(".safetensors") and not f.rfilename.startswith("checkpoint-")
    )
    return license_name, safetensors_bytes / (1024 * 1024)


def evaluate_model(
    model_id: str,
    samples: list[SmokeSample],
    device: torch.device,
    api: HfApi,
) -> dict[str, object]:
    """加载单个候选模型并在全量烟雾集样本上实跑 FP16 推理。"""
    print("=" * 88)
    print(f"[MODEL] {model_id}")
    license_name, weight_mb = fetch_repo_metadata(api, model_id)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t_load0 = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    use_fp16 = device.type == "cuda"
    if use_fp16:
        model = model.half()
    model = model.to(device)
    model.eval()
    load_s = time.perf_counter() - t_load0

    raw_id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    fake_idx, fake_label = resolve_fake_label(raw_id2label)
    arch_list = getattr(model.config, "architectures", None) or [type(model).__name__]
    param_m = sum(p.numel() for p in model.parameters()) / 1e6
    input_size_desc = format_processor_size(processor)

    print(f"  License          : {license_name}")
    print(f"  Architecture     : {arch_list[0]} (model_type={model.config.model_type})")
    print(f"  Params / Weights : {param_m:.2f}M params | safetensors={weight_mb:.1f} MB")
    print(f"  Processor Input  : {input_size_desc} (processor={type(processor).__name__})")
    print(f"  Config id2label  : {raw_id2label}")
    print(f"  Fake Mapping     : idx={fake_idx} -> LOCAL_FAKE_LABEL={fake_label!r}")
    prec_str = "fp16" if use_fp16 else "fp32"
    print(f"  Device/Precision : {device.type} / {prec_str} (load={load_s:.2f}s)")

    # 预热 2 次（不计入耗时统计）
    with open_safe(samples[0].path) as warm_raw:
        warm_rgb = warm_raw.convert("RGB")
    for _ in range(2):
        inputs = processor(images=warm_rgb, return_tensors="pt")
        inputs = {
            k: v.to(device=device, dtype=torch.float16)
            if (use_fp16 and torch.is_floating_point(v))
            else v.to(device=device)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            _ = model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    per_sample_rows: list[dict[str, object]] = []
    latencies_ms: list[float] = []

    for sample in samples:
        with open_safe(sample.path) as img_raw:
            img_rgb = img_raw.convert("RGB")

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        inputs = processor(images=img_rgb, return_tensors="pt")
        inputs = {
            k: v.to(device=device, dtype=torch.float16)
            if (use_fp16 and torch.is_floating_point(v))
            else v.to(device=device)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            logits = model(**inputs).logits
            probs = torch.softmax(logits.float(), dim=-1)[0]
            fake_prob = float(probs[fake_idx].item())

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        pred_fake = fake_prob >= 0.5
        correct = pred_fake == sample.is_fake
        per_sample_rows.append(
            {
                "relative_path": sample.relative_path,
                "is_fake": sample.is_fake,
                "source_tag": sample.generator_or_camera,
                "fake_prob": fake_prob,
                "pred_fake": pred_fake,
                "correct": correct,
                "latency_ms": elapsed_ms,
            }
        )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    )

    total = len(per_sample_rows)
    tp = sum(1 for r in per_sample_rows if r["is_fake"] and r["pred_fake"])
    fn = sum(1 for r in per_sample_rows if r["is_fake"] and not r["pred_fake"])
    tn = sum(1 for r in per_sample_rows if (not r["is_fake"]) and (not r["pred_fake"]))
    fp = sum(1 for r in per_sample_rows if (not r["is_fake"]) and r["pred_fake"])

    acc = (tp + tn) / total
    real_acc = tn / (tn + fp)
    fake_recall = tp / (tp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    denom = precision + fake_recall
    f1 = (2 * precision * fake_recall / denom) if denom else 0.0

    real_scores = [float(r["fake_prob"]) for r in per_sample_rows if not r["is_fake"]]
    fake_scores = [float(r["fake_prob"]) for r in per_sample_rows if r["is_fake"]]

    # 默认路由阈值 (lo=0.08, hi=0.92) 下的落点与高置信误判统计
    lo, hi = 0.08, 0.92
    short_real = sum(1 for r in per_sample_rows if float(r["fake_prob"]) <= lo)
    short_fake = sum(1 for r in per_sample_rows if float(r["fake_prob"]) >= hi)
    deep_ambig = total - short_real - short_fake
    high_conf_fp = sum(
        1 for r in per_sample_rows if (not r["is_fake"]) and float(r["fake_prob"]) >= hi
    )
    high_conf_fn = sum(
        1 for r in per_sample_rows if r["is_fake"] and float(r["fake_prob"]) <= lo
    )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    lat_p50, lat_p95 = np.percentile(lat_arr, [50, 95])

    print(
        f"  Accuracy (@0.5)  : {acc * 100:.2f}% ({tp + tn}/{total}) | "
        f"Real TNR={real_acc * 100:.2f}% ({tn}/{tn + fp}) | "
        f"AI Recall={fake_recall * 100:.2f}% ({tp}/{tp + fn}) | "
        f"Precision={precision * 100:.2f}% | F1={f1:.4f}"
    )
    print(f"  Confusion Matrix : TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"  Real fake_prob   : {summarize_scores(real_scores)}")
    print(f"  AI   fake_prob   : {summarize_scores(fake_scores)}")
    print(
        f"  Route [0.08,0.92]: short_real(<=0.08)={short_real}, ambiguous={deep_ambig}, "
        f"short_fake(>=0.92)={short_fake} | "
        f"high_conf_err(FP>=0.92:{high_conf_fp}, FN<=0.08:{high_conf_fn})"
    )
    print(
        f"  Latency & VRAM   : p50={lat_p50:.1f} ms, p95={lat_p95:.1f} ms, "
        f"mean={lat_arr.mean():.1f} ms | peak_VRAM={peak_vram_mb:.1f} MB"
    )

    # 按生成器 / 相机分组统计
    by_source: dict[str, list[dict[str, object]]] = {}
    for r in per_sample_rows:
        tag = str(r["source_tag"])
        by_source.setdefault(tag, []).append(r)
    print("  By Source Breakdown:")
    for tag, items in by_source.items():
        ok_cnt = sum(1 for x in items if x["correct"])
        mean_p = statistics.mean(float(x["fake_prob"]) for x in items)
        kind = "AI" if items[0]["is_fake"] else "Real"
        print(
            f"    - [{kind:4s}] {tag:28s}: {ok_cnt}/{len(items)} correct | "
            f"mean fake_prob={mean_p:.4f}"
        )

    print("  Per-Sample Predictions:")
    for r in per_sample_rows:
        gt_str = "AI  " if r["is_fake"] else "REAL"
        pred_str = "FAKE" if r["pred_fake"] else "REAL"
        mark = "OK" if r["correct"] else "XX"
        print(
            f"    [{mark}] {str(r['relative_path']):28s} | GT={gt_str} | "
            f"fake_prob={float(r['fake_prob']):.4f} -> Pred={pred_str} | {r['source_tag']}"
        )

    del model, processor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "license": license_name,
        "architecture": arch_list[0],
        "param_m": param_m,
        "weight_mb": weight_mb,
        "input_size": input_size_desc,
        "id2label": raw_id2label,
        "fake_idx": fake_idx,
        "fake_label": fake_label,
        "accuracy": acc,
        "real_tnr": real_acc,
        "fake_recall": fake_recall,
        "precision": precision,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "real_scores": real_scores,
        "fake_scores": fake_scores,
        "high_conf_fp": high_conf_fp,
        "high_conf_fn": high_conf_fn,
        "ambiguous_cnt": deep_ambig,
        "lat_p50_ms": float(lat_p50),
        "lat_p95_ms": float(lat_p95),
        "peak_vram_mb": peak_vram_mb,
    }


def main() -> None:
    """执行全量烟雾集模型选型评测并输出对比汇总。"""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    print("=== T11 Local Detector Smoke Benchmark ===")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__} (CUDA available={torch.cuda.is_available()})")
    if torch.cuda.is_available():
        print(f"GPU Device   : {torch.cuda.get_device_name(0)}")
    print(f"Transformers : {transformers.__version__}")
    print(f"HF_HOME      : {os.environ.get('HF_HOME')}")
    print(f"TORCH_HOME   : {os.environ.get('TORCH_HOME')}")
    print(f"UV_CACHE_DIR : {os.environ.get('UV_CACHE_DIR')}")
    print(f"PIP_CACHE_DIR: {os.environ.get('PIP_CACHE_DIR')}")

    samples = load_smoke_samples(MANIFEST_PATH)
    n_real = sum(1 for s in samples if not s.is_fake)
    n_fake = sum(1 for s in samples if s.is_fake)
    print(
        f"Smoke Dataset: {len(samples)} samples (real={n_real}, ai={n_fake}) "
        f"from {MANIFEST_PATH}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    api = HfApi()

    summaries: list[dict[str, object]] = []
    for model_id in CANDIDATE_MODELS:
        res = evaluate_model(model_id, samples, device, api)
        summaries.append(res)

    print("\n" + "=" * 88)
    print("=== SUMMARY TABLE (D01 Smoke Set, N=24) ===")
    for s in summaries:
        print(
            f"- {s['model_id']:36s} | lic={s['license']:12s} | "
            f"fake_label={s['fake_label']!r:12s} (idx={s['fake_idx']}) | "
            f"Acc={float(s['accuracy']) * 100:6.2f}% "
            f"(Real={float(s['real_tnr']) * 100:6.2f}%, "
            f"AI={float(s['fake_recall']) * 100:6.2f}%) | "
            f"F1={float(s['f1']):.4f} | "
            f"hi_err={int(s['high_conf_fp']) + int(s['high_conf_fn'])} | "
            f"p50={float(s['lat_p50_ms']):5.1f}ms | VRAM={float(s['peak_vram_mb']):5.1f}MB"
        )


if __name__ == "__main__":
    main()
