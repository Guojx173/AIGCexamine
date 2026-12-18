"""离线评测四种对比模式运行器（对齐 SPEC §8.2/§8.3 与 ARCHITECTURE §10/A6/A7）。

支持模式：
- `local_only`：本地分类器 `fake_prob >= 0.5 -> fake`，无 `uncertain`；
- `vlm_only`：全量走 VLM（支持 `live` 录制与 `replay` 零成本回放），`suspicion >= 0.5 -> fake`；
- `agent`：完整 LangGraph 状态机（`use_cache=False`，可选 `--force-deep-all`）；
- `agent_no_vlm`：完整图但 `VLM_MODE=off`（`OffVLM`），消融验证 VLM 边际收益。

严禁导入 `app.api`、`app.main` 或任何 Web 框架。
"""

from __future__ import annotations

import asyncio
import csv
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.config import PipelineConfig, Settings
from app.graph.builder import build_graph
from app.graph.context import ClassifierProtocol, RunContext
from app.schemas import VLMResult
from app.services.detection_service import DetectionError, run_detection
from app.tools import images, metadata
from app.tools.vlm import (
    MockVLM,
    OffVLM,
    RecordingVLM,
    ReplayVLM,
    VLMClient,
    VLMError,
    build_vlm_client,
    vlm_cache_path,
)

logger = logging.getLogger(__name__)

EvalMode = Literal["local_only", "vlm_only", "agent", "agent_no_vlm"]
EvalVlmKind = Literal["live", "replay", "mock", "off"]

VALID_MODES: tuple[EvalMode, ...] = ("local_only", "vlm_only", "agent", "agent_no_vlm")

__all__ = [
    "EvalMode",
    "EvalSample",
    "EvalVlmKind",
    "VALID_MODES",
    "build_eval_vlm",
    "load_manifest",
    "run_mode",
]


@dataclass(frozen=True, slots=True)
class EvalSample:
    """`data/eval/manifest.csv` 中的单条评测样本记录。"""

    id: str
    path: Path
    label: Literal["real", "fake"]
    source: str
    group: str
    base_id: str
    split: Literal["dev", "test"]
    origin_note: str


def load_manifest(
    manifest_path: str | Path,
    *,
    split: Literal["dev", "test", "all"] = "dev",
    limit: int | None = None,
) -> list[EvalSample]:
    """读取 `manifest.csv` 并按 `split` 过滤返回样本列表。"""
    csv_path = Path(manifest_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"manifest 文件不存在: {csv_path}")

    samples: list[EvalSample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row_split = str(row["split"]).strip()
            if split != "all" and row_split != split:
                continue
            row_label = str(row["label"]).strip()
            if row_label not in {"real", "fake"}:
                raise ValueError(f"非法样本标签 {row_label!r} (id={row.get('id')})")
            samples.append(
                EvalSample(
                    id=str(row["id"]).strip(),
                    path=Path(str(row["path"]).strip()),
                    label="fake" if row_label == "fake" else "real",
                    source=str(row["source"]).strip(),
                    group=str(row["group"]).strip(),
                    base_id=str(row["base_id"]).strip(),
                    split="dev" if row_split == "dev" else "test",
                    origin_note=str(row.get("origin_note", "")).strip(),
                )
            )
            if limit is not None and len(samples) >= limit:
                break
    return samples


class _CacheFirstLiveVLM:
    """Live 模式下优先复用已有录制缓存，未命中再调真 VLM 并原子落盘（支持断点续传省钱）。"""

    def __init__(
        self,
        live_recorder: RecordingVLM,
        replay_reader: ReplayVLM,
        cache_dir: Path,
        prompt_variant: str,
        model: str,
        *,
        overwrite_cache: bool = False,
    ) -> None:
        self._recorder = live_recorder
        self._replay = replay_reader
        self._cache_dir = cache_dir
        self._prompt_variant = prompt_variant
        self._model = model
        self._overwrite_cache = overwrite_cache

    async def review(self, path: str | Path, sha256: str | None = None) -> VLMResult | None:
        resolved_sha = sha256 or await asyncio.to_thread(images.sha256_file, path)
        target = vlm_cache_path(self._cache_dir, resolved_sha, self._prompt_variant, self._model)
        if not self._overwrite_cache and target.exists():
            try:
                return await self._replay.review(path, resolved_sha)
            except VLMError:
                logger.warning("缓存文件损坏，重新发起 live VLM 请求: %s", target.name)
        return await self._recorder.review(path, resolved_sha)


def build_eval_vlm(
    settings: Settings,
    vlm_kind: EvalVlmKind,
    *,
    cache_dir: Path | None = None,
    overwrite_cache: bool = False,
) -> VLMClient:
    """按评测参数构造对应的 VLM 客户端（live 模式自动启用缓存优先 + RecordingVLM 录制）。"""
    effective_cache = cache_dir or (settings.eval_dir / "vlm_cache")
    if vlm_kind == "off":
        return OffVLM()
    if vlm_kind == "mock":
        return MockVLM(settings)
    if vlm_kind == "replay":
        return ReplayVLM(effective_cache, settings=settings)

    # live 模式：自动外包 RecordingVLM，且默认优先复用已有缓存（断点续传零重复扣费）
    live_cfg = settings.model_copy(update={"vlm_mode": "live"})
    live_client = build_vlm_client(live_cfg, cache_dir=effective_cache, record=True)
    assert isinstance(live_client, RecordingVLM)
    replay_reader = ReplayVLM(effective_cache, settings=live_cfg)
    return _CacheFirstLiveVLM(
        live_recorder=live_client,
        replay_reader=replay_reader,
        cache_dir=effective_cache,
        prompt_variant=live_cfg.vlm_prompt_variant,
        model=live_cfg.vlm_model,
        overwrite_cache=overwrite_cache,
    )


def _calc_vlm_cost(in_tokens: int, out_tokens: int, p_cfg: PipelineConfig) -> float:
    est = (in_tokens * p_cfg.price_in + out_tokens * p_cfg.price_out) / 1_000_000.0
    return round(est, 8)


def _compute_recorded_deep_latency(
    per_node_ms: dict[str, int],
    vlm_recorded_ms: int | None,
) -> int:
    """按 ARCHITECTURE §10 口径计算 replay 模式下的 deep 路径总延迟。"""
    intake_ms = int(per_node_ms.get("intake", 0))
    stage1_ms = max(
        int(per_node_ms.get("metadata_tool", 0)),
        int(per_node_ms.get("local_classifier", 0)),
    )
    router_ms = int(per_node_ms.get("router", 0))
    vlm_ms = (
        int(vlm_recorded_ms)
        if vlm_recorded_ms is not None
        else int(per_node_ms.get("vlm_review", 0))
    )
    stage2_ms = max(int(per_node_ms.get("artifact_tool", 0)), vlm_ms)
    synth_ms = int(per_node_ms.get("synthesizer", 0))
    return intake_ms + stage1_ms + router_ms + stage2_ms + synth_ms


async def _eval_local_only(
    sample: EvalSample,
    classifier: ClassifierProtocol,
    gpu_sem: asyncio.Semaphore,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    degraded = False
    fake_prob: float | None = None
    try:
        async with gpu_sem:
            res = await asyncio.to_thread(classifier.predict, sample.path)
        fake_prob = float(res.fake_prob)
        pred = "fake" if fake_prob >= 0.5 else "real"
        fake_score = fake_prob
    except Exception as exc:
        logger.warning("local_only 推理失败 id=%s err=%s", sample.id, exc)
        degraded = True
        pred = "uncertain"
        fake_score = 0.5

    # 同时提取一次 metadata 供 sweep 离线回放复用
    gen_trace: str | None = None
    try:
        meta = await asyncio.to_thread(metadata.extract, sample.path)
        gen_trace = meta.generator_trace
    except Exception:
        gen_trace = None

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "id": sample.id,
        "label": sample.label,
        "group": sample.group,
        "source": sample.source,
        "split": sample.split,
        "mode": "local_only",
        "pred": pred,
        "fake_score": round(fake_score, 5),
        "route": "local_only",
        "degraded": degraded,
        "local_fake_prob": round(fake_prob, 5) if fake_prob is not None else None,
        "vlm_suspicion": None,
        "generator_trace": gen_trace,
        "latency_ms": latency_ms,
        "latency_kind": "measured",
        "in_tokens": 0,
        "out_tokens": 0,
        "cost_usd": 0.0,
    }


async def _eval_vlm_only(
    sample: EvalSample,
    vlm: VLMClient,
    p_cfg: PipelineConfig,
    vlm_kind: EvalVlmKind,
    vlm_sem: asyncio.Semaphore,
) -> dict[str, Any]:
    sha256 = await asyncio.to_thread(images.sha256_file, sample.path)
    t0 = time.perf_counter()
    degraded = False
    suspicion: float | None = None
    in_tokens = 0
    out_tokens = 0
    recorded_latency: int | None = None

    try:
        async with vlm_sem:
            vlm_res = await vlm.review(sample.path, sha256)
        if vlm_res is None:
            raise VLMError("VLM 返回 None（当前为 OffVLM）")
        suspicion = float(vlm_res.suspicion)
        in_tokens = int(vlm_res.input_tokens)
        out_tokens = int(vlm_res.output_tokens)
        recorded_latency = int(vlm_res.latency_ms)
        pred = "fake" if suspicion >= 0.5 else "real"
        fake_score = suspicion
    except Exception as exc:
        logger.warning("vlm_only 调用失败 id=%s err=%s", sample.id, exc)
        degraded = True
        pred = "uncertain"
        fake_score = 0.5

    wall_ms = int((time.perf_counter() - t0) * 1000)
    if vlm_kind == "replay" and recorded_latency is not None:
        latency_ms = recorded_latency
        latency_kind = "recorded"
    else:
        use_rec = recorded_latency is not None and wall_ms < 50
        latency_ms = recorded_latency if use_rec and recorded_latency is not None else wall_ms
        latency_kind = "recorded" if use_rec else "measured"

    return {
        "id": sample.id,
        "label": sample.label,
        "group": sample.group,
        "source": sample.source,
        "split": sample.split,
        "mode": "vlm_only",
        "pred": pred,
        "fake_score": round(fake_score, 5),
        "route": "vlm_only",
        "degraded": degraded,
        "local_fake_prob": None,
        "vlm_suspicion": round(suspicion, 5) if suspicion is not None else None,
        "generator_trace": None,
        "latency_ms": latency_ms,
        "latency_kind": latency_kind,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "cost_usd": _calc_vlm_cost(in_tokens, out_tokens, p_cfg),
    }


async def _eval_agent_mode(
    sample: EvalSample,
    *,
    mode: Literal["agent", "agent_no_vlm"],
    settings: Settings,
    classifier: ClassifierProtocol,
    vlm: VLMClient,
    gpu_sem: asyncio.Semaphore,
    vlm_sem: asyncio.Semaphore,
    graph: Any,
    vlm_kind: EvalVlmKind,
    force_deep_all: bool,
) -> dict[str, Any]:
    sha256 = await asyncio.to_thread(images.sha256_file, sample.path)
    effective_vlm: VLMClient = OffVLM() if mode == "agent_no_vlm" else vlm

    # 包一层轻量信号量与录制延迟捕获（用于 replay 口径延迟计算）
    captured_vlm_ms: list[int] = []

    class _TrackedVLM:
        async def review(self, path: str | Path, sha256: str | None = None) -> VLMResult | None:
            if isinstance(effective_vlm, OffVLM):
                return None
            async with vlm_sem:
                res = await effective_vlm.review(path, sha256=sha256)
            if res is not None:
                captured_vlm_ms.append(int(res.latency_ms))
            return res

    ctx = RunContext(
        emit=lambda _event, _payload: None,
        classifier=classifier,
        vlm=_TrackedVLM(),
        gpu_sem=gpu_sem,
        repo=None,
        settings=settings,
        use_cache=False,  # A7：评测严禁读/写缓存，不污染 detections 表
        started_perf=time.perf_counter(),
    )

    try:
        verdict = await run_detection(
            ctx,
            image_path=sample.path,
            sha256=sha256,
            force_deep=force_deep_all,
            use_cache=False,
            graph=graph,
        )
    except DetectionError as exc:
        logger.warning("%s 执行失败 id=%s err=%s", mode, sample.id, exc)
        return {
            "id": sample.id,
            "label": sample.label,
            "group": sample.group,
            "source": sample.source,
            "split": sample.split,
            "mode": mode,
            "pred": "uncertain",
            "fake_score": 0.5,
            "route": "deep",
            "degraded": True,
            "local_fake_prob": None,
            "vlm_suspicion": None,
            "generator_trace": None,
            "latency_ms": 0,
            "latency_kind": "measured",
            "in_tokens": 0,
            "out_tokens": 0,
            "cost_usd": 0.0,
        }

    scores = verdict.get("scores") or {}
    meta_score = scores.get("metadata") or {}
    local_score = scores.get("local_model") or {}
    vlm_score = scores.get("vlm") or {}
    cost = verdict.get("cost") or {}
    timing = verdict.get("timing") or {}
    per_node_ms = timing.get("per_node_ms") or {}

    route = str(verdict.get("route", "deep"))
    vlm_calls = int(cost.get("vlm_calls", 0))
    if vlm_kind == "replay" and route == "deep" and vlm_calls > 0 and captured_vlm_ms:
        latency_ms = _compute_recorded_deep_latency(per_node_ms, captured_vlm_ms[0])
        latency_kind = "recorded"
    else:
        latency_ms = int(timing.get("total_ms", 0))
        latency_kind = "measured"

    return {
        "id": sample.id,
        "label": sample.label,
        "group": sample.group,
        "source": sample.source,
        "split": sample.split,
        "mode": mode,
        "pred": str(verdict.get("label", "uncertain")),
        "fake_score": round(float(verdict.get("fake_score", 0.5)), 5),
        "route": route,
        "degraded": bool(verdict.get("degraded", False)),
        "local_fake_prob": (
            round(float(local_score["fake_prob"]), 5)
            if "fake_prob" in local_score and local_score["fake_prob"] is not None
            else None
        ),
        "vlm_suspicion": (
            round(float(vlm_score["suspicion"]), 5)
            if "suspicion" in vlm_score and vlm_score["suspicion"] is not None
            else None
        ),
        "generator_trace": meta_score.get("generator_trace"),
        "latency_ms": latency_ms,
        "latency_kind": latency_kind,
        "in_tokens": int(cost.get("input_tokens", 0)),
        "out_tokens": int(cost.get("output_tokens", 0)),
        "cost_usd": float(cost.get("est_cost_usd", 0.0)),
    }


async def run_mode(
    mode: EvalMode,
    samples: list[EvalSample],
    *,
    settings: Settings,
    classifier: ClassifierProtocol | None = None,
    vlm: VLMClient | None = None,
    vlm_kind: EvalVlmKind = "replay",
    force_deep_all: bool = False,
    concurrency: int = 4,
    on_record: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """按指定模式评测全部样本，保持输入顺序并返回 `per_sample` 记录列表。"""
    if mode not in VALID_MODES:
        raise ValueError(f"不支持的评测模式: {mode!r}")

    gpu_sem = asyncio.Semaphore(1)
    vlm_sem = asyncio.Semaphore(max(1, int(concurrency)))
    p_cfg = settings.to_pipeline_config()
    graph = build_graph() if mode in {"agent", "agent_no_vlm"} else None

    async def _run_one(sample: EvalSample) -> dict[str, Any]:
        if mode == "local_only":
            assert classifier is not None, "local_only 模式需要传入 classifier"
            rec = await _eval_local_only(sample, classifier, gpu_sem)
        elif mode == "vlm_only":
            assert vlm is not None, "vlm_only 模式需要传入 vlm"
            rec = await _eval_vlm_only(sample, vlm, p_cfg, vlm_kind, vlm_sem)
        else:
            assert classifier is not None, f"{mode} 模式需要传入 classifier"
            effective_vlm = vlm if vlm is not None else OffVLM()
            rec = await _eval_agent_mode(
                sample,
                mode=mode,
                settings=settings,
                classifier=classifier,
                vlm=effective_vlm,
                gpu_sem=gpu_sem,
                vlm_sem=vlm_sem,
                graph=graph,
                vlm_kind=vlm_kind,
                force_deep_all=force_deep_all,
            )
        if on_record is not None:
            on_record(rec)
        return rec

    # vlm_only 并发加速；其余含本地 GPU / 磁盘产物任务按适度并发调度（GPU 仍有 gpu_sem=1 串行保护）
    worker_sem = asyncio.Semaphore(max(1, int(concurrency)) if mode == "vlm_only" else 2)

    async def _bounded(sample: EvalSample) -> dict[str, Any]:
        async with worker_sem:
            return await _run_one(sample)

    tasks = [asyncio.create_task(_bounded(s)) for s in samples]
    return await asyncio.gather(*tasks)
