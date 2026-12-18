"""命令行独立鉴伪入口（Entry 层，脱离 FastAPI 独立运行，对齐 SPEC §4.2/§6.3 与 A2）。

用法示例：
    uv run python -m app.cli detect path/to/image.jpg
    uv run python -m app.cli detect path/to/image.jpg --deep
    uv run python -m app.cli detect path/to/image.jpg --no-cache --vlm-mode mock
    uv run python -m app.cli detect path/to/image.jpg --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from app.config import Settings
from app.db import DetectionRepository
from app.graph.context import ClassifierProtocol, DetectionRepoProtocol, EmitCallback, RunContext
from app.schemas import EventType, LocalModelResult
from app.services.detection_service import DetectionError, run_detection
from app.tools import images
from app.tools.images import ImageToolError
from app.tools.vlm import VLMClient, build_vlm_client

__all__ = [
    "LazyLocalClassifier",
    "build_arg_parser",
    "execute_detect",
    "main",
]


class LazyLocalClassifier:
    """按需懒加载本地视觉分类器，确保缓存命中路径（intake -> END）零权重加载与零 torch 导入开销。"""

    def __init__(self, settings: Settings) -> None:
        self._settings: Settings = settings
        self._lock = threading.Lock()
        self._inner: ClassifierProtocol | None = None

    def _ensure_loaded(self) -> ClassifierProtocol:
        if self._inner is None:
            with self._lock:
                if self._inner is None:
                    from app.tools.local_classifier import LocalClassifier

                    self._inner = LocalClassifier.from_settings(self._settings).load()
        return self._inner

    def predict(self, path: str | Path) -> LocalModelResult:
        """首次推理时加载模型，之后复用已加载的 `LocalClassifier` 实例。"""
        return self._ensure_loaded().predict(path)


def _one_line(value: Any) -> str:
    """将任意文本压缩为安全单行，保证每条 CLI 事件严格占一行。"""
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def _make_cli_emit(stream: TextIO | None = None) -> EmitCallback:
    """构造 CLI 单行事件发射回调（对齐 SPEC §6.3），内部维护从 0 递增的 seq。"""
    target = stream if stream is not None else sys.stdout
    seq = 0

    def _emit(event_type: EventType, payload: dict[str, Any]) -> None:
        nonlocal seq
        cur_seq = seq
        seq += 1

        if event_type == "task_started":
            sha_short = str(payload.get("image_sha256", ""))[:12]
            detail = (
                f"sha256={sha_short} "
                f"force_deep={payload.get('force_deep')} "
                f"pipeline_version={payload.get('pipeline_version')}"
            )
        elif event_type == "node_start":
            detail = f"node={payload.get('node')}"
        elif event_type == "route_decision":
            detail = (
                f"route={payload.get('route')} "
                f'reason="{_one_line(payload.get("reason", ""))}" '
                f"skipped={payload.get('skipped_nodes', [])}"
            )
        elif event_type == "node_end":
            base = (
                f"node={payload.get('node')} "
                f"status={payload.get('status')} "
                f"elapsed_ms={payload.get('elapsed_ms')}"
            )
            if payload.get("error"):
                detail = f"{base} error={_one_line(payload.get('error'))}"
            elif payload.get("summary"):
                summary_str = json.dumps(payload["summary"], ensure_ascii=False)
                detail = f"{base} summary={summary_str}"
            else:
                detail = base
        elif event_type == "final":
            res = payload.get("result") or {}
            timing = res.get("timing") or {}
            detail = (
                f"label={res.get('label')} "
                f"fake_score={res.get('fake_score')} "
                f"route={res.get('route')} "
                f"cache_hit={res.get('cache_hit')} "
                f"degraded={res.get('degraded')} "
                f"total_ms={timing.get('total_ms')}"
            )
        elif event_type == "error":
            detail = (
                f"code={payload.get('code')} "
                f"message={_one_line(payload.get('message', ''))}"
            )
        else:
            detail = _one_line(payload)

        print(f"[event #{cur_seq}] {event_type} | {detail}", file=target, flush=True)

    return _emit


def _format_verdict_summary(verdict: Mapping[str, Any]) -> str:
    """将最终 `DetectionResult` 字典格式化为可读终端摘要。"""
    timing = verdict.get("timing") or {}
    cost = verdict.get("cost") or {}
    reasons = verdict.get("reasons") or []
    evidence = verdict.get("evidence") or []

    lines: list[str] = [
        "-" * 60,
        f"task_id          : {verdict.get('task_id')}",
        f"label            : {verdict.get('label')}",
        f"fake_score       : {verdict.get('fake_score')}",
        f"confidence       : {verdict.get('confidence')}",
        f"route            : {verdict.get('route')}",
        f"route_reason     : {verdict.get('route_reason')}",
        f"degraded         : {verdict.get('degraded')}",
        f"cache_hit        : {verdict.get('cache_hit')}",
        f"total_ms         : {timing.get('total_ms')} ms",
        (
            f"vlm_cost         : calls={cost.get('vlm_calls', 0)} "
            f"in={cost.get('input_tokens', 0)} out={cost.get('output_tokens', 0)} "
            f"est_usd={cost.get('est_cost_usd', 0.0)}"
        ),
        f"pipeline_version : {verdict.get('pipeline_version')}",
        f"report           : {verdict.get('report')}",
    ]
    if reasons:
        lines.append("reasons          :")
        for item in reasons:
            lines.append(
                f"  - [{item.get('source')}|w={item.get('weight')}] {item.get('text')}"
            )
    if evidence:
        lines.append("evidence         :")
        for item in evidence:
            lines.append(
                f"  - {item.get('type')}: {item.get('url')} ({item.get('note')})"
            )
    lines.append("-" * 60)
    return "\n".join(lines)


async def execute_detect(
    image_path: str | Path,
    *,
    force_deep: bool = False,
    use_cache: bool = True,
    settings: Settings | None = None,
    classifier: ClassifierProtocol | None = None,
    vlm: VLMClient | None = None,
    repo: DetectionRepoProtocol | None = None,
    graph: Any | None = None,
    emit: EmitCallback | None = None,
) -> dict[str, Any]:
    """执行单张本地图片的 CLI 鉴伪流程并返回 `DetectionResult` 字典。"""
    cfg = settings if settings is not None else Settings()
    target_path = Path(image_path)

    # 入口层提前校验文件存在性、格式与可解码性，避免损坏文件污染数据库任务记录
    images.get_image_info(target_path, max_side=cfg.max_image_side)
    sha256 = images.sha256_file(target_path)

    effective_repo: DetectionRepoProtocol | None = repo
    if use_cache and effective_repo is None:
        sqlite_repo = DetectionRepository(cfg.db_path)
        sqlite_repo.init()
        effective_repo = sqlite_repo

    effective_classifier: ClassifierProtocol = (
        classifier if classifier is not None else LazyLocalClassifier(cfg)
    )
    owns_vlm = vlm is None
    effective_vlm: VLMClient = vlm if vlm is not None else build_vlm_client(cfg)

    ctx = RunContext(
        emit=emit if emit is not None else _make_cli_emit(),
        classifier=effective_classifier,
        vlm=effective_vlm,
        gpu_sem=asyncio.Semaphore(1),
        repo=effective_repo,
        settings=cfg,
        use_cache=use_cache,
    )

    try:
        return await run_detection(
            ctx,
            target_path,
            sha256,
            force_deep=force_deep,
            use_cache=use_cache,
            graph=graph,
        )
    finally:
        if owns_vlm and hasattr(effective_vlm, "aclose"):
            await effective_vlm.aclose()


def build_arg_parser() -> argparse.ArgumentParser:
    """构造 `python -m app.cli` 参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="AIGC 图片鉴伪 Agent 命令行入口（脱离 FastAPI 独立运行）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    detect_parser = subparsers.add_parser(
        "detect",
        help="对单张本地图片执行鉴伪检测",
    )
    detect_parser.add_argument(
        "image",
        help="待检测本地图片路径（支持 JPEG / PNG / WEBP）",
    )
    detect_parser.add_argument(
        "--deep",
        action="store_true",
        help="强制走深度取证路径（跳过本地高置信短路，执行 ELA/FFT 与 VLM 审查）",
    )
    detect_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="禁用 SQLite 去重缓存（不读缓存也不写入数据库，对应 A7）",
    )
    detect_parser.add_argument(
        "--vlm-mode",
        choices=("live", "mock", "replay", "off"),
        default=None,
        help="临时覆盖环境变量中的 VLM_MODE（默认遵循配置）",
    )
    detect_parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="在 stdout 输出纯净 JSON 格式的最终 DetectionResult（事件流改输出至 stderr）",
    )
    detect_parser.add_argument(
        "--quiet",
        action="store_true",
        help="静默中间单行事件流，仅输出最终检测结果",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    classifier: ClassifierProtocol | None = None,
    vlm: VLMClient | None = None,
    repo: DetectionRepoProtocol | None = None,
    graph: Any | None = None,
) -> int:
    """CLI 主入口函数，成功返回 0，失败打印错误到 stderr 并返回 1。"""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command != "detect":
        parser.error(f"未知子命令: {args.command}")

    try:
        cfg = settings if settings is not None else Settings()
        if args.vlm_mode is not None:
            cfg = cfg.model_copy(update={"vlm_mode": args.vlm_mode})

        emit_cb: EmitCallback
        if args.quiet:
            emit_cb = lambda _et, _payload: None  # noqa: E731
        elif args.json_output:
            emit_cb = _make_cli_emit(sys.stderr)
        else:
            emit_cb = _make_cli_emit(sys.stdout)

        verdict = asyncio.run(
            execute_detect(
                args.image,
                force_deep=bool(args.deep),
                use_cache=not bool(args.no_cache),
                settings=cfg,
                classifier=classifier,
                vlm=vlm,
                repo=repo,
                graph=graph,
                emit=emit_cb,
            )
        )
    except (ImageToolError, DetectionError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.json_output:
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
    else:
        print(_format_verdict_summary(verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
