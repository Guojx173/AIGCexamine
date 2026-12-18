"""离线评测主入口（`python -m eval.run`，对齐 SPEC §8.4 与 ARCHITECTURE §10）。

用法示例：
    uv run python -m eval.run --split dev --modes local_only,vlm_only --vlm live
    uv run python -m eval.run --split dev --modes agent,agent_no_vlm --vlm replay
    uv run python -m eval.run --split test --modes local_only,vlm_only,agent --vlm replay
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from app.config import Settings, pipeline_version
from app.tools.local_classifier import LocalClassifier
from eval.modes import (
    VALID_MODES,
    EvalMode,
    EvalVlmKind,
    build_eval_vlm,
    load_manifest,
    run_mode,
)
from eval.report import render_summary_markdown

logger = logging.getLogger(__name__)


def _get_git_status() -> tuple[str, bool]:
    """读取当前仓库 git commit sha 与工作区是否 dirty。"""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return sha or "unknown", bool(dirty_out)
    except Exception:
        return "unknown", False


def _parse_modes(raw: str) -> list[EvalMode]:
    modes: list[EvalMode] = []
    for item in raw.replace(" ", ",").split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if cleaned not in VALID_MODES:
            raise ValueError(f"不支持的模式 {cleaned!r}，可选: {', '.join(VALID_MODES)}")
        modes.append(cleaned)  # type: ignore[arg-type]
    if not modes:
        raise ValueError("至少需要指定一个评测模式")
    return modes


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AIGC 图像鉴伪 Agent 离线评测入口")
    parser.add_argument(
        "--manifest",
        default="data/eval/manifest.csv",
        help="manifest.csv 路径（默认 data/eval/manifest.csv）",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="dev",
        help="评测切分（默认 dev）",
    )
    parser.add_argument(
        "--modes",
        default="local_only,vlm_only,agent,agent_no_vlm",
        help="逗号分隔的评测模式列表",
    )
    parser.add_argument(
        "--vlm",
        choices=("live", "replay", "mock", "off"),
        default="replay",
        help="VLM 执行模式（live 自动录制缓存，replay 零成本回放）",
    )
    parser.add_argument(
        "--force-deep-all",
        action="store_true",
        help="agent / agent_no_vlm 模式下强制全部样本走深路径",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="VLM 并发数（默认 4，本地 GPU 始终由 Semaphore(1) 串行保护）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="仅跑前 N 条样本（调试用）",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="结果输出目录（默认 eval/results/<timestamp>）",
    )
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help="live 模式下忽略已有 VLM 缓存强制重新调用",
    )
    parser.add_argument(
        "--i-know",
        action="store_true",
        help="覆盖 data/eval/.test_lock 冻结保护（仅在明确知晓风险时使用）",
    )
    return parser


async def _run_async(args: argparse.Namespace) -> Path:
    settings = Settings()
    modes = _parse_modes(args.modes)
    split: Literal["dev", "test", "all"] = args.split
    vlm_kind: EvalVlmKind = args.vlm

    # test 冻结保护（SPEC §8.4）
    test_lock = settings.eval_dir / ".test_lock"
    if split == "test" and test_lock.exists() and not args.i_know:
        raise RuntimeError(
            f"检测到冻结锁 {test_lock}，拒绝重复运行 test 集（如确需重跑请显式传 --i-know）"
        )

    samples = load_manifest(args.manifest, split=split, limit=args.limit)
    if not samples:
        raise RuntimeError(f"在 {args.manifest} 中未找到 split={split!r} 的任何样本")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (Path("eval/results") / timestamp)
    out_dir.mkdir(parents=True, exist_ok=True)

    git_sha, git_dirty = _get_git_status()
    if git_dirty:
        print("[warn] 检测到当前 git 工作区存在未提交改动 (dirty)", file=sys.stderr)

    pv = pipeline_version(settings)
    config_meta: dict[str, Any] = {
        "timestamp": timestamp,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "pipeline_version": pv,
        "pipeline_config": settings.to_pipeline_config().to_dict(),
        "manifest": str(args.manifest),
        "split": split,
        "sample_count": len(samples),
        "modes": modes,
        "vlm_mode": vlm_kind,
        "force_deep_all": bool(args.force_deep_all),
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    need_classifier = any(m in {"local_only", "agent", "agent_no_vlm"} for m in modes)
    need_vlm = any(m in {"vlm_only", "agent"} for m in modes)

    classifier = LocalClassifier.from_settings(settings).load() if need_classifier else None
    if classifier is not None:
        classifier.warmup()
    vlm = (
        build_eval_vlm(
            settings,
            vlm_kind,
            overwrite_cache=bool(args.overwrite_cache),
        )
        if need_vlm
        else None
    )

    jsonl_path = out_dir / "per_sample.jsonl"
    all_records: list[dict[str, Any]] = []

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as out_fh:
        for mode in modes:
            print(f"[eval] 开始运行 mode={mode} split={split} n={len(samples)} vlm={vlm_kind}")
            done_cnt = 0

            def _on_record(rec: dict[str, Any], _mode: str = mode) -> None:
                nonlocal done_cnt
                done_cnt += 1
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_fh.flush()
                if done_cnt % 20 == 0 or done_cnt == len(samples):
                    print(f"  [{_mode}] 进度 {done_cnt}/{len(samples)}", flush=True)

            mode_records = await run_mode(
                mode,
                samples,
                settings=settings,
                classifier=classifier,
                vlm=vlm,
                vlm_kind=vlm_kind,
                force_deep_all=bool(args.force_deep_all),
                concurrency=args.concurrency,
                on_record=_on_record,
            )
            all_records.extend(mode_records)

    summary_md = render_summary_markdown(all_records, config_meta)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    if split == "test" and not test_lock.exists():
        test_lock.parent.mkdir(parents=True, exist_ok=True)
        test_lock.write_text(
            json.dumps({"timestamp": timestamp, "git_sha": git_sha, "out_dir": str(out_dir)}),
            encoding="utf-8",
        )

    print(f"[eval] 完成！结果目录: {out_dir}")
    print(f"  - per_sample.jsonl: {jsonl_path}")
    print(f"  - summary.md      : {out_dir / 'summary.md'}")
    return out_dir


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    asyncio.run(_run_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
