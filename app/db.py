"""SQLite 检测记录持久化与去重缓存仓储（叶子层，对齐 SPEC §7 与 ARCHITECTURE A3/§7.3）。

职责与约束：
1. 使用标准库 `sqlite3`（开启 `WAL` 日志模式），每次操作独立打开并在 `finally` 中显式关闭连接
   （规避 Windows 文件句柄残留锁），异步上下文由调用方用 `asyncio.to_thread` 包装；
2. 创建 `detections` 主表、`idx_cache` 联合索引及预留的 `feedback` 空表；
3. 同时提供面向 `RunContext.repo` 注入的 `DetectionRepository` 实例与模块级便捷函数
   （`init`、`insert`、`update`、`find_cached`、`get`、`list`）；
4. 严禁导入 `fastapi`、`starlette`、`langgraph`、`app.tools`、`app.graph`、
   `app.services` 或 `app.api`。
"""

from __future__ import annotations

import builtins
import json
import sqlite3
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Literal

from app.config import Settings
from app.schemas import DetectionResult, LabelType, RouteType

DetectionStatus = Literal["queued", "running", "succeeded", "failed"]
DbTarget = str | Path | Settings

VALID_STATUSES: Final[frozenset[str]] = frozenset({"queued", "running", "succeeded", "failed"})
_SQLITE_TIMEOUT_S: Final[float] = 30.0
_BUSY_TIMEOUT_MS: Final[int] = 5000

_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS detections (
  task_id          TEXT PRIMARY KEY,
  image_sha256     TEXT NOT NULL,
  force_deep       INTEGER NOT NULL,
  pipeline_version TEXT NOT NULL,
  status           TEXT NOT NULL,      -- queued|running|succeeded|failed
  label            TEXT,
  fake_score       REAL,
  route            TEXT,
  degraded         INTEGER,
  result_json      TEXT,
  error            TEXT,
  created_at       REAL NOT NULL,
  finished_at      REAL
);

CREATE INDEX IF NOT EXISTS idx_cache
  ON detections(image_sha256, force_deep, pipeline_version, status);

CREATE TABLE IF NOT EXISTS feedback (
  id               INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id          TEXT NOT NULL,
  user_label       TEXT NOT NULL,
  comment          TEXT,
  created_at       REAL NOT NULL,
  FOREIGN KEY (task_id) REFERENCES detections(task_id)
);
"""

_UNSET: Final[object] = object()
_builtin_list = builtins.list


def _resolve_db_path(target: DbTarget) -> Path:
    """将路径字符串、`Path` 或 `Settings` 统一解析为 SQLite 数据库文件路径。"""
    if isinstance(target, Settings):
        return target.db_path
    return Path(target)


def _validate_status(status: str) -> None:
    if status not in VALID_STATUSES:
        allowed = ", ".join(sorted(VALID_STATUSES))
        raise ValueError(f"非法检测任务状态 {status!r}（仅支持 {allowed}）")


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """打开短生命周期 SQLite 连接，配置 WAL 与 busy_timeout，提交事务并在退出时显式关闭。"""
    conn = sqlite3.connect(db_path, timeout=_SQLITE_TIMEOUT_S)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS};")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _serialize_result(
    result: DetectionResult | Mapping[str, Any] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """序列化 `DetectionResult` 或字典为 UTF-8 JSON 字符串，并返回字典供提取列快照。"""
    if result is None:
        return None, None

    payload = (
        result.model_dump(mode="json")
        if isinstance(result, DetectionResult)
        else dict(result)
    )
    return json.dumps(payload, ensure_ascii=False), payload


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """将 `detections` 表行转换为标准化 Python 字典（含反序列化后的 `result` 对象）。"""
    raw_json: str | None = row["result_json"]
    degraded_col: int | None = row["degraded"]
    return {
        "task_id": row["task_id"],
        "image_sha256": row["image_sha256"],
        "force_deep": bool(row["force_deep"]),
        "pipeline_version": row["pipeline_version"],
        "status": row["status"],
        "label": row["label"],
        "fake_score": row["fake_score"],
        "route": row["route"],
        "degraded": bool(degraded_col) if degraded_col is not None else None,
        "result_json": raw_json,
        "result": json.loads(raw_json) if raw_json is not None else None,
        "error": row["error"],
        "created_at": row["created_at"],
        "finished_at": row["finished_at"],
    }


class DetectionRepository:
    """SQLite 检测记录仓储实例（供 `RunContext.repo` 注入及服务层/CLI 调用）。"""

    def __init__(self, db_path: DbTarget) -> None:
        self.db_path: Path = _resolve_db_path(db_path)

    def init(self) -> str:
        """创建父目录、开启 WAL 模式并初始化 `detections` / `idx_cache` / `feedback` 表。

        返回 SQLite 实际生效的 `journal_mode`（文件库为 `'wal'`）。
        """
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with _connect(self.db_path) as conn:
            mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            journal_mode = str(mode_row[0]).lower() if mode_row else ""
            conn.executescript(_SCHEMA_SQL)
        return journal_mode

    def insert(
        self,
        *,
        task_id: str,
        image_sha256: str,
        pipeline_version: str,
        force_deep: bool = False,
        status: DetectionStatus = "running",
        label: LabelType | None = None,
        fake_score: float | None = None,
        route: RouteType | None = None,
        degraded: bool | None = None,
        result: DetectionResult | Mapping[str, Any] | None = None,
        error: str | None = None,
        created_at: float | None = None,
        finished_at: float | None = None,
    ) -> dict[str, Any]:
        """插入新检测任务记录并返回插入后的完整字典。"""
        _validate_status(status)
        serialized_json, payload = _serialize_result(result)

        resolved_label = label if label is not None else (payload.get("label") if payload else None)
        resolved_score = (
            fake_score
            if fake_score is not None
            else (payload.get("fake_score") if payload else None)
        )
        resolved_route = route if route is not None else (payload.get("route") if payload else None)
        resolved_degraded = (
            degraded if degraded is not None else (payload.get("degraded") if payload else None)
        )

        now = time.time()
        created_ts = now if created_at is None else float(created_at)
        finished_ts = (
            float(finished_at)
            if finished_at is not None
            else (now if status in {"succeeded", "failed"} else None)
        )

        with _connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO detections (
                    task_id, image_sha256, force_deep, pipeline_version, status,
                    label, fake_score, route, degraded, result_json, error,
                    created_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    image_sha256,
                    int(bool(force_deep)),
                    pipeline_version,
                    status,
                    resolved_label,
                    float(resolved_score) if resolved_score is not None else None,
                    resolved_route,
                    int(bool(resolved_degraded)) if resolved_degraded is not None else None,
                    serialized_json,
                    error,
                    created_ts,
                    finished_ts,
                ),
            )
            row = conn.execute(
                "SELECT * FROM detections WHERE task_id = ?",
                (task_id,),
            ).fetchone()

        assert row is not None
        return _row_to_dict(row)

    def update(
        self,
        task_id: str,
        *,
        status: DetectionStatus | object = _UNSET,
        label: LabelType | None | object = _UNSET,
        fake_score: float | None | object = _UNSET,
        route: RouteType | None | object = _UNSET,
        degraded: bool | None | object = _UNSET,
        result: DetectionResult | Mapping[str, Any] | None | object = _UNSET,
        error: str | None | object = _UNSET,
        finished_at: float | None | object = _UNSET,
    ) -> dict[str, Any] | None:
        """按 `task_id` 更新指定字段；若记录不存在则返回 `None`。"""
        if status is not _UNSET:
            _validate_status(str(status))

        updates: dict[str, Any] = {}
        payload: dict[str, Any] | None = None

        if result is not _UNSET:
            serialized_json, payload = _serialize_result(result)  # type: ignore[arg-type]
            updates["result_json"] = serialized_json

        if status is not _UNSET:
            updates["status"] = str(status)

        if label is not _UNSET:
            updates["label"] = label
        elif payload is not None and "label" in payload:
            updates["label"] = payload["label"]

        if fake_score is not _UNSET:
            updates["fake_score"] = float(fake_score) if fake_score is not None else None  # type: ignore[arg-type]
        elif payload is not None and payload.get("fake_score") is not None:
            updates["fake_score"] = float(payload["fake_score"])

        if route is not _UNSET:
            updates["route"] = route
        elif payload is not None and "route" in payload:
            updates["route"] = payload["route"]

        if degraded is not _UNSET:
            updates["degraded"] = int(bool(degraded)) if degraded is not None else None
        elif payload is not None and payload.get("degraded") is not None:
            updates["degraded"] = int(bool(payload["degraded"]))

        if error is not _UNSET:
            updates["error"] = error

        with _connect(self.db_path) as conn:
            existing = conn.execute(
                "SELECT * FROM detections WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if existing is None:
                return None

            if finished_at is not _UNSET:
                updates["finished_at"] = (
                    float(finished_at) if finished_at is not None else None  # type: ignore[arg-type]
                )
            elif (
                status in {"succeeded", "failed"}
                and existing["finished_at"] is None
            ):
                updates["finished_at"] = time.time()

            if updates:
                set_clause = ", ".join(f"{col} = ?" for col in updates)
                params = [*updates.values(), task_id]
                conn.execute(
                    f"UPDATE detections SET {set_clause} WHERE task_id = ?",
                    params,
                )

            updated_row = conn.execute(
                "SELECT * FROM detections WHERE task_id = ?",
                (task_id,),
            ).fetchone()

        assert updated_row is not None
        return _row_to_dict(updated_row)

    def find_cached(
        self,
        image_sha256: str,
        force_deep: bool,
        pipeline_version: str,
    ) -> dict[str, Any] | None:
        """按 SPEC §7 查询精确去重缓存。

        仅命中同一 `(image_sha256, force_deep, pipeline_version)` 且
        `status='succeeded'`、`degraded=0`、`result_json IS NOT NULL` 的记录；
        降级结果（`degraded=1`）或不同 `pipeline_version` 绝不命中。
        """
        with _connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT *
                FROM detections
                WHERE image_sha256 = ?
                  AND force_deep = ?
                  AND pipeline_version = ?
                  AND status = 'succeeded'
                  AND degraded = 0
                  AND result_json IS NOT NULL
                ORDER BY finished_at DESC, created_at DESC, rowid DESC
                LIMIT 1
                """,
                (image_sha256, int(bool(force_deep)), pipeline_version),
            ).fetchone()

        return _row_to_dict(row) if row is not None else None

    def get(self, task_id: str) -> dict[str, Any] | None:
        """按 `task_id` 获取单条检测记录；不存在时返回 `None`。"""
        with _connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM detections WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list(self, *, limit: int = 20, offset: int = 0) -> _builtin_list[dict[str, Any]]:
        """按创建时间倒序分页列出历史检测记录（支持 P1 `GET /detections`）。"""
        if limit < 0:
            raise ValueError(f"limit 不能为负数，当前为 {limit}")
        if offset < 0:
            raise ValueError(f"offset 不能为负数，当前为 {offset}")

        with _connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM detections
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


# ---------------------------------------------------------------------------
# 模块级便捷函数（与 DetectionRepository 方法一一对应）
# ---------------------------------------------------------------------------


def init(db_path: DbTarget) -> str:
    """初始化 SQLite 数据库（开启 WAL 并创建 `detections` / `idx_cache` / `feedback`）。"""
    return DetectionRepository(db_path).init()


def insert(
    db_path: DbTarget,
    *,
    task_id: str,
    image_sha256: str,
    pipeline_version: str,
    force_deep: bool = False,
    status: DetectionStatus = "running",
    label: LabelType | None = None,
    fake_score: float | None = None,
    route: RouteType | None = None,
    degraded: bool | None = None,
    result: DetectionResult | Mapping[str, Any] | None = None,
    error: str | None = None,
    created_at: float | None = None,
    finished_at: float | None = None,
) -> dict[str, Any]:
    """向指定数据库插入一条检测记录。"""
    return DetectionRepository(db_path).insert(
        task_id=task_id,
        image_sha256=image_sha256,
        pipeline_version=pipeline_version,
        force_deep=force_deep,
        status=status,
        label=label,
        fake_score=fake_score,
        route=route,
        degraded=degraded,
        result=result,
        error=error,
        created_at=created_at,
        finished_at=finished_at,
    )


def update(
    db_path: DbTarget,
    task_id: str,
    *,
    status: DetectionStatus | object = _UNSET,
    label: LabelType | None | object = _UNSET,
    fake_score: float | None | object = _UNSET,
    route: RouteType | None | object = _UNSET,
    degraded: bool | None | object = _UNSET,
    result: DetectionResult | Mapping[str, Any] | None | object = _UNSET,
    error: str | None | object = _UNSET,
    finished_at: float | None | object = _UNSET,
) -> dict[str, Any] | None:
    """按 `task_id` 更新指定数据库中的检测记录；不存在时返回 `None`。"""
    return DetectionRepository(db_path).update(
        task_id,
        status=status,
        label=label,
        fake_score=fake_score,
        route=route,
        degraded=degraded,
        result=result,
        error=error,
        finished_at=finished_at,
    )


def find_cached(
    db_path: DbTarget,
    image_sha256: str,
    force_deep: bool,
    pipeline_version: str,
) -> dict[str, Any] | None:
    """在指定数据库中查询精确去重缓存。"""
    return DetectionRepository(db_path).find_cached(
        image_sha256=image_sha256,
        force_deep=force_deep,
        pipeline_version=pipeline_version,
    )


def get(db_path: DbTarget, task_id: str) -> dict[str, Any] | None:
    """按 `task_id` 查询单条检测记录；不存在时返回 `None`。"""
    return DetectionRepository(db_path).get(task_id)


def list(
    db_path: DbTarget,
    *,
    limit: int = 20,
    offset: int = 0,
) -> _builtin_list[dict[str, Any]]:
    """分页查询历史检测记录列表。"""
    return DetectionRepository(db_path).list(limit=limit, offset=offset)
