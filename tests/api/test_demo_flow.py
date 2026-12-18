"""API、SSE 实时流与静态资源端到端冒烟测试（覆盖 T51–T54 核心演示链路）。"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.tools.vlm import MockVLM


def _make_png_bytes(
    size: tuple[int, int] = (96, 96),
    color: tuple[int, int, int] = (40, 120, 200),
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _parse_sse_events(raw_text: str) -> list[dict[str, Any]]:
    """解析 SSE 文本流为 `{id, event, data}` 列表。"""
    events: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for line in raw_text.splitlines():
        if not line.strip():
            if cur:
                events.append(cur)
                cur = {}
            continue
        if line.startswith(":"):
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            v = v.lstrip(" ")
            if k == "data":
                cur["data"] = json.loads(v)
            else:
                cur[k] = v
    if cur:
        events.append(cur)
    return events


@pytest.mark.asyncio
async def test_demo_end_to_end_upload_sse_artifacts_and_errors(
    tmp_path: Path,
    fake_classifier_factory: Any,
) -> None:
    """验证 /healthz、/、上传校验（413/415/422）、202、SSE 全序、Last-Event-ID 重放与证据图访问。"""
    settings = Settings(
        data_dir=tmp_path / "data",
        vlm_mode="mock",
        max_upload_mb=1,
        max_image_side=512,
    )
    fake_clf = fake_classifier_factory(fake_prob=0.55)
    fastapi_app = create_app(
        settings=settings,
        classifier=fake_clf,
        vlm=MockVLM(settings),
        skip_warmup=True,
    )

    async with fastapi_app.router.lifespan_context(fastapi_app):
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1) /healthz 与 / 首页
            hz = await client.get("/healthz")
            assert hz.status_code == 200
            hz_json = hz.json()
            assert hz_json["status"] == "ok"
            assert hz_json["vlm_mode"] == "mock"
            assert hz_json["pipeline_version"].startswith("v")

            home = await client.get("/")
            assert home.status_code == 200
            assert "AIGC 图像鉴伪 Agent" in home.text

            # 2) 上传校验：415 非图片、422 损坏文件、413 超大文件
            r415 = await client.post(
                "/api/v1/detections",
                files={"file": ("note.txt", b"hello", "text/plain")},
            )
            assert r415.status_code == 415
            assert r415.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

            r422 = await client.post(
                "/api/v1/detections",
                files={"file": ("broken.png", b"not-a-valid-png", "image/png")},
            )
            assert r422.status_code == 422
            assert r422.json()["error"]["code"] == "INVALID_IMAGE"

            r413 = await client.post(
                "/api/v1/detections",
                files={"file": ("huge.png", b"x" * (1024 * 1024 + 10), "image/png")},
            )
            assert r413.status_code == 413
            assert r413.json()["error"]["code"] == "FILE_TOO_LARGE"

            # 3) 正常提交模糊区间图 → 走 deep 路径
            png_bytes = _make_png_bytes()
            r202 = await client.post(
                "/api/v1/detections",
                files={"file": ("sample.png", png_bytes, "image/png")},
                data={"force_deep": "false"},
            )
            assert r202.status_code == 202
            body = r202.json()
            task_id = body["task_id"]
            assert body["status"] == "queued"
            assert body["events_url"] == f"/api/v1/detections/{task_id}/events"

            # 4) 订阅 SSE 事件流，校验 seq 连续、事件齐全
            sse_resp = await client.get(body["events_url"])
            assert sse_resp.status_code == 200
            events = _parse_sse_events(sse_resp.text)
            assert len(events) >= 10
            seqs = [int(ev["id"]) for ev in events]
            assert seqs == list(range(len(events)))
            assert events[0]["event"] == "task_started"
            assert any(ev["event"] == "route_decision" for ev in events)
            assert events[-1]["event"] == "final"

            result = events[-1]["data"]["result"]
            assert result["task_id"] == task_id
            assert result["route"] == "deep"
            assert len(result["evidence"]) == 2

            # 5) 验证 Last-Event-ID 断线重放只补后续事件
            replay_resp = await client.get(
                body["events_url"],
                headers={"Last-Event-ID": str(len(events) - 2)},
            )
            assert replay_resp.status_code == 200
            replay_events = _parse_sse_events(replay_resp.text)
            assert len(replay_events) == 1
            assert replay_events[0]["event"] == "final"

            # 6) 查询 GET /api/v1/detections/{task_id} 与静态证据图 /artifacts/...
            res_get = await client.get(body["result_url"])
            assert res_get.status_code == 200
            assert res_get.json()["status"] == "succeeded"
            assert res_get.json()["result"]["task_id"] == task_id

            for ev_item in result["evidence"]:
                art_resp = await client.get(ev_item["url"])
                assert art_resp.status_code == 200
                assert art_resp.headers["content-type"].startswith("image/png")

            # 7) 未知 task 返回 404 JSON
            r404 = await client.get("/api/v1/detections/nonexistent-id")
            assert r404.status_code == 404
            assert r404.json()["error"]["code"] == "TASK_NOT_FOUND"
