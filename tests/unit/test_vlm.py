"""VLM 视觉审查工具（app/tools/vlm.py 与 app/prompts/vlm_blind_v1.txt）离线单元测试。"""

from __future__ import annotations

import ast
import base64
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from PIL import Image

from app.config import Settings
from app.schemas import VLMFinding, VLMResult
from app.tools import images
from app.tools.vlm import (
    CORRECTION_PROMPT,
    LiveVLM,
    MockVLM,
    OffVLM,
    RecordingVLM,
    ReplayVLM,
    VLMClient,
    VLMError,
    build_vlm_client,
    load_prompt,
    vlm_cache_path,
)
from app.tools.vlm import main as vlm_cli_main


def _make_sample_image(
    path: Path,
    size: tuple[int, int] = (320, 240),
    color: tuple[int, int, int] = (60, 120, 180),
) -> Path:
    """在临时目录生成测试图像文件。"""
    Image.new("RGB", size, color).save(path, format="JPEG", quality=92)
    return path


def _chat_completion_json(
    content: str,
    *,
    prompt_tokens: int = 1200,
    completion_tokens: int = 95,
    model: str = "qwen3-vl-plus",
) -> dict[str, Any]:
    """构造标准 OpenAI ChatCompletion JSON 响应体。"""
    return {
        "id": "chatcmpl-unit-test",
        "object": "chat.completion",
        "created": 1734000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _make_live_vlm_with_handler(
    handler: Callable[[httpx2.Request], httpx2.Response],
    *,
    json_mode: bool = True,
    max_side: int = 1024,
    jpeg_q: int = 85,
) -> tuple[LiveVLM, httpx2.AsyncClient]:
    """构建挂载离线 `httpx2.MockTransport` 的 `LiveVLM` 实例（完全不连外网）。"""
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    vlm = LiveVLM(
        Settings(_env_file=None),
        api_key="sk-offline-unit-test",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen3-vl-plus",
        json_mode=json_mode,
        max_side=max_side,
        jpeg_q=jpeg_q,
        http_client=http_client,
        retry_backoff_s=0.0,
    )
    return vlm, http_client


def test_prompt_file_exists_and_contains_json_keyword(tmp_path: Path) -> None:
    """vlm_blind_v1.txt 必须存在、UTF-8 可读，且显式包含 'JSON' 一词以满足百炼 JSON mode 前提。"""
    repo_root = Path(__file__).resolve().parents[2]
    prompt_file = repo_root / "app/prompts/vlm_blind_v1.txt"
    assert prompt_file.is_file()

    raw_text = prompt_file.read_text(encoding="utf-8")
    assert "JSON" in raw_text
    assert load_prompt("blind_v1", "blind") == raw_text.strip()

    with pytest.raises(VLMError, match="未找到 VLM 提示词文件"):
        load_prompt("non_existent_v99", "blind", prompts_dir=tmp_path)


async def test_vlm_client_protocol_factory_and_off_mode(tmp_path: Path) -> None:
    """四种客户端与 RecordingVLM 均符合 VLMClient 协议；OffVLM 直接返回 None。"""
    base_settings = Settings(_env_file=None, data_dir=tmp_path / "data")

    live = build_vlm_client(base_settings.model_copy(update={"vlm_mode": "live"}))
    mock = build_vlm_client(base_settings.model_copy(update={"vlm_mode": "mock"}))
    replay = build_vlm_client(base_settings.model_copy(update={"vlm_mode": "replay"}))
    off = build_vlm_client(base_settings.model_copy(update={"vlm_mode": "off"}))
    rec = build_vlm_client(base_settings.model_copy(update={"vlm_mode": "mock"}), record=True)

    assert isinstance(live, LiveVLM) and isinstance(live, VLMClient)
    assert isinstance(mock, MockVLM) and isinstance(mock, VLMClient)
    assert isinstance(replay, ReplayVLM) and isinstance(replay, VLMClient)
    assert isinstance(off, OffVLM) and isinstance(off, VLMClient)
    assert isinstance(rec, RecordingVLM) and isinstance(rec, VLMClient)

    sample = _make_sample_image(tmp_path / "off_sample.jpg")
    assert await off.review(sample) is None


async def test_live_vlm_reuses_downscale_for_vlm_and_keeps_source_immutable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiveVLM 读图与缩放必须复用 images.downscale_for_vlm，且不修改原图文件。"""
    src = _make_sample_image(tmp_path / "large.jpg", size=(1600, 1200))
    before_sha = images.sha256_file(src)

    calls: list[tuple[Path, int, int]] = []
    real_downscale = images.downscale_for_vlm

    def spy_downscale(path: str | Path, max_side: int = 1024, q: int = 85) -> bytes:
        calls.append((Path(path), max_side, q))
        return real_downscale(path, max_side=max_side, q=q)

    monkeypatch.setattr(images, "downscale_for_vlm", spy_downscale)

    captured_payloads: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        captured_payloads.append(json.loads(req.content.decode("utf-8")))
        reply = json.dumps({"suspicion": 0.12, "findings": [], "summary": "自然光学特征。"})
        return httpx2.Response(200, json=_chat_completion_json(reply))

    vlm, hc = _make_live_vlm_with_handler(handler, json_mode=True, max_side=512, jpeg_q=80)
    try:
        result = await vlm.review(src, before_sha)
    finally:
        await vlm.aclose()
        await hc.aclose()

    assert images.sha256_file(src) == before_sha
    assert calls == [(src, 512, 80)]
    assert result.suspicion == pytest.approx(0.12)

    # 校验发往服务端的 base64 Data URL 确实是缩放后的 JPEG
    msg_content = captured_payloads[0]["messages"][0]["content"]
    image_part = next(item for item in msg_content if item["type"] == "image_url")
    data_url: str = image_part["image_url"]["url"]
    assert data_url.startswith("data:image/jpeg;base64,")
    raw_jpeg = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw_jpeg)) as sent_img:
        assert sent_img.format == "JPEG"
        assert max(sent_img.size) == 512


@pytest.mark.parametrize("json_mode", [True, False])
async def test_live_vlm_json_mode_on_and_off_request_params(
    tmp_path: Path,
    json_mode: bool,
) -> None:
    """VLM_JSON_MODE 开启时必须发送 response_format={'type': 'json_object'}，关闭时不发送。"""
    src = _make_sample_image(tmp_path / "sample.jpg")
    captured_requests: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_requests.append(body)
        valid_output = json.dumps(
            {
                "suspicion": 0.86,
                "findings": [
                    {
                        "category": "hands",
                        "description": "右手出现六指结构畸变",
                        "severity": "high",
                    }
                ],
                "summary": "手部解剖结构存在明显 AI 合成破绽。",
            },
            ensure_ascii=False,
        )
        return httpx2.Response(
            200,
            json=_chat_completion_json(valid_output, prompt_tokens=1420, completion_tokens=118),
        )

    vlm, hc = _make_live_vlm_with_handler(handler, json_mode=json_mode)
    try:
        res = await vlm.review(src)
    finally:
        await vlm.aclose()
        await hc.aclose()

    assert len(captured_requests) == 1
    sent_body = captured_requests[0]
    assert sent_body["model"] == "qwen3-vl-plus"

    text_part = next(
        item for item in sent_body["messages"][0]["content"] if item["type"] == "text"
    )
    assert "JSON" in text_part["text"]

    if json_mode:
        assert sent_body.get("response_format") == {"type": "json_object"}
    else:
        assert "response_format" not in sent_body

    assert isinstance(res, VLMResult)
    assert res.model == "qwen3-vl-plus"
    assert res.prompt_variant == "blind"
    assert res.suspicion == pytest.approx(0.86)
    assert len(res.findings) == 1
    assert res.findings[0] == VLMFinding(
        category="hands",
        description="右手出现六指结构畸变",
        severity="high",
    )
    assert res.input_tokens == 1420
    assert res.output_tokens == 118
    assert res.latency_ms >= 0


@pytest.mark.parametrize("json_mode", [True, False])
async def test_strip_code_fences_works_in_both_json_modes(
    tmp_path: Path,
    json_mode: bool,
) -> None:
    """JSON mode 开与关两种模式下，返回带 ```json 代码围栏的合法 JSON 均应直接剥离成功且不重试。"""
    src = _make_sample_image(tmp_path / "fenced.jpg")
    call_count = 0

    def handler(_req: httpx2.Request) -> httpx2.Response:
        nonlocal call_count
        call_count += 1
        fenced_reply = (
            "下面是审查结果：\n"
            "```json\n"
            '{"suspicion": 0.25, "findings": [], "summary": "纹理与光影自然。"}\n'
            "```"
        )
        return httpx2.Response(200, json=_chat_completion_json(fenced_reply))

    vlm, hc = _make_live_vlm_with_handler(handler, json_mode=json_mode)
    try:
        res = await vlm.review(src)
    finally:
        await vlm.aclose()
        await hc.aclose()

    assert call_count == 1
    assert res.suspicion == pytest.approx(0.25)
    assert res.findings == []


@pytest.mark.parametrize("json_mode", [True, False])
@pytest.mark.parametrize(
    "bad_first_reply",
    [
        "这张图看起来像是 AI 生成的，因为手指不太自然。",
        '{"suspicion": 1.75, "findings": [], "summary": "越界分数"}',
        (
            '{"suspicion": 0.5, "findings": [{"category": "invalid_cat", '
            '"description": "x", "severity": "low"}], "summary": "非法枚举"}'
        ),
    ],
)
async def test_invalid_json_or_schema_retries_once_with_correction_prompt(
    tmp_path: Path,
    json_mode: bool,
    bad_first_reply: str,
) -> None:
    """JSON mode 开/关下遇到非法 JSON 或非法字段契约，均应带纠正提示重试 1 次并累加 token。"""
    src = _make_sample_image(tmp_path / "retry_json.jpg")
    captured_requests: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_requests.append(body)
        if len(captured_requests) == 1:
            return httpx2.Response(
                200,
                json=_chat_completion_json(
                    bad_first_reply,
                    prompt_tokens=1000,
                    completion_tokens=40,
                ),
            )
        corrected = '```json\n{"suspicion": 0.72, "findings": [], "summary": "修正后输出。"}\n```'
        return httpx2.Response(
            200,
            json=_chat_completion_json(corrected, prompt_tokens=1100, completion_tokens=50),
        )

    vlm, hc = _make_live_vlm_with_handler(handler, json_mode=json_mode)
    try:
        res = await vlm.review(src)
    finally:
        await vlm.aclose()
        await hc.aclose()

    assert len(captured_requests) == 2
    second_messages = captured_requests[1]["messages"]
    assert len(second_messages) == 3
    assert second_messages[1] == {"role": "assistant", "content": bad_first_reply}
    assert second_messages[2]["role"] == "user"
    assert second_messages[2]["content"] == CORRECTION_PROMPT
    assert "JSON" in second_messages[2]["content"]

    if json_mode:
        assert captured_requests[1].get("response_format") == {"type": "json_object"}
    else:
        assert "response_format" not in captured_requests[1]

    assert res.suspicion == pytest.approx(0.72)
    assert res.input_tokens == 2100
    assert res.output_tokens == 90


async def test_invalid_json_twice_raises_vlm_error(tmp_path: Path) -> None:
    """首次输出与 1 次纠正重试后仍为非法 JSON 时，必须停止重试并抛出 VLMError。"""
    src = _make_sample_image(tmp_path / "bad_twice.jpg")
    call_count = 0

    def handler(_req: httpx2.Request) -> httpx2.Response:
        nonlocal call_count
        call_count += 1
        return httpx2.Response(200, json=_chat_completion_json("still not a valid json"))

    vlm, hc = _make_live_vlm_with_handler(handler, json_mode=True)
    try:
        with pytest.raises(VLMError, match="纠正重试 1 次后仍不是合法 VLMResult"):
            await vlm.review(src)
    finally:
        await vlm.aclose()
        await hc.aclose()

    assert call_count == 2


async def test_4xx_rejecting_response_format_removes_param_and_resends_without_consuming_retry(
    tmp_path: Path,
) -> None:
    """服务端 4xx 拒绝 response_format 时应自动去参重发，且不消耗后续非法 JSON 的 1 次重试配额。"""
    src = _make_sample_image(tmp_path / "fallback_4xx.jpg")
    captured_requests: list[dict[str, Any]] = []
    non_rf_calls = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal non_rf_calls
        body = json.loads(req.content.decode("utf-8"))
        captured_requests.append(body)

        if "response_format" in body:
            return httpx2.Response(
                400,
                json={
                    "error": {
                        "message": "response_format is not supported for this model",
                        "type": "invalid_request_error",
                    }
                },
            )

        non_rf_calls += 1
        if non_rf_calls == 1:
            # 第一次去参重发故意返回非 JSON，验证仍保留 1 次 JSON 纠正重试机会
            return httpx2.Response(200, json=_chat_completion_json("非 JSON 首次输出"))

        ok_json = '{"suspicion": 0.61, "findings": [], "summary": "降级去参并纠正成功。"}'
        return httpx2.Response(200, json=_chat_completion_json(ok_json))

    vlm, hc = _make_live_vlm_with_handler(handler, json_mode=True)
    try:
        res = await vlm.review(src)
    finally:
        await vlm.aclose()
        await hc.aclose()

    assert len(captured_requests) == 3
    assert captured_requests[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in captured_requests[1]
    assert "response_format" not in captured_requests[2]
    assert res.suspicion == pytest.approx(0.61)


@pytest.mark.parametrize(
    "failure_kind",
    ["timeout", "disconnect", "http_503", "http_429"],
)
async def test_disconnect_timeout_and_5xx_retry_once_then_raise_vlm_error(
    tmp_path: Path,
    failure_kind: str,
) -> None:
    """断网、超时、429 限流或 5xx 异常均应精确重试 1 次（共 2 次尝试）后抛出 VLMError。"""
    src = _make_sample_image(tmp_path / f"err_{failure_kind}.jpg")
    attempts = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        if failure_kind == "timeout":
            raise httpx2.ReadTimeout("request timed out", request=req)
        if failure_kind == "disconnect":
            raise httpx2.ConnectError("network unreachable", request=req)
        if failure_kind == "http_503":
            return httpx2.Response(503, json={"error": {"message": "service unavailable"}})
        return httpx2.Response(429, json={"error": {"message": "rate limit exceeded"}})

    vlm, hc = _make_live_vlm_with_handler(handler, json_mode=True)
    try:
        with pytest.raises(VLMError, match="重试 1 次后仍失败"):
            await vlm.review(src)
    finally:
        await vlm.aclose()
        await hc.aclose()

    assert attempts == 2


async def test_transient_timeout_succeeds_on_retry(tmp_path: Path) -> None:
    """首次请求超时但重试 1 次成功时，应正常返回合法 VLMResult。"""
    src = _make_sample_image(tmp_path / "transient_timeout.jpg")
    attempts = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx2.ReadTimeout("first attempt timed out", request=req)
        ok_json = '{"suspicion": 0.33, "findings": [], "summary": "重试后恢复正常。"}'
        return httpx2.Response(200, json=_chat_completion_json(ok_json))

    vlm, hc = _make_live_vlm_with_handler(handler, json_mode=True)
    try:
        res = await vlm.review(src)
    finally:
        await vlm.aclose()
        await hc.aclose()

    assert attempts == 2
    assert res.suspicion == pytest.approx(0.33)


async def test_live_vlm_empty_api_key_raises_vlm_error_on_review(tmp_path: Path) -> None:
    """live 模式下未配置 VLM_API_KEY 时可正常实例化，但在调用 review() 时必须抛出 VLMError。"""
    src = _make_sample_image(tmp_path / "no_key.jpg")
    vlm = LiveVLM(Settings(_env_file=None, vlm_api_key=""), api_key="")
    with pytest.raises(VLMError, match="VLM_API_KEY"):
        await vlm.review(src)


async def test_mock_vlm_same_input_produces_identical_output(tmp_path: Path) -> None:
    """Mock 模式下同一输入（相同文件或相同字节拷贝）多次调用输出必须逐字段完全一致。"""
    img_a1 = _make_sample_image(tmp_path / "a1.jpg", color=(10, 80, 200))
    img_a2 = tmp_path / "a2_copy.jpg"
    img_a2.write_bytes(img_a1.read_bytes())
    img_b = _make_sample_image(tmp_path / "b_diff.jpg", color=(220, 40, 30))

    sha_a = images.sha256_file(img_a1)
    mock1 = MockVLM(Settings(_env_file=None))
    mock2 = MockVLM(Settings(_env_file=None))

    res1 = await mock1.review(img_a1)
    res2 = await mock1.review(img_a1, sha_a)
    res3 = await mock2.review(img_a2)
    res_other = await mock1.review(img_b)

    assert res1 == res2 == res3
    assert res1.model_dump() == res3.model_dump()
    assert res1.suspicion != res_other.suspicion


async def test_recording_and_replay_vlm_roundtrip_and_miss_error(tmp_path: Path) -> None:
    """RecordingVLM 规范落盘，ReplayVLM 无网还原原始耗时与 token，未命中或损坏抛 VLMError。"""
    cache_dir = tmp_path / "vlm_cache"
    src = _make_sample_image(tmp_path / "cache_me.jpg")
    img_sha = images.sha256_file(src)

    inner_calls = 0

    class _StubInnerVLM:
        mode = "live"

        async def review(self, path: str | Path, sha256: str | None = None) -> VLMResult:
            nonlocal inner_calls
            _ = (path, sha256)
            inner_calls += 1
            return VLMResult(
                model="qwen3-vl-plus",
                prompt_variant="blind",
                suspicion=0.91,
                findings=[
                    VLMFinding(
                        category="texture",
                        description="皮肤呈现明显蜡像平滑质感",
                        severity="high",
                    )
                ],
                summary="高度疑似扩散模型生成。",
                input_tokens=1530,
                output_tokens=142,
                latency_ms=3480,
            )

    recorder = RecordingVLM(_StubInnerVLM(), cache_dir)
    recorded = await recorder.review(src)
    assert recorded is not None
    assert inner_calls == 1

    expected_file = vlm_cache_path(cache_dir, img_sha, "blind", "qwen3-vl-plus")
    assert expected_file.name == f"{img_sha}_blind_qwen3-vl-plus.json"
    assert expected_file.is_file()

    replayer = ReplayVLM(cache_dir, settings=Settings(_env_file=None))
    replayed = await replayer.review(src)
    assert replayed == recorded
    assert replayed.latency_ms == 3480
    assert replayed.input_tokens == 1530
    assert replayed.output_tokens == 142

    # 缓存未命中必须抛 VLMError
    uncached = _make_sample_image(tmp_path / "uncached.jpg", color=(1, 2, 3))
    with pytest.raises(VLMError, match="未命中"):
        await replayer.review(uncached)

    # 损坏的缓存文件同样抛 VLMError
    corrupted_sha = "f" * 64
    corrupted_file = vlm_cache_path(cache_dir, corrupted_sha, "blind", "qwen3-vl-plus")
    corrupted_file.write_text("{not-json", encoding="utf-8")
    with pytest.raises(VLMError, match="损坏或格式非法"):
        await replayer.review(src, corrupted_sha)

    # RecordingVLM 包装 OffVLM 时返回 None 且不生成多余文件
    off_recorder = RecordingVLM(OffVLM(), tmp_path / "empty_cache")
    assert await off_recorder.review(src) is None
    assert not (tmp_path / "empty_cache").exists()


def test_cli_verify_both_json_modes_writes_redacted_doc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --verify-both-json-modes --write-doc 应依次验证开/关两种模式并生成脱敏报告。"""
    src = _make_sample_image(tmp_path / "cli_smoke.jpg")
    doc_out = tmp_path / "docs" / "vlm_live_verification.md"
    seen_flags: list[bool] = []

    async def fake_review(
        self: LiveVLM,
        path: str | Path,
        sha256: str | None = None,
    ) -> VLMResult:
        _ = (path, sha256)
        seen_flags.append(self.json_mode)
        return VLMResult(
            model=self.model,
            prompt_variant=self.prompt_variant,
            suspicion=0.92 if self.json_mode else 0.89,
            findings=[],
            summary="离线打桩验证 CLI 双模式报告生成。",
            input_tokens=1350 if self.json_mode else 1340,
            output_tokens=88 if self.json_mode else 96,
            latency_ms=2100,
        )

    monkeypatch.setenv("VLM_API_KEY", "sk-super-secret-do-not-leak")
    monkeypatch.setattr(LiveVLM, "review", fake_review)

    exit_code = vlm_cli_main(
        [
            str(src),
            "--verify-both-json-modes",
            "--write-doc",
            str(doc_out),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert seen_flags == [True, False]
    assert doc_out.is_file()

    doc_text = doc_out.read_text(encoding="utf-8")
    assert "1350" in doc_text and "1340" in doc_text
    assert "sk-super-secret-do-not-leak" not in doc_text
    assert "sk-super-secret-do-not-leak" not in captured.out


def test_vlm_module_respects_leaf_layer_imports() -> None:
    """app/tools/vlm.py 作为叶子层，严禁反向依赖上层或 Web/Graph 框架。"""
    repo_root = Path(__file__).resolve().parents[2]
    target = repo_root / "app/tools/vlm.py"
    tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    forbidden_roots = {"fastapi", "starlette", "langgraph"}
    forbidden_prefixes = ("app.graph", "app.services", "app.api")
    _ = openai  # 显式确认 openai 属于允许的叶子层 SDK

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
                assert not alias.name.startswith(forbidden_prefixes)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots
            assert not node.module.startswith(forbidden_prefixes)


async def test_conftest_failing_vlm_and_mock_vlm_fixtures(
    failing_vlm: VLMClient,
    mock_vlm: MockVLM,
    rgb_jpeg_img: Path,
) -> None:
    """验证 conftest.py 中 FailingVLM 与 MockVLM 夹具符合 VLMClient 协议且异常行为符合预期。"""
    assert isinstance(failing_vlm, VLMClient)
    assert isinstance(mock_vlm, VLMClient)

    with pytest.raises(VLMError, match="simulated VLM failure"):
        await failing_vlm.review(rgb_jpeg_img, "abc123")
    assert getattr(failing_vlm, "calls", None) == [(rgb_jpeg_img, "abc123")]

    mock_res = await mock_vlm.review(rgb_jpeg_img)
    assert isinstance(mock_res, VLMResult)
    assert await mock_vlm.review(rgb_jpeg_img) == mock_res

