"""云端 VLM 视觉审查工具模块（叶子层，严禁反向依赖 Web/Graph/服务层框架）。

提供：
- `VLMError`：统一的 VLM 调用、超时、限流、解析或缓存未命中异常；
- `VLMClient`：异步 `review(path, sha256) -> VLMResult | None` 协议；
- 四种运行模式实现：
  - `LiveVLM`：基于阿里云百炼 OpenAI 兼容端点（默认 `qwen3-vl-plus`），复用
    `app.tools.images.downscale_for_vlm` 缩放编码；支持 `VLM_JSON_MODE` 开关、服务端 4xx 拒绝
    `response_format` 时自动去参重发（不计入重试次数）、剥离 Markdown 代码围栏、非法 JSON
    带纠正提示重试 1 次、断网/超时/限流/5xx 重试 1 次后抛出 `VLMError`；
  - `MockVLM`：基于输入文件 SHA-256 种子生成 100% 确定性的模拟 `VLMResult`（零成本，开发期默认）；
  - `ReplayVLM`：读取离线评测缓存 `vlm_cache/{sha256}_{prompt_variant}_{model}.json`，未命中或损坏时
    抛出 `VLMError`；
  - `OffVLM`：不调用 VLM，直接返回 `None`（用于 `agent_no_vlm` 消融实验，见 ARCHITECTURE A6）；
- `RecordingVLM(inner, cache_dir)`：透明包装任意 `VLMClient`，将有效 `VLMResult`（含 token 用量与
  原始 `latency_ms`）原子落盘至评测缓存目录。
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import openai
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.config import Settings
from app.schemas import PromptVariantType, VLMFinding, VLMResult
from app.tools import images

logger = logging.getLogger(__name__)

PROMPTS_DIR: Path = Path(__file__).resolve().parent.parent / "prompts"

# 非法 JSON 兜底重试的纠正提示词（显式包含 "JSON" 以兼容百炼 json_object 模式要求）
CORRECTION_PROMPT: str = (
    "上一次输出不是合法的 JSON 或不符合字段契约。请只输出合法 JSON 对象（严禁使用 ```json "
    "等 Markdown 代码围栏，严禁附加任何解释文字），必须严格包含以下字段："
    '"suspicion"（0.0 到 1.0 的浮点数）、'
    '"findings"（数组，每项含 category [仅限 lighting/hands/text/texture/geometry/other]、'
    "description [非空中文描述]、severity [仅限 low/medium/high]）、"
    '"summary"（一两句非空中文总结）。'
)

# 匹配闭合的三反引号 Markdown 代码块（如 ```json ... ``` 或 ``` ... ```）
_CLOSED_FENCE_RE: re.Pattern[str] = re.compile(
    r"```(?:[a-zA-Z0-9_-]+)?[ \t]*\r?\n?([\s\S]*?)\r?\n?```",
    re.IGNORECASE,
)
_OPEN_FENCE_PREFIX_RE: re.Pattern[str] = re.compile(
    r"^```(?:[a-zA-Z0-9_-]+)?[ \t]*\r?\n?",
    re.IGNORECASE,
)
_WINDOWS_UNSAFE_FILENAME_RE: re.Pattern[str] = re.compile(r'[<>:"/\\|?*]+')

# Mock 模式确定性候选发现项模板池
_MOCK_HIGH_FINDINGS: tuple[tuple[str, str, str], ...] = (
    ("hands", "手部边缘与关节过渡存在轻微结构粘连与比例失真", "high"),
    ("lighting", "主体高光方向与背景投射阴影方向存在局部不一致", "medium"),
    ("texture", "皮肤与背景高频纹理呈现过度平滑的合成涂抹质感", "high"),
    ("geometry", "远景建筑线条在遮挡衔接处存在轻微透视错位", "medium"),
    ("text", "背景细小字符笔画出现非自然粘连与伪字特征", "high"),
    ("other", "局部细节边缘呈现扩散生成模型常见的柔和伪影", "medium"),
)
_MOCK_AMBIGUOUS_FINDINGS: tuple[tuple[str, str, str], ...] = (
    ("texture", "局部高频细节略显平滑，可能由重压缩或降噪导致", "low"),
    ("lighting", "环境漫反射过渡偏柔和，但未见明显物理矛盾", "low"),
    ("geometry", "边缘细节略有涂抹感，需结合其他信号综合判断", "medium"),
    ("other", "画面整体自然，仅局部纹理存在轻微合成存疑特征", "low"),
)


class VLMError(RuntimeError):
    """云端 VLM 调用、解析或缓存读取失败统一异常（供上层节点捕获并触发降级）。"""


@runtime_checkable
class VLMClient(Protocol):
    """云端 VLM 审查客户端统一异步协议（对齐 ARCHITECTURE §6.2 与 A6）。"""

    async def review(
        self,
        path: str | Path,
        sha256: str | None = None,
    ) -> VLMResult | None:
        """审查单张本地图片并返回结构化 `VLMResult`；`OffVLM` 模式下返回 `None`。"""


class _RawVLMPayload(BaseModel):
    """对模型原始 JSON 文本的严格字段契约校验模型（缺失任一核心字段均触发纠正重试）。"""

    model_config = ConfigDict(extra="ignore")

    suspicion: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    findings: list[VLMFinding]
    summary: str = Field(min_length=1)

    @field_validator("summary")
    @classmethod
    def _summary_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("summary 不能为空白字符串")
        return cleaned


def load_prompt(
    prompt_version: str = "blind_v1",
    prompt_variant: PromptVariantType = "blind",
    *,
    prompts_dir: str | Path | None = None,
) -> str:
    """按 `PROMPT_VERSION` 从 `app/prompts/` 读取 UTF-8 提示词文本。"""
    ver = prompt_version.strip()
    if not ver:
        raise VLMError("prompt_version 不能为空")

    base_dir = Path(prompts_dir) if prompts_dir is not None else PROMPTS_DIR
    prompt_path=base_dir / f"vlm_{ver}.txt"
    if prompt_path.is_file():
        text = prompt_path.read_text(encoding="utf-8").strip()
        if not text:
            raise VLMError(f"VLM 提示词文件内容为空: {prompt_path}")
        return text

    searched = str(prompt_path)
    raise VLMError(f"已查找: {searched},未找到 VLM 提示词文件")


def strip_code_fences(raw_text: str) -> str:
    """剥离模型输出中可能包裹的三反引号 Markdown 代码围栏（如 ```json ... ```）。"""
    stripped = raw_text.strip()
    if not stripped:
        return ""
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    match = _CLOSED_FENCE_RE.search(stripped)
    if match is not None:
        return match.group(1).strip()

    if stripped.startswith("```"):
        without_open = _OPEN_FENCE_PREFIX_RE.sub("", stripped, count=1)
        return without_open.rstrip("`").strip()

    return stripped


def parse_vlm_output(
    raw_text: str,
    *,
    model: str,
    prompt_variant: PromptVariantType,
    input_tokens: int,
    output_tokens: int,
    latency_ms: int,
) -> VLMResult:
    """剥离代码围栏、解析 JSON 并校验构造 `VLMResult`；不合法时抛出 `ValueError`。"""
    cleaned = strip_code_fences(raw_text)
    if not cleaned:
        raise ValueError("VLM 返回内容为空")

    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"非法 JSON 语法: {exc}") from exc

    if not isinstance(decoded, dict):
        raise ValueError(f"VLM JSON 顶层必须为对象，实际为 {type(decoded).__name__}")

    payload = _RawVLMPayload.model_validate(decoded)
    return VLMResult(
        model=model,
        prompt_variant=prompt_variant,
        suspicion=payload.suspicion,
        findings=payload.findings,
        summary=payload.summary,
        input_tokens=max(0, input_tokens),
        output_tokens=max(0, output_tokens),
        latency_ms=max(0, latency_ms),
    )


def _sanitize_filename_part(value: str) -> str:
    """清理 Windows 文件名非法字符，对标准模型名（如 qwen3-vl-plus）保持原样。"""
    cleaned = _WINDOWS_UNSAFE_FILENAME_RE.sub("_", value.strip())
    return cleaned or "unknown"


def vlm_cache_path(
    cache_dir: str | Path,
    sha256: str,
    prompt_variant: str,
    model: str,
) -> Path:
    """按 SPEC §8.3 规范生成 VLM 缓存文件路径 `{sha256}_{prompt_variant}_{model}.json`。"""
    norm_sha = sha256.strip().lower()
    if not norm_sha:
        raise VLMError("缓存键 sha256 不能为空")
    safe_variant = _sanitize_filename_part(prompt_variant)
    safe_model = _sanitize_filename_part(model)
    return Path(cache_dir) / f"{norm_sha}_{safe_variant}_{safe_model}.json"


async def _resolve_sha256(path: str | Path, sha256: str | None) -> str:
    """优先使用调用方传入的 sha256；未传入时在工作线程流式计算文件 SHA-256。"""
    if sha256 is not None and sha256.strip():
        return sha256.strip().lower()
    return await asyncio.to_thread(images.sha256_file, path)


def _extract_status_code(exc: BaseException) -> int | None:
    """从 OpenAI SDK 或兼容 HTTP 异常中提取整数状态码。"""
    if isinstance(exc, openai.APIStatusError):
        return int(exc.status_code)
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    return None


def _is_retryable_request_error(exc: BaseException) -> bool:
    """判定异常是否属于需要网络重试 1 次的断网、超时、429 限流或 5xx 故障。"""
    if isinstance(
        exc,
        (
            openai.APITimeoutError,
            openai.APIConnectionError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True

    status_code = _extract_status_code(exc)
    if status_code is not None:
        return status_code == 429 or status_code >= 500

    # 兼容底层 httpx / httpx2 直接抛出的传输层与超时异常
    cls_names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(
        cls_names
        & {
            "TimeoutException",
            "ConnectError",
            "NetworkError",
            "TransportError",
            "RemoteProtocolError",
            "ReadError",
            "WriteError",
        }
    )


def _extract_message_text(response: Any) -> str:
    """从 OpenAI ChatCompletion 响应对象中提取文本内容。"""
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("VLM 响应缺少 choices 字段或 choices 为空")

    message = getattr(choices[0], "message", None)
    if message is None:
        raise ValueError("VLM 响应 choice 缺少 message 字段")

    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif hasattr(item, "text") and isinstance(item.text, str):
                parts.append(item.text)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _extract_usage_tokens(response: Any) -> tuple[int, int]:
    """从 OpenAI ChatCompletion 响应中提取 `(input_tokens, output_tokens)`。"""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    in_tok = getattr(usage, "prompt_tokens", 0) or 0
    out_tok = getattr(usage, "completion_tokens", 0) or 0
    return max(0, int(in_tok)), max(0, int(out_tok))


class LiveVLM:
    """阿里云百炼 OpenAI 兼容协议实网 VLM 客户端（对齐 SPEC §5.5 与 ARCHITECTURE §6.2）。"""

    mode: Literal["live"] = "live"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        json_mode: bool | None = None,
        prompt_variant: PromptVariantType | None = None,
        prompt_version: str | None = None,
        prompt_text: str | None = None,
        timeout_s: float | None = None,
        max_side: int | None = None,
        jpeg_q: int | None = None,
        client: Any | None = None,
        http_client: Any | None = None,
        retry_backoff_s: float = 0.1,
    ) -> None:
        cfg = settings or Settings()

        self._api_key: str = cfg.vlm_api_key if api_key is None else api_key
        self._base_url: str = (cfg.vlm_base_url if base_url is None else base_url).strip()
        self._model: str = (cfg.vlm_model if model is None else model).strip()
        self._json_mode: bool = cfg.vlm_json_mode if json_mode is None else bool(json_mode)
        self._prompt_variant: PromptVariantType = (
            cfg.vlm_prompt_variant if prompt_variant is None else prompt_variant
        )
        self._prompt_version: str = (
            cfg.prompt_version if prompt_version is None else prompt_version
        ).strip()
        self._timeout_s: float = float(cfg.vlm_timeout_s if timeout_s is None else timeout_s)
        self._max_side: int = int(cfg.vlm_max_side if max_side is None else max_side)
        self._jpeg_q: int = int(cfg.vlm_jpeg_q if jpeg_q is None else jpeg_q)
        self._retry_backoff_s: float = max(0.0, float(retry_backoff_s))

        if not self._model:
            raise VLMError("VLM_MODEL 不能为空")
        if self._timeout_s <= 0:
            raise VLMError(f"VLM_TIMEOUT_S 必须大于 0，当前为 {self._timeout_s}")

        self._prompt_text: str = (
            prompt_text
            if prompt_text is not None
            else load_prompt(self._prompt_version, self._prompt_variant)
        )

        self._client: Any | None = client
        self._owns_client: bool = client is None
        self._http_client: Any | None = http_client

    @property
    def model(self) -> str:
        """当前配置的云端 VLM 模型名。"""
        return self._model

    @property
    def json_mode(self) -> bool:
        """是否开启 `response_format={"type": "json_object"}`。"""
        return self._json_mode

    @property
    def prompt_variant(self) -> PromptVariantType:
        """当前提示词变体（`blind` / `informed`）。"""
        return self._prompt_variant

    def _get_or_create_client(self) -> Any:
        """懒加载构造 `max_retries=0` 的 `AsyncOpenAI`；未配置 Key 时在调用期抛 `VLMError`。"""
        if self._client is not None:
            return self._client

        cleaned_key = self._api_key.strip()
        if not cleaned_key:
            raise VLMError("VLM_API_KEY 未配置，无法执行 live 模式 VLM 调用")

        kwargs: dict[str, Any] = {
            "api_key": cleaned_key,
            "base_url": self._base_url,
            "timeout": self._timeout_s,
            "max_retries": 0,
        }
        if self._http_client is not None:
            kwargs["http_client"] = self._http_client

        self._client = openai.AsyncOpenAI(**kwargs)
        return self._client

    async def aclose(self) -> None:
        """关闭内部托管的异步 HTTP 客户端连接池。"""
        if self._owns_client and self._client is not None and hasattr(self._client, "close"):
            await self._client.close()
            self._client = None

    async def _request_once_with_retry(
        self,
        client: Any,
        messages: list[dict[str, Any]],
        *,
        use_json_mode: bool,
    ) -> tuple[Any, bool]:
        """发送单轮对话请求，内置 4xx 去 `response_format` 重发与断网/超时/5xx 1 次重试。"""
        effective_json_mode = use_json_mode
        network_attempts = 0
        max_network_retries = 1

        while True:
            req_kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": messages,
            }
            if effective_json_mode:
                req_kwargs["response_format"] = {"type": "json_object"}

            try:
                response = await client.chat.completions.create(**req_kwargs)
                return response, effective_json_mode
            except Exception as exc:
                status_code = _extract_status_code(exc)

                # 服务端 400/422 拒绝 response_format 参数时（排除 401/403 鉴权与权限异常）：
                # 记 warning 并移除该字段重发（不计入重试次数）
                if effective_json_mode and status_code in (400, 422):
                    logger.warning(
                        "VLM 服务端返回 HTTP %s 拒绝 response_format 参数，自动移除该字段重发: %s",
                        status_code,
                        exc,
                    )
                    effective_json_mode = False
                    continue

                # 断网、超时、429 限流或 5xx 服务端异常：重试 1 次后抛出 VLMError
                if _is_retryable_request_error(exc):
                    if network_attempts < max_network_retries:
                        network_attempts += 1
                        logger.warning(
                            "VLM 请求遇到瞬态异常 (%s: %s)，正在执行第 %d/%d 次重试",
                            type(exc).__name__,
                            exc,
                            network_attempts,
                            max_network_retries,
                        )
                        if self._retry_backoff_s > 0:
                            await asyncio.sleep(self._retry_backoff_s)
                        continue
                    raise VLMError(
                        f"VLM 请求在重试 {max_network_retries} 次后仍失败 "
                        f"({type(exc).__name__}): {exc}"
                    ) from exc

                raise VLMError(f"VLM 请求失败 ({type(exc).__name__}): {exc}") from exc

    async def review(
        self,
        path: str | Path,
        sha256: str | None = None,
    ) -> VLMResult:
        """缩放编码输入图片并调用云端 VLM，执行围栏剥离与 1 次非法 JSON 纠正重试。"""
        _ = sha256  # Live 模式实时审查图片内容，保留参数以严格对齐 VLMClient 协议
        t0 = time.perf_counter()
        client = self._get_or_create_client()

        jpeg_bytes = await asyncio.to_thread(
            images.downscale_for_vlm,
            path,
            self._max_side,
            self._jpeg_q,
        )
        b64_str = base64.b64encode(jpeg_bytes).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64_str}"

        base_messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": self._prompt_text},
                ],
            }
        ]

        total_in_tokens = 0
        total_out_tokens = 0
        current_json_mode = self._json_mode

        # 第 1 次生成尝试
        resp1, current_json_mode = await self._request_once_with_retry(
            client,
            base_messages,
            use_json_mode=current_json_mode,
        )
        in_tok1, out_tok1 = _extract_usage_tokens(resp1)
        total_in_tokens += in_tok1
        total_out_tokens += out_tok1

        try:
            raw_text1 = _extract_message_text(resp1)
            elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
            return parse_vlm_output(
                raw_text1,
                model=self._model,
                prompt_variant=self._prompt_variant,
                input_tokens=total_in_tokens,
                output_tokens=total_out_tokens,
                latency_ms=elapsed_ms,
            )
        except (ValueError, ValidationError) as first_parse_err:
            logger.warning(
                "VLM 首次输出未通过 JSON/Schema 校验 (%s)，带纠正提示重试 1 次",
                first_parse_err,
            )
            bad_reply = raw_text1 if "raw_text1" in locals() else ""

        # 非法 JSON / Schema 不合法：带纠正提示重试 1 次（JSON mode 开/关两种模式共用）
        retry_messages: list[dict[str, Any]] = [
            *base_messages,
            {"role": "assistant", "content": bad_reply},
            {"role": "user", "content": CORRECTION_PROMPT},
        ]
        resp2, _ = await self._request_once_with_retry(
            client,
            retry_messages,
            use_json_mode=current_json_mode,
        )
        in_tok2, out_tok2 = _extract_usage_tokens(resp2)
        total_in_tokens += in_tok2
        total_out_tokens += out_tok2

        try:
            raw_text2 = _extract_message_text(resp2)
            elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
            return parse_vlm_output(
                raw_text2,
                model=self._model,
                prompt_variant=self._prompt_variant,
                input_tokens=total_in_tokens,
                output_tokens=total_out_tokens,
                latency_ms=elapsed_ms,
            )
        except (ValueError, ValidationError) as second_parse_err:
            raise VLMError(
                f"VLM 输出在纠正重试 1 次后仍不是合法 VLMResult: {second_parse_err}"
            ) from second_parse_err


class MockVLM:
    """确定性 Mock VLM 客户端：基于图片 SHA-256 种子生成可复现假数据（零成本，开发期默认）。"""

    mode: Literal["mock"] = "mock"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        prompt_variant: PromptVariantType | None = None,
    ) -> None:
        cfg = settings or Settings()
        self._model: str = (cfg.vlm_model if model is None else model).strip() or "mock-vlm"
        self._prompt_variant: PromptVariantType = (
            cfg.vlm_prompt_variant if prompt_variant is None else prompt_variant
        )

    async def review(
        self,
        path: str | Path,
        sha256: str | None = None,
    ) -> VLMResult:
        """根据文件 SHA-256 返回完全确定性的 `VLMResult`，同一输入所有字段恒等。"""
        resolved_sha = await _resolve_sha256(path, sha256)
        seed_material = f"{resolved_sha}:{self._prompt_variant}:{self._model}"
        digest = hashlib.sha256(seed_material.encode("utf-8")).digest()

        suspicion = round(int.from_bytes(digest[:4], "big") / 0xFFFFFFFF, 4)

        findings: list[VLMFinding] = []
        if suspicion >= 0.65:
            count = 1 + (digest[4] % 2)
            start_idx = digest[5] % len(_MOCK_HIGH_FINDINGS)
            for offset in range(count):
                idx = (start_idx + offset) % len(_MOCK_HIGH_FINDINGS)
                cat, desc, sev = _MOCK_HIGH_FINDINGS[idx]
                findings.append(
                    VLMFinding(
                        category=cat,  # type: ignore[arg-type]
                        description=desc,
                        severity=sev,  # type: ignore[arg-type]
                    )
                )
            summary = "Mock 盲审：画面存在多处疑似 AI 合成的局部结构与纹理异常。"
        elif suspicion <= 0.35:
            summary = "Mock 盲审：画面光影透视与材质细节自然，未发现明显 AI 生成破绽。"
        else:
            cat, desc, sev = _MOCK_AMBIGUOUS_FINDINGS[digest[4] % len(_MOCK_AMBIGUOUS_FINDINGS)]
            findings.append(
                VLMFinding(
                    category=cat,  # type: ignore[arg-type]
                    description=desc,
                    severity=sev,  # type: ignore[arg-type]
                )
            )
            summary = "Mock 盲审：局部细节存在轻微模糊或平滑特征，真伪特征尚不显著。"

        return VLMResult(
            model=self._model,
            prompt_variant=self._prompt_variant,
            suspicion=suspicion,
            findings=findings,
            summary=summary,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
        )


class ReplayVLM:
    """离线评测回放 VLM 客户端：从 `vlm_cache/` 读取录制缓存，未命中时抛出 `VLMError`。"""

    mode: Literal["replay"] = "replay"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        settings: Settings | None = None,
        model: str | None = None,
        prompt_variant: PromptVariantType | None = None,
    ) -> None:
        cfg = settings or Settings()
        self._cache_dir: Path = (
            Path(cache_dir) if cache_dir is not None else (cfg.eval_dir / "vlm_cache")
        )
        self._model: str = (cfg.vlm_model if model is None else model).strip()
        self._prompt_variant: PromptVariantType = (
            cfg.vlm_prompt_variant if prompt_variant is None else prompt_variant
        )
        if not self._model:
            raise VLMError("ReplayVLM 的 model 配置不能为空")

    @property
    def cache_dir(self) -> Path:
        """当前回放读取的 VLM 缓存目录。"""
        return self._cache_dir

    def _read_cached_result(self, target_file: Path) -> VLMResult:
        """同步读取并校验单个缓存 JSON 文件。"""
        if not target_file.is_file():
            raise VLMError(f"VLM 回放缓存未命中: {target_file}")

        try:
            raw_text = target_file.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            if isinstance(data, dict) and isinstance(data.get("result"), dict) and (
                "suspicion" not in data
            ):
                data = data["result"]
            return VLMResult.model_validate(data)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise VLMError(f"VLM 回放缓存文件损坏或格式非法 ({target_file}): {exc}") from exc

    async def review(
        self,
        path: str | Path,
        sha256: str | None = None,
    ) -> VLMResult:
        """按 `{sha256}_{prompt_variant}_{model}.json` 读取缓存并保留原始 `latency_ms` 与 token。"""
        resolved_sha = await _resolve_sha256(path, sha256)
        target_file = vlm_cache_path(
            self._cache_dir,
            resolved_sha,
            self._prompt_variant,
            self._model,
        )
        return await asyncio.to_thread(self._read_cached_result, target_file)


class OffVLM:
    """禁用 VLM 客户端（对应 `VLM_MODE=off` / `agent_no_vlm`，见 ARCHITECTURE A6）。"""

    mode: Literal["off"] = "off"

    async def review(
        self,
        path: str | Path,
        sha256: str | None = None,
    ) -> None:
        """不发起任何 VLM 调用，直接返回 `None`（上层节点据此标记 `skipped` 且不计入 `errors`）。"""
        _ = (path, sha256)
        return None


class RecordingVLM:
    """评测缓存录制装饰器：调用内层 `VLMClient` 并将返回的 `VLMResult` 原子写入 `cache_dir`。"""

    def __init__(self, inner: VLMClient, cache_dir: str | Path) -> None:
        self._inner: VLMClient = inner
        self._cache_dir: Path = Path(cache_dir)

    @property
    def mode(self) -> str:
        """透传内层客户端模式标识。"""
        return str(getattr(self._inner, "mode", "live"))

    @property
    def cache_dir(self) -> Path:
        """录制缓存输出目录。"""
        return self._cache_dir

    def _write_cache_atomic(self, target_file: Path, sha256: str, result: VLMResult) -> None:
        """使用同目录临时文件 + `os.replace` 原子落盘 UTF-8 缓存 JSON。"""
        target_file.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "sha256": sha256,
            **result.model_dump(mode="json"),
        }
        serialized = json.dumps(record, ensure_ascii=False, indent=2)
        tmp_file = target_file.with_name(f".{target_file.name}.{os.getpid()}.tmp")
        try:
            tmp_file.write_text(serialized, encoding="utf-8")
            os.replace(tmp_file, target_file)
        finally:
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)

    async def review(
        self,
        path: str | Path,
        sha256: str | None = None,
    ) -> VLMResult | None:
        """委托内层执行审查，成功拿到 `VLMResult` 后写入 `{sha256}_{variant}_{model}.json`。"""
        resolved_sha = await _resolve_sha256(path, sha256)
        result = await self._inner.review(path, resolved_sha)
        if result is None:
            return None

        target_file = vlm_cache_path(
            self._cache_dir,
            resolved_sha,
            result.prompt_variant,
            result.model,
        )
        await asyncio.to_thread(self._write_cache_atomic, target_file, resolved_sha, result)
        return result


def build_vlm_client(
    settings: Settings | None = None,
    *,
    cache_dir: str | Path | None = None,
    record: bool = False,
) -> VLMClient:
    """按 `Settings.vlm_mode` 构造对应的 `VLMClient` 实例；`record=True` 时外包 `RecordingVLM`。"""
    cfg = settings or Settings()
    effective_cache_dir = (
        Path(cache_dir) if cache_dir is not None else (cfg.eval_dir / "vlm_cache")
    )

    client: VLMClient
    if cfg.vlm_mode == "live":
        client = LiveVLM(cfg)
    elif cfg.vlm_mode == "mock":
        client = MockVLM(cfg)
    elif cfg.vlm_mode == "replay":
        client = ReplayVLM(effective_cache_dir, settings=cfg)
    elif cfg.vlm_mode == "off":
        client = OffVLM()
    else:
        raise VLMError(f"不支持的 VLM_MODE: {cfg.vlm_mode!r}")

    if record:
        return RecordingVLM(client, effective_cache_dir)
    return client


# ---------------------------------------------------------------------------
# CLI 入口：用于单图审查与 T22 单次百炼 Live 验收（自动脱敏 API Key）
# ---------------------------------------------------------------------------


def _render_live_verification_markdown(
    *,
    image_path: Path,
    image_sha256: str,
    base_url: str,
    model: str,
    prompt_version: str,
    res_json_on: VLMResult,
    res_json_off: VLMResult,
) -> str:
    """渲染 T22 百炼实网验收记录 Markdown 文档（完全不含任何密钥信息）。"""
    now_str = datetime.now(UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    rel_img = image_path.as_posix()
    on_json = json.dumps(res_json_on.model_dump(mode="json"), ensure_ascii=False, indent=2)
    off_json = json.dumps(res_json_off.model_dump(mode="json"), ensure_ascii=False, indent=2)
    on_total = res_json_on.input_tokens + res_json_on.output_tokens
    off_total = res_json_off.input_tokens + res_json_off.output_tokens

    header = (
        "| `VLM_JSON_MODE` | 请求携带 `response_format` | `VLMResult` 校验 | "
        "`suspicion` | 发现项数 | `input_tokens` | `output_tokens` | 总 Tokens | `latency_ms` |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|\n"
    )
    row_on = (
        f"| `true`（开启） | `{{\"type\": \"json_object\"}}` | 通过 | "
        f"`{res_json_on.suspicion:.4f}` | `{len(res_json_on.findings)}` | "
        f"`{res_json_on.input_tokens}` | `{res_json_on.output_tokens}` | "
        f"`{on_total}` | `{res_json_on.latency_ms}` |\n"
    )
    row_off = (
        f"| `false`（关闭） | 未携带（仅靠 Prompt 约束） | 通过 | "
        f"`{res_json_off.suspicion:.4f}` | `{len(res_json_off.findings)}` | "
        f"`{res_json_off.input_tokens}` | `{res_json_off.output_tokens}` | "
        f"`{off_total}` | `{res_json_off.latency_ms}` |\n\n"
    )

    return (
        "# 云端 VLM 百炼实网验收记录（T22）\n\n"
        f"- **验收时间**：`{now_str}`\n"
        f"- **服务端点（`VLM_BASE_URL`）**：`{base_url}`\n"
        f"- **模型标识（`VLM_MODEL`）**：`{model}`\n"
        f"- **提示词版本（`PROMPT_VERSION`）**：`{prompt_version}`"
        f"（`app/prompts/vlm_{prompt_version}.txt`，含 `JSON` 关键字）\n"
        f"- **测试样本**：`{rel_img}`（SHA-256: `{image_sha256}`）\n"
        "- **凭证脱敏状态**：`VLM_API_KEY=[REDACTED]`"
        "（仅从本地环境变量 / `.env` 读取，未入库）\n\n"
        "## 1. `VLM_JSON_MODE` 开 / 关实测对比与 Token 用量\n\n"
        + header
        + row_on
        + row_off
        + "## 2. 结构化返回明细\n\n"
        "### 2.1 `VLM_JSON_MODE=true`\n\n"
        f"```json\n{on_json}\n```\n\n"
        "### 2.2 `VLM_JSON_MODE=false`\n\n"
        f"```json\n{off_json}\n```\n"
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.tools.vlm",
        description="VLM 视觉审查单图调试与 T22 百炼实网双模式（JSON mode 开/关）验收工具",
    )
    parser.add_argument("image", help="待审查的本地图片路径（JPEG / PNG / WEBP）")
    parser.add_argument(
        "--mode",
        choices=("live", "mock", "replay", "off"),
        default=None,
        help="覆盖 VLM_MODE（默认读取 Settings 配置）",
    )
    json_group = parser.add_mutually_exclusive_group()
    json_group.add_argument(
        "--json-mode",
        dest="json_mode",
        action="store_true",
        default=None,
        help="强制开启 VLM_JSON_MODE=true",
    )
    json_group.add_argument(
        "--no-json-mode",
        dest="json_mode",
        action="store_false",
        help="强制关闭 VLM_JSON_MODE=false",
    )
    json_group.add_argument(
        "--verify-both-json-modes",
        action="store_true",
        help="对同一张图依次执行 VLM_JSON_MODE=true 与 false 两次 live 调用并对比 token 用量",
    )
    parser.add_argument(
        "--write-doc",
        default=None,
        help="配合 --verify-both-json-modes 将脱敏验收报告写入指定 Markdown 路径",
    )
    return parser


async def _async_main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    image_path = Path(args.image)

    settings = Settings()
    img_sha = await asyncio.to_thread(images.sha256_file, image_path)

    if args.verify_both_json_modes:
        results: dict[bool, VLMResult] = {}
        for flag in (True, False):
            live_client = LiveVLM(settings, json_mode=flag)
            try:
                res = await live_client.review(image_path, img_sha)
            finally:
                await live_client.aclose()
            results[flag] = res
            print(
                f"[VLM Live] json_mode={flag} | model={res.model} | "
                f"suspicion={res.suspicion:.4f} | findings={len(res.findings)} | "
                f"input_tokens={res.input_tokens} | output_tokens={res.output_tokens} | "
                f"latency_ms={res.latency_ms} | api_key=[REDACTED]"
            )
            print(json.dumps(res.model_dump(mode="json"), ensure_ascii=False, indent=2))

        if args.write_doc:
            doc_path = Path(args.write_doc)
            doc_path.parent.mkdir(parents=True, exist_ok=True)
            md = _render_live_verification_markdown(
                image_path=image_path,
                image_sha256=img_sha,
                base_url=settings.vlm_base_url,
                model=settings.vlm_model,
                prompt_version=settings.prompt_version,
                res_json_on=results[True],
                res_json_off=results[False],
            )
            doc_path.write_text(md, encoding="utf-8")
            print(f"[VLM Live] 已写入脱敏验收报告: {doc_path.as_posix()}")
        return 0

    overrides: dict[str, Any] = {}
    if args.mode is not None:
        overrides["vlm_mode"] = args.mode
    if args.json_mode is not None:
        overrides["vlm_json_mode"] = args.json_mode
    if overrides:
        settings = settings.model_copy(update=overrides)

    client = build_vlm_client(settings)
    try:
        res = await client.review(image_path, img_sha)
    finally:
        if isinstance(client, LiveVLM):
            await client.aclose()

    print(
        f"[VLM] mode={settings.vlm_mode} | json_mode={settings.vlm_json_mode} | "
        f"sha256={img_sha[:12]}... | api_key=[REDACTED]"
    )
    if res is None:
        print("None (VLM_MODE=off)")
    else:
        print(json.dumps(res.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI 同步入口。"""
    try:
        return asyncio.run(_async_main(argv))
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
