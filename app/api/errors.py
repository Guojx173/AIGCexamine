"""FastAPI 统一错误模型与全局异常处理器（Entry 层，对齐 SPEC §6.2）。"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

__all__ = [
    "APIError",
    "error_body",
    "register_error_handlers",
]


class APIError(Exception):
    """业务层主动抛出的结构化 HTTP 错误，统一序列化为 SPEC §6.2 错误体。"""

    def __init__(self, code: str, http_status: int, message: str) -> None:
        self.code: str = code
        self.http_status: int = int(http_status)
        self.message: str = message
        super().__init__(message)


def error_body(code: str, message: str) -> dict[str, Any]:
    """构造 SPEC §6.2 约定的统一错误响应体。"""
    return {"error": {"code": code, "message": message}}


def register_error_handlers(app: FastAPI) -> None:
    """向 FastAPI 实例注册统一异常处理器（APIError / HTTP / 校验 / 兜底 500）。"""

    @app.exception_handler(APIError)
    async def _handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.http_status,
            content=error_body(exc.code, exc.message),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        msg = str(first.get("msg") or "invalid request parameters")
        return JSONResponse(
            status_code=422,
            content=error_body("INVALID_REQUEST", msg),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        code_map = {
            404: "NOT_FOUND",
            405: "METHOD_NOT_ALLOWED",
            413: "FILE_TOO_LARGE",
            415: "UNSUPPORTED_MEDIA_TYPE",
            422: "INVALID_IMAGE",
        }
        code = code_map.get(exc.status_code, "HTTP_ERROR")
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(code, detail),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception(
            "未捕获异常 path=%s method=%s err=%s",
            request.url.path,
            request.method,
            exc,
        )
        return JSONResponse(
            status_code=500,
            content=error_body("INTERNAL", "internal server error"),
        )
