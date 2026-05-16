from __future__ import annotations

from http import HTTPStatus
from time import perf_counter
from uuid import uuid4

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from stock_predictor.infrastructure.monitoring.logging import get_logger
from stock_predictor.infrastructure.monitoring.metrics import record_request


class RequestTimingMiddleware(BaseHTTPMiddleware):

    async def dispatch(self, request: Request, call_next):
        logger = get_logger("APIRequest")
        request_id = request.headers.get("x-request-id") or str(uuid4())
        request.state.request_id = request_id
        started_at = perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = (perf_counter() - started_at) * 1000.0
        response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.2f}"
        response.headers["X-Request-ID"] = request_id
        record_request(
            request.url.path, response.status_code, elapsed_ms, request.method
        )
        try:
            status = HTTPStatus(response.status_code)
        except ValueError:
            status = HTTPStatus.OK
        logger.info(
            "request method=%s path=%s status=%s duration_ms=%.2f"
            % (request.method, request.url.path, response.status_code, elapsed_ms),
            status=status,
            request_id=request_id,
        )
        return response
