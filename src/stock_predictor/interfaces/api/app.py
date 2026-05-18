from __future__ import annotations

from http import HTTPStatus

from fastapi import FastAPI

from stock_predictor.infrastructure.monitoring.logging import (
    configure_logging,
    get_logger,
)
from stock_predictor.infrastructure.monitoring.middleware import RequestTimingMiddleware
from stock_predictor.interfaces.api.error_handlers import register_exception_handlers
from stock_predictor.interfaces.api.routes import router

logger = get_logger("APIApp")


def create_app(log_level: str = "INFO") -> FastAPI:
    configure_logging(log_level)
    logger.info("create_app called", status=HTTPStatus.OK)
    app = FastAPI(
        title="Stock Price Forecast API",
        version="0.1.0",
        description="API de previsao de precos de acoes com LSTM e arquitetura hexagonal.",
    )
    app.add_middleware(RequestTimingMiddleware)
    register_exception_handlers(app)
    app.include_router(router)
    return app
