from __future__ import annotations

from fastapi import FastAPI

from stock_predictor.infrastructure.monitoring.logging import configure_logging
from stock_predictor.infrastructure.monitoring.middleware import RequestTimingMiddleware
from stock_predictor.interfaces.api.error_handlers import register_exception_handlers
from stock_predictor.interfaces.api.routes import router


def create_app(log_level: str = "INFO") -> FastAPI:
    configure_logging(log_level)
    app = FastAPI(
        title="Stock Price Forecast API",
        version="0.1.0",
        description="API de previsao de precos de acoes com LSTM e arquitetura hexagonal.",
    )
    app.add_middleware(RequestTimingMiddleware)
    register_exception_handlers(app)
    app.include_router(router)
    return app
