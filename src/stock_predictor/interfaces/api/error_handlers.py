from __future__ import annotations

from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from stock_predictor.exceptions import (
    DataFetchError,
    InsufficientDataError,
    ModelNotFoundError,
    PreprocessingError,
    StockPredictorError,
    TrainingError,
    ValidationError,
)
from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("ExceptionHandler")


def register_exception_handlers(app: FastAPI) -> None:

    def _request_id(request: Request) -> str | None:
        return getattr(request.state, "request_id", None) or request.headers.get(
            "x-request-id"
        )

    @app.exception_handler(ValidationError)
    async def validation_error_handler(
        request: Request, exc: ValidationError
    ) -> JSONResponse:
        logger.warning(
            f"Validation error: {exc.message}",
            status=HTTPStatus.BAD_REQUEST,
            request_id=_request_id(request),
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": "Validation Error",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    @app.exception_handler(DataFetchError)
    async def data_fetch_error_handler(
        request: Request, exc: DataFetchError
    ) -> JSONResponse:
        logger.error(
            f"Data fetch error: {exc.message}",
            status=HTTPStatus.SERVICE_UNAVAILABLE,
            request_id=_request_id(request),
        )
        return JSONResponse(
            status_code=503,
            content={
                "error": "Data Fetch Error",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    @app.exception_handler(InsufficientDataError)
    async def insufficient_data_error_handler(
        request: Request, exc: InsufficientDataError
    ) -> JSONResponse:
        logger.warning(
            f"Insufficient data: {exc.message}",
            status=HTTPStatus.UNPROCESSABLE_ENTITY,
            request_id=_request_id(request),
        )
        return JSONResponse(
            status_code=422,
            content={
                "error": "Insufficient Data",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_error_handler(
        request: Request, exc: ModelNotFoundError
    ) -> JSONResponse:
        logger.warning(
            f"Model not found: {exc.message}",
            status=HTTPStatus.NOT_FOUND,
            request_id=_request_id(request),
        )
        return JSONResponse(
            status_code=404,
            content={
                "error": "Model Not Found",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    @app.exception_handler(TrainingError)
    async def training_error_handler(
        request: Request, exc: TrainingError
    ) -> JSONResponse:
        logger.error(
            f"Training error: {exc.message}",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
            request_id=_request_id(request),
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "Training Error",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    @app.exception_handler(PreprocessingError)
    async def preprocessing_error_handler(
        request: Request, exc: PreprocessingError
    ) -> JSONResponse:
        logger.error(
            f"Preprocessing error: {exc.message}",
            status=HTTPStatus.UNPROCESSABLE_ENTITY,
            request_id=_request_id(request),
        )
        return JSONResponse(
            status_code=422,
            content={
                "error": "Preprocessing Error",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    @app.exception_handler(StockPredictorError)
    async def stock_predictor_error_handler(
        request: Request, exc: StockPredictorError
    ) -> JSONResponse:
        logger.error(
            f"Application error: {exc.message}",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
            request_id=_request_id(request),
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "Application Error",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception(
            "Unhandled exception",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
            request_id=_request_id(request),
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal Server Error",
                "error_code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred",
            },
        )
