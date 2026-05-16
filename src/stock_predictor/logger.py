import inspect
import json
import logging
import os
from http import HTTPStatus
from typing import Any


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": self.formatTime(record, "%Y-%m-%d %H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        trace_id = getattr(record, "dd.trace_id", None)
        span_id = getattr(record, "dd.span_id", None)
        if trace_id:
            log_record["dd.trace_id"] = str(trace_id)
        if span_id:
            log_record["dd.span_id"] = str(span_id)
        return json.dumps(log_record)


class LogManager:
    @staticmethod
    def setup(level: str | None = None) -> None:
        level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
        try:
            names_map = logging.getLevelNamesMapping()
            log_level = names_map.get(level_name, logging.INFO)
        except Exception:
            log_level = logging.INFO

        root = logging.getLogger()
        for handler in root.handlers[:]:
            root.removeHandler(handler)

        root.setLevel(log_level)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(JsonLogFormatter())
        root.addHandler(console_handler)

        logging.getLogger("werkzeug").setLevel(logging.WARNING)

        logging.captureWarnings(True)


class AppLogger:
    def __init__(self, name: str):
        self.logger = logging.getLogger(name)

    def _log(
        self,
        level: str,
        message: str,
        status: HTTPStatus,
        request_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        try:
            caller_file = os.path.basename(inspect.stack()[2].filename)
        except Exception:
            caller_file = "unknown"

        if trace_id is None:
            trace_id = self._get_trace_id()

        log_data: dict[str, Any] = {
            "message": message,
            "status_code": status.value,
            "file": caller_file,
        }
        if request_id:
            log_data["request_id"] = request_id
        if trace_id:
            log_data["trace_id"] = trace_id

        getattr(self.logger, level)(json.dumps(log_data, ensure_ascii=True))

    def _get_trace_id(self) -> str | None:
        try:
            from ddtrace import tracer
        except Exception:
            return None

        span = tracer.current_span()
        if span is None:
            return None
        trace_id = getattr(span, "trace_id", None)
        if trace_id is None:
            return None
        return str(trace_id)

    def info(
        self,
        message: str,
        status: HTTPStatus = HTTPStatus.OK,
        request_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        self._log("info", message, status, request_id=request_id, trace_id=trace_id)

    def warning(
        self,
        message: str,
        status: HTTPStatus = HTTPStatus.BAD_REQUEST,
        request_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        self._log(
            "warning",
            message,
            status,
            request_id=request_id,
            trace_id=trace_id,
        )

    def error(
        self,
        message: str,
        status: HTTPStatus = HTTPStatus.INTERNAL_SERVER_ERROR,
        request_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        self._log(
            "error",
            message,
            status,
            request_id=request_id,
            trace_id=trace_id,
        )

    def exception(
        self,
        message: str,
        status: HTTPStatus = HTTPStatus.INTERNAL_SERVER_ERROR,
        request_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        self._log(
            "exception",
            message,
            status,
            request_id=request_id,
            trace_id=trace_id,
        )
