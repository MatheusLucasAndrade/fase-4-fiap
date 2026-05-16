from __future__ import annotations

from stock_predictor.logger import AppLogger, LogManager


def configure_logging(level: str = "INFO") -> None:
    LogManager.setup(level)


def get_logger(name: str) -> AppLogger:
    return AppLogger(name)
