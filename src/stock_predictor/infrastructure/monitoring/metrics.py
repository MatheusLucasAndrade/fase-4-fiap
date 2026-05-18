from __future__ import annotations

import os
import resource
import threading
from collections import defaultdict
from http import HTTPStatus
from time import process_time
from typing import Any

from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("Metrics")

_lock = threading.Lock()
_request_count = 0
_total_duration_ms = 0.0
_status_counts: dict[str, int] = defaultdict(int)
_path_counts: dict[str, int] = defaultdict(int)


def record_request(
    path: str, status_code: int, duration_ms: float, method: str
) -> None:
    global _request_count, _total_duration_ms
    with _lock:
        _request_count += 1
        _total_duration_ms += duration_ms
        _status_counts[str(status_code)] += 1
        _path_counts[path] += 1
    logger.info("requisição registrada", status=HTTPStatus.OK)


def snapshot_metrics() -> dict[str, Any]:
    logger.info("snapshot de métricas solicitado", status=HTTPStatus.OK)
    with _lock:
        request_count = _request_count
        total_duration_ms = _total_duration_ms
        status_counts = dict(_status_counts)
        path_counts = dict(_path_counts)

    average_duration_ms = (
        total_duration_ms / request_count if request_count > 0 else 0.0
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "process": {
            "pid": os.getpid(),
            "cpu_time_seconds": process_time(),
            "max_rss_kb": usage.ru_maxrss,
        },
        "requests": {
            "total": request_count,
            "average_duration_ms": average_duration_ms,
            "status_counts": status_counts,
            "path_counts": path_counts,
        },
    }
