from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class AppSettings:

    model_dir: Path = Path(os.getenv("MODEL_DIR", "models"))
    retention_policy: int = int(os.getenv("RETENTION_POLICY", "5"))
    default_ticker: str = os.getenv("DEFAULT_TICKER", "PETR4.SA")
    default_interval: str = os.getenv("DEFAULT_INTERVAL", "1d")
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()
