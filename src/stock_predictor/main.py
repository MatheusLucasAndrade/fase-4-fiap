from __future__ import annotations

import uvicorn
from ddtrace import patch_all

from stock_predictor.config import get_settings
from stock_predictor.interfaces.api.app import create_app

patch_all()

settings = get_settings()
app = create_app(settings.log_level)


def main() -> None:
    uvicorn.run(
        "stock_predictor.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()
