from __future__ import annotations

from datetime import date
from http import HTTPStatus

import pandas as pd
import yfinance as yf

from stock_predictor.exceptions import DataFetchError, ValidationError
from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("YFinanceAdapter")


class YFinanceMarketDataAdapter:

    def fetch_history(
        self,
        ticker: str,
        start_date: date | None,
        end_date: date | None,
        interval: str,
    ) -> pd.DataFrame:
        if not ticker or not isinstance(ticker, str):
            raise ValidationError("Ticker deve ser uma string não vazia")

        logger.info(f"busca de histórico iniciada para {ticker}", status=HTTPStatus.OK)

        try:
            frame: pd.DataFrame = yf.download(
                tickers=ticker,
                start=start_date,
                end=end_date,
                interval=interval,
                auto_adjust=False,
                progress=False,
            )
        except Exception as e:
            logger.exception(
                f"busca falhou para {ticker}: {e}",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            raise DataFetchError(
                f"Falha ao buscar dados para o ticker '{ticker}': {str(e)}"
            )

        if frame.empty:
            logger.warning(
                f"nenhum dado de mercado para {ticker}", status=HTTPStatus.NO_CONTENT
            )
            raise DataFetchError(
                f"Nenhum dado de mercado retornado para o ticker '{ticker}'."
            )

        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [column[0] for column in frame.columns]

        frame = frame.reset_index()
        if "Date" not in frame.columns and "Datetime" in frame.columns:
            frame = frame.rename(columns={"Datetime": "Date"})
        return frame
