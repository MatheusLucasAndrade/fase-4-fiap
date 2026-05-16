from __future__ import annotations

from datetime import date

import pandas as pd
import yfinance as yf

from stock_predictor.exceptions import DataFetchError, ValidationError


class YFinanceMarketDataAdapter:

    def fetch_history(
        self,
        ticker: str,
        start_date: date | None,
        end_date: date | None,
        interval: str,
    ) -> pd.DataFrame:
        if not ticker or not isinstance(ticker, str):
            raise ValidationError("Ticker must be a non-empty string")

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
            raise DataFetchError(
                f"Failed to fetch data for ticker '{ticker}': {str(e)}"
            )

        if frame.empty:
            raise DataFetchError(f"No market data returned for ticker '{ticker}'.")

        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [column[0] for column in frame.columns]

        frame = frame.reset_index()
        if "Date" not in frame.columns and "Datetime" in frame.columns:
            frame = frame.rename(columns={"Datetime": "Date"})
        return frame
