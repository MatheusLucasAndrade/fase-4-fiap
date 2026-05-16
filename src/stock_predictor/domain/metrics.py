from __future__ import annotations

import numpy as np

RETURN_METRIC_KEYS = (
    "mae",
    "rmse",
    "directional_accuracy",
    "sharpe_simulated",
    "hit_ratio",
    "price_mae",
    "price_rmse",
)
PRICE_METRIC_KEYS = ("mae", "rmse")


def empty_metrics(target_mode: str = "return") -> dict[str, float]:

    keys = RETURN_METRIC_KEYS if target_mode == "return" else PRICE_METRIC_KEYS
    return {key: 0.0 for key in keys}


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_mode: str = "return",
    periods_per_year: int = 252,
) -> dict[str, float]:

    true_values = np.asarray(y_true, dtype=float).reshape(-1)
    pred_values = np.asarray(y_pred, dtype=float).reshape(-1)

    if true_values.size == 0 or pred_values.size == 0:
        return empty_metrics(target_mode)

    size = min(true_values.size, pred_values.size)
    true_values = true_values[:size]
    pred_values = pred_values[:size]

    diff = true_values - pred_values
    metrics = {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
    }

    if target_mode != "return":
        return metrics

    true_direction = np.sign(true_values)
    pred_direction = np.sign(pred_values)
    strategy_returns = pred_direction * true_values
    strategy_std = float(np.std(strategy_returns, ddof=1)) if size > 1 else 0.0
    sharpe = 0.0
    if strategy_std > 0.0:
        sharpe = float(
            np.sqrt(periods_per_year) * np.mean(strategy_returns) / strategy_std
        )

    metrics.update(
        {
            "directional_accuracy": float(np.mean(true_direction == pred_direction)),
            "sharpe_simulated": sharpe,
            "hit_ratio": float(np.mean(strategy_returns > 0.0)),
        }
    )
    return metrics


def compute_return_price_metrics(
    previous_prices: np.ndarray,
    y_true_returns: np.ndarray,
    y_pred_returns: np.ndarray,
) -> dict[str, float]:

    previous = np.asarray(previous_prices, dtype=float).reshape(-1)
    true_returns = np.asarray(y_true_returns, dtype=float).reshape(-1)
    pred_returns = np.asarray(y_pred_returns, dtype=float).reshape(-1)

    if previous.size == 0 or true_returns.size == 0 or pred_returns.size == 0:
        return {"price_mae": 0.0, "price_rmse": 0.0}

    size = min(previous.size, true_returns.size, pred_returns.size)
    true_close = previous[:size] * (1.0 + true_returns[:size])
    pred_close = previous[:size] * (1.0 + pred_returns[:size])
    diff = true_close - pred_close
    return {
        "price_mae": float(np.mean(np.abs(diff))),
        "price_rmse": float(np.sqrt(np.mean(diff**2))),
    }
