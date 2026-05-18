from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from http import HTTPStatus

import matplotlib.pyplot as plt

from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("Visualization")


def plot_predictions(
    target_values: list[float], predicted_values: list[float], output_path: Path
) -> None:
    logger.info("geração de gráfico iniciada", status=HTTPStatus.OK)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.plot(target_values, label="Real", linewidth=2)
    plt.plot(predicted_values, label="Previsto", linewidth=2)
    plt.title("Valores reais vs previstos")
    plt.xlabel("Amostras")
    plt.ylabel("Preco de fechamento")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info("gráfico salvo", status=HTTPStatus.OK)
