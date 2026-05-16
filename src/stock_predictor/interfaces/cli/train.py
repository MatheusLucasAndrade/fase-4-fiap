from __future__ import annotations

import argparse
import json
from datetime import date

from stock_predictor.application.dto import TrainModelCommand
from stock_predictor.domain.entities import TimeSeriesConfig
from stock_predictor.interfaces.api.dependencies import get_train_use_case


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Treina o modelo LSTM de previsao de acoes."
    )
    parser.add_argument("--ticker", default="PETR4.SA")
    parser.add_argument(
        "--start-date",
        type=lambda value: date.fromisoformat(value),
        default=date(2025, 1, 1),
    )
    parser.add_argument(
        "--end-date", type=lambda value: date.fromisoformat(value), default=None
    )
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--direction-loss-weight", type=float, default=0.2)
    parser.add_argument("--direction-loss-scale", type=float, default=100.0)
    parser.add_argument(
        "--target-mode",
        choices=["price", "return"],
        default="return",
    )
    parser.add_argument(
        "--feature-set",
        choices=["basic", "technical"],
        default="technical",
    )
    parser.add_argument("--model-name", default="lstm_close_forecaster")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo mode with synthetic data (fast training for testing)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    epochs = args.epochs
    batch_size = args.batch_size
    lookback = args.lookback
    if args.demo:
        epochs = 1
        batch_size = 8
        lookback = 5
        print(
            "Demo mode enabled: using minimal epochs, batch size, and lookback for fast training."
        )

    target_column = "return" if args.target_mode == "return" else "Close"
    config = TimeSeriesConfig(
        ticker=args.ticker,
        start_date=args.start_date,
        end_date=args.end_date,
        interval=args.interval,
        lookback=lookback,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        epochs=epochs,
        batch_size=batch_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        patience=args.patience,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        direction_loss_weight=args.direction_loss_weight,
        direction_loss_scale=args.direction_loss_scale,
        target_mode=args.target_mode,
        feature_set=args.feature_set,
        target_column=target_column,
        model_name=args.model_name,
    )

    use_case = get_train_use_case()
    result = use_case.execute(TrainModelCommand(config=config))
    print(
        json.dumps(
            {
                "artifact": result.artifact.metadata,
                "metrics": result.metrics,
                "validation_metrics": result.validation_metrics,
                "baseline_metrics": result.baseline_metrics,
                "walk_forward_metrics": result.walk_forward_metrics,
                "plot_path": result.plot_path,
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
