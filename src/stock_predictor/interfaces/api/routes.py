from __future__ import annotations

from http import HTTPStatus
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from stock_predictor.application.dto import PredictPriceCommand, TrainModelCommand
from stock_predictor.domain.entities import PredictionResult
from stock_predictor.infrastructure.monitoring.logging import get_logger
from stock_predictor.interfaces.api.dependencies import (
    get_artifact_store,
    get_predict_use_case,
    get_train_use_case,
)
from stock_predictor.interfaces.api.schemas import (
    ArtifactDetail,
    ArtifactSummary,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    TrainRequest,
    TrainResponse,
)

router = APIRouter()
logger = get_logger("Routes")


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    logger.info("rota /health chamada", status=HTTPStatus.OK)
    return HealthResponse()


@router.get("/ready", response_model=ReadyResponse)
def ready(
    model_name: str = "lstm_close_forecaster",
    store=Depends(get_artifact_store),
) -> JSONResponse | ReadyResponse:
    artifacts = store.list_artifacts(model_name)
    logger.info("rota /ready chamada", status=HTTPStatus.OK)
    payload = ReadyResponse(
        status="ready" if artifacts else "not_ready",
        model_name=model_name,
        artifacts=len(artifacts),
    )
    if not artifacts:
        logger.warning(
            "modelo não pronto",
            status=HTTPStatus.SERVICE_UNAVAILABLE,
        )
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


@router.post("/predict", response_model=PredictResponse)
def predict(
    payload: PredictRequest,
    use_case=Depends(get_predict_use_case),
) -> PredictResponse:
    logger.info("rota /predict chamada", status=HTTPStatus.OK)
    try:
        result: PredictionResult = use_case.execute(
            PredictPriceCommand(
                ticker=payload.ticker,
                prices=payload.prices,
                history=(
                    [row.model_dump(by_alias=True) for row in payload.history]
                    if payload.history is not None
                    else None
                ),
                start_date=payload.start_date,
                end_date=payload.end_date,
                interval=payload.interval,
                lookback=payload.lookback,
                model_name=payload.model_name,
            )
        )
        return PredictResponse(**result.__dict__)
    except Exception as exc:  # pragma: no cover - surface errors via logs
        logger.exception(
            f"previsão falhou para {getattr(payload, 'ticker', None)}: {exc}",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
        )
        raise


@router.post("/train", response_model=TrainResponse)
def train(
    payload: TrainRequest,
    use_case=Depends(get_train_use_case),
):

    from stock_predictor.interfaces.api.dependencies import build_training_config

    logger.info("rota /train chamada", status=HTTPStatus.OK)

    try:
        ts_config = build_training_config(
            ticker=payload.ticker,
            start_date=payload.start_date,
            end_date=payload.end_date,
            interval=payload.interval,
            lookback=payload.lookback,
            epochs=payload.epochs,
            batch_size=payload.batch_size,
            hidden_size=payload.hidden_size,
            num_layers=payload.num_layers,
            dropout=payload.dropout,
            learning_rate=payload.learning_rate,
            patience=payload.patience,
            weight_decay=payload.weight_decay,
            gradient_clip=payload.gradient_clip,
            direction_loss_weight=payload.direction_loss_weight,
            direction_loss_scale=payload.direction_loss_scale,
            target_mode=payload.target_mode,
            feature_set=payload.feature_set,
            model_name=payload.model_name,
        )
        result = use_case.execute(TrainModelCommand(config=ts_config))
        return TrainResponse(
            model_name=ts_config.model_name,
            artifact=result.artifact.metadata,
            metrics=result.metrics,
            plot_path=result.plot_path,
            validation_metrics=result.validation_metrics,
            baseline_metrics=result.baseline_metrics,
            walk_forward_metrics=result.walk_forward_metrics,
        )
    except Exception as exc:  # pragma: no cover - surface errors via logs
        logger.exception(
            f"treinamento falhou para {getattr(payload, 'ticker', None)}: {exc}",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
        )
        raise


@router.get("/artifacts/{model_name}", response_model=list[ArtifactSummary])
def list_artifacts(
    model_name: str, store=Depends(get_artifact_store)
) -> list[ArtifactSummary]:
    logger.info("listagem de artefatos iniciada", status=HTTPStatus.OK)
    rows = store.list_artifacts(model_name)
    summaries: list[ArtifactSummary] = []
    for m in rows:
        stem = Path(m.get("model_path", "")).stem
        summaries.append(
            ArtifactSummary(
                stem=stem,
                model_name=m.get("model_name", ""),
                trained_at=m.get("trained_at"),
            )
        )
    logger.info("listagem de artefatos concluída", status=HTTPStatus.OK)
    return summaries


@router.get("/artifact/{stem}", response_model=ArtifactDetail)
def get_artifact(stem: str, store=Depends(get_artifact_store)) -> ArtifactDetail:
    logger.info("obter artefato chamado", status=HTTPStatus.OK)
    metadata = store.metadata_by_stem(stem)
    if not metadata:
        logger.warning(
            f"artefato não encontrado para stem={stem}",
            status=HTTPStatus.NOT_FOUND,
        )
    return ArtifactDetail(stem=stem, metadata=metadata)


@router.get("/metrics")
def metrics(request: Request):
    from stock_predictor.infrastructure.monitoring.metrics import snapshot_metrics

    request_id = getattr(request.state, "request_id", None) or request.headers.get(
        "x-request-id"
    )
    logger.info("rota /metrics chamada", request_id=request_id)
    return snapshot_metrics()
