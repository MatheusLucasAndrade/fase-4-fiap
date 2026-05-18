from __future__ import annotations

from typing import Optional


class StockPredictorError(Exception):

    def __init__(self, message: str, error_code: str = "INTERNAL_ERROR"):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


class DataFetchError(StockPredictorError):

    def __init__(self, message: str = "Falha ao buscar dados de mercado"):
        super().__init__(message, error_code="DATA_FETCH_ERROR")


class ValidationError(StockPredictorError):

    def __init__(self, message: str = "Validação falhou"):
        super().__init__(message, error_code="VALIDATION_ERROR")


class InsufficientDataError(StockPredictorError):

    def __init__(self, message: str = "Dados insuficientes"):
        super().__init__(message, error_code="INSUFFICIENT_DATA")


class ModelNotFoundError(StockPredictorError):

    def __init__(self, model_name: str = ""):
        msg = f"Model '{model_name}' not found" if model_name else "Model not found"
        super().__init__(msg, error_code="MODEL_NOT_FOUND")


class TrainingError(StockPredictorError):

    def __init__(self, message: str = "Treinamento falhou"):
        super().__init__(message, error_code="TRAINING_ERROR")


class PreprocessingError(StockPredictorError):

    def __init__(self, message: str = "Pré-processamento falhou"):
        super().__init__(message, error_code="PREPROCESSING_ERROR")
