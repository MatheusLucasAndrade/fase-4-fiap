# Fase 4 - Stock Predictor

Sistema de previsao de preco de acoes com FastAPI, yfinance, LSTM e arquitetura hexagonal. O projeto treina um modelo de serie temporal, salva artefatos versionados e expoe endpoints para treinamento, predicao, saude, prontidao, metricas e consulta de artefatos.

## Visao geral

O fluxo principal e:

1. Buscar historico de mercado com `yfinance`.
2. Limpar e enriquecer os dados com features tecnicas.
3. Transformar a serie em janelas temporais com `lookback`.
4. Treinar um modelo LSTM com PyTorch, quando disponivel.
5. Usar um treinador NumPy simples como fallback em ambientes sem Torch.
6. Salvar modelo, scaler e metadados em `models/`.
7. Servir predicoes por API ou treinar pela CLI.

## Principais recursos

- API HTTP com FastAPI.
- CLI para treinamento.
- Modelo LSTM para regressao temporal.
- Predicao por ticker, lista de precos ou historico OHLCV.
- Features tecnicas: retornos, medias moveis, volatilidade e RSI.
- Modos de alvo `return` e `price`.
- Metricas de erro e de direcao: `mae`, `rmse`, `directional_accuracy`, `hit_ratio`, `sharpe_simulated`, `price_mae` e `price_rmse`.
- Versionamento de artefatos com politica de retencao.
- Tags e limpeza de artefatos.
- Middleware de request id, tempo de resposta e metricas em memoria.
- Tratamento padronizado de erros da API.
- Suporte a Docker e Datadog APM.

## Arquitetura

O projeto segue uma organizacao inspirada em arquitetura hexagonal:

```text
src/stock_predictor/
  application/        Casos de uso e DTOs
  domain/             Entidades, portas e metricas de negocio
  infrastructure/     Adaptadores de dados, modelo, preprocessing, monitoramento
  interfaces/         API FastAPI e CLI
```

As dependencias externas ficam nas bordas:

- `YFinanceMarketDataAdapter` implementa a busca de dados.
- `TimeSeriesPreprocessor` prepara datasets e janelas de inferencia.
- `TorchLSTMTrainer` treina a rede LSTM.
- `NumpyTrainer` funciona como fallback simples.
- `TorchArtifactStore` salva e carrega modelos, scalers e metadados.

## Requisitos

- Python 3.13 ou superior.
- Poetry.
- Opcional: PyTorch para treinamento LSTM real.
- Opcional: Docker e Docker Compose.

## Configuracao

Copie o arquivo de exemplo quando for usar Docker/Datadog:

```bash
cp .env.example .env
```

Variaveis principais:

| Variavel | Padrao | Descricao |
| --- | --- | --- |
| `MODEL_DIR` | `models` | Diretorio onde os artefatos sao salvos |
| `RETENTION_POLICY` | `5` | Quantidade maxima de versoes mantidas por modelo |
| `DEFAULT_TICKER` | `PETR4.SA` | Ticker padrao |
| `DEFAULT_INTERVAL` | `1d` | Intervalo padrao dos dados |
| `HOST` | `0.0.0.0` | Host da API |
| `PORT` | `8000` | Porta da API |
| `LOG_LEVEL` | `INFO` | Nivel de log |

## Instalacao local

Instale as dependencias principais:

```bash
poetry install
```

Para instalar tambem o extra de machine learning com PyTorch:

```bash
poetry install --extras ml
```

## Executando a API

```bash
poetry run stock-predictor-api
```

Alternativa pelo arquivo raiz:

```bash
poetry run python main.py
```

A API fica disponivel em:

- `http://localhost:8000`
- Documentacao Swagger: `http://localhost:8000/docs`

## Treinando pela CLI

Treino padrao:

```bash
poetry run stock-predictor-train --ticker PETR4.SA --start-date 2025-01-01
```

Treino rapido de demonstracao:

```bash
poetry run stock-predictor-train --demo
```

Exemplo com parametros:

```bash
poetry run stock-predictor-train \
  --ticker PETR4.SA \
  --start-date 2025-01-01 \
  --lookback 30 \
  --epochs 25 \
  --target-mode return \
  --feature-set technical
```

## Endpoints da API

### Saude

```bash
curl http://localhost:8000/health
```

Resposta esperada:

```json
{"status":"ok"}
```

### Prontidao

```bash
curl http://localhost:8000/ready
```

Retorna `ready` quando existe pelo menos um artefato salvo para o modelo informado.

### Treinamento

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "PETR4.SA",
    "start_date": "2025-01-01",
    "lookback": 30,
    "epochs": 5,
    "target_mode": "return",
    "feature_set": "technical"
  }'
```

O resultado inclui metadados do artefato, metricas de teste, validacao, baseline, walk-forward e caminho do grafico de predicoes.

### Predicao com ticker

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "PETR4.SA",
    "lookback": 30
  }'
```

### Predicao com serie de precos

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "prices": [30.1, 30.4, 30.2, 30.8, 31.0],
    "lookback": 5
  }'
```

### Predicao com historico OHLCV

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "history": [
      {
        "date": "2026-05-01",
        "open": 30.0,
        "high": 31.0,
        "low": 29.5,
        "close": 30.5,
        "adj_close": 30.5,
        "volume": 1000
      }
    ],
    "lookback": 1
  }'
```

### Artefatos

```bash
curl http://localhost:8000/artifacts/lstm_close_forecaster
curl http://localhost:8000/artifact/lstm_close_forecaster_20250101T000000_000000Z
```

### Metricas

```bash
curl http://localhost:8000/metrics
```

## Docker

Execute:

```bash
docker compose up --build
```

O `docker-compose.yml` sobe:

- API na porta `8000`.
- Volume `./models:/app/models`.
- Datadog Agent com APM habilitado.

Para usar o Datadog, configure `DD_API_KEY`, `DD_SITE`, `DD_ENV`, `DD_SERVICE` e `DD_VERSION` no `.env`.

## Testes

Execute a suite:

```bash
poetry run pytest
```

Os testes cobrem:

- Endpoints da API.
- Tratamento de erros.
- Validacoes.
- Preprocessamento de serie temporal.
- Treinamento integrado e end-to-end com dados sinteticos.
- Versionamento, tags, retencao e limpeza de artefatos.

## Artefatos gerados

Os modelos sao salvos em `models/` com nomes timestampados. Cada treino pode gerar:

- Modelo `.pt` quando usa PyTorch.
- Modelo `.joblib` quando usa fallback NumPy.
- Scaler `_scaler.joblib`.
- Metadados `.json`.
- Grafico de predicoes `.png`.

O diretorio `models/` e ignorado pelo Git.

## Observacoes

- O endpoint `/predict` exige que um modelo ja tenha sido treinado e salvo.
- Dados reais dependem da disponibilidade do `yfinance`.
- Previsoes financeiras nao devem ser usadas como recomendacao de investimento.
- O modo `return` transforma a previsao de retorno em preco estimado usando o ultimo fechamento disponivel.
