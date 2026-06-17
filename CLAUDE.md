# MLflow Quack Bridge

## Project Overview
Camada analítica colunar para o Postgres do MLflow via DuckDB. Implementa a arquitetura híbrida OLTP+OLAP (como Langfuse com Postgres+ClickHouse, mas usando DuckDB local).

## Key Architecture Decisions
- DuckDB connects to PostgreSQL via ATTACH with READ_ONLY — zero risk of locks
- Filter pushdown is enabled by default — filters are sent to Postgres before data transfer
- JSON data in `spans.content` is extracted using DuckDB's `json_extract_string()`
- MLflow 3.x schema: `trace_info` (PK: request_id) + `spans` (FK: trace_id → request_id)
- Inputs/outputs are serialized JSON inside `content.attributes["mlflow.spanInputs"]`

## Commands
- `uv sync` — install dependencies
- `uv run pytest` — run tests
- `uv run ruff check .` — lint
- `docker compose up -d --wait` — start Postgres + MLflow

## File Structure
- `src/mlflow_quack/core.py` — MLflowQuackBridge (DuckDB↔PostgreSQL motor)
- `src/mlflow_quack/safety.py` — Proteções (URI validation, days_back, table whitelist)
- `src/mlflow_quack/extractors.py` — Extratores colunares de JSON
- `src/mlflow_quack/schema.py` — Auto-discovery do schema MLflow
- `src/mlflow_quack/cli.py` — CLI (Click)
- `src/mlflow_quack/dashboard.py` — Dashboard (Plotly Dash)

## MLflow Tracing Schema (PostgreSQL)
- `trace_info`: request_id (PK), experiment_id, timestamp_ms, execution_time_ms, status
- `spans`: trace_id (FK→trace_info), span_id, name, type, content (JSON), duration_ns
- JSON in spans.content: attributes["mlflow.spanInputs"], attributes["mlflow.spanOutputs"], attributes["mlflow.chat.tokenUsage"]
