"""Extratores colunares de JSON: convertem spans.content em DataFrames achatados."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

from mlflow_quack.core import MLflowQuackBridge
from mlflow_quack.safety import SafetyConfig, validate_days_back

logger = logging.getLogger(__name__)


def extract_llm_calls(
    bridge: MLflowQuackBridge,
    days_back: int,
    *,
    config: SafetyConfig | None = None,
) -> pd.DataFrame:
    """Extrai chamadas LLM dos spans, achatando o JSON de content em colunas.

    A query faz JOIN entre trace_info e spans, filtra por tipo LLM e
    período temporal, e extrai dados do JSON em spans.content usando
    json_extract_string() do DuckDB.

    Args:
        bridge: Ponte DuckDB↔PostgreSQL inicializada.
        days_back: Número de dias para retroceder (obrigatório para safety).
        config: Configuração de segurança (usa default se None).

    Returns:
        DataFrame com colunas: request_id, timestamp_ms, execution_time_ms,
        trace_status, span_id, parent_span_id, span_name, span_type,
        duration_ms, raw_inputs, raw_outputs, token_usage_raw.
    """
    validate_days_back(days_back, config)

    query = f"""
        SELECT
            t.request_id,
            t.timestamp_ms,
            t.execution_time_ms,
            t.status AS trace_status,
            s.span_id,
            s.parent_span_id,
            s.name AS span_name,
            s.type AS span_type,
            s.duration_ns / 1e6 AS duration_ms,
            json_extract_string(s.content, '$.attributes.mlflow.spanInputs')  AS raw_inputs,
            json_extract_string(s.content, '$.attributes.mlflow.spanOutputs') AS raw_outputs,
            json_extract_string(s.content, '$.attributes.mlflow.chat.tokenUsage') AS token_usage_raw
        FROM pg_mlflow.public.trace_info t
        JOIN pg_mlflow.public.spans s ON s.trace_id = t.request_id
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
          AND s.type = 'LLM'
        ORDER BY t.timestamp_ms DESC
    """
    logger.info("Extracting LLM calls for last %d days", days_back)
    return bridge.execute(query)


def extract_token_usage(
    bridge: MLflowQuackBridge,
    days_back: int,
    *,
    config: SafetyConfig | None = None,
) -> pd.DataFrame:
    """Agrega uso de tokens por modelo e período.

    Args:
        bridge: Ponte DuckDB↔PostgreSQL inicializada.
        days_back: Número de dias para retroceder (obrigatório para safety).
        config: Configuração de segurança (usa default se None).

    Returns:
        DataFrame com colunas: model_name, day, total_input_tokens,
        total_output_tokens, num_calls.
    """
    validate_days_back(days_back, config)

    query = f"""
        SELECT
            s.name AS model_name,
            DATE_TRUNC('day', TO_TIMESTAMP(t.timestamp_ms / 1000)) AS day,
            SUM(CAST(json_extract_string(
                s.content, '$.attributes.mlflow.chat.tokenUsage.input_tokens'
            ) AS INTEGER)) AS total_input_tokens,
            SUM(CAST(json_extract_string(
                s.content, '$.attributes.mlflow.chat.tokenUsage.output_tokens'
            ) AS INTEGER)) AS total_output_tokens,
            COUNT(*) AS num_calls
        FROM pg_mlflow.public.trace_info t
        JOIN pg_mlflow.public.spans s ON s.trace_id = t.request_id
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
          AND s.type = 'LLM'
        GROUP BY s.name, DATE_TRUNC('day', TO_TIMESTAMP(t.timestamp_ms / 1000))
        ORDER BY day DESC, total_input_tokens + total_output_tokens DESC
    """
    logger.info("Extracting token usage for last %d days", days_back)
    return bridge.execute(query)


def extract_trace_summary(
    bridge: MLflowQuackBridge,
    days_back: int,
    *,
    config: SafetyConfig | None = None,
) -> pd.DataFrame:
    """Extrai resumo de traces com métricas agregadas.

    Args:
        bridge: Ponte DuckDB↔PostgreSQL inicializada.
        days_back: Número de dias para retroceder (obrigatório para safety).
        config: Configuração de segurança (usa default se None).

    Returns:
        DataFrame com colunas: request_id, timestamp_ms, execution_time_ms,
        trace_status, num_spans, num_llm_spans, total_duration_ms.
    """
    validate_days_back(days_back, config)

    query = f"""
        SELECT
            t.request_id,
            t.timestamp_ms,
            t.execution_time_ms,
            t.status AS trace_status,
            COUNT(s.span_id) AS num_spans,
            COUNT(CASE WHEN s.type = 'LLM' THEN 1 END) AS num_llm_spans,
            SUM(s.duration_ns) / 1e6 AS total_duration_ms
        FROM pg_mlflow.public.trace_info t
        JOIN pg_mlflow.public.spans s ON s.trace_id = t.request_id
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
        GROUP BY t.request_id, t.timestamp_ms, t.execution_time_ms, t.status
        ORDER BY t.timestamp_ms DESC
    """
    logger.info("Extracting trace summary for last %d days", days_back)
    return bridge.execute(query)


def extract_span_types(
    bridge: MLflowQuackBridge,
    days_back: int,
    *,
    config: SafetyConfig | None = None,
) -> pd.DataFrame:
    """Extrai distribuição de tipos de spans e suas latências.

    Args:
        bridge: Ponte DuckDB↔PostgreSQL inicializada.
        days_back: Número de dias para retroceder (obrigatório para safety).
        config: Configuração de segurança (usa default se None).

    Returns:
        DataFrame com colunas: span_type, count, avg_duration_ms,
        p50_duration_ms, p99_duration_ms.
    """
    validate_days_back(days_back, config)

    query = f"""
        SELECT
            s.type AS span_type,
            COUNT(*) AS count,
            AVG(s.duration_ns / 1e6) AS avg_duration_ms,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY s.duration_ns / 1e6) AS p50_duration_ms,
            PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY s.duration_ns / 1e6) AS p99_duration_ms
        FROM pg_mlflow.public.trace_info t
        JOIN pg_mlflow.public.spans s ON s.trace_id = t.request_id
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
        GROUP BY s.type
        ORDER BY count DESC
    """
    logger.info("Extracting span types for last %d days", days_back)
    return bridge.execute(query)
