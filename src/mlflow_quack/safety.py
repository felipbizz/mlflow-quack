"""Proteções de infraestrutura para queries contra o Postgres de produção."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Regex para validar URI PostgreSQL
_PG_URI_PATTERN = re.compile(
    r"^postgresql(?:s)?://[^\s]+@[^\s]+:\d+/[^\s]+$",
)

# Nomes de tabelas permitidas para query (whitelist)
_ALLOWED_TABLES: frozenset[str] = frozenset({
    "trace_info",
    "spans",
    "trace_tags",
    "trace_metadata",
    "trace_metrics",
    "span_metrics",
    "assessments",
    "experiments",
    "runs",
    "metrics",
    "params",
    "tags",
    "latest_metrics",
})


@dataclass(frozen=True)
class SafetyConfig:
    """Configuração de segurança para queries analíticas.

    Attributes:
        max_days_back: Máximo de dias que uma query pode retroceder (default: 365).
        max_rows: Limite máximo de rows retornado por query (default: 1_000_000).
        memory_limit: Limite de RAM para o DuckDB (default: 4GB).
        connection_limit: Máximo de conexões simultâneas ao Postgres (default: 10).
        allowed_tables: Tabelas permitidas para query (whitelist).
    """

    max_days_back: int = 365
    max_rows: int = 1_000_000
    memory_limit: str = "4GB"
    connection_limit: int = 10
    allowed_tables: frozenset[str] = field(default_factory=lambda: _ALLOWED_TABLES)


def validate_postgres_uri(uri: str) -> str:
    """Valida uma URI PostgreSQL para prevenir SQL injection no ATTACH.

    Args:
        uri: URI de conexão PostgreSQL.

    Returns:
        A URI validada.

    Raises:
        ValueError: Se a URI não parece ser uma URI PostgreSQL válida.
    """
    uri = uri.strip()

    # Aceita tanto postgresql:// quanto postgres://
    if not uri.startswith(("postgresql://", "postgres://")):
        msg = f"URI deve começar com 'postgresql://' ou 'postgres://', recebido: {uri[:30]}..."
        raise ValueError(msg)

    # Verifica se não contém caracteres suspeitos para SQL injection
    if ";" in uri or "--" in uri or "/*" in uri:
        msg = f"URI contém caracteres suspeitos (possível SQL injection): {uri[:30]}..."
        raise ValueError(msg)

    return uri


def validate_days_back(days_back: int, config: SafetyConfig | None = None) -> int:
    """Valida o parâmetro days_back para impedir varreduras completas.

    Args:
        days_back: Número de dias para retroceder na query.
        config: Configuração de segurança (usa default se None).

    Returns:
        O valor validado de days_back.

    Raises:
        ValueError: Se days_back é inválido ou excede o máximo permitido.
    """
    cfg = config or SafetyConfig()

    if days_back <= 0:
        msg = f"days_back deve ser positivo, recebido: {days_back}"
        raise ValueError(msg)

    if days_back > cfg.max_days_back:
        msg = f"days_back={days_back} excede o máximo permitido de {cfg.max_days_back} dias"
        raise ValueError(msg)

    return days_back


def validate_table_name(table_name: str, config: SafetyConfig | None = None) -> str:
    """Valida que o nome da tabela está na whitelist.

    Args:
        table_name: Nome da tabela a ser consultada.
        config: Configuração de segurança (usa default se None).

    Returns:
        O nome da tabela validado.

    Raises:
        ValueError: Se a tabela não está na whitelist.
    """
    cfg = config or SafetyConfig()

    if table_name not in cfg.allowed_tables:
        msg = f"Tabela '{table_name}' não está na whitelist. Permitidas: {sorted(cfg.allowed_tables)}"
        raise ValueError(msg)

    return table_name


def build_safe_query(base_query: str, days_back: int, max_rows: int = 1_000_000) -> str:
    """Adiciona proteções de segurança a uma query base.

    Args:
        base_query: Query SQL base (deve conter placeholder para filtro temporal).
        days_back: Número de dias para retroceder (validado por validate_days_back).
        max_rows: Limite máximo de rows.

    Returns:
        Query com proteções adicionadas.
    """
    validate_days_back(days_back)

    # Adiciona LIMIT se não estiver presente
    if "LIMIT" not in base_query.upper():
        base_query = base_query.rstrip(";") + f"\nLIMIT {max_rows}"

    return base_query
