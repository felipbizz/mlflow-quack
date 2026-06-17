"""Descoberta automática do schema MLflow no PostgreSQL."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from mlflow_quack.core import MLflowQuackBridge

logger = logging.getLogger(__name__)

# Prefixos de tabelas relevantes para tracing
_TRACE_TABLE_PREFIXES = ("trace_", "span_", "spans", "trace_info", "assessments")


@dataclass
class ColumnInfo:
    """Informação sobre uma coluna do schema."""

    name: str
    data_type: str
    is_nullable: bool
    character_maximum_length: int | None = None
    numeric_precision: int | None = None


@dataclass
class TableInfo:
    """Informação sobre uma tabela do schema."""

    name: str
    columns: list[ColumnInfo] = field(default_factory=list)
    indexes: list[str] = field(default_factory=list)


@dataclass
class SchemaReport:
    """Relatório completo do schema descoberto."""

    tables: list[TableInfo] = field(default_factory=list)
    trace_tables: list[TableInfo] = field(default_factory=list)
    content_json_keys: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Gera um resumo legível do schema."""
        lines = ["=" * 60, "MLflow Schema Report", "=" * 60]
        lines.append(f"\nTotal de tabelas encontradas: {len(self.tables)}")
        lines.append(f"Tabelas de tracing: {len(self.trace_tables)}")

        lines.append("\n--- Tabelas de Tracing ---")
        for table in self.trace_tables:
            lines.append(f"\n📋 {table.name}")
            for col in table.columns:
                nullable = "NULL" if col.is_nullable else "NOT NULL"
                length = f"({col.character_maximum_length})" if col.character_maximum_length else ""
                lines.append(f"  ├── {col.name}: {col.data_type}{length} {nullable}")
            for idx in table.indexes:
                lines.append(f"  └── INDEX: {idx}")

        if self.content_json_keys:
            lines.append("\n--- Chaves JSON em spans.content ---")
            for key in self.content_json_keys:
                lines.append(f"  ├── {key}")

        return "\n".join(lines)


def discover_schema(bridge: MLflowQuackBridge, *, schema_name: str = "public") -> SchemaReport:
    """Descobre automaticamente o schema do MLflow no PostgreSQL.

    Inspeciona information_schema.columns para mapear tabelas, colunas e indexes.
    Identifica tabelas de tracing e detecta a estrutura do JSON em spans.content.

    Args:
        bridge: Ponte DuckDB↔PostgreSQL inicializada.
        schema_name: Nome do schema PostgreSQL a inspecionar.

    Returns:
        SchemaReport com todas as informações descobertas.
    """
    report = SchemaReport()

    # 1. Descobrir todas as tabelas e colunas
    tables_df = bridge.execute(f"""
        SELECT
            table_name,
            column_name,
            data_type,
            is_nullable,
            character_maximum_length,
            numeric_precision
        FROM pg_mlflow.information_schema.columns
        WHERE table_schema = '{schema_name}'
        ORDER BY table_name, ordinal_position
    """)

    current_table: str | None = None
    current_columns: list[ColumnInfo] = []

    for _, row in tables_df.iterrows():
        table_name = row["table_name"]
        if table_name != current_table:
            if current_table is not None:
                table_info = TableInfo(name=current_table, columns=current_columns)
                report.tables.append(table_info)
                if _is_trace_table(current_table):
                    report.trace_tables.append(table_info)
            current_table = table_name
            current_columns = []

        current_columns.append(ColumnInfo(
            name=row["column_name"],
            data_type=row["data_type"],
            is_nullable=(row["is_nullable"] == "YES"),
            character_maximum_length=row["character_maximum_length"],
            numeric_precision=row["numeric_precision"],
        ))

    # Não esquecer da última tabela
    if current_table is not None:
        table_info = TableInfo(name=current_table, columns=current_columns)
        report.tables.append(table_info)
        if _is_trace_table(current_table):
            report.trace_tables.append(table_info)

    # 2. Descobrir indexes das tabelas de tracing
    for table in report.trace_tables:
        try:
            indexes_df = bridge.execute(f"""
                SELECT indexname, indexdef
                FROM pg_mlflow.pg_indexes
                WHERE schemaname = '{schema_name}'
                  AND tablename = '{table.name}'
            """)
            for _, row in indexes_df.iterrows():
                table.indexes.append(f"{row['indexname']}: {row['indexdef']}")
        except Exception:
            logger.warning("Could not discover indexes for table %s", table.name)

    # 3. Amostrar spans.content para descobrir chaves JSON
    report.content_json_keys = _discover_content_keys(bridge, schema_name)

    logger.info("Schema discovery complete: %d tables, %d trace tables", len(report.tables), len(report.trace_tables))
    return report


def _is_trace_table(table_name: str) -> bool:
    """Verifica se uma tabela é relevante para tracing."""
    lower = table_name.lower()
    return any(lower.startswith(prefix) or lower == prefix for prefix in _TRACE_TABLE_PREFIXES)


def _discover_content_keys(bridge: MLflowQuackBridge, schema_name: str) -> list[str]:
    """Amostra spans.content para descobrir as chaves JSON presentes.

    Faz uma query limitada para extrair um sample de spans.content e
    identificar as chaves no nível raiz e em attributes.
    """
    try:
        sample_df = bridge.execute(f"""
            SELECT s.content
            FROM pg_mlflow.{schema_name}.spans s
            LIMIT 5
        """)

        keys: set[str] = set()
        for _, row in sample_df.iterrows():
            content = row["content"]
            if content is None:
                continue
            try:
                parsed = json.loads(content) if isinstance(content, str) else content
                # Chaves no nível raiz
                keys.update(parsed.keys())
                # Chaves em attributes
                if "attributes" in parsed and isinstance(parsed["attributes"], dict):
                    keys.update(f"attributes.{k}" for k in parsed["attributes"])
            except (json.JSONDecodeError, TypeError):
                continue

        return sorted(keys)
    except Exception as e:
        logger.warning("Could not discover content JSON keys: %s", e)
        return []
