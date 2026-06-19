"""Motor da ponte analítica: DuckDB lê o Postgres do MLflow em modo READ_ONLY."""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING

import duckdb

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


class MLflowQuackBridge:
    """Ponte analítica colunar: DuckDB lê o Postgres do MLflow em modo READ_ONLY.

    A ponte conecta o DuckDB ao PostgreSQL onde o MLflow armazena traces e spans,
    ativando otimizações de filter pushdown, binary copy e scan paralelo para
    extrair dados de JSONs pesados com velocidade analítica.
    """

    def __init__(
        self,
        postgres_uri: str,
        *,
        read_only: bool = True,
        memory_limit: str = "4GB",
        connection_limit: int = 10,
        pg_schema: str = "public",
    ) -> None:
        """Inicializa a ponte DuckDB↔PostgreSQL.

        Args:
            postgres_uri: URI de conexão PostgreSQL (ex: postgresql://user:pass@host:5432/dbname).
                         DuckDB aceita URIs PostgreSQL diretamente, sem parsing manual.
            read_only: Se True, conecta em modo READ_ONLY (zero risco de lock no Postgres).
            memory_limit: Limite de RAM para o DuckDB (spill to disk se ultrapassar).
            connection_limit: Máximo de conexões simultâneas ao Postgres.
            pg_schema: Schema PostgreSQL a ser anexado (default: public).
        """
        self.con = duckdb.connect(database=":memory:")
        self.pg_conn_str = postgres_uri
        self._read_only = read_only
        self._memory_limit = memory_limit
        self._connection_limit = connection_limit
        self._pg_schema = pg_schema
        self._setup_quack_engine()

    def _setup_quack_engine(self) -> None:
        """Configura o motor DuckDB com o Protocolo Quack sobre o Postgres."""
        # Instala e carrega a extension postgres do DuckDB
        self.con.execute("INSTALL postgres;")
        self.con.execute("LOAD postgres;")

        # ATTACH com READ_ONLY — zero risco de lock no Postgres de produção
        attach_opts = f"TYPE postgres, SCHEMA '{self._pg_schema}'"
        if self._read_only:
            attach_opts += ", READ_ONLY"
        self.con.execute(f"ATTACH '{self.pg_conn_str}' AS pg_mlflow ({attach_opts});")

        # Otimizações do Protocolo Quack
        self.con.execute("SET pg_experimental_filter_pushdown = true;")  # Filter pushdown para o Postgres
        self.con.execute("SET pg_use_binary_copy = true;")  # Transfer via Arrow binary
        self.con.execute("SET pg_use_ctid_scan = true;")  # Scan paralelo por CTID

        # Proteções de memória e performance
        self.con.execute(f"SET memory_limit = '{self._memory_limit}';")  # Anti-OOM (spill to disk)
        self.con.execute("SET preserve_insertion_order = false;")  # Performance em queries analíticas

        # Connection pooling
        self.con.execute(f"SET pg_connection_limit = {self._connection_limit};")

        logger.info(
            "Quack engine initialized: read_only=%s, memory_limit=%s, schema=%s",
            self._read_only,
            self._memory_limit,
            self._pg_schema,
        )

    def materialize(self, days_back: int) -> None:
        """Materializa dados do Postgres em tabelas colunares locais do DuckDB.

        Replica o padrão Langfuse (Postgres → ClickHouse): copia traces e spans
        do Postgres para o formato colunar nativo do DuckDB, onde queries analíticas
        são executadas com velocidade vectorizada sem precisar acessar o Postgres.

        Após materializar, use execute() com queries contra as tabelas locais
        'trace_info' e 'spans' (sem o prefixo pg_mlflow.public).

        Args:
            days_back: Número de dias de dados a materializar.
        """
        cutoff = f"EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000"

        logger.info("Materializing trace_info for last %d days...", days_back)
        self.con.execute(f"""
            CREATE OR REPLACE TABLE trace_info AS
            SELECT * FROM pg_mlflow.{self._pg_schema}.trace_info
            WHERE timestamp_ms >= {cutoff}
        """)

        logger.info("Materializing spans for last %d days...", days_back)
        self.con.execute(f"""
            CREATE OR REPLACE TABLE spans AS
            SELECT * FROM pg_mlflow.{self._pg_schema}.spans
            WHERE trace_id IN (SELECT request_id FROM trace_info)
        """)

        trace_count = self.con.execute("SELECT COUNT(*) FROM trace_info").fetchone()[0]
        span_count = self.con.execute("SELECT COUNT(*) FROM spans").fetchone()[0]
        logger.info("Materialized %d traces, %d spans into DuckDB columnar format", trace_count, span_count)

    def execute(self, query: str) -> pd.DataFrame:
        """Executa uma query SQL arbitrária e retorna o resultado como DataFrame.

        Args:
            query: Query SQL a ser executada contra o Postgres via DuckDB.

        Returns:
            DataFrame Pandas com o resultado da query.
        """
        return self.con.execute(query).df()

    def close(self) -> None:
        """Fecha a conexão DuckDB e detacha do Postgres."""
        with contextlib.suppress(Exception):
            self.con.execute("DETACH pg_mlflow;")
        self.con.close()
        logger.info("Quack engine closed.")

    def __enter__(self) -> MLflowQuackBridge:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
