"""Benchmark: compara Postgres JSONB vs DuckDB json_extract para traces de LLM."""

from __future__ import annotations

import argparse
import time

import duckdb
import psycopg2

PG_URI = "postgresql://mlflow:mlflow@localhost:5432/mlflow"
QUERY_DESCRIPTION = "Extrair token usage dos spans LLM dos últimos 7 dias"


def run_postgres_benchmark(pg_uri: str = PG_URI, days_back: int = 7) -> dict:
    """Roda a query de benchmark diretamente no Postgres com JSONB.

    Returns:
        Dict com tempo, rows e erro (se houver).
    """
    query = f"""
        SELECT
            s.name AS model_name,
            DATE_TRUNC('day', TO_TIMESTAMP(t.timestamp_ms / 1000)) AS day,
            SUM((s.content::jsonb->'attributes'->'mlflow.chat.tokenUsage'
                ->>'input_tokens')::int) AS total_input_tokens,
            SUM((s.content::jsonb->'attributes'->'mlflow.chat.tokenUsage'
                ->>'output_tokens')::int) AS total_output_tokens,
            COUNT(*) AS num_calls
        FROM trace_info t
        JOIN spans s ON s.trace_id = t.request_id
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
          AND s.type = 'LLM'
        GROUP BY s.name, DATE_TRUNC('day', TO_TIMESTAMP(t.timestamp_ms / 1000))
        ORDER BY day DESC
    """

    try:
        conn = psycopg2.connect(pg_uri)
        conn.set_session(readonly=True, autocommit=True)
        cur = conn.cursor()

        start = time.perf_counter()
        cur.execute(query)
        rows = cur.fetchall()
        elapsed = time.perf_counter() - start

        cur.close()
        conn.close()

        return {"engine": "PostgreSQL JSONB", "time_s": elapsed, "rows": len(rows), "error": None}
    except Exception as e:
        return {"engine": "PostgreSQL JSONB", "time_s": 0, "rows": 0, "error": str(e)}


def run_duckdb_benchmark(pg_uri: str = PG_URI, days_back: int = 7) -> dict:
    """Roda a query de benchmark via DuckDB bridge.

    Returns:
        Dict com tempo, rows e erro (se houver).
    """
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
        ORDER BY day DESC
    """

    try:
        con = duckdb.connect(database=":memory:")
        con.execute("INSTALL postgres; LOAD postgres;")
        con.execute(f"ATTACH '{pg_uri}' AS pg_mlflow (TYPE postgres, READ_ONLY);")
        con.execute("SET pg_experimental_filter_pushdown = true;")
        con.execute("SET pg_use_binary_copy = true;")

        start = time.perf_counter()
        df = con.execute(query).df()
        elapsed = time.perf_counter() - start

        con.close()

        return {"engine": "DuckDB Quack", "time_s": elapsed, "rows": len(df), "error": None}
    except Exception as e:
        return {"engine": "DuckDB Quack", "time_s": 0, "rows": 0, "error": str(e)}


def run_benchmark(pg_uri: str = PG_URI, days_back: int = 7, iterations: int = 3) -> None:
    """Roda benchmark comparativo: Postgres JSONB vs DuckDB Quack.

    Args:
        pg_uri: URI de conexão PostgreSQL.
        days_back: Dias para retroceder na query.
        iterations: Número de iterações para média.
    """
    print("=" * 60)
    print("🦆 MLflow Quack Bridge — Benchmark")
    print("=" * 60)
    print(f"\nQuery: {QUERY_DESCRIPTION}")
    print(f"Período: últimos {days_back} dias")
    print(f"Iterações: {iterations}\n")

    # Warmup
    print("🔥 Warmup...")
    run_duckdb_benchmark(pg_uri, days_back)
    run_postgres_benchmark(pg_uri, days_back)

    # DuckDB benchmark
    print("\n⚡ DuckDB Quack Bridge:")
    duckdb_times = []
    for i in range(iterations):
        result = run_duckdb_benchmark(pg_uri, days_back)
        if result["error"]:
            print(f"  Iteração {i + 1}: ❌ {result['error']}")
            break
        duckdb_times.append(result["time_s"])
        print(f"  Iteração {i + 1}: {result['time_s']:.4f}s ({result['rows']} rows)")

    # Postgres benchmark
    print("\n🐘 PostgreSQL JSONB:")
    pg_times = []
    for i in range(iterations):
        result = run_postgres_benchmark(pg_uri, days_back)
        if result["error"]:
            print(f"  Iteração {i + 1}: ❌ {result['error']}")
            break
        pg_times.append(result["time_s"])
        print(f"  Iteração {i + 1}: {result['time_s']:.4f}s ({result['rows']} rows)")

    # Resultado comparativo
    if duckdb_times and pg_times:
        avg_duckdb = sum(duckdb_times) / len(duckdb_times)
        avg_pg = sum(pg_times) / len(pg_times)
        speedup = avg_pg / avg_duckdb

        print("\n" + "=" * 60)
        print("📊 RESULTADO COMPARATIVO")
        print("=" * 60)
        print(f"  DuckDB Quack (média): {avg_duckdb:.4f}s")
        print(f"  PostgreSQL JSONB (média): {avg_pg:.4f}s")
        print(f"  🚀 Speedup: {speedup:.1f}x")
        print()

        if speedup >= 10:
            print("  ✅ Critério de sucesso ATINGIDO (≥10x mais rápido)")
        else:
            print(f"  ⚠️  Critério de sucesso NÃO atingido ({speedup:.1f}x < 10x)")
    else:
        print("\n❌ Benchmark falhou — verifique erros acima")


def main() -> None:
    """Entry point do script."""
    parser = argparse.ArgumentParser(description="Benchmark: Postgres JSONB vs DuckDB Quack")
    parser.add_argument("--pg-uri", default=PG_URI, help="URI do PostgreSQL")
    parser.add_argument("--days-back", type=int, default=7, help="Dias para retroceder")
    parser.add_argument("--iterations", type=int, default=3, help="Número de iterações")
    args = parser.parse_args()

    run_benchmark(args.pg_uri, args.days_back, args.iterations)


if __name__ == "__main__":
    main()
