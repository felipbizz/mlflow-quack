"""Benchmark com gráficos: compara Postgres JSONB vs DuckDB materializado para traces de LLM.

Gera dados estatisticamente relevantes (múltiplas iterações) e plota gráficos
comparativos usando Plotly, salvando como PNG para inclusão no README.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

import duckdb
import psycopg2

PG_URI = "postgresql://mlflow:mlflow@localhost:5432/mlflow"


@dataclass
class BenchmarkResult:
    """Resultado de um cenário de benchmark."""

    name: str
    duckdb_times: list[float] = field(default_factory=list)
    pg_times: list[float] = field(default_factory=list)
    duckdb_rows: int = 0
    pg_rows: int = 0
    mat_time: float = 0.0
    trace_cnt: int = 0
    span_cnt: int = 0

    @property
    def avg_duckdb(self) -> float:
        return sum(self.duckdb_times) / len(self.duckdb_times) if self.duckdb_times else 0

    @property
    def avg_pg(self) -> float:
        return sum(self.pg_times) / len(self.pg_times) if self.pg_times else 0

    @property
    def speedup(self) -> float:
        return self.avg_pg / self.avg_duckdb if self.avg_duckdb > 0 else 0

    @property
    def min_duckdb(self) -> float:
        return min(self.duckdb_times) if self.duckdb_times else 0

    @property
    def max_duckdb(self) -> float:
        return max(self.duckdb_times) if self.duckdb_times else 0

    @property
    def min_pg(self) -> float:
        return min(self.pg_times) if self.pg_times else 0

    @property
    def max_pg(self) -> float:
        return max(self.pg_times) if self.pg_times else 0


def _run_pg_query(pg_uri: str, query: str) -> tuple[float, int]:
    """Roda query no Postgres e retorna (tempo, rows)."""
    conn = psycopg2.connect(pg_uri)
    conn.set_session(readonly=True, autocommit=True)
    cur = conn.cursor()
    start = time.perf_counter()
    cur.execute(query)
    rows = len(cur.fetchall())
    elapsed = time.perf_counter() - start
    cur.close()
    conn.close()
    return elapsed, rows


def run_benchmark(
    pg_uri: str = PG_URI, days_back: int = 365, iterations: int = 10
) -> BenchmarkResult:
    """Roda benchmark: DuckDB materializado vs PostgreSQL JSONB."""
    print("=" * 70)
    print("🦆 MLflow Quack Bridge — Benchmark (Materializado)")
    print("=" * 70)
    print(f"Período: últimos {days_back} dias | Iterações: {iterations}\n")

    # ── Queries analíticas (mesmas em ambos os engines) ────────────────────
    pg_queries = [
        f"""SELECT s.name, SUM((s.content::jsonb->'attributes'->'mlflow.chat.tokenUsage'
            ->>'total_tokens')::int) AS total_tokens
        FROM trace_info t JOIN spans s ON s.trace_id = t.request_id
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
          AND s.type = 'LLM' GROUP BY s.name ORDER BY total_tokens DESC""",
        f"""SELECT s.type, AVG(s.duration_ns / 1e6) AS avg_ms,
            PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY s.duration_ns / 1e6) AS p99_ms
        FROM trace_info t JOIN spans s ON s.trace_id = t.request_id
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
        GROUP BY s.type ORDER BY avg_ms DESC""",
        f"""SELECT t.request_id, COUNT(s.span_id) AS num_spans,
            SUM(s.duration_ns)/1e6 AS total_ms
        FROM trace_info t JOIN spans s ON s.trace_id = t.request_id
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
        GROUP BY t.request_id ORDER BY num_spans DESC LIMIT 20""",
        f"""SELECT t.status, COUNT(*) AS cnt
        FROM trace_info t
        WHERE t.timestamp_ms >= EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000
        GROUP BY t.status ORDER BY cnt DESC""",
    ]

    # ── Baseline PostgreSQL ────────────────────────────────────────────────
    print("━" * 70)
    print("PostgreSQL JSONB — 4 queries analíticas (baseline)")
    print("━" * 70)

    r = BenchmarkResult(name="4 queries materializado")

    # Warmup
    for q in pg_queries:
        _run_pg_query(pg_uri, q)

    for i in range(iterations):
        pt = sum(_run_pg_query(pg_uri, q)[0] for q in pg_queries)
        r.pg_times.append(pt)
        print(f"  Iter {i+1}: Postgres={pt:.3f}s")

    print(f"  → Postgres média: {r.avg_pg:.3f}s\n")

    # ── DuckDB materializado ───────────────────────────────────────────────
    print("━" * 70)
    print("DuckDB Quack — 4 queries em dados MATERIALIZADOS")
    print("━" * 70)

    con = duckdb.connect(database="/tmp/mlflow-quack-benchmark.duckdb")
    con.execute("INSTALL postgres; LOAD postgres;")
    con.execute(f"ATTACH '{pg_uri}' AS pg_mlflow (TYPE postgres, READ_ONLY);")
    con.execute("SET pg_experimental_filter_pushdown = true;")
    con.execute("SET pg_use_binary_copy = true;")
    con.execute("SET memory_limit = '12GB';")
    con.execute("SET temp_directory = '/tmp/duckdb-spill';")
    con.execute("SET preserve_insertion_order = false;")

    cutoff = f"EXTRACT(EPOCH FROM NOW() - INTERVAL '{days_back} days') * 1000"
    print("  Materializando trace_info...")
    mat_start = time.perf_counter()
    con.execute(f"CREATE TABLE trace_info AS SELECT * FROM pg_mlflow.public.trace_info WHERE timestamp_ms >= {cutoff}")
    print("  Materializando spans...")
    con.execute(
        "CREATE TABLE spans AS SELECT * FROM pg_mlflow.public.spans "
        "WHERE trace_id IN (SELECT request_id FROM trace_info)"
    )
    mat_time = time.perf_counter() - mat_start
    trace_cnt = con.execute("SELECT COUNT(*) FROM trace_info").fetchone()[0]
    span_cnt = con.execute("SELECT COUNT(*) FROM spans").fetchone()[0]
    r.mat_time = mat_time
    r.trace_cnt = trace_cnt
    r.span_cnt = span_cnt
    print(f"  ✅ Materializados {trace_cnt} traces + {span_cnt} spans em {mat_time:.2f}s")
    print("  (Custo one-time — queries subsequentes são ultra-rápidas)\n")

    mat_queries = [
        """SELECT s.name, SUM(CAST(json_extract_string(s.content,
            '$.attributes.mlflow.chat.tokenUsage.total_tokens') AS INTEGER)) AS total_tokens
        FROM trace_info t JOIN spans s ON s.trace_id = t.request_id
        WHERE s.type = 'LLM' GROUP BY s.name ORDER BY total_tokens DESC""",
        """SELECT s.type, AVG(s.duration_ns / 1e6) AS avg_ms,
            PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY s.duration_ns / 1e6) AS p99_ms
        FROM trace_info t JOIN spans s ON s.trace_id = t.request_id
        GROUP BY s.type ORDER BY avg_ms DESC""",
        """SELECT t.request_id, COUNT(s.span_id) AS num_spans,
            SUM(s.duration_ns)/1e6 AS total_ms
        FROM trace_info t JOIN spans s ON s.trace_id = t.request_id
        GROUP BY t.request_id ORDER BY num_spans DESC LIMIT 20""",
        """SELECT t.status, COUNT(*) AS cnt
        FROM trace_info t GROUP BY t.status ORDER BY cnt DESC""",
    ]

    # Warmup
    for q in mat_queries:
        con.execute(q).fetchall()

    for i in range(iterations):
        start = time.perf_counter()
        for q in mat_queries:
            con.execute(q).fetchall()
        elapsed = time.perf_counter() - start
        r.duckdb_times.append(elapsed)
        print(f"  Iter {i+1}: DuckDB materializado={elapsed:.3f}s")

    con.close()
    print(f"  → DuckDB materializado: {r.avg_duckdb:.3f}s | Speedup: {r.speedup:.1f}×\n")

    # ── Resumo ─────────────────────────────────────────────────────────────
    print("=" * 70)
    print("📊 RESUMO")
    print("=" * 70)
    print(f"  DuckDB materializado: {r.avg_duckdb:.3f}s")
    print(f"  PostgreSQL JSONB:     {r.avg_pg:.3f}s")
    print(f"  Speedup:              {r.speedup:.1f}×")
    print(f"  Materialização:       {r.mat_time:.2f}s (one-time, {r.trace_cnt} traces + {r.span_cnt} spans)")
    print()

    return r


def generate_charts(result: BenchmarkResult, output_dir: str = "docs") -> None:
    """Gera gráficos comparativos focados no modo materializado."""
    import os

    import plotly.graph_objects as go

    os.makedirs(output_dir, exist_ok=True)

    # ── Gráfico 1: Bar chart comparativo ───────────────────────────────────
    fig1 = go.Figure()

    fig1.add_trace(go.Bar(
        name="PostgreSQL JSONB",
        x=["4 queries analíticas"],
        y=[result.avg_pg],
        marker_color="#336791",
        text=[f"{result.avg_pg:.2f}s"],
        textposition="outside",
        textfont=dict(size=16),
        width=0.4,
    ))
    fig1.add_trace(go.Bar(
        name="DuckDB Quack (materializado)",
        x=["4 queries analíticas"],
        y=[result.avg_duckdb],
        marker_color="#FFF000",
        marker_line_color="#000000",
        marker_line_width=1,
        text=[f"{result.avg_duckdb:.2f}s"],
        textposition="outside",
        textfont=dict(size=16),
        width=0.4,
    ))

    fig1.update_layout(
        title=dict(
            text="🦆 MLflow Quack — PostgreSQL vs DuckDB Materializado",
            font=dict(size=20),
        ),
        yaxis_title="Tempo (segundos)",
        yaxis=dict(rangemode="tozero"),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=[dict(
            text=f"<b>Speedup: {result.speedup:.1f}×</b>  |  Materialização one-time: {result.mat_time:.1f}s",
            xref="paper", yref="paper",
            x=0.5, y=-0.18,
            showarrow=False,
            font=dict(size=14),
            align="center",
        )],
        margin=dict(b=80),
        width=700,
        height=500,
    )

    fig1.write_image(os.path.join(output_dir, "benchmark_comparison.png"), scale=2)
    print(f"  📊 Salvo: {output_dir}/benchmark_comparison.png")

    # ── Gráfico 2: Per-iteration lines (variância) ─────────────────────────
    fig2 = go.Figure()

    iterations_x = list(range(1, len(result.duckdb_times) + 1))

    fig2.add_trace(go.Scatter(
        x=iterations_x,
        y=result.pg_times,
        mode="lines+markers",
        name="PostgreSQL JSONB",
        line=dict(color="#336791", width=2),
        marker=dict(size=7),
    ))
    fig2.add_trace(go.Scatter(
        x=iterations_x,
        y=result.duckdb_times,
        mode="lines+markers",
        name="DuckDB materializado",
        line=dict(color="#FFF000", width=2),
        marker=dict(size=7),
    ))

    fig2.update_layout(
        title=dict(
            text="📊 Variância por Iteração — Consistência do Speedup",
            font=dict(size=18),
        ),
        xaxis_title="Iteração",
        yaxis_title="Tempo (segundos)",
        yaxis=dict(rangemode="tozero"),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
        width=700,
        height=450,
    )

    fig2.write_image(os.path.join(output_dir, "benchmark_variance.png"), scale=2)
    print(f"  📊 Salvo: {output_dir}/benchmark_variance.png")

    # ── Gráfico 3: Speedup com error bars ──────────────────────────────────
    fig3 = go.Figure()

    best = (result.max_pg / result.min_duckdb) if result.min_duckdb > 0 else result.speedup
    worst = (result.min_pg / result.max_duckdb) if result.max_duckdb > 0 else result.speedup
    err_low = result.speedup - min(result.speedup, worst)
    err_high = max(best, result.speedup) - result.speedup

    color = "#FF6B35" if result.speedup >= 2 else "#4ECDC4"

    fig3.add_trace(go.Bar(
        x=["DuckDB materializado vs PostgreSQL"],
        y=[result.speedup],
        error_y=dict(
            type="data",
            symmetric=False,
            array=[err_high],
            arrayminus=[err_low],
        ),
        marker_color=color,
        text=[f"{result.speedup:.1f}×"],
        textposition="outside",
        textfont=dict(size=18, color="black"),
        width=0.5,
    ))

    fig3.add_hline(
        y=1, line_dash="dash", line_color="gray",
        annotation_text="baseline (1×)",
        annotation_position="bottom right",
    )

    fig3.update_layout(
        title=dict(
            text="🚀 Speedup DuckDB Materializado vs PostgreSQL",
            font=dict(size=20),
        ),
        yaxis_title="Speedup (×)",
        yaxis=dict(rangemode="tozero"),
        template="plotly_white",
        width=600,
        height=500,
        margin=dict(t=80),
    )

    fig3.write_image(os.path.join(output_dir, "benchmark_speedup.png"), scale=2)
    print(f"  📊 Salvo: {output_dir}/benchmark_speedup.png")

    print(f"\n✅ 3 gráficos salvos em {output_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark com gráficos: Postgres JSONB vs DuckDB Quack")
    parser.add_argument("--pg-uri", default=PG_URI, help="URI do PostgreSQL")
    parser.add_argument("--days-back", type=int, default=365)
    parser.add_argument("--iterations", type=int, default=5, help="Número de iterações (padrão: 5)")
    parser.add_argument("--output-dir", default="docs", help="Diretório para salvar gráficos")
    args = parser.parse_args()

    result = run_benchmark(args.pg_uri, args.days_back, args.iterations)
    generate_charts(result, args.output_dir)


if __name__ == "__main__":
    main()
