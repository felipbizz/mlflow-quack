"""CLI do mlflow-quack: interface de linha de comando com Click."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from mlflow_quack import __version__


def _get_postgres_uri(ctx: click.Context) -> str:
    """Resolve a URI do Postgres do contexto ou config file."""
    uri = ctx.obj.get("postgres_uri")
    if uri:
        return uri

    # Tenta ler do config file
    config_path = Path.home() / ".mlflow-quack" / "config"
    if config_path.exists():
        uri = config_path.read_text().strip()
        if uri:
            return uri

    click.echo("❌ URI do PostgreSQL não configurada. Use --postgres-uri ou mlflow-quack config", err=True)
    sys.exit(1)


@click.group()
@click.version_option(version=__version__, prog_name="mlflow-quack")
@click.option("--postgres-uri", envvar="MLFLOW_QUACK_POSTGRES_URI", help="URI do PostgreSQL (ex: postgresql://user:pass@host:5432/db)")
@click.pass_context
def main(ctx: click.Context, postgres_uri: str | None) -> None:
    """🦆 MLflow Quack Bridge — Camada analítica colunar para o Postgres do MLflow via DuckDB."""
    ctx.ensure_object(dict)
    ctx.obj["postgres_uri"] = postgres_uri


@main.command()
@click.option("--postgres-uri", help="URI do PostgreSQL para salvar")
@click.pass_context
def config(ctx: click.Context, postgres_uri: str | None) -> None:
    """Configura a URI do PostgreSQL persistente."""
    uri = postgres_uri or ctx.obj.get("postgres_uri")
    if not uri:
        uri = click.prompt("PostgreSQL URI")

    config_dir = Path.home() / ".mlflow-quack"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config").write_text(uri)
    click.echo(f"✅ Configuração salva em {config_dir / 'config'}")


@main.command()
@click.option("--postgres-uri", help="URI do PostgreSQL (sobrepõe config)")
@click.pass_context
def inspect(ctx: click.Context, postgres_uri: str | None) -> None:
    """Mostra o schema do MLflow descoberto automaticamente."""
    from mlflow_quack.core import MLflowQuackBridge
    from mlflow_quack.schema import discover_schema

    uri = postgres_uri or _get_postgres_uri(ctx)
    click.echo("🔍 Descobrindo schema do MLflow...")

    with MLflowQuackBridge(uri) as bridge:
        report = discover_schema(bridge)

    click.echo(report.summary())


@main.command()
@click.option(
    "--days-back", type=int, required=True,
    help="Número de dias para retroceder (obrigatório)",
)
@click.option(
    "--type", "query_type",
    type=click.Choice(["llm-calls", "token-usage", "trace-summary", "span-types"]),
    required=True, help="Tipo de query",
)
@click.option(
    "--format", "output_format",
    type=click.Choice(["table", "csv", "json"]),
    default="table", help="Formato de saída",
)
@click.option("--postgres-uri", help="URI do PostgreSQL (sobrepõe config)")
@click.pass_context
def query(
    ctx: click.Context,
    days_back: int,
    query_type: str,
    output_format: str,
    postgres_uri: str | None,
) -> None:
    """Executa queries predefinidas contra o MLflow via DuckDB."""
    from mlflow_quack.core import MLflowQuackBridge
    from mlflow_quack.extractors import (
        extract_llm_calls,
        extract_span_types,
        extract_token_usage,
        extract_trace_summary,
    )

    uri = postgres_uri or _get_postgres_uri(ctx)
    click.echo(f"⚡ Executando query '{query_type}' (últimos {days_back} dias)...")

    with MLflowQuackBridge(uri) as bridge:
        extractors = {
            "llm-calls": extract_llm_calls,
            "token-usage": extract_token_usage,
            "trace-summary": extract_trace_summary,
            "span-types": extract_span_types,
        }
        df = extractors[query_type](bridge, days_back)

    if output_format == "csv":
        click.echo(df.to_csv(index=False))
    elif output_format == "json":
        click.echo(df.to_json(orient="records", indent=2))
    else:
        click.echo(df.to_string())


@main.command()
@click.option("--num-traces", default=100_000, help="Número de traces sintéticos a gerar")
@click.option("--no-docker", is_flag=True, help="Não subir Docker (usa MLflow já rodando)")
@click.pass_context
def demo(ctx: click.Context, num_traces: int, no_docker: bool) -> None:
    """🚀 Sobe ambiente de demonstração, gera dados e roda benchmark."""
    import subprocess

    if not no_docker:
        click.echo("🐳 Subindo ambiente Docker (Postgres + MLflow)...")
        subprocess.run(
            ["docker", "compose", "up", "-d", "--wait"],
            check=True,
        )
        click.echo("✅ Ambiente pronto!")

    click.echo(f"📊 Gerando {num_traces:,} traces sintéticos...")
    subprocess.run(
        [sys.executable, "-m", "scripts.generate_synthetic_data", "--num-traces", str(num_traces)],
        check=True,
    )

    click.echo("⚡ Rodando benchmark...")
    subprocess.run(
        [sys.executable, "-m", "scripts.benchmark"],
        check=True,
    )

    click.echo("📈 Iniciando dashboard Plotly...")
    subprocess.run(
        [sys.executable, "-m", "mlflow_quack.dashboard"],
        check=True,
    )
