"""Dashboard Plotly Dash para visualização de traces e benchmark."""

from __future__ import annotations

import sys

import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State

from mlflow_quack.core import MLflowQuackBridge
from mlflow_quack.extractors import extract_llm_calls, extract_span_types, extract_token_usage, extract_trace_summary


def create_app(postgres_uri: str) -> dash.Dash:
    """Cria o app Dash com layout e callbacks.

    Args:
        postgres_uri: URI de conexão PostgreSQL.

    Returns:
        App Dash configurado.
    """
    app = dash.Dash(__name__, title="MLflow Quack Bridge 🦆")

    app.layout = html.Div(
        className="container",
        children=[
            html.H1("🦆 MLflow Quack Bridge — Dashboard", style={"textAlign": "center"}),
            html.P("Camada analítica colunar para o Postgres do MLflow via DuckDB", style={"textAlign": "center"}),

            # Controles
            html.Div(
                className="controls",
                children=[
                    html.Label("Dias para retroceder:"),
                    dcc.Input(id="days-back", type="number", value=7, min=1, max=365, step=1),
                    html.Button("Atualizar", id="refresh-btn", n_clicks=0),
                ],
                style={"display": "flex", "gap": "10px", "alignItems": "center", "margin": "20px 0"},
            ),

            # Tabs
            dcc.Tabs(
                id="tabs",
                value="token-usage",
                children=[
                    dcc.Tab(label="📊 Token Usage", value="token-usage"),
                    dcc.Tab(label="🔍 LLM Calls", value="llm-calls"),
                    dcc.Tab(label="⏱️ Trace Summary", value="trace-summary"),
                    dcc.Tab(label="📈 Span Types", value="span-types"),
                ],
            ),

            html.Div(id="tab-content", style={"marginTop": "20px"}),
        ],
    )

    _register_callbacks(app, postgres_uri)
    return app


def _register_callbacks(app: dash.Dash, postgres_uri: str) -> None:
    """Registra callbacks interativos."""

    @app.callback(
        Output("tab-content", "children"),
        [Input("tabs", "value"), Input("refresh-btn", "n_clicks")],
        [State("days-back", "value")],
    )
    def render_tab(tab: str, _n_clicks: int, days_back: int) -> html.Div:
        days_back = days_back or 7

        try:
            with MLflowQuackBridge(postgres_uri) as bridge:
                if tab == "token-usage":
                    df = extract_token_usage(bridge, days_back)
                    return _render_token_usage(df)
                elif tab == "llm-calls":
                    df = extract_llm_calls(bridge, days_back)
                    return _render_llm_calls(df)
                elif tab == "trace-summary":
                    df = extract_trace_summary(bridge, days_back)
                    return _render_trace_summary(df)
                elif tab == "span-types":
                    df = extract_span_types(bridge, days_back)
                    return _render_span_types(df)
        except Exception as e:
            return html.Div(f"❌ Erro: {e}", style={"color": "red"})

        return html.Div("Selecione uma tab.")


def _render_token_usage(df: object) -> html.Div:
    """Renderiza tab de token usage."""
    import plotly.express as px

    fig = px.bar(
        df,
        x="day",
        y=["total_input_tokens", "total_output_tokens"],
        color_discrete_sequence=["#1f77b4", "#ff7f0e"],
        title="Token Usage por Dia",
        labels={"value": "Tokens", "day": "Dia", "variable": "Tipo"},
        barmode="stack",
    )

    return html.Div([
        dcc.Graph(figure=fig),
        html.H3("Dados Brutos"),
        html.Pre(df.to_string()),
    ])


def _render_llm_calls(df: object) -> html.Div:
    """Renderiza tab de LLM calls."""
    import plotly.express as px

    fig = px.histogram(
        df,
        x="duration_ms",
        color="span_name",
        title="Distribuição de Latência por Modelo",
        labels={"duration_ms": "Duração (ms)", "span_name": "Modelo"},
    )

    return html.Div([
        dcc.Graph(figure=fig),
        html.H3(f"Total de chamadas LLM: {len(df)}"),
        html.Pre(df.head(20).to_string()),
    ])


def _render_trace_summary(df: object) -> html.Div:
    """Renderiza tab de trace summary."""
    import plotly.express as px

    fig = px.scatter(
        df,
        x="num_spans",
        y="total_duration_ms",
        color="trace_status",
        title="Spans vs Duração Total por Trace",
        labels={"num_spans": "Número de Spans", "total_duration_ms": "Duração Total (ms)"},
    )

    return html.Div([
        dcc.Graph(figure=fig),
        html.H3(f"Total de traces: {len(df)}"),
        html.Pre(df.head(20).to_string()),
    ])


def _render_span_types(df: object) -> html.Div:
    """Renderiza tab de span types."""
    import plotly.express as px

    fig = px.bar(
        df,
        x="span_type",
        y="count",
        title="Distribuição de Tipos de Spans",
        labels={"span_type": "Tipo", "count": "Contagem"},
    )

    return html.Div([
        dcc.Graph(figure=fig),
        html.Pre(df.to_string()),
    ])


def main() -> None:
    """Entry point para rodar o dashboard standalone."""
    import os

    postgres_uri = os.environ.get("MLFLOW_QUACK_POSTGRES_URI")
    if not postgres_uri:
        # Tenta ler do config
        from pathlib import Path

        config_path = Path.home() / ".mlflow-quack" / "config"
        if config_path.exists():
            postgres_uri = config_path.read_text().strip()
        else:
            print("❌ Configure a URI via MLFLOW_QUACK_POSTGRES_URI ou mlflow-quack config")
            sys.exit(1)

    app = create_app(postgres_uri)
    app.run(debug=True, port=8050)


if __name__ == "__main__":
    main()
