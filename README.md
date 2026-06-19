# 🦆 MLflow Quack Bridge

Camada analítica colunar para o Postgres do MLflow via DuckDB.

## O que é?

O MLflow Quack Bridge é uma ferramenta que conecta o DuckDB ao PostgreSQL onde o MLflow armazena traces e spans de LLM, ativando otimizações de filter pushdown, binary copy e scan paralelo para extrair dados de JSONs pesados com velocidade analítica.

**Analogia:** Se o Langfuse usa Postgres + ClickHouse, nós usamos Postgres + DuckDB local — mesma arquitetura híbrida (OLTP + OLAP), sem infraestrutura adicional.

## 📊 Benchmark

Comparativo: **4 queries analíticas** (token usage, latency, trace summary, status distribution) sobre **6.935 traces + 4.861 spans** com JSONs pesados (~100MB na tabela `spans`), 5 iterações.

| Engine | Tempo (4 queries) | Modo |
|--------|-------------------|------|
| **DuckDB Quack (materializado)** | **2.0s** | Dados copiados para formato colunar (one-time: 22.6s) |
| PostgreSQL JSONB | 5.4s | Processamento server-side |

**🚀 Speedup: 2.7×** com dados materializados — e a vantagem escala com volume e complexidade dos JSONs.

> O modo `materialize()` copia dados uma vez para formato colunar nativo do DuckDB, ideal para dashboards e análises repetitivas — replicando o padrão Langfuse (Postgres → ClickHouse).

### Gráficos

![Comparativo de tempo por cenário](docs/benchmark_comparison.png)

![Variância por iteração](docs/benchmark_variance.png)

![Speedup com intervalos de confiança](docs/benchmark_speedup.png)

## Instalação

```bash
uv tool install mlflow-quack
```

## Uso Rápido

```bash
# Configurar conexão
mlflow-quack config --postgres-uri postgresql://user:pass@host:5432/mlflow

# Inspecionar schema
mlflow-quack inspect

# Extrair chamadas LLM dos últimos 7 dias
mlflow-quack query --days-back 7 --type llm-calls

# Token usage em CSV
mlflow-quack query --days-back 30 --type token-usage --format csv

# Demo completo (sobe Docker, gera dados, benchmark, dashboard)
mlflow-quack demo
```

## Arquitetura

```
[App LLM] → MLflow Server → PostgreSQL (OLTP)
                                    ↓
[mlflow-quack] → DuckDB (ATTACH READ_ONLY)
                    ├── Filter Pushdown
                    ├── Projection Pushdown
                    ├── Binary Copy (Arrow)
                    └── json_extract() → DataFrame

[mlflow-quack] → DuckDB (MATERIALIZE)
                    ├── Copia dados para formato colunar (one-time)
                    ├── Queries subsequentes sem acesso ao Postgres
                    └── Vectorized JSON extraction → DataFrame
```

## Desenvolvimento

```bash
# Instalar com dev dependencies
uv sync --extra dev

# Rodar testes
uv run pytest

# Lint
uv run ruff check .

# Subir ambiente Docker
docker compose up -d --wait
```

## Stack

| Pacote | Versão |
|--------|--------|
| Python | 3.13+ |
| MLflow | 3.14+ |
| DuckDB | 1.5+ |
| Plotly | 6.8+ |
| Click | 8.4+ |
| Pandas | 2.x |
| PyArrow | 24.x |

## Licença

MIT
