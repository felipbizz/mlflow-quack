# 🦆 MLflow Quack Bridge

Camada analítica colunar para o Postgres do MLflow via DuckDB.

## O que é?

O MLflow Quack Bridge é uma ferramenta que conecta o DuckDB ao PostgreSQL onde o MLflow armazena traces e spans de LLM, ativando otimizações de filter pushdown, binary copy e scan paralelo para extrair dados de JSONs pesados com velocidade analítica.

**Analogia:** Se o Langfuse usa Postgres + ClickHouse, nós usamos Postgres + DuckDB local — mesma arquitetura híbrida (OLTP + OLAP), sem infraestrutura adicional.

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
| Pandas | 3.0+ |

## Licença

MIT
