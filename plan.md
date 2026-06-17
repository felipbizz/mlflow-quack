O objetivo central é criar o **"puxadinho analítico oficial"** (a ponte arquitetural): o MLflow continua salvando tudo no Postgres (escrita OLTP rápida), e a sua ferramenta entra exclusivamente como a camada colunar acoplada (leitura OLAP ultra-rápida) que destrincha os JSONs de LLM. O comando `demo` servirá apenas para provar esse conceito na prática de forma visual e empacotada.

Para alinhar 100% com a arquitetura híbrida do Langfuse (Postgres + ClickHouse), mas usando a eficiência local do **DuckDB + Protocolo Quack**, aqui está a definição do **Planejamento Definitivo e Robusto**.

---

# 📋 Planejamento Definitivo: MLflow Quack Bridge (MAB)

## 🏗️ 1. Definição da Arquitetura de Referência

O seu projeto implementará a exata topologia de banco duplo que resolve o problema de escala de dados em IA Generativa:

1. **Ingestão (OLTP):** Sua aplicação ➔ MLflow Server ➔ **PostgreSQL** (Escreve Traces e Spans lineares rapidamente).
2. **Consulta (OLAP):** Usuário ➔ Sua CLI/SDK (`mlflow-quack`) ➔ **DuckDB (Engine Local)** ⚡ (Usa o Protocolo Quack para processar e filtrar os JSONs pesados direto no hardware do Postgres, trazendo apenas os resultados mastigados).

### Stack Tecnológico (Versões Atuais — Junho 2026)

| Pacote | Versão | Nota |
|--------|--------|------|
| Python | **3.13.x** | 3.14.6 é latest mas muito novo; 3.13 é estável e maduro |
| MLflow | **3.14.0** | MLflow 3.x com tracing nativo e schema próprio |
| DuckDB | **1.5.4** | Extension postgres madura com filter pushdown |
| Plotly | **6.8.0** | Dashboard interativo (substitui Streamlit) |
| Dash | **3.0.0** | Framework web para o dashboard Plotly |
| Click | **8.4.1** | CLI framework |
| Pandas | **3.0.3** | Com PyArrow backend nativo |
| PyArrow | **24.0.0** | Zero-copy transfer DuckDB→pandas |
| uv | **0.11.21** | Package manager moderno |

---

## 🗺️ 2. Schema Real do MLflow Tracing (PostgreSQL)

> ⚠️ **Crítico:** O MLflow 3.x usa tabelas `trace_info` e `spans`, NÃO `mlflow_traces_table`. Os dados de inputs/outputs ficam serializados como JSON dentro de `spans.content`, não como colunas diretas.

### Tabela `trace_info`

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| request_id | String(50) | **PK** do trace |
| experiment_id | Integer | FK → experiments |
| timestamp_ms | BigInteger | Timestamp da requisição |
| execution_time_ms | BigInteger | Duração total em ms |
| status | String(50) | Status do trace (OK, ERROR, etc.) |
| client_request_id | String(50) | ID do cliente |
| request_preview | String(1000) | Preview do input (truncado) |
| response_preview | String(1000) | Preview do output (truncado) |
| db_payload_generation | Integer | Geração do payload |

**Index:** `(experiment_id, timestamp_ms)`

### Tabela `spans` ⚡ (onde o JSON pesado mora)

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| trace_id | String(50) | FK → trace_info.request_id (CASCADE) |
| experiment_id | Integer | FK → experiments |
| span_id | String(50) | ID do span |
| parent_span_id | String(50) | Span pai (null = root span) |
| name | Text | Nome do span |
| type | String(500) | Tipo: LLM, TOOL, CHAIN, etc. |
| status | String(50) | Status do span |
| start_time_unix_nano | BigInteger | Início em nanosegundos Unix |
| end_time_unix_nano | BigInteger | Fim em nanosegundos Unix |
| duration_ns | BigInteger | Computado: end - start (persistido) |
| **content** | **Text** | **JSON com inputs, outputs, attributes** |
| dimension_attributes | MutableJSON | Atributos dimensionais |

**Indexes:** `experiment_id`; `(experiment_id, status, type)`; `(experiment_id, type, status)`; `(experiment_id, duration_ns)`

### Estrutura JSON dentro de `spans.content`

```json
{
  "attributes": {
    "mlflow.spanInputs": "{\"messages\": [...], \"model\": \"gpt-4o\"}",
    "mlflow.spanOutputs": "{\"choices\": [...], \"usage\": {...}}",
    "mlflow.spanType": "LLM",
    "mlflow.spanFunctionName": "my_llm_call",
    "mlflow.chat.tokenUsage": "{\"input_tokens\": 150, \"output_tokens\": 300, \"total_tokens\": 450}",
    "mlflow.chat.tools": "..."
  },
  "status": { "code": "STATUS_CODE_OK", "message": "" }
}
```

> **Nota:** `mlflow.spanInputs` e `mlflow.spanOutputs` são strings JSON **serializadas dentro** do JSON de attributes. Para extrair dados, é necessário duplo parsing: primeiro `json_extract_string(content, '$.attributes.mlflow.spanInputs')` e depois parsear o resultado como JSON.

### Tabelas auxiliares de tracing

| Tabela | Descrição |
|--------|-----------|
| `trace_tags` | Tags do trace (key, value, request_id) |
| `trace_metadata` | Metadata do trace (key, value, request_id) |
| `trace_metrics` | Métricas do trace (request_id, key, value) |
| `span_metrics` | Métricas do span (trace_id, span_id, key, value) |
| `assessments` | Avaliações do trace (assessment_id, trace_id, name, value, etc.) |

---

## 📅 3. Cronograma de Desenvolvimento (Fases)

### Fase 1: Fundação do Projeto + Engenharia Reversa Automatizada

Antes de ler os dados, precisamos garantir onde e como eles são salvos pelo MLflow para mapear as queries do DuckDB. Desta vez, com **descoberta automática** em vez de inspeção manual.

* [ ] Inicializar projeto com `uv init` (Python 3.13)
* [ ] Configurar `pyproject.toml` com versões atualizadas (ver seção 4)
* [ ] Criar Docker Compose com Postgres 16 + MLflow 3.14.0
* [ ] Implementar `schema.py` — descoberta automática do schema:
  - Conectar ao Postgres e inspecionar `information_schema.columns` para tabelas `trace_info`, `spans`, `trace_*`, `span_*`
  - Mapear tipos de colunas e indexes existentes
  - Detectar estrutura do JSON em `spans.content` via amostragem
  - Gerar relatório de schema (usado pelas queries da Fase 2)
* [ ] Gerar dados sintéticos de tracing com MLflow 3.x API (`@mlflow.trace`, `mlflow.start_span`)
* [ ] Validar que os dados aparecem nas tabelas corretas do Postgres

### Fase 2: Construção da Ponte Analítica (`core.py` + `safety.py` + `extractors.py`)

Aqui você programa o motor que faz o DuckDB se comportar como o ClickHouse do Langfuse.

* [ ] `core.py` — `MLflowQuackBridge`:
  - `__init__(postgres_uri, read_only=True, memory_limit='4GB')`
  - Aceitar URI PostgreSQL diretamente (sem parsing manual — DuckDB aceita `postgresql://user:pass@host:port/dbname`)
  - `ATTACH` com `READ_ONLY` nativo: `ATTACH '...' AS pg_mlflow (TYPE postgres, READ_ONLY)`
  - Configurar `SET memory_limit = '4GB'` (proteção de RAM — correto, não `max_memory`)
  - Configurar `SET preserve_insertion_order = false` (performance)
  - Configurar `SET pg_experimental_filter_pushdown = true` (já default, mas explícito)
  - Configurar `SET pg_use_binary_copy = true` (transfer Arrow eficiente)
  - Configurar `SET pg_use_ctid_scan = true` (scan paralelo)
  - Conexão com retry e timeout configurável

* [ ] `safety.py` — Proteções de infraestrutura:
  - **Controle de Concorrência:** Usar `READ_ONLY` no ATTACH (não `READ UNCOMMITTED`). Nenhuma query analítica pode dar *lock* nas escritas do MLflow.
  - **Filtros Mandatórios (Pushdown):** Impedir varreduras completas. Exigir `days_back` para que o DuckDB envie o filtro temporal direto para o Postgres antes de trafegar os dados.
  - **Gerenciamento de Memória (Anti-OOM):** `SET memory_limit` rígido, forçando spill to disk caso o volume ultrapasse a RAM.
  - **Connection Pooling:** `SET pg_connection_limit` para limitar conexões simultâneas.
  - **Validação de URI:** Prevenir SQL injection no ATTACH.

* [ ] `extractors.py` — Extração colunar de JSON:
  - `extract_llm_calls(days_back)` → DataFrame com: request_id, span_id, span_name, span_type, start_time, end_time, duration_ms, input_tokens, output_tokens, total_tokens, model_name, user_prompt, assistant_response
  - `extract_token_usage(days_back)` → DataFrame agregado de tokens por modelo/período
  - `extract_trace_summary(days_back)` → DataFrame com métricas por trace
  - Usar `json_extract_string()` do DuckDB para achatar JSON
  - Usar PyArrow para zero-copy DuckDB→pandas

### Fase 3: CLI (`cli.py`)

Interface de linha de comando completa.

* [ ] `mlflow-quack inspect` — Mostra schema descoberto, tabelas, indexes
* [ ] `mlflow-quack query --days-back 7 --type llm-calls` — Executa queries predefinidas
* [ ] `mlflow-quack query --days-back 7 --type token-usage --format csv` — Output em CSV/JSON
* [ ] `mlflow-quack demo` — Sobe ambiente Docker, gera dados, roda benchmark
* [ ] `mlflow-quack config --postgres-uri ...` — Configura URI persistente

### Fase 4: Dashboard (`dashboard.py`)

Painel visual Plotly Dash para demonstração e uso interativo.

* [ ] Dashboard Plotly Dash com:
  - Gráfico comparativo de performance (Postgres direto vs DuckDB bridge)
  - Tabela de traces com filtros interativos
  - Gráficos de token usage por modelo/período
  - Latency distribution por span type
* [ ] Integração com `mlflow-quack demo` — sobe automaticamente
* [ ] Layout responsivo com Dash Bootstrap Components

### Fase 5: Testes e Validação

* [ ] Testes unitários com pytest (core, safety, extractors)
* [ ] Testes de integração com Postgres real (Docker)
* [ ] Benchmark automatizado: Postgres JSONB vs DuckDB json_extract (validar ≥10x)
* [ ] Teste de isolamento: query massiva NÃO causa locks no Postgres
* [ ] Teste end-to-end do `mlflow-quack demo`

---

## 🛠️ 4. Esqueleto Inicial do Projeto (Pronto para Codar)

### Configuração do Projeto (`pyproject.toml`)

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "mlflow-quack"
version = "0.1.0"
description = "Camada analítica colunar para o Postgres do MLflow via DuckDB"
requires-python = ">=3.13"
dependencies = [
    "mlflow>=3.14.0",
    "duckdb>=1.5.0",
    "plotly>=6.8.0",
    "dash>=3.0.0",
    "click>=8.4.0",
    "pandas>=3.0.0",
    "pyarrow>=24.0.0",
]

[project.scripts]
mlflow-quack = "mlflow_quack.cli:main"

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-docker>=3.0.0",
    "ruff>=0.11.0",
]

[tool.ruff]
target-version = "py313"
```

### O Motor da Ponte (`mlflow_quack/core.py`)

```python
import duckdb
import pandas as pd


class MLflowQuackBridge:
    """Ponte analítica colunar: DuckDB lê o Postgres do MLflow em modo READ_ONLY."""

    def __init__(self, postgres_uri: str, *, read_only: bool = True, memory_limit: str = "4GB"):
        self.con = duckdb.connect(database=":memory:")
        self.pg_conn_str = postgres_uri  # DuckDB aceita URI PostgreSQL diretamente
        self._read_only = read_only
        self._memory_limit = memory_limit
        self._setup_quack_engine()

    def _setup_quack_engine(self) -> None:
        # Instala e carrega a extension postgres do DuckDB
        self.con.execute("INSTALL postgres; LOAD postgres;")

        # ATTACH com READ_ONLY — zero risco de lock no Postgres de produção
        attach_mode = "READ_ONLY" if self._read_only else ""
        attach_opts = f"TYPE postgres{', READ_ONLY' if self._read_only else ''}"
        self.con.execute(f"ATTACH '{self.pg_conn_str}' AS pg_mlflow ({attach_opts});")

        # Otimizações do Protocolo Quack
        self.con.execute("SET pg_experimental_filter_pushdown = true;")   # Filter pushdown para o Postgres
        self.con.execute("SET pg_use_binary_copy = true;")                # Transfer via Arrow binary
        self.con.execute("SET pg_use_ctid_scan = true;")                  # Scan paralelo por CTID

        # Proteções de memória e performance
        self.con.execute(f"SET memory_limit = '{self._memory_limit}';")   # Anti-OOM (spill to disk)
        self.con.execute("SET preserve_insertion_order = false;")         # Performance em queries analíticas

    def extract_llm_calls(self, days_back: int) -> pd.DataFrame:
        """Extrai chamadas LLM dos spans, achatando o JSON de content em colunas."""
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
        return self.con.execute(query).df()

    def extract_token_usage(self, days_back: int) -> pd.DataFrame:
        """Agrega uso de tokens por modelo e período."""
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
        return self.con.execute(query).df()
```

### Estrutura de Arquivos do Projeto

```
mlflow-quack/
├── pyproject.toml
├── README.md
├── CLAUDE.md
├── docker-compose.yaml
├── .github/
│   └── workflows/
│       └── ci.yaml
├── src/
│   └── mlflow_quack/
│       ├── __init__.py
│       ├── core.py          # MLflowQuackBridge
│       ├── schema.py        # Auto-discovery do schema
│       ├── safety.py        # Proteções de infraestrutura
│       ├── extractors.py    # Extratores colunares de JSON
│       ├── cli.py           # CLI (Click)
│       └── dashboard.py     # Dashboard Plotly Dash
├── tests/
│   ├── conftest.py
│   ├── test_core.py
│   ├── test_safety.py
│   ├── test_extractors.py
│   ├── test_cli.py
│   └── test_integration.py
├── scripts/
│   ├── generate_synthetic_data.py
│   └── benchmark.py
└── docker/
    ├── postgres.conf
    └── mlflow-entrypoint.sh
```

---

## ⚠️ 5. Critérios de Sucesso (Métricas de Validação)

Para considerar o projeto concluído e robusto, ele deve passar nos seguintes testes:

1. **Diferença de Performance:** A extração e contagem de tokens nos JSONs usando a sua ponte DuckDB deve ser, no mínimo, **10x mais rápida** do que fazer a mesma extração usando funções nativas de JSONB no Postgres puro.
2. **Isolamento de Produção:** Rodar uma query analítica massiva através da sua lib não pode causar picos de *Lock Duration* (bloqueios) na tabela principal do Postgres. Validado via `pg_stat_activity`.
3. **Experiência do Usuário (DevEx):** O comando `uvx mlflow-quack demo` deve rodar do início ao fim sem exigir que o usuário configure manualmente nenhuma variável de ambiente ou banco de dados.
4. **Correção de Schema:** O schema do MLflow é descoberto automaticamente por `schema.py` — zero hardcoding de nomes de tabela/coluna.

Com este planejamento estratégico definido, você tem em mãos o escopo exato para construir uma ferramenta extremamente técnica, elegante e com alto valor para a comunidade de engenharia de dados e MLOps.
