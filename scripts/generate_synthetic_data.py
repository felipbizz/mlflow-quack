"""Geração de dados sintéticos de tracing MLflow para benchmark.

O objetivo é gerar JSONs pesados e realistas no spans.content — exatamente
o cenário onde o DuckDB brilha vs PostgreSQL JSONB. Quanto maior o JSON,
maior a vantagem colunar do DuckDB sobre o parsing row-based do Postgres.
"""

from __future__ import annotations

import argparse
import random
import string
import time

import mlflow

# ---------------------------------------------------------------------------
# Modelos LLM simulados
# ---------------------------------------------------------------------------
LLM_MODELS = [
    "gpt-4o",
    "gpt-4o-mini",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
    "gemini-2.5-pro",
    "llama-3.3-70b",
]


# ---------------------------------------------------------------------------
# Geradores de conteúdo pesado — quanto maior o JSON, maior a vantagem DuckDB
# ---------------------------------------------------------------------------

def _generate_long_text(min_words: int, max_words: int) -> str:
    """Gera texto longo simulando respostas reais de LLM."""
    word_count = random.randint(min_words, max_words)
    # Frases base para parecer conteúdo real de LLM
    templates = [
        "O conceito de {topic} é fundamental em {domain} porque {reason}.",
        "Quando analisamos {topic} sob a perspectiva de {domain}, observamos que {reason}.",
        "É importante notar que {topic} interage com {domain} de forma que {reason}.",
        "Em termos práticos, {topic} permite que {domain} alcance {reason}.",
        "A implementação de {topic} requer atenção a {domain} pois {reason}.",
    ]
    topics = [
        "attention mechanism", "gradient descent", "batch normalization",
        "token embedding", "positional encoding", "layer normalization",
        "cross-attention", "self-attention", "feed-forward network",
        "residual connection", "dropout regularization", "learning rate scheduling",
        "beam search", "temperature sampling", "top-k filtering",
    ]
    domains = [
        "transformer architecture", "language model pre-training",
        "fine-tuning com LoRA", "reinforcement learning from human feedback",
        "in-context learning", "chain-of-thought reasoning",
        "retrieval-augmented generation", "multi-modal learning",
        "knowledge distillation", "quantization-aware training",
    ]
    reasons = [
        "o modelo consegue capturar dependências de longo alcance",
        "a convergência é mais estável durante o treinamento",
        "a generalização melhora significativamente com mais dados",
        "o custo computacional se reduz sem perda de qualidade",
        "a latência de inferência diminui consideravelmente",
        "o overfitting é mitigado pela regularização implícita",
        "a representação latente torna-se mais discriminativa",
        "o gradiente flui melhor através das camadas profundas",
    ]

    parts = []
    for _ in range(word_count):
        template = random.choice(templates)
        text = template.format(
            topic=random.choice(topics),
            domain=random.choice(domains),
            reason=random.choice(reasons),
        )
        parts.append(text)

    return " ".join(parts)


def _generate_chat_messages(num_messages: int = 5, response_size: str = "large") -> list[dict]:
    """Gera conversa multi-turn com mensagens pesadas.

    Args:
        num_messages: Número de mensagens na conversa (context window).
        response_size: Tamanho das respostas — "small", "medium", "large", "huge".
    """
    size_map = {
        "small": (20, 80),      # ~50-200 tokens
        "medium": (80, 300),    # ~200-800 tokens
        "large": (300, 1000),   # ~800-3000 tokens (cenário comum de chat)
        "huge": (1000, 3000),   # ~3000-10000 tokens (code generation, long docs)
    }
    min_w, max_w = size_map.get(response_size, size_map["large"])

    messages = []
    for i in range(num_messages):
        # User message — menor mas ainda substancial
        if i % 2 == 0:
            user_min = max(10, min_w // 4)
            user_max = max(30, max_w // 4)
            content = _generate_long_text(user_min, user_max)
            messages.append({"role": "user", "content": content})
        else:
            # Assistant response — grande, este é o payload pesado
            content = _generate_long_text(min_w, max_w)
            messages.append({"role": "assistant", "content": content})

    return messages


def _generate_tool_calls(num_tools: int = 3) -> list[dict]:
    """Gera tool calls com payloads JSON extensos (cenário de agente)."""
    tool_names = ["search_web", "read_file", "execute_sql", "call_api", "run_python"]
    tools = []
    for _ in range(num_tools):
        tool_name = random.choice(tool_names)
        # Gera argumentos JSON grandes — simula resultados de API, query results, etc.
        args = {
            "query": _generate_long_text(10, 50),
            "parameters": {
                f"param_{j}": _generate_long_text(5, 20)
                for j in range(random.randint(3, 10))
            },
            "metadata": {
                "source": random.choice(["database", "api", "filesystem", "cache"]),
                "timestamp": time.time(),
                "request_id": "".join(random.choices(string.ascii_lowercase + string.digits, k=32)),
            },
        }
        result = {
            "status": "success",
            "data": [
                {f"field_{k}": _generate_long_text(5, 15) for k in range(random.randint(5, 15))}
                for _ in range(random.randint(2, 8))
            ],
            "execution_time_ms": random.uniform(10, 5000),
        }
        tools.append({
            "tool_name": tool_name,
            "arguments": args,
            "result": result,
        })
    return tools


def _generate_rag_context(num_chunks: int = 8) -> list[dict]:
    """Gera contexto RAG com chunks de documento (cenário de RAG pipeline)."""
    chunks = []
    for i in range(num_chunks):
        chunks.append({
            "chunk_id": f"doc_{i}_chunk_{random.randint(0, 100)}",
            "content": _generate_long_text(50, 200),
            "metadata": {
                "source": f"document_{random.randint(1, 50)}.pdf",
                "page": random.randint(1, 200),
                "score": random.uniform(0.5, 1.0),
                "embedding_model": "text-embedding-3-large",
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# Gerador principal
# ---------------------------------------------------------------------------

def generate_traces(
    num_traces: int,
    experiment_name: str = "mlflow-quack-benchmark",
    response_size: str = "large",
    include_tools: bool = True,
    include_rag: bool = True,
) -> None:
    """Gera traces sintéticos com spans LLM realistas e JSONs pesados.

    Cada trace simula cenários reais que geram JSON grande no spans.content:
    - Conversas multi-turn com respostas longas
    - Tool calls com payloads extensos (agentes)
    - Contexto RAG com múltiplos chunks
    - Metadata rica (token usage, model info, latency breakdown)

    É exatamente nesse cenário de JSON pesado que o DuckDB brilha
    vs PostgreSQL JSONB — o parsing colunar é muito mais eficiente.

    Args:
        num_traces: Número de traces a gerar.
        experiment_name: Nome do experimento MLflow.
        response_size: Tamanho das respostas — "small", "medium", "large", "huge".
        include_tools: Se True, gera spans de tool call.
        include_rag: Se True, gera spans de RAG retrieval.
    """
    mlflow.set_experiment(experiment_name)

    tracking_uri = mlflow.get_tracking_uri()
    print(f"MLflow Tracking URI: {tracking_uri}")
    print(f"Tamanho das respostas: {response_size}")
    print(f"Incluir tool calls: {include_tools}")
    print(f"Incluir RAG context: {include_rag}")

    start_time = time.time()

    for i in range(num_traces):
        model = random.choice(LLM_MODELS)
        input_tokens = random.randint(200, 5000)
        output_tokens = random.randint(500, 15000)
        total_tokens = input_tokens + output_tokens

        # 1. Span LLM — com mensagens pesadas
        messages = _generate_chat_messages(
            num_messages=random.randint(3, 10),
            response_size=response_size,
        )

        # Response com conteúdo extenso
        assistant_content = _generate_long_text(
            *{
                "small": (20, 80),
                "medium": (80, 300),
                "large": (300, 1000),
                "huge": (1000, 3000),
            }[response_size]
        )

        llm_inputs = {"messages": messages, "model": model, "temperature": 0.7}
        llm_outputs = {
            "choices": [{
                "message": {"role": "assistant", "content": assistant_content},
                "finish_reason": random.choice(["stop", "length"]),
            }],
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            },
        }

        with mlflow.start_span(name=f"chat_completion_{model}") as span:
            span.set_inputs(llm_inputs)
            span.set_outputs(llm_outputs)
            span.set_attributes({
                "mlflow.spanType": "LLM",
                "mlflow.chat.tokenUsage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                },
            })

        # 2. Span de Tool Call — com payload grande (cenário de agente)
        if include_tools and random.random() < 0.6:
            tool_calls = _generate_tool_calls(num_tools=random.randint(1, 5))
            with mlflow.start_span(name="tool_execution") as tool_span:
                tool_span.set_inputs({"tool_calls": tool_calls})
                tool_span.set_outputs({
                    "results": [tc["result"] for tc in tool_calls],
                    "execution_time_ms": sum(tc["result"]["execution_time_ms"] for tc in tool_calls),
                })
                tool_span.set_attributes({"mlflow.spanType": "TOOL"})

        # 3. Span de RAG Retrieval — com chunks pesados (cenário RAG)
        if include_rag and random.random() < 0.4:
            rag_chunks = _generate_rag_context(num_chunks=random.randint(4, 12))
            with mlflow.start_span(name="rag_retrieval") as rag_span:
                rag_span.set_inputs({
                    "query": _generate_long_text(10, 30),
                    "top_k": len(rag_chunks),
                })
                rag_span.set_outputs({"retrieved_chunks": rag_chunks})
                rag_span.set_attributes({"mlflow.spanType": "CHAIN"})

        # Progress indicator
        if (i + 1) % 1_000 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            print(f"  [{i + 1:,}/{num_traces:,}] traces gerados ({rate:.0f}/s)")

    elapsed = time.time() - start_time
    print(f"\n✅ {num_traces:,} traces gerados em {elapsed:.1f}s ({num_traces / elapsed:.0f} traces/s)")


def main() -> None:
    """Entry point do script."""
    parser = argparse.ArgumentParser(description="Gera dados sintéticos de tracing MLflow")
    parser.add_argument("--num-traces", type=int, default=100_000, help="Número de traces a gerar")
    parser.add_argument("--mlflow-uri", default="http://localhost:5000", help="URI do MLflow Server")
    parser.add_argument("--experiment", default="mlflow-quack-benchmark", help="Nome do experimento")
    parser.add_argument(
        "--response-size",
        choices=["small", "medium", "large", "huge"],
        default="large",
        help="Tamanho das respostas LLM (maior = mais vantagem DuckDB)",
    )
    parser.add_argument("--no-tools", action="store_true", help="Desabilitar tool calls")
    parser.add_argument("--no-rag", action="store_true", help="Desabilitar RAG context")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.mlflow_uri)
    generate_traces(
        args.num_traces,
        args.experiment,
        response_size=args.response_size,
        include_tools=not args.no_tools,
        include_rag=not args.no_rag,
    )


if __name__ == "__main__":
    main()
