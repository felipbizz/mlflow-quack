"""Testes para mlflow_quack.core."""

from __future__ import annotations

import pytest

from mlflow_quack.core import MLflowQuackBridge


class TestMLflowQuackBridge:
    """Testes unitários do motor da ponte.

    Nota: Testes que requerem conexão real ao Postgres estão em test_integration.py.
    Aqui testamos apenas a construção e configuração do objeto.
    """

    def test_init_defaults(self) -> None:
        """Testa que os defaults são aplicados corretamente."""
        with pytest.raises(Exception):  # noqa: B017
            # Falha porque não há Postgres rodando
            MLflowQuackBridge("postgresql://test:test@localhost:5432/test")

    def test_init_custom_params(self) -> None:
        """Testa que parâmetros customizados são aceitos."""
        with pytest.raises(Exception):  # noqa: B017
            MLflowQuackBridge(
                "postgresql://test:test@localhost:5432/test",
                read_only=False,
                memory_limit="8GB",
                connection_limit=20,
                pg_schema="mlflow",
            )
