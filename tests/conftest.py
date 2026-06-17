"""Fixtures compartilhadas para os testes."""

from __future__ import annotations

import pytest

from mlflow_quack.safety import SafetyConfig


@pytest.fixture
def safety_config() -> SafetyConfig:
    """Configuração de segurança para testes."""
    return SafetyConfig(max_days_back=30, max_rows=10_000)
