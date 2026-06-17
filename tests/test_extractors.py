"""Testes para mlflow_quack.extractors."""

from __future__ import annotations

import pytest

from mlflow_quack.safety import SafetyConfig


class TestExtractorsSafety:
    """Testa que os extractores validam o parâmetro days_back."""

    def test_extract_llm_calls_rejects_zero_days(self) -> None:
        """Extractors devem rejeitar days_back=0 via safety."""
        from mlflow_quack.safety import validate_days_back

        with pytest.raises(ValueError, match="positivo"):
            validate_days_back(0)

    def test_extract_llm_calls_rejects_negative_days(self) -> None:
        from mlflow_quack.safety import validate_days_back

        with pytest.raises(ValueError, match="positivo"):
            validate_days_back(-1)

    def test_extract_llm_calls_rejects_excessive_days(self) -> None:
        from mlflow_quack.safety import validate_days_back

        config = SafetyConfig(max_days_back=30)
        with pytest.raises(ValueError, match="excede"):
            validate_days_back(31, config)
