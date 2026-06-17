"""Testes para mlflow_quack.safety."""

from __future__ import annotations

import pytest

from mlflow_quack.safety import (
    SafetyConfig,
    build_safe_query,
    validate_days_back,
    validate_postgres_uri,
    validate_table_name,
)


class TestValidatePostgresUri:
    def test_valid_postgresql_uri(self) -> None:
        uri = "postgresql://user:pass@host:5432/dbname"
        assert validate_postgres_uri(uri) == uri

    def test_valid_postgres_uri(self) -> None:
        uri = "postgres://user:pass@host:5432/dbname"
        assert validate_postgres_uri(uri) == uri

    def test_invalid_scheme(self) -> None:
        with pytest.raises(ValueError, match="deve começar com"):
            validate_postgres_uri("mysql://user:pass@host/db")

    def test_sql_injection_semicolon(self) -> None:
        with pytest.raises(ValueError, match="suspeitos"):
            validate_postgres_uri("postgresql://user; DROP TABLE--@host:5432/db")

    def test_sql_injection_comment(self) -> None:
        with pytest.raises(ValueError, match="suspeitos"):
            validate_postgres_uri("postgresql://user:pass--@host:5432/db")

    def test_strips_whitespace(self) -> None:
        uri = "  postgresql://user:pass@host:5432/db  "
        assert validate_postgres_uri(uri) == uri.strip()


class TestValidateDaysBack:
    def test_valid_days(self) -> None:
        assert validate_days_back(7) == 7
        assert validate_days_back(365) == 365

    def test_zero_days(self) -> None:
        with pytest.raises(ValueError, match="positivo"):
            validate_days_back(0)

    def test_negative_days(self) -> None:
        with pytest.raises(ValueError, match="positivo"):
            validate_days_back(-1)

    def test_exceeds_max(self) -> None:
        config = SafetyConfig(max_days_back=30)
        with pytest.raises(ValueError, match="excede o máximo"):
            validate_days_back(31, config)

    def test_at_max(self) -> None:
        config = SafetyConfig(max_days_back=30)
        assert validate_days_back(30, config) == 30


class TestValidateTableName:
    def test_allowed_table(self) -> None:
        assert validate_table_name("trace_info") == "trace_info"
        assert validate_table_name("spans") == "spans"

    def test_disallowed_table(self) -> None:
        with pytest.raises(ValueError, match="não está na whitelist"):
            validate_table_name("secret_table")

    def test_custom_whitelist(self) -> None:
        config = SafetyConfig(allowed_tables=frozenset({"custom_table"}))
        assert validate_table_name("custom_table", config) == "custom_table"


class TestBuildSafeQuery:
    def test_adds_limit(self) -> None:
        query = "SELECT * FROM trace_info"
        result = build_safe_query(query, days_back=7, max_rows=1000)
        assert "LIMIT 1000" in result

    def test_preserves_existing_limit(self) -> None:
        query = "SELECT * FROM trace_info LIMIT 50"
        result = build_safe_query(query, days_back=7)
        assert "LIMIT 50" in result
        # Não deve adicionar LIMIT duplo
        assert result.count("LIMIT") == 1

    def test_invalid_days_back(self) -> None:
        with pytest.raises(ValueError):
            build_safe_query("SELECT 1", days_back=0)
