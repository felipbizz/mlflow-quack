"""Testes para mlflow_quack.cli."""

from __future__ import annotations

from click.testing import CliRunner

from mlflow_quack.cli import main


class TestCLI:
    def test_version(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0
        assert "mlflow-quack" in result.output

    def test_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "MLflow Quack Bridge" in result.output

    def test_inspect_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["inspect", "--help"])
        assert result.exit_code == 0
        assert "schema" in result.output.lower()

    def test_query_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["query", "--help"])
        assert result.exit_code == 0
        assert "days-back" in result.output
