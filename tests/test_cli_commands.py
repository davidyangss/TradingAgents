"""Regression coverage for the public CLI command shape."""

from unittest import mock

from typer.testing import CliRunner

import cli.main as m


runner = CliRunner()


def test_analyze_is_exposed_as_a_subcommand():
    result = runner.invoke(m.app, ["analyze", "--help"])

    assert result.exit_code == 0
    assert "--checkpoint" in result.output
    assert "--clear-checkpoints" in result.output


def test_analyze_checkpoint_flag_reaches_run_analysis():
    with mock.patch.object(m, "run_analysis") as run_analysis:
        result = runner.invoke(m.app, ["analyze", "--checkpoint"])

    assert result.exit_code == 0
    run_analysis.assert_called_once_with(checkpoint=True)


def test_clear_checkpoints_uses_configured_cache_before_analysis(tmp_path):
    config = dict(m.DEFAULT_CONFIG, data_cache_dir=str(tmp_path))
    with (
        mock.patch.object(m, "DEFAULT_CONFIG", config),
        mock.patch("tradingagents.graph.checkpointer.clear_all_checkpoints", return_value=2),
        mock.patch.object(m, "run_analysis") as run_analysis,
    ):
        result = runner.invoke(m.app, ["analyze", "--clear-checkpoints"])

    assert result.exit_code == 0
    assert "Cleared 2 checkpoint(s)." in result.output
    run_analysis.assert_called_once_with(checkpoint=None)
