"""Shared `CliRunner` helper for exercising `smartrodent.cli` commands in tests."""

from pathlib import Path

from click.testing import CliRunner

from smartrodent.cli import cli


def invoke(command: str, config_path: Path):
    """Run a CLI command against `config_path`, letting exceptions propagate.

    Args:
        command: Click subcommand name, e.g. "downsample".
        config_path: YAML configuration passed as the command's positional argument.

    Returns:
        The `click.testing.Result`.
    """
    return CliRunner().invoke(cli, [command, str(config_path)], catch_exceptions=False)
