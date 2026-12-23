"""Core command dispatch and native extension boundaries."""

import importlib.util

from pulserver import _cli, _ext


def test_the_command_without_a_known_subcommand_prints_its_usage(capsys):
    assert _cli.main(["simulate"]) == 2
    usage = capsys.readouterr().err
    assert "pulserver design" in usage
    assert "pulserver scan " not in usage
    assert "pulserver console " not in usage


def test_scanner_namespace_and_native_fourier_are_not_in_core():
    assert importlib.util.find_spec("pulserver.virtual") is None
    assert not hasattr(_ext, "fourier")
