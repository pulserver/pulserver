"""The reconstruction benchmark can acquire and replay in separate environments."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

from pulserver.host._blocks import format_limits


@pytest.fixture
def benchmark():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_recon.py"
    spec = importlib.util.spec_from_file_location("benchmark_recon", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_new_scan_runs_external_scanner_with_prescription(
    benchmark, tmp_path, monkeypatch
):
    scanner = tmp_path / "scanner"
    scanner.touch(mode=0o755)
    monkeypatch.chdir(tmp_path)
    calls = []

    def run(command, *, check, cwd):
        calls.append((command, check, cwd))

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    limits = format_limits(benchmark.LIMITS)
    work = tmp_path / "work"
    raw, store = benchmark.scan("gre2d-R2", work, limits, "cpu", "./scanner")
    [(command, check, cwd)] = calls
    assert command[:2] == [str(scanner.resolve()), "scan"]
    assert check and cwd == raw.parent
    for flag, value in {
        "--plugins": benchmark.SEQUENCES,
        "--plugin": "gre2d",
        "--protocol": cwd / "protocol.txt",
        "--limits": cwd / "limits.txt",
        "--store": store,
        "--mrd": raw,
        "--coil": "head8/head32",
        "--phantom": "brainweb",
        "--spacing": "2",
        "--device": "cpu",
    }.items():
        assert command[command.index(flag) + 1] == str(value)
    assert (cwd / "limits.txt").read_text() == limits
    assert "Ry: 2\n" in (cwd / "protocol.txt").read_text()


def test_missing_scanner_refuses_new_scan_before_writing(benchmark, tmp_path):
    limits = format_limits(benchmark.LIMITS)
    with pytest.raises(RuntimeError, match="New acquisitions require"):
        benchmark.scan("gre2d-R2", tmp_path, limits, "cpu", str(tmp_path / "absent"))
    assert not (tmp_path / "gre2d-R2").exists()


def test_cached_raw_is_reused_without_scanner_or_changed_inputs(
    benchmark, tmp_path, monkeypatch
):
    scanner = tmp_path / "scanner"
    scanner.touch(mode=0o755)
    limits = format_limits(benchmark.LIMITS)
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: None)
    raw, store = benchmark.scan("gre2d-R2", tmp_path, limits, None, str(scanner))
    # The cache contract is independent of the content's reconstruction, which
    # is covered by the replay worker and reconstruction integration tests.
    raw.write_bytes(b"unchanged acquisition")
    store.mkdir()
    scanner.unlink()

    def unexpected(*args, **kwargs):
        raise AssertionError("cached data must not invoke the scanner")

    monkeypatch.setattr(benchmark.subprocess, "run", unexpected)
    assert benchmark.scan("gre2d-R2", tmp_path, limits, None, str(scanner)) == (
        raw,
        store,
    )
    assert raw.read_bytes() == b"unchanged acquisition"
    with pytest.raises(RuntimeError, match="different inputs"):
        benchmark.scan("gre2d-R2", tmp_path, limits + "\n", None, str(scanner))
    assert raw.read_bytes() == b"unchanged acquisition"


def test_failed_new_scan_removes_partial_raw(benchmark, tmp_path, monkeypatch):
    scanner = tmp_path / "scanner"
    scanner.touch(mode=0o755)

    def refused(command, **kwargs):
        raw = Path(command[command.index("--mrd") + 1])
        raw.write_bytes(b"incomplete")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(benchmark.subprocess, "run", refused)
    with pytest.raises(subprocess.CalledProcessError):
        benchmark.scan(
            "gre2d-R2", tmp_path, format_limits(benchmark.LIMITS), None, str(scanner)
        )
    assert not (tmp_path / "gre2d-R2" / "raw.h5").exists()
