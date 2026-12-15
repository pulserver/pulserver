"""The warm design server: forwarded calls, each answered in a child of its own."""

import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
from _host import LIMITS, PLUGINS

from pulserver.host._blocks import format_limits
from pulserver.host._server import answer
from pulserver.protocol._wire import (
    PROTOCOL_BEGIN,
    PROTOCOL_END,
    parse_rf_definitions,
    parse_rf_layout,
)

DEADLINE = 60.0


def block(values):
    lines = [f"{name}: {value}" for name, value in values.items()]
    return "\n".join([PROTOCOL_BEGIN, *lines, PROTOCOL_END]) + "\n"


def command(*args, stdin="", env=None):
    return subprocess.run(
        [sys.executable, "-m", "pulserver._cli", "design", *args],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=DEADLINE,
    )


@pytest.fixture
def limits_file(tmp_path):
    path = tmp_path / "limits"
    path.write_text(format_limits(LIMITS))
    return path


@pytest.fixture
def server():
    """A warm server over the test plugins, whose stalling plugin marks a file.

    The socket is in a directory of its own under the system's temporary
    directory: a pytest directory can exceed the length of a Unix socket path.
    """
    directory = Path(tempfile.mkdtemp(prefix="ps"))
    socket_path = directory / "s"
    marker = directory / "stalled"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "pulserver._cli",
            "design",
            "serve",
            "--plugins",
            str(PLUGINS),
            "--socket",
            str(socket_path),
        ],
        env={**os.environ, "PULSERVER_STALL_MARKER": str(marker)},
    )
    deadline = time.monotonic() + DEADLINE
    while not socket_path.exists():
        if process.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError("the design server did not start")
        time.sleep(0.05)
    process.socket = socket_path
    process.marker = marker
    yield process
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=DEADLINE)
    shutil.rmtree(directory, ignore_errors=True)


def calls(limits_file, store=None):
    common = ["--plugins", str(PLUGINS), "--plugin", "gre2d"]
    with_limits = [*common, "--limits", str(limits_file)]
    stored = (
        [*with_limits, "--store", str(store), "--scan", "scan"]
        if store is not None
        else None
    )
    return common, with_limits, stored


def test_a_forwarded_call_replies_as_the_call_answered_in_its_own_process(
    server, limits_file, tmp_path
):
    common, with_limits, stored = calls(limits_file, tmp_path / "designs")
    request = block({"nx": 32, "ny": 32, "TE": 5000})
    forwarded = ["--socket", str(server.socket)]
    for args, stdin in (
        (["list", *common], ""),
        (["validate", *with_limits], request),
        (["generate", *stored], request),
    ):
        direct = command(*args, stdin=stdin)
        through = command(*args, *forwarded, stdin=stdin)
        assert (through.returncode, through.stdout) == (
            direct.returncode,
            direct.stdout,
        )
        assert direct.returncode == 0


def test_a_forwarded_rf_request_replies_as_the_call_answered_in_its_own_process(
    server, limits_file
):
    common = [
        "--plugins",
        str(PLUGINS),
        "--plugin",
        "rf_train",
        "--limits",
        str(limits_file),
    ]
    forwarded = ["--socket", str(server.socket)]
    for args, stdin, opens in (
        (["list", *common], "", "PROTOCOL\n"),
        (["list", *common, "--rf-definitions"], "", "[RfDefinitions]"),
        (["validate", *common, "--rf-layout"], block({"etl": 4}), "[RfLayout]"),
    ):
        direct = command(*args, stdin=stdin)
        through = command(*args, *forwarded, stdin=stdin)
        assert (through.returncode, through.stdout) == (
            direct.returncode,
            direct.stdout,
        )
        assert direct.returncode == 0
        assert opens in direct.stdout


def test_a_listing_request_carrying_limits_and_store_answers_the_protocol(tmp_path):
    store = tmp_path / "designs"
    request = {
        "call": "list",
        "plugins": [str(PLUGINS)],
        "plugin": "rf_train",
        "store": str(store),
        "limits": format_limits(LIMITS),
    }

    status, listed = answer(request)
    asked_status, asked = answer({**request, "rf_definitions": True})

    assert (status, asked_status) == (0, 0)
    assert listed.startswith("PROTOCOL\n")
    assert "[RfDefinitions" not in listed
    assert asked.startswith(listed)
    assert [d.use for d in parse_rf_definitions(asked)] == ["excitation", "refocusing"]
    assert not store.exists()


def test_a_validation_request_carries_the_rf_layout_only_when_it_asks(tmp_path):
    request = {
        "call": "validate",
        "plugins": [str(PLUGINS)],
        "plugin": "rf_train",
        "store": str(tmp_path / "designs"),
        "limits": format_limits(LIMITS),
        "input": block({"etl": 4}),
    }

    status, plain = answer(request)
    asked_status, asked = answer({**request, "rf_layout": True})

    assert (status, asked_status) == (0, 0)
    assert "[RfLayout" not in plain
    assert asked.startswith(plain)
    assert parse_rf_layout(asked).definition == (0, 1, 1, 1, 1)


def test_the_exam_directory_of_a_command_is_forwarded_to_the_call(tmp_path):
    from pulserver.host._command import _parser, request

    limits = tmp_path / "limits"
    limits.write_text(format_limits(LIMITS))
    argv = ["--plugins", str(PLUGINS), "--plugin", "rf_train", "--limits", str(limits)]
    args = _parser().parse_args(["validate", *argv, "--exam", str(tmp_path)])
    forwarded = request(args, block({"etl": 4}))

    assert forwarded["exam"] == str(tmp_path.absolute())
    assert answer(forwarded) == answer({**forwarded, "exam": None})


def test_a_crashing_plugin_fails_only_its_call(server, limits_file):
    forwarded = ["--limits", str(limits_file), "--socket", str(server.socket)]
    crashed = command(
        "validate",
        "--plugins",
        str(PLUGINS),
        "--plugin",
        "crash",
        *forwarded,
        stdin=block({"TE": 8000}),
    )
    assert (crashed.returncode, crashed.stdout) == (
        1,
        "ERROR the design call ended with exit status 1\n",
    )
    healthy = command(
        "validate",
        "--plugins",
        str(PLUGINS),
        "--plugin",
        "tiny",
        *forwarded,
        stdin=block({"TE": 8000}),
    )
    assert healthy.stdout.startswith("VALID ")


def _stall(server, limits_file):
    """Start a call that does not return; return its thread once it has started."""
    stalled = {}

    def call():
        stalled["reply"] = command(
            "validate",
            "--plugins",
            str(PLUGINS),
            "--plugin",
            "stall",
            "--limits",
            str(limits_file),
            "--socket",
            str(server.socket),
            stdin=block({"TE": 8000}),
        )

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    deadline = time.monotonic() + DEADLINE
    while not server.marker.exists():
        assert time.monotonic() < deadline, "the stalling call never started"
        time.sleep(0.05)
    return thread, stalled


def test_a_call_is_answered_while_another_runs(server, limits_file):
    thread, _ = _stall(server, limits_file)
    answered = command(
        "list",
        "--plugins",
        str(PLUGINS),
        "--plugin",
        "tiny",
        "--socket",
        str(server.socket),
    )
    assert answered.stdout.startswith("PROTOCOL\n")
    assert thread.is_alive()


def test_a_stopped_server_ends_its_running_calls(server, limits_file):
    thread, stalled = _stall(server, limits_file)
    started = time.monotonic()
    server.send_signal(signal.SIGTERM)
    assert server.wait(timeout=DEADLINE) == 0
    assert time.monotonic() - started < 15
    thread.join(timeout=DEADLINE)
    assert stalled["reply"].returncode == 1
    assert stalled["reply"].stdout.startswith("ERROR ")
    assert not server.socket.exists()


@pytest.mark.parametrize("length", [8, 200])
def test_a_call_naming_a_socket_no_server_listens_on_is_answered_in_its_process(
    length,
):
    # No Unix socket path takes 200 characters, so no server listens there.
    with tempfile.TemporaryDirectory(prefix="ps") as directory:
        absent = Path(directory) / ("s" * length)
        listed = command(
            "list",
            "--plugins",
            str(PLUGINS),
            "--plugin",
            "tiny",
            "--socket",
            str(absent),
        )
    assert listed.returncode == 0
    assert listed.stdout.startswith("PROTOCOL\n")


PROBE = """
import sys
from pulserver._cli import main
status = main(sys.argv[1:])
loaded = sorted(m for m in ("numpy", "pypulseq", "pypulseqpp") if m in sys.modules)
print(status, loaded, file=sys.stderr)
"""


@pytest.mark.parametrize("named_by", ["option", "environment"])
def test_a_forwarded_call_loads_no_design_engine(server, named_by):
    args = ["design", "list", "--plugins", str(PLUGINS), "--plugin", "tiny"]
    env = dict(os.environ)
    if named_by == "option":
        args += ["--socket", str(server.socket)]
    else:
        env["PULSERVER_DESIGN_SOCKET"] = str(server.socket)
    probe = subprocess.run(
        [sys.executable, "-c", PROBE, *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        timeout=DEADLINE,
    )
    assert probe.stdout.startswith("PROTOCOL\n")
    assert probe.stderr.strip().splitlines()[-1] == "0 []"


def test_a_forwarded_rf_request_loads_no_design_engine(server, limits_file):
    args = [
        "design",
        "list",
        "--plugins",
        str(PLUGINS),
        "--plugin",
        "rf_train",
        "--limits",
        str(limits_file),
        "--rf-definitions",
        "--socket",
        str(server.socket),
    ]
    probe = subprocess.run(
        [sys.executable, "-c", PROBE, *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=DEADLINE,
    )
    assert "[RfDefinitions]" in probe.stdout
    assert probe.stderr.strip().splitlines()[-1] == "0 []"


WARMED = """
import os, sys
from pypulseqpp.sequences.sequence import fse3D_sequence
from pulserver.host._server import DesignServer
designed = []
fse3D_sequence.design_trains = lambda *args, **kwargs: designed.append(args)
DesignServer(sys.argv[1], sys.argv[1] + "/s").warm()
modules = ("blochsim.optim", "blochsim.simulators", "torch")
loaded = sorted(m for m in modules if m in sys.modules)
import torch
print(loaded, torch.cuda.is_initialized(), len(designed), flush=True)
pid = os.fork()
if pid == 0:
    status = 1
    try:
        x = torch.ones(3, requires_grad=True)
        (x * x).sum().backward()
        status = 0 if x.grad.tolist() == [2.0, 2.0, 2.0] else 2
    finally:
        os._exit(status)
print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""


@pytest.mark.skipif(
    importlib.util.find_spec("blochsim") is None
    or importlib.util.find_spec("torch") is None,
    reason="needs blochsim and torch",
)
def test_a_warm_server_imports_the_train_design_and_leaves_autograd_and_cuda_to_its_children(
    tmp_path,
):
    """The parent imports what a train design takes but designs none; a forked child differentiates."""
    warmed = subprocess.run(
        [sys.executable, "-c", WARMED, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=DEADLINE,
    )
    parent, child = warmed.stdout.strip().splitlines()[-2:]
    assert parent == "['blochsim.optim', 'blochsim.simulators', 'torch'] False 0"
    # On macOS a child forked after the gradient echo design aborts in the
    # Objective-C runtime, train warm-up or not.
    if sys.platform != "darwin":
        assert child == "0", warmed.stderr


def test_a_call_naming_a_log_file_appends_its_outcome_there(server, tmp_path):
    from pulserver.host._command import forward

    log = tmp_path / "scan" / "design.log"
    log.parent.mkdir()
    request = {"call": "list", "plugins": [str(PLUGINS)], "plugin": "gre2d"}
    status, output = forward(server.socket, {**request, "log": str(log)})
    assert status == 0
    assert output == forward(server.socket, request)[1]
    assert "list gre2d: status 0 in" in log.read_text()


def test_a_call_whose_log_file_cannot_be_opened_is_answered_all_the_same(
    server, tmp_path
):
    from pulserver.host._command import forward

    request = {"call": "list", "plugins": [str(PLUGINS)], "plugin": "gre2d"}
    missing = tmp_path / "absent" / "design.log"
    assert forward(server.socket, {**request, "log": str(missing)})[0] == 0
