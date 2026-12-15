"""The warm design server: one pre-imported process, one forked child per call, and what the calls keep for each other."""

from __future__ import annotations

import base64
import contextlib
import functools
import hashlib
import importlib.util
import json
import logging
import os
import signal
import socket
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .._logs import configure, redirect
from .._plugins import PluginPath, directories, names
from . import _memo

_log = logging.getLogger("pulserver.host")

# How often the accept loop reaps children and looks for a stop request.
_POLL = 0.2
# How long a stopping server waits for a terminated child.
_GRACE = 5.0
# A request line past this many bytes is refused.
_REQUEST_LIMIT = 64 << 20


def answer(request: Mapping[str, Any]) -> tuple[int, str]:
    """Answer a forwarded call as the command does in its own process.

    ``request`` carries ``call`` and, as the call takes them, ``plugins``
    (the plugin directories, in search order), ``plugin``, ``limits`` (the
    text of a ``[Limits]`` block), ``store`` and ``scan`` (the store root
    and the scan's directory in it), ``push`` and ``input`` (the block the
    command reads from standard input, and for ``list`` the value block whose
    option entries the plugin is listed at). ``store`` and ``scan`` are passed
    to ``generate`` and ``import`` only, and ignored by the other calls.
    ``exam``, for
    ``validate`` and ``generate``, is the directory of the current exam's
    cache. ``rf_definitions``, for ``list``, and
    ``rf_layout``, for ``validate``, ask when true for the RF block of the
    reply, ``grad_layout``, for ``validate``, for its gradient block, and
    ``tr_padding``, for ``validate``, for its padding block.
    """
    from . import _service
    from ._blocks import parse_limits
    from ._store import DesignStore

    call = request.get("call")
    inputs: dict[str, Any] = {}
    if request.get("plugin") is not None:
        inputs["plugins"] = directories(request["plugins"])
        inputs["plugin"] = str(request["plugin"])
    if request.get("limits") is not None:
        inputs["limits"] = parse_limits(str(request["limits"]))
    if request.get("store") is not None and call in ("generate", "import"):
        inputs["store"] = DesignStore(request["store"], str(request.get("scan", "")))
    if call in ("validate", "generate", "import") or (
        call == "list" and request.get("input")
    ):
        inputs["block"] = str(request.get("input", ""))
    if request.get("push"):
        inputs["push"] = str(request["push"])
    if request.get("exam") and call in ("validate", "generate"):
        inputs["exam"] = str(request["exam"])
    if call == "list" and request.get("rf_definitions"):
        inputs["rf_definitions"] = True
    if call == "validate" and request.get("rf_layout"):
        inputs["rf_layout"] = True
    if call == "validate" and request.get("grad_layout"):
        inputs["grad_layout"] = True
    if call == "validate" and request.get("tr_padding"):
        inputs["tr_padding"] = True
    return _service.answer_design_call(str(call), **inputs)


def _logged(request: Mapping[str, Any]) -> tuple[int, str]:
    """Answer ``request``, logging the call, its outcome, its duration and the processor time it took.

    A request naming a file under ``log`` has the rest of its child's output
    appended there, so the calls one scan makes can be logged beside it.
    """
    started, worked = time.monotonic(), time.process_time()
    call = f"{request.get('call')} {request.get('plugin') or ''}".rstrip()
    if request.get("log"):
        _log.info("%s: logged to %s", call, request["log"])
        try:
            redirect(request["log"])
        except OSError as error:
            _log.warning("%s: cannot log there: %s", call, error)
    try:
        code, output = answer(request)
    except Exception:
        _log.exception("%s: failed after %.2f s", call, time.monotonic() - started)
        raise
    _log.info(
        "%s: status %d in %.3f s, %.3f s of processor time",
        call,
        code,
        time.monotonic() - started,
        time.process_time() - worked,
    )
    return code, output


class DesignServer:
    """Server of design calls on a Unix socket, each answered in a child forked from a warm parent.

    The parent imports the design engine, designs, checks and converts one
    sequence of its own, imports what designing a refocusing train with
    blochsim takes, and imports every plugin the directories ``plugins``
    hold; no plugin code designs in it, and no derivative is taken in it. A
    call is answered in a child forked from it, which inherits what the
    parent imported, answers as :func:`answer` does and exits: nothing a call
    does outlives its child but the designs it stores and the entries it
    keeps for the calls after it (:mod:`pulserver.host._memo`) -- the replies
    of ``list`` and ``validate``, the RF a plugin lists, the slew rate each
    request was lowered to, whether a plugin's TR may be padded, and the SLR
    pulses, RF bandwidths and crushers pypulseqpp worked out
    (:func:`keep_designs`) -- in a directory the server makes when it
    starts serving and removes when it stops. A child that ends without
    a reply, a crash of plugin code among them, is answered with an ``ERROR``
    line naming its exit status. Calls run concurrently, one child each.

    A request is one line of JSON, as :func:`answer` takes it; the reply is
    one line of JSON, ``{"status": <exit status>, "output": <reply text>}``.
    A request may also carry ``log``, a file the child appends its log and
    output to rather than the server's. The socket is neither authenticated
    nor encrypted; its file permissions decide who may call.
    """

    def __init__(self, plugins: PluginPath, socket_path: Path | str) -> None:
        self.plugins = directories(plugins)
        self.socket_path = Path(socket_path)
        self._stopping = False
        self._children: dict[int, socket.socket] = {}

    def warm(self) -> None:
        """Design, check and convert pypulseqpp's 2D gradient echo, import the train design, and import every plugin.

        A plugin that cannot be imported is left cold, and so is the train
        design without blochsim or where its import fails; their calls are
        answered all the same.
        """
        from . import _service

        _warm_design()
        try:
            _warm_trains()
        except Exception as error:  # the train design stays cold
            _log.info("warming the train design stopped: %s", error)
        for name in names(self.plugins):
            try:
                _service.list_protocol(self.plugins, name)
            except Exception as error:  # a plugin that fails to list stays cold
                _log.info("warming %s stopped: %s", name, error)

    def serve(self) -> None:
        """Answer calls until :meth:`stop`, then end every running child."""
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket_path.unlink(missing_ok=True)
        listener.bind(str(self.socket_path))
        listener.listen(64)
        listener.settimeout(_POLL)
        _log.info("serving design calls on %s", self.socket_path)
        _log.info("keeping what the calls share in %s", _memo.start())
        keep_designs()
        try:
            while not self._stopping:
                self._reap()
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._stopping:
                        break
                    raise
                connection.settimeout(None)
                pid = os.fork()
                if pid == 0:
                    listener.close()
                    self._child(connection)
                self._children[pid] = connection
        finally:
            listener.close()
            self.socket_path.unlink(missing_ok=True)
            self._end_children()
            _memo.stop()

    def stop(self) -> None:
        """Make :meth:`serve` return within one poll; safe to call from a signal handler."""
        self._stopping = True

    def _child(self, connection: socket.socket) -> None:
        for other in self._children.values():
            other.close()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        status = 1
        try:
            with connection.makefile("rb") as reader:
                line = reader.readline(_REQUEST_LIMIT + 1)
            if len(line) > _REQUEST_LIMIT:
                code, output = 1, "ERROR the request exceeds the size a call takes\n"
            else:
                code, output = _logged(json.loads(line))
            reply = json.dumps({"status": code, "output": output}) + "\n"
            connection.sendall(reply.encode())
            status = 0
        finally:
            os._exit(status)

    def _reap(self) -> None:
        while self._children:
            try:
                pid, wait_status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            connection = self._children.pop(pid, None)
            if connection is None:
                continue
            code = os.waitstatus_to_exitcode(wait_status)
            if code != 0:
                reply = {
                    "status": 1,
                    "output": f"ERROR the design call ended with exit status {code}\n",
                }
                with contextlib.suppress(OSError):
                    connection.sendall((json.dumps(reply) + "\n").encode())
            connection.close()

    def _end_children(self) -> None:
        for pid in list(self._children):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
        for pid, connection in list(self._children.items()):
            with contextlib.suppress(ChildProcessError):
                _wait(pid, _GRACE)
            connection.close()
        self._children.clear()


def keep_designs() -> None:
    """Keep what pypulseqpp caches per process among the entries the server's calls share.

    pypulseqpp caches, in the process that worked them out, the SLR pulse
    designs (a least-squares or equiripple filter, a tenth of a second or
    more each), the RF spectra it measured bandwidths from (a transform of
    ``1 / (dw dt)`` samples, a few milliseconds per pulse) and the crushers it solved for, and
    a call's process ends with them: every evaluation designed, measured and
    solved them again. From here on the first child that works one out keeps
    it (:mod:`pulserver.host._memo`) and the children after it read it. Each
    is a function of its arguments and of the pypulseqpp the server imported.
    A cache pypulseqpp no longer holds under its name is left as it is, and
    so is one kept already.
    """
    _keep_pulse_designs()
    from pypulseqpp import _gradients

    bandwidths = importlib.import_module("pypulseqpp._calc_rf_bandwidth")
    _keep_cache(bandwidths, "_SPECTRA", _SPECTRA, _encoded_corners, _decoded_spectrum)
    _keep_cache(_gradients, "_CRUSHERS", _CRUSHERS, _encoded_corners, _decoded_corners)


def _keep_pulse_designs() -> None:
    from pypulseqpp import _slr

    design = getattr(_slr, "_design", None)
    if design is None or getattr(design, "kept", False):
        return

    @functools.wraps(design)
    def kept(*arguments: Any, **named: Any) -> Any:
        key = repr((arguments, sorted(named.items())))
        found, entry = _memo.read(_DESIGNS, key)
        if found:
            return _decoded_array(entry)
        designed = design(*arguments, **named)
        _memo.write(_DESIGNS, key, _encoded_array(designed))
        return designed

    kept.kept = True
    _slr._design = kept


class _KeptCache(OrderedDict):
    """A pypulseqpp cache that also reads and writes the entries of one :mod:`pulserver.host._memo` kind.

    An entry this process lacks is looked up among the kept entries by a
    digest of its key; an entry set here is kept as well. Evicting an entry
    removes it from this process only.
    """

    def __init__(
        self,
        kind: str,
        encode: Callable[[Any], Any],
        decode: Callable[[Any], Any],
        entries: Mapping[Any, Any],
    ) -> None:
        super().__init__()
        self.kind = kind
        self.encode = encode
        self.decode = decode
        for key, value in entries.items():
            super().__setitem__(key, value)

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self:
            return self[key]
        found, entry = _memo.read(self.kind, _digest(key))
        if not found:
            return default
        value = self.decode(entry)
        super().__setitem__(key, value)
        return value

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        _memo.write(self.kind, _digest(key), self.encode(value))


def _keep_cache(
    module: Any,
    name: str,
    kind: str,
    encode: Callable[[Any], Any],
    decode: Callable[[Any], Any],
) -> None:
    cache = getattr(module, name, None)
    if not isinstance(cache, dict) or isinstance(cache, _KeptCache):
        return
    setattr(module, name, _KeptCache(kind, encode, decode, cache))


def _digest(key: Any) -> str:
    return hashlib.sha256(repr(key).encode()).hexdigest()


def _encoded_array(array: Any) -> dict[str, Any]:
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "samples": base64.b64encode(array.tobytes()).decode(),
    }


def _decoded_array(entry: Mapping[str, Any]) -> Any:
    import numpy as np

    samples = np.frombuffer(base64.b64decode(entry["samples"]), dtype=entry["dtype"])
    return samples.reshape(entry["shape"]).copy()


def _decoded_spectrum(entry: list[Mapping[str, Any]]) -> tuple[Any, Any]:
    """Return a kept ``(spectrum, frequency)`` pair read-only, as pypulseqpp holds it."""
    spectrum, frequency = (_decoded_array(array) for array in entry)
    spectrum.setflags(write=False)
    frequency.setflags(write=False)
    return spectrum, frequency


def _encoded_corners(corners: tuple[Any, Any]) -> list[dict[str, Any]]:
    return [_encoded_array(array) for array in corners]


def _decoded_corners(entry: list[Mapping[str, Any]]) -> tuple[Any, Any]:
    times, amplitudes = (_decoded_array(array) for array in entry)
    return times, amplitudes


# The entries of :mod:`pulserver.host._memo` the kept pypulseqpp caches are.
_DESIGNS = "pulse-design"
_SPECTRA = "rf-spectrum"
_CRUSHERS = "crusher-corners"


def _warm_design() -> None:
    import pypulseqpp as pp
    from pypulseqpp import sequences
    from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d

    from .. import ir

    system = pp.Opts()
    with tempfile.TemporaryDirectory(prefix="pulserver-warm-") as scratch:
        first = sequences.write(
            Path(scratch) / "sequence.seq", gre2d(system), offline=False
        )[0]
        ir.check_limits(first, system)
        ir.convert(first, system)


def _warm_trains() -> None:
    """Import pypulseqpp's 3D fast spin echo and the blochsim and torch modules its optimized trains are designed with.

    Nothing is designed: a derivative taken here would start autograd's
    worker threads, and a forked child could then take none of its own.
    Neither is CUDA initialised, so a child can still use it.
    """
    if importlib.util.find_spec("blochsim") is None:
        return
    import blochsim.optim
    import blochsim.simulators  # noqa: F401
    import pypulseqpp.sequences.sequence.fse3D_sequence  # noqa: F401
    import torch  # noqa: F401


def _wait(pid: int, timeout: float) -> None:
    """Wait for a child to end, killing it once ``timeout`` has passed."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done:
            return
        time.sleep(0.05)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)


def serve(plugins: PluginPath, socket_path: Path | str) -> int:
    """Warm a server, then answer calls on ``socket_path`` until SIGTERM or SIGINT."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    configure()
    server = DesignServer(plugins, socket_path)
    signal.signal(signal.SIGTERM, lambda *_: server.stop())
    signal.signal(signal.SIGINT, lambda *_: server.stop())
    server.warm()
    server.serve()
    return 0
