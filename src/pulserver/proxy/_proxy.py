"""TCP MRD servers: the reconstruction proxy, and the reconstruction server a proxy forwards to."""

from __future__ import annotations

__all__ = ["ReconProxy", "ReconServer"]

import contextlib
import itertools
import logging
import os
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import ismrmrd
import ismrmrd.xsd as xsd

from .._plugins import NAME, PluginPath, directories, find
from ..recon._runtime import constants
from ..recon._runtime.concurrency import (
    DEFAULT_PER_RECON_GB,
    HostSlots,
    Slot,
    memory_allows,
    memory_holds,
    series_gib,
    slot_devices,
)
from ..recon._runtime.connection import Connection
from ..recon._runtime.exam import (
    DEFAULT_EXAM_DIRECTORY,
    EXAM_DIRECTORY_MODE,
    ExamCacheManager,
)
from ..recon._runtime.mrd2dicom import MrdDicomBuilder
from ..recon._runtime.readers import deserialize_config, read_text
from ..recon.handlers.pics import VIRTUAL_COILS
from . import _held
from ._designs import Design, DesignCache
from ._enrich import enrich_acquisition, enrich_header, header_fov_offset_m
from ._motion import FILENAME, MotionLog, MotionWriter, Pose, pose_of, pose_waveform
from ._queue import QueueFile
from ._receiver import DicomReceiver
from ._seqdesc import is_description
from ._workers import WorkerPool

_log = logging.getLogger("pulserver.proxy")

# How often a series held for memory checks again while none finishes.
_MEMORY_POLL = 1.0
# A worker spawns, imports its plugin and connects; past this it is not coming.
# Also how long a reconstruction server may take to accept a forwarded series.
_CONNECT_TIMEOUT = 120.0
# How long closing a server waits for each running series.
_WORKER_TIMEOUT = 120.0
# How often the accept loop looks at whether the server is closing.
_ACCEPT_POLL = 0.5
# How long a refused client may send nothing before the proxy stops reading it.
_DRAIN_IDLE = 30.0
# How often the exams nothing has leased for a while are looked for.
_EXPIRY_POLL = 60.0

#: Suffix of a kept series whose stream has not ended.
PART = ".part"


class _Listener:
    """Accepts MRD clients on a TCP port, one series per connection and a thread each."""

    def __init__(
        self,
        serving: Path | str,
        save_to: Path | str | None = None,
        idle_timeout: float | None = None,
    ) -> None:
        self._serving = serving
        self.save_to = None if save_to is None else Path(save_to)
        self._idle_timeout = idle_timeout
        self._server: socket.socket | None = None
        self._closing = threading.Event()
        self._stopping = False
        self._threads: list[threading.Thread] = []
        self._idle_since = time.monotonic()
        self._keeping = threading.Lock()

    def bind(self, port: int = 0, host: str = "127.0.0.1") -> int:
        """Listen on ``port`` and return the port bound; 0 takes a free one.

        ``host`` is the address to listen on, the loopback interface by
        default; ``"0.0.0.0"`` is every interface. The stream is neither
        authenticated nor encrypted.
        """
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(16)
        server.settimeout(_ACCEPT_POLL)
        self._server = server
        return int(server.getsockname()[1])

    def serve(self) -> None:
        """Accept clients until :meth:`stop`, :meth:`close`, or nothing comes.

        A server started for one scan outlives it: whoever started it has gone
        by the time the last series is reconstructed, and nothing is left to
        stop it. An idle timeout is how it ends on its own, counted from the
        last client to leave rather than from when it started, so a long
        reconstruction never trips it.
        """
        if self._server is None:
            self.bind()
        _log.info("serving %s on port %d", self._serving, self.port)
        self._idle_since = time.monotonic()
        while not (self._stopping or self._closing.is_set()):
            try:
                stream, _ = self._server.accept()
            except TimeoutError:
                if (
                    self._idle_timeout is not None
                    and self._idle_elapsed() > self._idle_timeout
                ):
                    _log.info(
                        "nothing has connected for %.0f s; closing",
                        self._idle_timeout,
                    )
                    break
                continue
            except OSError:
                break
            thread = threading.Thread(target=self._client, args=(stream,), daemon=True)
            thread.start()
            self._threads = [t for t in self._threads if t.is_alive()]
            self._threads.append(thread)
            self._idle_since = time.monotonic()

    def _idle_elapsed(self) -> float:
        """Seconds since the last client left; 0 while one is still connected."""
        if any(thread.is_alive() for thread in self._threads):
            self._idle_since = time.monotonic()
            return 0.0
        return time.monotonic() - self._idle_since

    @property
    def port(self) -> int:
        """Port the server listens on.

        Raises
        ------
        RuntimeError
            Before :meth:`bind`.
        """
        if self._server is None:
            raise RuntimeError("the server is not bound")
        return int(self._server.getsockname()[1])

    def stop(self) -> None:
        """Make :meth:`serve` return within one accept poll.

        Sets a flag and takes no lock, so a signal handler may call it.
        """
        self._stopping = True

    def _close_listener(self) -> None:
        """Stop accepting clients and wait for the running series."""
        self._closing.set()
        if self._server is not None:
            with contextlib.suppress(OSError):
                self._server.close()
        for thread in self._threads:
            thread.join(timeout=_WORKER_TIMEOUT)

    def _client(self, stream: socket.socket) -> None:
        connection = Connection(stream)
        # The config names a plugin, so the server keeps the text the client
        # wrote rather than the mapping a parser makes of it.
        connection.add_reader(constants.GADGET_MESSAGE_CONFIG, read_text)
        try:
            config, header = _opening(connection)
        except _NothingSent:
            # Something opened the port and left: a readiness probe, or a
            # client that gave up before sending. There is no series to refuse
            # and nothing to say it to.
            _log.debug("a client connected and sent nothing")
            connection.shutdown_close()
            return
        except Exception as error:
            _log.exception("a series could not be read")
            _refuse(connection, error)
            connection.shutdown_close()
            return
        try:
            self._series(connection, config, header)
        except Exception as error:
            _log.exception("series failed")
            _refuse(connection, error)
        finally:
            connection.shutdown_close()

    def _series(self, client: Connection, config: str, header: Any) -> None:
        raise NotImplementedError

    def _kept(self, header: Any, items: Iterator[Any]) -> Iterator[Any]:
        """Return a series, written where it can be received again.

        The proxy keeps the series as it reconstructs it, header and
        acquisitions enriched (the header marked ``pulserver_enriched``), the
        sequence description among its waveforms; a replay plays such a file
        as it is. A server keeps a forwarded series
        as the proxy sent it, enriched too. The header is written as this is
        called, into a file named with :data:`PART` appended, which takes its
        own name once the stream has ended: whoever collects the directory
        tells a series still arriving by the suffix.
        """
        if self.save_to is None:
            return items
        with self._keeping:
            path = _unkept_path(self.save_to)
            kept = QueueFile(_partial(path))
        _log.info("keeping the series in %s", path)
        kept.write_header(header)
        return _keeping(kept, items, path)


class ReconProxy(_Listener):
    """Routes each series of an MRD stream to a reconstruction.

    A client connection carries one series and is served by a thread of its
    own: an optional config text, the header, one acquisition per readout of
    the chain and a ``CLOSE``. The header's ``pulserver_design`` user parameter
    names the design of the store the series was played from. Its readout
    table enriches the header and every acquisition; the samples are passed on
    as received, demodulated to the prescribed field-of-view centre by the
    playout (``prescribe``). The reconstruction receives the
    chain's sequence description as ISMRMRD waveforms, after the header and
    before the first acquisition
    (:func:`~pulserver.proxy._seqdesc.waveforms`); they are not sent back to
    the client. The reconstruction plugin is the one the client's config
    text names. A series that breaks these rules, or whose stream ends without
    its ``CLOSE`` or an acquisition flagged ``LAST_IN_MEASUREMENT``, is refused
    with a text naming the reason and a ``CLOSE``, and what the client still
    sends is discarded until it closes the connection.

    The series is reconstructed by a local worker or, with ``forward``, by the
    MRD server at that address, which is sent a config file message naming
    ``forward_config`` or else the series' plugin (the client's config text is
    not forwarded) and decides by its own slots and queue when the series
    runs. Images, DICOM and text go back to the client as they arrive, once
    the client's stream has ended whole: what arrives before is held until
    then, and dropped with a series that is refused. The client's close closes
    the reconstruction's stream, and the reconstruction's close closes the
    client. A message the proxy has no reader for ends what goes back, with a
    text naming its type. Once the client's stream ends, the proxy waits for
    the reconstruction to close unless ``recon_timeout`` caps it.

    A local series holds a slot while it runs. On a host with GPUs, found
    through ``CUDA_VISIBLE_DEVICES`` or ``nvidia-smi``, each slot holds one GPU,
    ``gpu_slots`` slots per GPU, and the reconstruction reads it as
    ``context.device``. A series that finds every slot busy, or the host's
    available memory short of one reconstruction's budget while another series
    of this proxy runs, is queued: its enriched stream is written to a file of
    ``queue`` while it arrives, its client stays connected, and the file is
    replayed to a worker and deleted once a slot and the memory are free.

    The series of one exam share a directory under the system's temporary
    directory, through which a reconstruction reads what an earlier series of
    the exam stored in its :class:`~pulserver.recon.ExamCache`. The directory
    is deleted once a header names another exam, or nothing has leased it for
    :data:`~pulserver.recon._runtime.exam.EXAM_IDLE` seconds, and no series of
    the exam still runs on any proxy.

    A series whose sequence sets ``EnablePmc`` is corrected for motion while it
    plays: the poses its reconstruction states are published into the pose
    file the scan reads, ``motion.buf`` in the scan's directory of the store,
    rather than sent to the client. A forwarded series publishes the poses the server
    passes back.

    What goes back to a client is also written to a directory under the
    system's temporary directory, shared with every other proxy on this host,
    and removed once the client has had all of it. When the client has gone, it
    is kept: a client opening a series with the same ``measurementID`` is sent
    it, once complete, in place of a new reconstruction. Kept output nobody
    takes up is removed after a day. With ``dicom_receiver``, the DICOM images
    of a series whose client has gone are stored to that receiver once the
    reconstruction ends, and the output is kept only if it did not store them
    all.

    Parameters
    ----------
    store : Path | str
        Design store, one directory per scan, as the design calls write it.
    plugins : PluginPath, default=None
        Directories of reconstruction plugin files, ``<plugin>.py``, in search
        order; required unless the proxy forwards.
    slots : int, default=None
        Series reconstructed at once; derived from memory and the GPUs when
        ``None``.
    gpu_slots : int, default=1
        Series reconstructed at once on each GPU, when ``slots`` is ``None``.
    spares : int, default=1
        Warm worker processes waiting for a series.
    recon_timeout : float, default=None
        Seconds a reconstruction may take after the stream ends before it is
        stopped and the client told so; ``None`` waits for its close. A local
        worker is terminated; a forwarded series' connection is closed.
    queue : Path | str, default=None
        Directory the queued series are written to; a temporary directory,
        removed on :meth:`close`, when ``None``.
    slot_directory : Path | str, default=None
        Directory the slots are held in, shared with every other proxy on this
        host so they count against one set;
        :data:`~pulserver.recon._runtime.concurrency.DEFAULT_SLOT_DIRECTORY`
        when ``None``.
    exam_directory : Path | str, default=None
        Directory the caches of an exam are held in, shared with every other
        proxy on this host so a map one series measures reaches a series on
        another;
        :data:`~pulserver.recon._runtime.exam.DEFAULT_EXAM_DIRECTORY` when
        ``None``. A directory the proxy creates is readable by its owner alone;
        one that exists is used with the permissions it has. An exam's
        directory is removed when the last proxy on that exam lets go of it.
    forward : tuple[str, int], default=None
        ``(host, port)`` of the MRD server that reconstructs every series;
        local workers when ``None``.
    forward_config : str, default=None
        Config name sent to that server instead of the reconstruction plugin.
    dicom : bool, default=False
        Convert each image to DICOM, from the enriched header, before it is
        relayed, whatever reconstructed it. Needed by a client that reads
        DICOM alone, with a plugin that emits images.
    save_to : Path | str, default=None
        Directory each series is kept in, as the scanner sent it, so that it
        can be reconstructed again offline; not kept when ``None``. A series
        is written to ``mrd_<time>.h5.part`` and renamed ``mrd_<time>.h5``
        once its stream has ended.
    idle_timeout : float, default=None
        Seconds without a client after which :meth:`serve` returns, counted
        from the last client to leave; never when ``None``.
    dicom_receiver : DicomReceiver, default=None
        Where the DICOM images of a series whose client has gone are stored;
        they are held for the client's return when ``None``.

    Attributes
    ----------
    workers : WorkerPool | None
        The spares assignments are taken from; ``None`` when forwarding.
    exams : ExamCacheManager | None
        The current exam and its directory; ``None`` when forwarding.
    queue : Path | None
        The queue directory; ``None`` when forwarding.

    Raises
    ------
    ValueError
        If the proxy neither forwards nor has a plugin directory.

    Examples
    --------
    A proxy that forwards starts no worker; one that reconstructs locally
    starts a warm worker process.

    >>> import tempfile
    >>> from pulserver.proxy import ReconProxy
    >>> with tempfile.TemporaryDirectory() as store:
    ...     proxy = ReconProxy(store, forward=("127.0.0.1", 9100))
    ...     workers = proxy.workers
    ...     proxy.close()
    >>> workers is None
    True
    """

    def __init__(
        self,
        store: Path | str,
        plugins: PluginPath | None = None,
        *,
        slots: int | None = None,
        gpu_slots: int = 1,
        spares: int = 1,
        recon_timeout: float | None = None,
        queue: Path | str | None = None,
        slot_directory: Path | str | None = None,
        exam_directory: Path | str | None = None,
        forward: tuple[str, int] | None = None,
        forward_config: str | None = None,
        dicom: bool = False,
        save_to: Path | str | None = None,
        idle_timeout: float | None = None,
        dicom_receiver: DicomReceiver | None = None,
    ) -> None:
        super().__init__(store, save_to, idle_timeout)
        self.designs = DesignCache(store)
        self.held = Path(_held.DEFAULT_HELD_DIRECTORY)
        self.dicom_receiver = dicom_receiver
        self.workers = self.exams = self.queue = None
        if forward is not None:
            self._reconstruction: _Workers | _Remote = _Remote(
                forward, forward_config, dicom, recon_timeout
            )
            return
        if plugins is None:
            raise ValueError("a proxy that does not forward needs a plugin directory")
        local = self._reconstruction = _Workers(
            plugins,
            slots,
            gpu_slots,
            spares,
            recon_timeout,
            queue,
            slot_directory,
            exam_directory,
            dicom,
        )
        self.workers, self.exams, self.queue = local.workers, local.exams, local.queue

    def close(self) -> None:
        """Stop accepting clients, wait for running series and release the spares.

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.proxy import ReconProxy
        >>> with tempfile.TemporaryDirectory() as store:
        ...     proxy = ReconProxy(store, forward=("127.0.0.1", 9100))
        ...     proxy.close()
        """
        self._close_listener()
        self._reconstruction.close()

    def _series(self, client: Connection, config: str, header: Any) -> None:
        path, claimable = _held.held_path(self.held, header)
        if claimable and _held.take_up(client, path):
            _drain(client)
            return
        design = self.designs.resolve(header)
        plugin = _config_plugin(config)
        enrich_header(header, design.table)
        enriched = self._kept(
            header,
            itertools.chain(
                design.sequence_waveforms,
                _enriched(_received(client), design, header_fov_offset_m(header)),
            ),
        )
        _log.info(
            "series on %s: %s, %d readouts",
            design.directory,
            plugin,
            len(design.table),
        )
        with _held.HeldClient(client, path, self.dicom_receiver) as held:
            self._reconstruction.run(
                held,
                config,
                header,
                plugin,
                enriched,
                motion=design.directory.parent / FILENAME
                if design.prospective_motion
                else None,
            )


class ReconServer(_Listener):
    """Reconstructs each series of an MRD stream as it is received.

    The server a :class:`ReconProxy` forwards to: one thread per client
    connection, which carries one series, a config naming its reconstruction
    plugin, the header, the acquisitions and a ``CLOSE``. The config is a
    config file message, whose name is the plugin, or a config text naming it
    as a bare name or under ``parameters.config``. Nothing is enriched. Workers,
    slots, the queue, the exam directories and the refusal of a stream that
    ends without its ``CLOSE`` are those of :class:`ReconProxy`.

    Parameters
    ----------
    plugins : PluginPath
        Directories of reconstruction plugin files, ``<plugin>.py``, in search
        order.
    slots : int, default=None
        Series reconstructed at once; derived from memory and the GPUs when
        ``None``.
    gpu_slots : int, default=1
        Series reconstructed at once on each GPU, when ``slots`` is ``None``.
    spares : int, default=1
        Warm worker processes waiting for a series.
    recon_timeout : float, default=None
        Seconds a worker may take after the stream ends before it is
        terminated and the client told so; ``None`` waits for its close.
    queue : Path | str, default=None
        Directory the queued series are written to; a temporary directory,
        removed on :meth:`close`, when ``None``.
    slot_directory : Path | str, default=None
        Directory the slots are held in, shared with every other proxy on this
        host so they count against one set;
        :data:`~pulserver.recon._runtime.concurrency.DEFAULT_SLOT_DIRECTORY`
        when ``None``.
    exam_directory : Path | str, default=None
        Directory the caches of an exam are held in, shared with every other
        proxy on this host so a map one series measures reaches a series on
        another;
        :data:`~pulserver.recon._runtime.exam.DEFAULT_EXAM_DIRECTORY` when
        ``None``. A directory the proxy creates is readable by its owner alone;
        one that exists is used with the permissions it has. An exam's
        directory is removed when the last proxy on that exam lets go of it.
    save_to : Path | str, default=None
        Directory each series is kept in, as received; not kept when ``None``.
    idle_timeout : float, default=None
        Seconds without a client after which :meth:`serve` returns; never when
        ``None``.

    Attributes
    ----------
    workers : WorkerPool
        The spares assignments are taken from.
    exams : ExamCacheManager
        The current exam and its directory.
    queue : Path
        The queue directory.

    Examples
    --------
    The constructor starts a warm worker process, which a doctest does not.

    >>> from pulserver.proxy import ReconServer
    >>> server = ReconServer("/opt/pulserver/recon", slots=2)  # doctest: +SKIP
    >>> port = server.bind()  # doctest: +SKIP
    >>> server.close()  # doctest: +SKIP
    """

    def __init__(
        self,
        plugins: PluginPath,
        *,
        slots: int | None = None,
        gpu_slots: int = 1,
        spares: int = 1,
        recon_timeout: float | None = None,
        queue: Path | str | None = None,
        slot_directory: Path | str | None = None,
        exam_directory: Path | str | None = None,
        save_to: Path | str | None = None,
        idle_timeout: float | None = None,
    ) -> None:
        super().__init__(plugins, save_to, idle_timeout)
        local = self._reconstruction = _Workers(
            plugins,
            slots,
            gpu_slots,
            spares,
            recon_timeout,
            queue,
            slot_directory,
            exam_directory,
        )
        self.workers, self.exams, self.queue = local.workers, local.exams, local.queue

    def close(self) -> None:
        """Stop accepting clients, wait for running series and release the spares.

        Examples
        --------
        >>> from pulserver.proxy import ReconServer
        >>> server = ReconServer("/opt/pulserver/recon")  # doctest: +SKIP
        >>> server.close()  # doctest: +SKIP
        """
        self._close_listener()
        self._reconstruction.close()

    def _series(self, client: Connection, config: str, header: Any) -> None:
        plugin = _config_plugin(config)
        if not plugin:
            raise ValueError("the config names no reconstruction")
        _log.info("series: %s", plugin)
        # The proxy that forwarded the series holds the scan's pose file, so a
        # pose goes back to it rather than being taken here.
        self._reconstruction.run(
            client,
            config,
            header,
            plugin,
            self._kept(header, _received(client)),
            poses=lambda pose: client.send(pose_waveform(pose)),
        )


class _Workers:
    """Local reconstruction: spare workers, slots, the exam directories and the queue."""

    def __init__(
        self,
        plugins: PluginPath,
        slots: int | None,
        gpu_slots: int,
        spares: int,
        recon_timeout: float | None,
        queue: Path | str | None,
        slot_directory: Path | str | None = None,
        exam_directory: Path | str | None = None,
        dicom: bool = False,
    ) -> None:
        self.dicom = dicom
        self._owns_queue = queue is None
        self.queue = (
            Path(tempfile.mkdtemp(prefix="pulserver-queue-"))
            if queue is None
            else Path(queue)
        )
        self.queue.mkdir(parents=True, exist_ok=True)
        self.plugins = directories(plugins)
        self.workers = WorkerPool(spares=spares)
        self.recon_timeout = recon_timeout
        # Shared across the proxies of the host, not private to this one: a
        # map measured by a series on one proxy is wanted by a series on
        # another, and an exam is the thing they have in common. Each exam
        # holds its own directory under this, and keeps it until the last
        # proxy on that exam lets go.
        self._exam_root = Path(
            DEFAULT_EXAM_DIRECTORY if exam_directory is None else exam_directory
        )
        # Readable by the owner alone when the proxy makes it: an exam's files
        # are unpickled, so a directory another user can write to is code
        # another user can run in a reconstruction worker. mkdir sets the mode
        # only where it creates, and a umask may have narrowed it, so it is
        # also set here -- which fails loudly on a default root this user does
        # not own. A root the site names and has made already is used as the
        # site made it: a scanner shares it with the design calls on the host,
        # which may run as another user.
        if exam_directory is None or not self._exam_root.exists():
            self._exam_root.mkdir(parents=True, exist_ok=True, mode=EXAM_DIRECTORY_MODE)
            self._exam_root.chmod(EXAM_DIRECTORY_MODE)
        self.exams = ExamCacheManager(directory=self._exam_root)
        self._closing = threading.Event()
        threading.Thread(
            target=self._expire_exams, daemon=True, name="exam-expiry"
        ).start()
        self._slots = HostSlots(slot_devices(slots, gpu_slots), slot_directory)
        # One pose reaches the scan at a time, whatever else is reconstructing:
        # a pose is a statement about where the object is, and two
        # reconstructions answering at once would each be overwriting the
        # other's. Held across proxies, like the slots.
        self._alone = HostSlots([None], Path(self._slots.directory) / "motion")
        self._queued = itertools.count(1)
        self._running = 0
        self._finished = threading.Condition()

    def run(
        self,
        client: Connection,
        config: str,
        header: Any,
        plugin: str,
        items: Iterator[Any],
        motion: Path | None = None,
        poses: Callable[[Pose], None] | None = None,
    ) -> None:
        """Reconstruct the series ``items`` streams on a worker, in a slot or from the queue.

        A series whose buffers, sized from its header, the host's physical
        memory cannot hold even alone is not reconstructed: its stream is read
        to its end, so the proxy keeps it, and the client is told why.

        ``motion`` is the pose file of a scan corrected for motion while it
        plays: the poses the reconstruction states are published into it,
        created anew for the series. Such a series runs alone among such
        series, wherever its proxy runs. Otherwise the poses go to ``poses``,
        and are dropped where it is ``None``.
        """
        path = self._plugin_path(plugin)
        buffers = _buffers_gb(header, plugin)
        budget = max(DEFAULT_PER_RECON_GB, buffers)
        if not memory_holds(buffers):
            for _ in items:
                pass
            raise ValueError(
                f"{plugin} would buffer {buffers:.1f} GiB of k-space, more than "
                "this host's memory holds for one reconstruction: the series is "
                "not reconstructed, and is kept where the proxy keeps series"
            )
        if motion is not None:
            # Waits rather than queueing: a pose is worth nothing once the scan
            # it described has moved on, so a series that would publish one
            # either runs now or runs behind the one that is.
            alone = self._alone.take(wait=True)
            try:
                slot = self._slots.take(wait=True)
                try:
                    with (
                        MotionWriter(motion) as writer,
                        MotionLog(motion.parent) as log,
                    ):
                        self._run(
                            client,
                            config,
                            header,
                            path,
                            slot,
                            lambda w: _send(items, w),
                            _publisher(writer, log),
                        )
                finally:
                    self._slots.release(slot)
            finally:
                self._alone.release(alone)
            return
        slot = self._slots.take(wait=False) if self._admits(budget) else None
        if slot is not None:
            try:
                self._run(
                    client,
                    config,
                    header,
                    path,
                    slot,
                    lambda w: _send(items, w),
                    poses,
                )
            finally:
                self._slots.release(slot)
            return
        queued = QueueFile(self.queue / f"{os.getpid()}-{next(self._queued)}.h5")
        _log.info("queued %s", queued.path.name)
        try:
            others = _record(items, header, queued)
            self._wait_for_memory(budget)
            slot = self._slots.take(wait=True)
            try:
                self._run(
                    client,
                    config,
                    header,
                    path,
                    slot,
                    lambda worker: _replay(queued, others, worker),
                    poses,
                )
            finally:
                self._slots.release(slot)
        finally:
            queued.unlink()

    def _admits(self, budget: float) -> bool:
        """Return whether a series of ``budget`` GiB may start now: memory holds it, or this proxy runs none."""
        with self._finished:
            return self._running == 0 or memory_allows(budget)

    def _wait_for_memory(self, budget: float) -> None:
        """Wait until :meth:`_admits` a series of ``budget`` GiB, rechecking as series finish and every second."""
        with self._finished:
            while self._running and not memory_allows(budget):
                self._finished.wait(timeout=_MEMORY_POLL)

    def close(self) -> None:
        self._closing.set()
        self.workers.close()
        # Closing the manager removes the directory of each exam nothing else
        # is on; the root is the host's and stays.
        self.exams.close()
        if self._owns_queue:
            shutil.rmtree(self.queue, ignore_errors=True)

    def _expire_exams(self) -> None:
        while not self._closing.wait(_EXPIRY_POLL):
            self.exams.expire()

    def _run(
        self,
        client: Connection,
        config: str,
        header: Any,
        plugin: Path,
        slot: Slot,
        feed: Callable[[Connection], None],
        poses: Callable[[Pose], None] | None = None,
    ) -> None:
        """Give a worker the config, the header and whatever ``feed`` sends it."""
        with self._finished:
            self._running += 1
        try:
            self._run_in_slot(client, config, header, plugin, slot, feed, poses)
        finally:
            with self._finished:
                self._running -= 1
                self._finished.notify_all()

    def _run_in_slot(
        self,
        client: Connection,
        config: str,
        header: Any,
        plugin: Path,
        slot: Slot,
        feed: Callable[[Connection], None],
        poses: Callable[[Pose], None] | None = None,
    ) -> None:
        convert = MrdDicomBuilder(header) if self.dicom else None
        with self.exams.lease(header) as exam:
            channel = _WorkerChannel(self.workers, plugin, exam.directory, slot.device)
            with channel as worker:
                worker.send_config(config)
                worker.send_header(header)
                _drive(
                    channel,
                    worker,
                    client,
                    feed,
                    self.recon_timeout,
                    f"{plugin.stem} did not finish",
                    convert,
                    poses,
                )

    def _plugin_path(self, plugin: str) -> Path:
        return _plugin_path(self.plugins, plugin)


class _Remote:
    """Reconstruction on the MRD server at an address."""

    def __init__(
        self,
        address: tuple[str, int],
        config: str | None,
        dicom: bool,
        recon_timeout: float | None,
    ) -> None:
        self.address = (str(address[0]), int(address[1]))
        self.config = config
        self.dicom = dicom
        self.recon_timeout = recon_timeout

    def run(
        self,
        client: Connection,
        _config: str,
        header: Any,
        plugin: str,
        items: Iterator[Any],
        motion: Path | None = None,
    ) -> None:
        """Stream the series ``items`` carries to the server and its outputs back.

        The poses the server passes back are published into ``motion``, the
        scan's pose file, when there is one. A series whose scan is corrected
        while it plays is not held apart here: the server decides what may run
        beside it.

        The client's config text is not forwarded: the server is told the
        configured name, or else ``plugin``.
        """
        name = self.config or plugin
        if not name:
            raise ValueError(
                "neither the client's config nor the forward config names a "
                "reconstruction"
            )
        convert = MrdDicomBuilder(header) if self.dicom else None
        host, port = self.address
        try:
            stream = socket.create_connection(self.address, timeout=_CONNECT_TIMEOUT)
        except OSError as error:
            raise ConnectionError(
                f"the reconstruction server at {host}:{port} cannot be reached: {error}"
            ) from error
        channel = _RemoteChannel(stream)
        with contextlib.ExitStack() as stack:
            server = stack.enter_context(channel)
            poses = (
                None
                if motion is None
                else _publisher(
                    stack.enter_context(MotionWriter(motion)),
                    stack.enter_context(MotionLog(motion.parent)),
                )
            )
            server.send_config_file(name)
            server.send_header(header)
            _drive(
                channel,
                server,
                client,
                lambda destination: _send(items, destination),
                self.recon_timeout,
                f"the reconstruction server at {host}:{port} did not finish",
                convert,
                poses,
            )

    def close(self) -> None:
        pass


def _drive(
    channel: _WorkerChannel | _RemoteChannel,
    reconstruction: Connection,
    client: Connection,
    feed: Callable[[Connection], None],
    timeout: float | None,
    late: str,
    convert: Callable[[Any], Any] | None = None,
    poses: Callable[[Pose], None] | None = None,
) -> None:
    """Feed a reconstruction its series while its outputs are relayed to the client.

    ``late`` opens the text the client receives when the reconstruction is
    still running ``timeout`` seconds after the series ended. ``poses`` is
    :func:`_relay`'s.
    """
    whole = _Verdict()
    relay = threading.Thread(
        target=_relay,
        args=(reconstruction, client, whole, convert, poses),
        daemon=True,
        name="relay",
    )
    relay.start()
    try:
        feed(reconstruction)
    except BaseException as error:
        # A series that cannot be fed whole is not reconstructed; what a
        # reconstruction that stopped reading said about why still goes back.
        whole.decide(isinstance(error, _StoppedReading))
        channel.terminate()
        relay.join()
        raise
    whole.decide(True)
    reconstruction.send_close()
    relay.join(timeout=timeout)
    if relay.is_alive():
        _log.warning("%s within %s s; stopping it", late, timeout)
        # The relay ends with the reconstruction, so the notice cannot
        # interleave with an image it is still sending.
        channel.terminate()
        relay.join()
        with contextlib.suppress(Exception):
            client.send(
                f"pulserver: {late} within {timeout:g} s of the end of the series"
            )


class _WorkerChannel:
    """A worker's end of one series: its Unix socket, its process, its stream."""

    def __init__(
        self,
        pool: WorkerPool,
        plugin: Path,
        exam_directory: Path | None,
        device: str | None,
    ) -> None:
        self._directory = Path(tempfile.mkdtemp(prefix="pulserver-series-"))
        self._pool = pool
        self._plugin = plugin
        self._exam_directory = exam_directory
        self._device = device
        self._process = None
        self.connection: Connection | None = None

    def __enter__(self) -> Connection:
        path = self._directory / "worker.sock"
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(path))
            listener.listen(1)
            listener.settimeout(_CONNECT_TIMEOUT)
            process = self._process = self._pool.assign(
                self._plugin, path, self._exam_directory, self._device
            )
            try:
                stream, _ = listener.accept()
            except TimeoutError:
                process.terminate()
                raise RuntimeError(
                    f"the worker for {self._plugin.stem} never connected"
                ) from None
        finally:
            listener.close()
        self.connection = Connection(stream)
        return self.connection

    def __exit__(self, *exception: object) -> None:
        if self.connection is not None:
            self.connection.shutdown_close()
        shutil.rmtree(self._directory, ignore_errors=True)

    def terminate(self) -> None:
        """Stop the worker process, whatever it is doing."""
        if self._process is not None and self._process.is_alive():
            self._process.terminate()


class _RemoteChannel:
    """A reconstruction server's end of one forwarded series."""

    def __init__(self, stream: socket.socket) -> None:
        self._stream = stream
        self.connection: Connection | None = None

    def __enter__(self) -> Connection:
        self.connection = Connection(self._stream)
        return self.connection

    def __exit__(self, *exception: object) -> None:
        if self.connection is not None:
            self.connection.shutdown_close()

    def terminate(self) -> None:
        """Close the connection, which ends the relay reading from it."""
        with contextlib.suppress(OSError):
            self._stream.shutdown(socket.SHUT_RDWR)


# %% private module subroutines


def _plugin_path(plugins: PluginPath, plugin: str) -> Path:
    if not plugin:
        raise ValueError("the config names no reconstruction")
    return find(plugins, plugin)


def _first(connection: Connection) -> Any:
    """Read the next item, or ``None`` when the stream ended first."""
    try:
        return connection.next()[1]
    except StopIteration:
        return None


#: Plugins that compress each readout to ``VIRTUAL_COILS`` channels as it arrives.
_STREAM_COMPRESSED = ("pics",)


def _buffers_gb(header: Any, plugin: str) -> float:
    """Return the GiB of k-space ``plugin`` buffers for a series, as its header sizes them."""
    channels = VIRTUAL_COILS if plugin in _STREAM_COMPRESSED else None
    buffers = series_gib(header, channels)
    _log.info("%s buffers %.1f GiB of k-space", plugin, buffers)
    return buffers


def _refuse(connection: Connection, error: Exception) -> None:
    """Send why a series failed and a CLOSE, then discard what the client still sends.

    The client reads the reason once it has sent its stream; closing the
    socket while it sends would end its stream with a reset instead.
    """
    with contextlib.suppress(Exception):
        connection.send(f"pulserver: {error}")
    _drain(connection)


def _drain(connection: Connection) -> None:
    """Send a CLOSE, then discard what the client still sends until it closes."""
    connection.send_close()
    raw = connection.socket.socket
    with contextlib.suppress(OSError):
        raw.shutdown(socket.SHUT_WR)
        raw.settimeout(_DRAIN_IDLE)
        while raw.recv(1 << 16):
            pass


class _NothingSent(Exception):
    """A connection that ended before it sent anything at all."""


def _opening(connection: Connection) -> tuple[str, Any]:
    """Return the config text and the header a stream opens with.

    The config is optional: a stream may open with its header, and its config
    text is then empty.

    Raises
    ------
    _NothingSent
        If the connection ended before anything arrived.
    ValueError
        If the stream carries no header after at most a config.
    """
    config = _first(connection)
    if config is None:
        raise _NothingSent
    if isinstance(config, xsd.ismrmrdHeader):
        return "", config
    header = _first(connection) if isinstance(config, str) else config
    if not isinstance(header, xsd.ismrmrdHeader):
        found = (
            "nothing"
            if header is None
            else f"a message of type {type(header).__name__}"
        )
        raise ValueError(f"the stream carries {found} where its MRD header belongs")
    return config, header


def _config_plugin(config: str) -> str:
    """Return the plugin a config text names.

    A bare name is the plugin; anything else is parsed as the runtime parses a
    config and read from ``parameters.config``. A name that is the path of a
    plugin file, ending in ``.py``, is the plugin of the file's stem, since the
    plugin finder takes bare names only.
    """
    text = config.strip()
    if "\n" in text or not (NAME.fullmatch(text) or text.endswith(".py")):
        parsed = deserialize_config(text, "")
        parameters = parsed.get("parameters") if isinstance(parsed, dict) else None
        if not isinstance(parameters, dict):
            return ""
        text = str(parameters.get("config", "")).strip()
    return Path(text).stem if text.endswith(".py") else text


def _is_close_marker(item: Any) -> bool:
    """Whether an acquisition is the empty end marker a CLOSE message is read as."""
    return (
        isinstance(item, ismrmrd.Acquisition)
        and int(item.number_of_samples) == 0
        and item.isFlagSet(ismrmrd.ACQ_LAST_IN_MEASUREMENT)
    )


def _enriched(
    items: Iterator[Any], design: Design, fov_offset_m: Any = None
) -> Iterator[Any]:
    """Yield a received series, its acquisitions enriched in play order.

    ``fov_offset_m`` is the position the header states; its difference from
    the design's shift is applied to the samples in full.
    Acquisitions are matched to readouts by position, so the stream carries
    one per readout of the chain, and once the client numbers them, every
    ``scan_counter`` must follow the previous one by one: a gap or a repeat is
    a dropped or duplicated readout that would shift every later row. A stream
    whose counters stay 0 is not numbered and not checked. An acquisition
    flagged ``LAST_IN_MEASUREMENT`` ends the stream, so only the last may
    carry the flag.

    Raises
    ------
    ValueError
        If the stream carries more or fewer acquisitions than the sequence
        plays, a second header, an acquisition flagged
        ``LAST_IN_MEASUREMENT`` before the last, or scan counters that skip or
        repeat one.
    """
    index = 0
    previous = None
    readouts = len(design.table)
    for item in items:
        if isinstance(item, xsd.ismrmrdHeader):
            raise ValueError("the stream carries a second MRD header")
        if isinstance(item, ismrmrd.Acquisition):
            if index >= readouts:
                raise ValueError(
                    f"the stream carries more than the {readouts} readouts "
                    f"{design.directory} plays"
                )
            if item.isFlagSet(ismrmrd.ACQ_LAST_IN_MEASUREMENT) and index + 1 < readouts:
                raise ValueError(
                    f"acquisition {index} is flagged LAST_IN_MEASUREMENT, which ends "
                    f"the stream, and {design.directory} plays {readouts} readouts"
                )
            counter = int(item.scan_counter)
            numbered = previous is not None and (previous, counter) != (0, 0)
            if numbered and counter != previous + 1:
                raise ValueError(
                    f"acquisition {index} carries scan counter {counter} after "
                    f"{previous}: the stream no longer matches the readouts "
                    f"{design.directory} plays"
                )
            previous = counter
            enrich_acquisition(item, design.table, index, fov_offset_m)
            index += 1
        yield item
    if index < readouts:
        raise ValueError(
            f"the stream ended after {index} of the {readouts} readouts "
            f"{design.directory} plays"
        )


def _keeping(kept: QueueFile, items: Iterator[Any], path: Path) -> Iterator[Any]:
    """Yield a series, appending each item to an open file renamed ``path`` once it ends."""
    try:
        for item in items:
            kept.append(item)
            yield item
    finally:
        kept.close()
        kept.path.replace(path)


def _unkept_path(directory: Path) -> Path:
    """Return a name in ``directory`` no kept series holds, nor one still arriving.

    Two series may start within one second, and a second writer opening the
    file of the first would append to it, leaving one file holding both.
    """
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for index in itertools.count():
        path = directory / f"mrd_{stamp}{f'-{index}' if index else ''}.h5"
        if not path.exists() and not _partial(path).exists():
            return path
    raise AssertionError("unreachable")


def _partial(path: Path) -> Path:
    return path.with_name(path.name + PART)


def _received(client: Connection) -> Iterator[Any]:
    """Yield the client's stream up to its CLOSE, as received.

    A stream also ends whole at an acquisition flagged
    ``LAST_IN_MEASUREMENT``, where :class:`Connection` stops reading.

    Raises
    ------
    ValueError
        If the stream ends otherwise: a message the proxy cannot read, or the
        client's connection shut or lost, which is how a client ends a scan
        the scanner stopped.
    """
    for item in client:
        if _is_close_marker(item):
            return
        # Read before the item is yielded: enrichment flags it in place.
        last = isinstance(item, ismrmrd.Acquisition) and item.isFlagSet(
            ismrmrd.ACQ_LAST_IN_MEASUREMENT
        )
        yield item
        if last:
            return
    if client.unreadable is not None:
        raise ValueError(
            f"the stream carries a message of type {client.unreadable}, which "
            "the proxy cannot read"
        )
    raise ValueError(
        "the stream ended without a CLOSE: the scan was not finished, and is not "
        "reconstructed"
    )


class _StoppedReading(ConnectionError):
    """A reconstruction that stopped reading a series the client sent whole."""


def _send(items: Iterator[Any], destination: Connection) -> None:
    """Send a series to the reconstruction as it arrives.

    Raises
    ------
    _StoppedReading
        If ``destination`` stops reading before it holds the acquisition
        flagged ``LAST_IN_MEASUREMENT``, once the rest of ``items`` is read and
        dropped: an error the stream raises meanwhile is raised instead.
    """
    stopped: OSError | None = None
    last_sent = False
    for item in items:
        if stopped is not None:
            continue
        try:
            destination.send(item)
        except OSError as error:
            stopped = error
            continue
        last_sent = last_sent or (
            isinstance(item, ismrmrd.Acquisition)
            and item.isFlagSet(ismrmrd.ACQ_LAST_IN_MEASUREMENT)
        )
    if stopped is not None and last_sent:
        # A physiological waveform can trail the last readout; a
        # reconstruction that closes once it holds every readout lost nothing.
        _log.info("dropped what followed the last readout: %s", stopped)
    elif stopped is not None:
        raise _StoppedReading(
            f"the reconstruction stopped reading the series: {stopped}"
        ) from stopped


def _record(items: Iterator[Any], header: Any, queued: QueueFile) -> list[Any]:
    """Store a series until it closes; return what the file cannot hold."""
    queued.write_header(header)
    others: list[Any] = []
    try:
        for item in items:
            if isinstance(item, (ismrmrd.Acquisition, ismrmrd.Waveform)):
                queued.append(item)
            else:
                others.append(item)
    finally:
        queued.close()
    return others


def _replay(queued: QueueFile, others: list[Any], worker: Connection) -> None:
    """Send a queued series, read whole already, to ``worker``; see :func:`_send`."""
    _send(itertools.chain(others, queued), worker)


def _publisher(
    writer: MotionWriter, log: MotionLog | None = None
) -> Callable[[Pose], None]:
    """Return what publishes each pose a reconstruction states into ``writer``, and logs it to ``log``."""

    def publish(pose: Pose) -> None:
        writer.publish(pose.rotation, rescan=pose.rescan)
        if log is not None:
            log.add(pose)

    return publish


class _Verdict:
    """Whether a client's stream ended whole; undecided until :meth:`decide`."""

    def __init__(self) -> None:
        self._decided = threading.Event()
        self._whole = False

    def decide(self, whole: bool) -> None:
        self._whole = whole
        self._decided.set()

    def decided(self) -> bool:
        return self._decided.is_set()

    def wait(self) -> bool:
        """Block until decided; return whether the stream ended whole."""
        self._decided.wait()
        return self._whole


def _relay(
    source: Connection,
    client: Connection,
    whole: _Verdict,
    convert: Callable[[Any], Any] | None = None,
    poses: Callable[[Pose], None] | None = None,
) -> None:
    """Send everything a reconstruction emits back to the client, until its close.

    What is emitted before ``whole`` is decided is held, sent once the stream
    is decided whole and dropped otherwise: a scan the scanner stopped after
    its last readout has its units reconstructed before its client ends the
    stream. ``convert`` turns each image into what is sent in its place.
    ``poses`` takes each pose the reconstruction states, at once and whatever
    the verdict, which is not sent on: a pose is addressed to the scan, not to
    whoever asked for the images; nor is the sequence description, which a
    reconstruction may echo. A message ``source`` has no reader for ends the
    relay, and the client is told its type, because what followed it in the
    stream cannot be read.
    """
    held: list[Any] = []

    def send(item: Any) -> None:
        if not whole.decided():
            held.append(item)
            return
        if whole.wait():
            for kept in held:
                client.send(kept)
            held.clear()
            client.send(item)

    try:
        for item in source:
            if _is_close_marker(item):
                break
            if is_description(item):
                continue
            if isinstance(item, ismrmrd.Waveform):
                found = pose_of(item)
                if found is not None:
                    if poses is not None:
                        poses(found)
                    continue
            if convert is not None and isinstance(item, ismrmrd.Image):
                item = convert(item)
            send(item)
        if source.unreadable is not None:
            send(
                f"pulserver: the reconstruction sent a message of type "
                f"{source.unreadable}, which the proxy cannot read; the rest of "
                "its output is lost"
            )
        if whole.wait():
            for kept in held:
                client.send(kept)
    except Exception:
        _log.exception("relaying a reconstruction's output failed")
