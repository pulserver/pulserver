"""Number of concurrent reconstructions the host memory and its GPUs allow."""

__all__ = [
    "DEFAULT_PER_RECON_GB",
    "HostSlots",
    "Slot",
    "Slots",
    "compute_max_concurrent",
    "gpu_devices",
    "memory_allows",
    "memory_holds",
    "series_gib",
    "slot_devices",
]

import contextlib
import fcntl
import functools
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_log = logging.getLogger("pulserver.proxy")

#: GiB budgeted for one reconstruction, the least a series is admitted with.
DEFAULT_PER_RECON_GB: float = 48.0
_DEFAULT_HEADROOM_FRACTION: float = 0.8


def _available_ram_gb() -> float:
    """Available memory in GiB from ``psutil``, else ``sysconf``; 0.0 when neither answers."""
    try:
        import psutil  # type: ignore[import-untyped]

        return psutil.virtual_memory().available / (1024**3)
    except ImportError:
        pass
    try:
        page_size: int = os.sysconf("SC_PAGE_SIZE")
        avail_pages: int = os.sysconf("SC_AVPHYS_PAGES")
        return page_size * avail_pages / (1024**3)
    except (AttributeError, ValueError, OSError):
        return 0.0


def _total_ram_gb() -> float:
    """Physical memory in GiB from ``psutil``, else ``sysconf``; 0.0 when neither answers."""
    try:
        import psutil  # type: ignore[import-untyped]

        return psutil.virtual_memory().total / (1024**3)
    except ImportError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    except (AttributeError, ValueError, OSError):
        return 0.0


def series_gib(header: Any, channels: int | None = None) -> float:
    """Return the GiB of complex64 k-space a series buffers at once, from its header.

    For each encoding space, ``channels`` x contrasts x averages x slices x
    the encoded phase encodes and partitions x the reconstructed readout
    (``reconSpace`` ``x``, the readout oversampling removed) x 8 bytes, summed
    over the spaces: the units of every contrast, average and slice are open
    together, those of repetitions, sets and phases one after the other.

    Parameters
    ----------
    header : ismrmrd.xsd.ismrmrdHeader
        The series' header.
    channels : int, default=None
        Channels each readout is buffered with; the header's
        ``receiverChannels`` when not given, or when it states fewer.
    """
    system = getattr(header, "acquisitionSystemInformation", None)
    received = int(getattr(system, "receiverChannels", 0) or 0) or 1
    coils = received if channels is None else min(received, int(channels))

    def size(space: Any, axis: str) -> int:
        matrix = getattr(space, "matrixSize", None)
        return max(1, int(getattr(matrix, axis, 1) or 1))

    def count(limits: Any, counter: str) -> int:
        limit = getattr(limits, counter, None)
        return max(1, int(getattr(limit, "maximum", 0) or 0) + 1)

    total = 0
    for encoding in getattr(header, "encoding", None) or ():
        encoded = getattr(encoding, "encodedSpace", None)
        recon = getattr(encoding, "reconSpace", None) or encoded
        limits = getattr(encoding, "encodingLimits", None)
        total += (
            coils
            * size(recon, "x")
            * size(encoded, "y")
            * size(encoded, "z")
            * math.prod(
                count(limits, name) for name in ("contrast", "average", "slice")
            )
            * 8
        )
    return total / (1024**3)


def compute_max_concurrent(
    per_recon_gb: float = DEFAULT_PER_RECON_GB,
    headroom_fraction: float = _DEFAULT_HEADROOM_FRACTION,
    override: int | None = None,
) -> int:
    """Return how many reconstructions may run at once.

    ``floor(available * headroom_fraction / per_recon_gb)``, at least 1, and 1
    when available memory cannot be read.

    Parameters
    ----------
    per_recon_gb : float, default=DEFAULT_PER_RECON_GB
        Memory budgeted for one reconstruction, in GiB.
    headroom_fraction : float, default=_DEFAULT_HEADROOM_FRACTION
        Fraction of available memory given to reconstructions.
    override : int, default=None
        Returned as is when positive.
    """
    if override is not None and override > 0:
        logging.info("MRD concurrency limit: %d slot(s)  [manual override]", override)
        return override

    avail_gb = _available_ram_gb()
    if avail_gb <= 0.0:
        logging.warning(
            "Could not determine available RAM — defaulting to 1 concurrent recon slot"
        )
        return 1

    slots = max(1, math.floor(avail_gb * headroom_fraction / per_recon_gb))
    logging.info(
        "MRD concurrency limit: %d slot(s)  "
        "(%.1f GiB available x %.0f%% headroom / %.1f GiB per recon)",
        slots,
        avail_gb,
        headroom_fraction * 100,
        per_recon_gb,
    )
    return slots


def memory_allows(
    per_recon_gb: float = DEFAULT_PER_RECON_GB,
    headroom_fraction: float = _DEFAULT_HEADROOM_FRACTION,
) -> bool:
    """Return whether the memory available now holds one more reconstruction.

    The budget of :func:`compute_max_concurrent`, measured at the moment of
    asking: ``available * headroom_fraction >= per_recon_gb``. ``True`` when
    available memory cannot be read.
    """
    available = _available_ram_gb()
    return available <= 0.0 or available * headroom_fraction >= per_recon_gb


def memory_holds(
    per_recon_gb: float, headroom_fraction: float = _DEFAULT_HEADROOM_FRACTION
) -> bool:
    """Return whether the host's physical memory, with nothing else running, holds one reconstruction of ``per_recon_gb``.

    ``True`` when physical memory cannot be read.
    """
    total = _total_ram_gb()
    return total <= 0.0 or total * headroom_fraction >= per_recon_gb


def gpu_devices() -> tuple[str, ...]:
    """Return the CUDA devices a worker reconstructs on, as ``cuda:<index>``.

    ``CUDA_VISIBLE_DEVICES``, when set, names them, numbered from 0 as CUDA
    numbers them; otherwise they are the GPUs ``nvidia-smi`` lists. Empty
    without either, and, with a warning, where bartorch cannot run on them,
    which a child process is asked once: the proxy imports no GPU library.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        count = sum(1 for entry in visible.split(",") if entry.strip())
    else:
        count = _listed_gpus()
    if count and (reason := _unusable_gpus()) is not None:
        _log.warning("reconstructing on the host, not the GPUs listed: %s", reason)
        return ()
    return tuple(f"cuda:{index}" for index in range(count))


def slot_devices(slots: int | None = None, per_gpu: int = 1) -> tuple[str | None, ...]:
    """Return the device each slot holds; ``None`` for the host.

    Without a GPU, one ``None`` per slot :func:`compute_max_concurrent` allows.
    With GPUs, ``per_gpu`` slots per device, taken in turn across them, at most
    as many as host memory allows; ``slots``, when given, is the count instead,
    in turn across the devices.
    """
    devices = gpu_devices()
    if not devices:
        return (None,) * compute_max_concurrent(override=slots)
    count = (
        slots
        if slots is not None and slots > 0
        else min(len(devices) * max(1, per_gpu), compute_max_concurrent())
    )
    return tuple(devices[index % len(devices)] for index in range(count))


@dataclass(frozen=True, eq=False)
class Slot:
    """One reconstruction's share of the host, and the device it runs on; ``None`` for the host."""

    device: str | None


class Slots:
    """The slots series take while they reconstruct, each on its device."""

    def __init__(self, devices: Sequence[str | None]) -> None:
        self._free = [Slot(device) for device in devices]
        self._condition = threading.Condition()

    def take(self, *, wait: bool) -> Slot | None:
        """Take a free slot; without ``wait``, ``None`` when every slot is taken."""
        with self._condition:
            while not self._free:
                if not wait:
                    return None
                self._condition.wait()
            return self._free.pop(0)

    def release(self, slot: Slot) -> None:
        """Return a slot :meth:`take` gave."""
        with self._condition:
            self._free.append(slot)
            self._condition.notify()


#: Where slots are held when no directory is named: one place per host, so
#: every proxy on it counts against the same slots.
DEFAULT_SLOT_DIRECTORY = Path(tempfile.gettempdir()) / "pulserver-slots"


@dataclass(frozen=True, eq=False)
class _HeldSlot(Slot):
    """A slot and the descriptor whose lock holds it."""

    fd: int = -1


class HostSlots:
    """The slots series take, counted across every process on the host.

    :class:`Slots` bounds the series one process reconstructs at once. Proxies
    on one host each derive the same count from the same memory and GPUs, so
    together they would admit more series than the host holds. A slot is held
    here by a lock on a file all of them share, so the count is the host's.

    The lock is the kernel's, so the slots of a proxy that dies are freed.
    Slot ``i`` holds ``devices[i]`` in every process, and :func:`slot_devices`
    gives the same list on one host, so two proxies never take the same GPU for
    different series.
    """

    def __init__(
        self, devices: Sequence[str | None], directory: Path | str | None = None
    ) -> None:
        self._devices = tuple(devices)
        self.directory = Path(
            DEFAULT_SLOT_DIRECTORY if directory is None else directory
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            self.directory.chmod(0o777)
        self._from = 0

    def take(self, *, wait: bool, poll: float = 0.2) -> Slot | None:
        """Take a free slot; without ``wait``, ``None`` when every slot is taken.

        Waiting polls, because what frees a slot is another process closing a
        descriptor, and there is nothing here to be woken by.
        """
        count = len(self._devices)
        while True:
            for step in range(count):
                # From where the last one was taken, so a series that follows
                # another does not land on the device it has just released:
                # memory a reconstruction held is not free the moment it exits.
                index = (self._from + step) % count
                held = self._hold(index, self._devices[index])
                if held is not None:
                    self._from = (index + 1) % count
                    return held
            if not wait:
                return None
            time.sleep(poll)

    def release(self, slot: Slot) -> None:
        """Return a slot :meth:`take` gave."""
        fd = getattr(slot, "fd", -1)
        if fd >= 0:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)

    def _hold(self, index: int, device: str | None) -> Slot | None:
        """Take slot ``index`` if nothing else holds it."""
        path = self.directory / f"slot{index:03d}"
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
        except OSError:
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return None
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
        return _HeldSlot(device, fd)


_ASKED = (
    "from pulserver._devices import RECONSTRUCTION, unusable_cuda; "
    "print(unusable_cuda(RECONSTRUCTION) or '')"
)


@functools.cache
def _unusable_gpus() -> str | None:
    """Why bartorch cannot run on a GPU here, from :func:`pulserver._devices.unusable_cuda`; ``None`` where it can."""
    try:
        asked = subprocess.run(  # noqa: S603 -- a fixed query, no caller input
            [sys.executable, "-c", _ASKED],
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        ).stdout
    except subprocess.CalledProcessError as error:
        return f"bartorch could not be asked: {error.stderr.strip()[-500:]}"
    except (OSError, subprocess.SubprocessError) as error:
        return f"bartorch could not be asked: {error}"
    lines = asked.strip().splitlines()
    return lines[-1] if lines else None


def _listed_gpus() -> int:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return 0
    try:
        listed = subprocess.run(  # noqa: S603 -- a fixed query, no caller input
            [executable, "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(1 for line in listed.splitlines() if line.strip().isdigit())
