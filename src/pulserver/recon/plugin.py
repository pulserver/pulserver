"""Reconstruction plugin contract.

A plugin module defines a :class:`ReconPlugin` subclass and a module-level
``PLUGIN`` instance. The same hooks run over a live MRD stream, over an MRD
file (:meth:`ReconPlugin.reconstruct_file`) and over an assembled bucket (calling the
instance). The plugin writes :meth:`ReconPlugin.recon`, which is given each
reconstruction unit as it closes.

Examples
--------
>>> import numpy as np
>>> from types import SimpleNamespace
>>> from pulserver.recon import ReconContext, ReconPlugin, ReconResult
>>> from pulserver.mrd import AcquisitionBucket
>>> class RootSumOfSquares(ReconPlugin):
...     def recon(self, context, branch, data):
...         del context, branch
...         return ReconResult(np.sqrt(np.sum(np.abs(data.data.kspace) ** 2, axis=0)))
>>> matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
>>> header = SimpleNamespace(
...     encoding=[SimpleNamespace(encodedSpace=matrix, reconSpace=matrix)],
...     acquisitionSystemInformation=SimpleNamespace(receiverChannels=2),
... )
>>> bucket = AcquisitionBucket.from_arrays(
...     np.ones((4, 2, 8), dtype=np.complex64),
...     labels={"kspace_encode_step_1": np.arange(4)},
... )
>>> result = RootSumOfSquares()(bucket, ReconContext.offline(header))
>>> result.data.shape
(4, 8)
"""

from __future__ import annotations

__all__ = [
    "ExamCache",
    "Gadget",
    "ReconBuffer",
    "ReconContext",
    "ReconData",
    "ReconPlugin",
    "ReconResult",
]

import collections
import contextlib
import copy
import hashlib
import logging
import math
import numbers
import os
import pickle
import threading
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import (
    Callable,
    Hashable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, final

import ismrmrd
import numpy as np

from ..mrd._acquisitions import AcquisitionBucket, AcquisitionFlag
from ..mrd._header import LOOP_COUNTERS, EncodingSpace
from ..mrd._metadata import has_acquisition_flag
from ._buffers import ReconBuffer, ReconData, ReconUnit
from ._units import UnitKey, _Closure, _FlagClosure, unit_key


@dataclass(frozen=True)
class ReconResult:
    """A reconstructed image array, packaged by the runtime as an MRD image or DICOM.

    The runtime builds the image header, so a plugin builds none. The field of
    view and matrix are those of the unit's own encoding space; position,
    orientation, table position and physiology time stamps are those of
    ``reference``; the acquisition time stamp is the earliest of the unit's
    imaging acquisitions. Plugins may return ``ismrmrd.Image`` objects instead.

    The MRD image holds the values of ``data`` unchanged, in ``float32`` for
    real floating-point data and ``complex64`` for complex data; wider types are
    downcast and integer types are kept. Integers are made only where DICOM is
    written, from the floating-point values, by one rescale mapping per
    ``series_index``.

    Parameters
    ----------
    data
        NumPy array or Torch tensor, on any device. A ``(z, y, x)`` array
        becomes one image per partition, each stating the smallest and largest
        value of the array, of its magnitude when complex, in its meta
        attributes ``ArrayMinimum`` and ``ArrayMaximum``.
    reference
        Acquisition the image takes its geometry from, such as an element of
        ``headers``. ``None`` is the unit's reference
        acquisition, :attr:`~pulserver.recon.ReconBuffer.reference`. An integer indexes the
        imaging acquisitions of the unit, negative values counting from the
        end, and is deprecated.
    series_index
        MRD ``image_series_index``, which also selects the DICOM series.
    image_index
        MRD ``image_index``; ``None`` numbers images consecutively.
    image_type
        ``"magnitude"``, ``"phase"``, ``"real"``, ``"imaginary"``,
        ``"complex"`` or ``"rgb"``. An RGB result is a ``(y, x, 3)`` array of
        values from 0 to 255, such as ``figure_rgb`` draws, and becomes a
        DICOM secondary capture.
    attributes
        MRD meta attributes, merged over the runtime's defaults. In a DICOM
        image ``RescaleSlope`` and ``RescaleIntercept`` state the mapping
        ``value = stored * slope + intercept`` of its stored integers.
    dicom
        Convert the image to DICOM before sending it.

    Examples
    --------
    >>> import numpy as np
    >>> import pulserver.recon as recon
    >>> result = recon.ReconResult(np.zeros((4, 4)), series_index=2)
    >>> result.data.shape, result.series_index, result.image_type
    ((4, 4), 2, 'magnitude')
    """

    data: Any
    reference: Any = None
    series_index: int = 0
    image_index: int | None = None
    image_type: str = "magnitude"
    attributes: Mapping[str, Any] = field(default_factory=dict)
    dicom: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.reference, numbers.Integral):
            warnings.warn(
                "ReconResult(reference=<int>) is deprecated; pass an acquisition, "
                "or None for the unit's reference acquisition",
                DeprecationWarning,
                stacklevel=3,
            )


#: Exam cache keys of the maps a calibration series leaves for the series that
#: follow. A plugin storing a map under another key stores it for itself alone.
#:
#: ``B0_MAP`` is off-resonance in Hz, ``B1_MAP`` the transmit field as a
#: fraction of the nominal one, and ``COIL_SENSITIVITIES`` the receive
#: sensitivity of each coil, a ``CoilSensitivities``. A
#: value is stored as measured, in the frame and on the grid it was measured
#: on. A map stored as an :class:`~pulserver.recon.ExamImage` carries that
#: geometry, and a series with another orientation, centre, field of view or
#: matrix reads it resampled onto its own grid with
#: :meth:`~pulserver.recon.ExamImage.resample_to_unit`. :func:`~pulserver.recon.coil_maps`
#: reslices coil sensitivities onto a series' grid the same way.
B0_MAP = "b0_map"
B1_MAP = "b1_map"
COIL_SENSITIVITIES = "coil_sensitivities"

#: The names a :class:`ReconContext` reads and writes as attributes of itself.
#: Each is its own key in the exam cache, so a hook reaching one by attribute
#: and a hook reaching it through :attr:`ReconContext.exam` reach the same map.
EXAM_ARTIFACTS = (B0_MAP, B1_MAP, COIL_SENSITIVITIES)

#: Where a noise scan leaves the prewhitening of its exam: the whitening matrix
#: with the coil labels and dwell time it was measured at. A
#: :class:`~pulserver.recon.Prewhiten` of a later series loads it when its coil
#: labels are those of the series. It is not an attribute of
#: :class:`ReconContext`; it is read as ``context.exam[NOISE_COVARIANCE]``.
NOISE_COVARIANCE = "noise_covariance"

#: The attributes of a :class:`ReconContext` that hold the state of one stream
#: and that a hook may assign.
_STREAM = ("coil_maps", "noise", "coil_compression", "coil_compressions")


class ExamCache(MutableMapping[Hashable, Any]):
    """Thread-safe store of artifacts shared by the series of one exam.

    A value is disposed when replaced by another object, deleted, cleared, or
    when the cache closes: through the ``cleanup`` stored with it, else its
    ``close()`` method when it has one. Disposal errors are logged, not raised.
    Reads and writes after :meth:`~pulserver.recon.ExamCache.close` raise ``RuntimeError``.

    With a ``directory``, every value stored is also written there with
    pickle, and a key this cache does not hold is read from there, so the
    caches of one exam in different processes share their values. A value
    read back is a copy, without the ``cleanup`` stored with it; a key or value
    that cannot be pickled is held by this cache alone. Closing leaves the
    directory as it is.

    Parameters
    ----------
    exam_id : Hashable
        Identifier of the owning exam.
    directory : Path | str, default=None
        Directory the exam's caches share; ``None`` holds values in memory
        only. Its files are unpickled, so only the processes sharing the exam
        may write to it: the proxy creates it under a directory only its own
        user can open.

    Examples
    --------
    >>> import pulserver.recon as recon
    >>> cache = recon.ExamCache("exam-1")
    >>> cache["coil_maps"] = "maps"
    >>> "coil_maps" in cache, len(cache)
    (True, 1)
    """

    def __init__(self, exam_id: Hashable, directory: Path | str | None = None) -> None:
        self.exam_id = exam_id
        self.directory = None if directory is None else Path(directory)
        self._values: dict[Hashable, Any] = {}
        self._cleanups: dict[Hashable, Callable[[Any], None] | None] = {}
        self._lock = RLock()
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether :meth:`~pulserver.recon.ExamCache.close` has run."""
        with self._lock:
            return self._closed

    def __getitem__(self, key: Hashable) -> Any:
        with self._lock:
            self._require_open()
            if key not in self._values:
                self._values[key] = self._read(key)
                self._cleanups[key] = None
            return self._values[key]

    def __setitem__(self, key: Hashable, value: Any) -> None:
        self.set(key, value)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            self._require_open()
            return key in self._values or self._written(key)

    def __delitem__(self, key: Hashable) -> None:
        with self._lock:
            self._require_open()
            written = self._forget(key)
            if key not in self._values:
                if not written:
                    raise KeyError(key)
                return
            value = self._values.pop(key)
            cleanup = self._cleanups.pop(key)
        _dispose(value, cleanup)

    def __iter__(self) -> Iterator[Hashable]:
        with self._lock:
            self._require_open()
            return iter(tuple(dict.fromkeys((*self._values, *self._written_keys()))))

    def __len__(self) -> int:
        with self._lock:
            self._require_open()
            return len(dict.fromkeys((*self._values, *self._written_keys())))

    def set(
        self,
        key: Hashable,
        value: Any,
        *,
        cleanup: Callable[[Any], None] | None = None,
    ) -> Any:
        """Store an artifact and return it, disposing the value it replaces.

        A key should identify everything the artifact depends on -- geometry, coil
        configuration, trajectory, calibration settings: sharing an exam does not
        make sensitivity maps interchangeable.

        Parameters
        ----------
        key : Hashable
            Artifact name.
        value : Any
            The artifact.
        cleanup : Callable[[Any], None], default=None
            Called with the value when it is disposed, instead of its ``close()``.

        Returns
        -------
        Any
            ``value``.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> cache = recon.ExamCache("exam-1")
        >>> cache.set("b0_map", [0.0, 12.5], cleanup=lambda value: value.clear())
        [0.0, 12.5]
        >>> cache["b0_map"]
        [0.0, 12.5]
        """
        previous: tuple[Any, Callable[[Any], None] | None] | None = None
        with self._lock:
            self._require_open()
            if key in self._values:
                previous = (self._values[key], self._cleanups[key])
            self._values[key] = value
            self._cleanups[key] = cleanup
            self._write(key, value)
        if previous is not None and previous[0] is not value:
            _dispose(*previous)
        return value

    def get_or_create(
        self,
        key: Hashable,
        factory: Callable[[], Any],
        *,
        cleanup: Callable[[Any], None] | None = None,
    ) -> Any:
        """Return the artifact at ``key``, calling ``factory`` to create it when absent.

        The factory runs under the cache lock: concurrent callers create a key once,
        and every other access waits until the factory returns.

        Parameters
        ----------
        key : Hashable
            Artifact name.
        factory : Callable[[], Any]
            Creates the artifact; not called when ``key`` is held.
        cleanup : Callable[[Any], None], default=None
            Stored with a value the factory created; see :meth:`set`.

        Returns
        -------
        Any
            The artifact at ``key``.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> cache = recon.ExamCache("exam-1")
        >>> cache.get_or_create("maps", lambda: [1, 2])
        [1, 2]
        >>> cache.get_or_create("maps", lambda: [3])
        [1, 2]
        """
        with self._lock:
            self._require_open()
            if key not in self._values and self._written(key):
                self._values[key] = self._read(key)
                self._cleanups[key] = None
            elif key not in self._values:
                self._values[key] = factory()
                self._cleanups[key] = cleanup
                self._write(key, self._values[key])
            return self._values[key]

    def pop(self, key: Hashable, default: Any = ...) -> Any:
        """Remove and return an artifact without disposing it.

        Ownership transfers to the caller. Use ``del cache[key]`` when the
        artifact should be disposed immediately.

        Parameters
        ----------
        key : Hashable
            Artifact name.
        default : Any
            Returned when ``key`` is absent; without it, absence raises.

        Returns
        -------
        Any
            The artifact, or ``default``.

        Raises
        ------
        KeyError
            If ``key`` is absent and no ``default`` is given.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> cache = recon.ExamCache("exam-1")
        >>> cache["b1_map"] = [1.0]
        >>> cache.pop("b1_map")
        [1.0]
        >>> cache.pop("b1_map", None) is None
        True
        """
        with self._lock:
            self._require_open()
            if key not in self._values and not self._written(key):
                if default is ...:
                    raise KeyError(key)
                return default
            value = self._values.pop(key) if key in self._values else self._read(key)
            self._cleanups.pop(key, None)
            self._forget(key)
            return value

    def clear(self) -> None:
        """Dispose and remove every cached artifact, the directory's included.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> cache = recon.ExamCache("exam-1")
        >>> cache["b1_map"] = [1.0]
        >>> cache.clear()
        >>> len(cache)
        0
        """
        with self._lock:
            values = tuple(
                (value, self._cleanups[key]) for key, value in self._values.items()
            )
            self._values.clear()
            self._cleanups.clear()
            if not self._closed:
                for key in self._written_keys():
                    self._forget(key)
        for value, cleanup in values:
            _dispose(value, cleanup)

    def close(self) -> None:
        """Dispose every artifact and retire the cache; repeated calls do nothing.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> cache = recon.ExamCache("exam-1")
        >>> cache.close()
        >>> cache.closed
        True
        >>> cache["b1_map"]
        Traceback (most recent call last):
        RuntimeError: exam cache 'exam-1' is retired
        """
        with self._lock:
            if self._closed:
                return
            values = tuple(
                (value, self._cleanups[key]) for key, value in self._values.items()
            )
            self._values.clear()
            self._cleanups.clear()
            self._closed = True
        for value, cleanup in values:
            _dispose(value, cleanup)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"exam cache {self.exam_id!r} is retired")

    # A key is written as ``<digest>.value`` and then ``<digest>.key``, so a
    # key file names a value that is complete.

    def _entry(self, key: object) -> Path | None:
        """Return the path of the key's files without their suffix, or ``None``."""
        if self.directory is None:
            return None
        try:
            digest = hashlib.sha256(pickle.dumps(key, pickle.HIGHEST_PROTOCOL))
        except Exception:
            return None
        return self.directory / digest.hexdigest()

    def _written(self, key: object) -> bool:
        entry = self._entry(key)
        return entry is not None and entry.with_suffix(".key").is_file()

    def _written_keys(self) -> list[Hashable]:
        if self.directory is None or not self.directory.is_dir():
            return []
        keys = []
        for path in sorted(self.directory.glob("*.key")):
            with contextlib.suppress(OSError, EOFError, pickle.UnpicklingError):
                # Only the processes sharing the exam write here; see ``directory``.
                keys.append(pickle.loads(path.read_bytes()))  # noqa: S301  # nosec B301
        return keys

    def _read(self, key: Hashable) -> Any:
        entry = self._entry(key)
        if entry is None or not entry.with_suffix(".key").is_file():
            raise KeyError(key)
        try:
            payload = entry.with_suffix(".value").read_bytes()
        except FileNotFoundError:
            raise KeyError(key) from None
        return pickle.loads(payload)  # noqa: S301  # nosec B301

    def _write(self, key: Hashable, value: Any) -> None:
        if self.directory is None:
            return
        entry = self._entry(key)
        try:
            if entry is None:
                raise TypeError("the key cannot be pickled")
            payload = pickle.dumps(value, pickle.HIGHEST_PROTOCOL)
        except Exception:
            logging.warning(
                "exam cache: %r cannot be pickled and stays with this series", key
            )
            self._forget(key)
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        _replace(entry.with_suffix(".value"), payload)
        _replace(entry.with_suffix(".key"), pickle.dumps(key, pickle.HIGHEST_PROTOCOL))

    def _forget(self, key: object) -> bool:
        """Delete the key's files; return whether it was written."""
        entry = self._entry(key)
        if entry is None:
            return False
        written = entry.with_suffix(".key").is_file()
        for suffix in (".key", ".value"):
            with contextlib.suppress(FileNotFoundError):
                entry.with_suffix(suffix).unlink()
        return written


@dataclass
class ReconContext:
    """Scan context passed to every hook of a plugin.

    The maps the series of an exam share are attributes of the context: a hook
    reads ``b0_map``, ``b1_map`` and ``coil_sensitivities`` from it
    and assigns to them what it measures, and a later series of the exam reads
    what was assigned, whichever proxy reconstructs it. Each is ``None`` until
    some series of the exam has measured it.

    Those three names are the whole vocabulary, so a misspelt one raises
    instead of being stored where nothing looks for it. A plugin carrying an
    artifact of its own puts it in :attr:`~pulserver.recon.ReconContext.exam` under a key it chooses.

    The calibration helpers keep the state of one stream on the context, empty
    when the stream starts and not shared with other series. :attr:`coil_maps`
    maps a slice counter to the ``CoilSensitivities`` the stream holds for
    it, and ``(slice, set)`` to those estimated from calibration readouts of a
    later set, such as a FLEET calibration's reversed phase encode;
    :attr:`noise` is the prewhitening a :class:`Prewhiten` applies,
    :attr:`coil_compressions` the bases a :class:`CoilCompression` holds by
    slice location and :attr:`coil_compression` the one it applied last; the
    noise and the applied basis are ``None`` until the stream has them. A
    hook may assign them.

    The scan context itself does not change once built: assigning to
    :attr:`header`, :attr:`~pulserver.recon.ReconContext.exam`, :attr:`config` or :attr:`device` raises.

    Parameters
    ----------
    header
        Parsed MRD XML header; offline, ``None`` or any header-like object.
    exam
        Artifact cache shared by the series of the exam, for artifacts the
        three names do not cover.
    config
        Configuration payload the client sent with the stream.
    device
        The GPU the proxy gave this series, as a torch device such as
        ``"cuda:0"``; ``None`` on the host, and offline.

    Examples
    --------
    >>> import pulserver.recon as recon
    >>> context = recon.ReconContext.offline()
    >>> context.b1_map is None
    True
    >>> context.b1_map = [1.0, 0.9]
    >>> context.b1_map
    [1.0, 0.9]
    >>> context.b1_mpa = [1.0]
    Traceback (most recent call last):
    AttributeError: ReconContext has no attribute 'b1_mpa'
    """

    header: Any
    exam: ExamCache
    config: Any = None
    device: str | None = None
    coil_maps: dict[int | tuple[int, int], Any] = field(
        default_factory=dict, init=False, repr=False
    )
    noise: Any = field(default=None, init=False, repr=False)
    coil_compression: Any = field(default=None, init=False, repr=False)
    coil_compressions: dict[int | None, Any] = field(
        default_factory=dict, init=False, repr=False
    )
    memos: dict[Hashable, Any] = field(default_factory=dict, init=False, repr=False)

    def memoized(
        self, key: Hashable, compute: Callable[[], Any], *, what: str | None = None
    ) -> Any:
        """Return what this stream computed for ``key``, calling ``compute`` the first time.

        The calibration of a series -- coil maps, a density compensation, the
        largest eigenvalue of an encoding -- is the same for every unit that
        shares what it was computed from, so it is computed for the first such
        unit and reused for the rest of the stream. ``key`` names everything the value depends on; an array
        enters it as a digest of its bytes. The values live in
        :attr:`memos`, on the host, for the stream alone.

        Parameters
        ----------
        key : Hashable
            What the value depends on.
        compute : Callable[[], Any]
            Computes the value.
        what : str, default=None
            Names the value in the ``INFO`` record logged, with the time it
            took, when it is computed; ``None`` logs nothing.

        Returns
        -------
        Any
            The value computed for ``key``.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> context = recon.ReconContext.offline()
        >>> calls = []
        >>> context.memoized(("density", 8), lambda: calls.append(1) or 0.5)
        0.5
        >>> context.memoized(("density", 8), lambda: calls.append(1) or 0.5)
        0.5
        >>> len(calls)
        1
        """
        if key in self.memos:
            return self.memos[key]
        start = time.perf_counter()
        value = self.memos[key] = compute()
        if what is not None:
            logging.getLogger("pulserver.recon").info(
                "%s computed in %.2f s and kept for the rest of the series",
                what,
                time.perf_counter() - start,
            )
        return value

    def __getattr__(self, name: str) -> Any:
        # Reached only where normal lookup failed, so never for a field.
        if name in EXAM_ARTIFACTS:
            exam = self.__dict__.get("exam")
            return None if exam is None else exam.get(name)
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if name in EXAM_ARTIFACTS:
            self.exam[name] = value
            return
        if name in _STREAM:
            object.__setattr__(self, name, value)
            return
        if name in self.__dataclass_fields__ and name not in self.__dict__:
            object.__setattr__(self, name, value)
            return
        if name in self.__dataclass_fields__:
            raise AttributeError(
                f"{type(self).__name__}.{name} is the scan's, not a hook's"
            )
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    @classmethod
    def offline(
        cls,
        header: Any = None,
        *,
        exam_id: Hashable = "offline",
        config: Any = None,
    ) -> ReconContext:
        """Create a context with a new :class:`ExamCache`, for running a plugin outside a stream.

        Parameters
        ----------
        header : Any, default=None
            MRD header, or any header-like object.
        exam_id : Hashable, default='offline'
            Identifier of the new cache.
        config : Any, default=None
            Configuration payload.

        Returns
        -------
        ReconContext
            A context with no device.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> context = recon.ReconContext.offline(exam_id="exam-7")
        >>> context.exam_id, context.device
        ('exam-7', None)
        """
        return cls(header=header, exam=ExamCache(exam_id), config=config)

    @property
    def exam_id(self) -> Hashable:
        """Identifier of :attr:`~pulserver.recon.ReconContext.exam`."""
        return self.exam.exam_id


class Gadget(ABC):
    """One per-acquisition step of a plugin's ``gadgets``.

    A gadget keeps what it learns from earlier acquisitions of its stream -- a
    noise covariance, a coil basis -- on ``self``. :meth:`ReconPlugin.spawn`
    copies the gadgets, so each stream has its own.

    A gadget that changes the samples of a readout states where its echo lies
    in the readout it returns by assigning ``center_sample``, ``discard_pre``
    and ``discard_post`` of the acquisition it was given, as Gadgetron's
    gadgets update the header they pass on. The next gadget and the buffers
    read them, and the length of the returned array is the readout's number of
    samples. The plugin gives each gadget a copy of the received acquisition,
    so an assignment changes neither the acquisition the stream delivered nor
    what :attr:`ReconData.acquisitions` lists.

    Attributes
    ----------
    context : ReconContext
        Set by :meth:`startup`.

    Examples
    --------
    >>> import pulserver.mrd as mrd
    >>> import pulserver.recon as recon
    >>> class DropNavigators(recon.Gadget):
    ...     def __call__(self, acquisition, data):
    ...         if mrd.has_acquisition_flag(acquisition, "ACQ_IS_NAVIGATION_DATA"):
    ...             return None
    ...         return data
    >>> isinstance(DropNavigators(), recon.Gadget)
    True
    """

    def startup(self, context: Any) -> None:
        """Prepare for one stream; the default stores ``context``, so overrides call it.

        Parameters
        ----------
        context : ReconContext
            The stream's scan context.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> class Passthrough(recon.Gadget):
        ...     def __call__(self, acquisition, data):
        ...         return data
        >>> gadget = Passthrough()
        >>> context = recon.ReconContext.offline()
        >>> gadget.startup(context)
        >>> gadget.context is context
        True
        """
        self.context = context

    @abstractmethod
    def __call__(self, acquisition: Any, data: Any) -> Any:
        """Return the readout as the next step should see it.

        Parameters
        ----------
        acquisition : ismrmrd.Acquisition
            The acquisition, for its flags and counters; its ``center_sample``
            and discards describe ``data``, and are to be updated where the
            readout returned differs from it.
        data : array_like
            ``(coils, samples)``: the acquisition's data, or the previous step's
            output.

        Returns
        -------
        ndarray, list or None
            The readout; ``None`` to consume the acquisition, or to hold it;
            or a list of ``(acquisition, readout)`` pairs, which gives on the
            readouts the gadget held, each with the acquisition it was given,
            followed or not by this one.
        """

    def release(self) -> list[tuple[Any, Any]]:
        """Return the ``(acquisition, readout)`` pairs still held when the stream ends; the default holds none.

        Returns
        -------
        list of tuple
            Held readouts in arrival order, each with the acquisition it was
            given with.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> class Passthrough(recon.Gadget):
        ...     def __call__(self, acquisition, data):
        ...         return data
        >>> Passthrough().release()
        []
        """
        return []


class ReconPlugin(ABC):
    """Base class for reconstruction plugins.

    The runtime drives one MRD stream through three hooks: :meth:`startup`
    once, before any acquisition; :meth:`recon` for each reconstruction unit as
    it closes; and :meth:`~pulserver.recon.ReconPlugin.finish` once, after the last unit. Only :meth:`recon`
    is abstract; the framework method :meth:`receive` is not overridden.

    A *unit* is the set of readouts reconstructed together: those of one
    branch and encoding space that share every image counter (slice, contrast,
    phase, repetition, set, average) not listed in ``axes`` or ``merge``. The
    counters in ``axes`` are axes of the unit's k-space instead, and those in
    ``merge`` are laid out along none; ``segment`` and the user counters
    separate no units unless ``segment`` is listed. Each accepted
    acquisition runs through the ``gadgets``, then joins the unit of the branch
    :meth:`branch_for` names, which places it by its flags (see
    :class:`ReconData`). A unit closes when the flag ``triggers`` names for its
    branch has arrived for every combination of the counters in ``axes`` and
    ``merge``. It leaves the plugin before :meth:`recon` runs, so its buffers
    are freed once :meth:`recon` returns; the memory a stream holds is bounded
    by the units open at once, and those waiting for the worker below. Units
    still open at ``LAST_IN_MEASUREMENT`` or at the end of the stream are
    reconstructed then, in the order they opened and under their own branches.

    With ``recon_in_worker`` true, :meth:`recon` runs in one worker thread,
    one unit at a time in the order they closed, while the readouts that
    follow run through the gadgets and into their units. What a unit returns
    is emitted, in that order, by the first :meth:`receive` after it is done,
    or by :meth:`flush`, which waits for every unit before :meth:`~pulserver.recon.ReconPlugin.finish`
    runs. At most ``RECON_BACKLOG`` closed units wait for the worker; one
    closing beyond them waits for the oldest. An exception raised in
    :meth:`recon` is raised by the :meth:`receive` or :meth:`flush` that
    would have emitted the unit's output, and the units behind it are
    dropped.

    Each stream runs on its own :meth:`spawn` of the module-level ``PLUGIN``, so
    state set in the hooks belongs to one stream. ``context.exam`` is shared
    across the series of an exam; a plugin adds to it and never clears it.

    Parameters
    ----------
    gadgets : Sequence[Gadget], default=()
        :class:`Gadget` steps applied to every accepted readout on arrival, in
        order, before it is placed; each receives a copy of the acquisition,
        which it may update to describe the readout it returns.
    triggers : Mapping[str, Any], default=None
        ``{branch: flag}``: the :class:`~pulserver.mrd.AcquisitionFlag` that
        closes a unit of the branch, combined with ``|`` for either of several.
        The first branch declared receives the readouts :meth:`branch_for`
        does not route elsewhere. The default is ``{"imaging":
        LAST_IN_MEASUREMENT}``.
    axes : Sequence[str], default=()
        Counters of a unit placed along axes of its k-space and waited for by
        the closing flag, instead of separating units: any of ``repetition``,
        ``phase``, ``slice``, ``contrast``, ``set``, ``average`` and
        ``segment``. Their extents are the header's encoding limits.
    merge : Sequence[str], default=()
        Counters of a unit waited for by the closing flag and laid out along no
        axis, instead of separating units: any of ``repetition``, ``phase``,
        ``slice``, ``contrast``, ``set`` and ``average``. A readout is placed
        by its other counters whatever its value of a merged one, so readouts
        that share them replace one another, with a warning; the echoes of one
        train, which fill phase encodes of their own, do not. A buffer holds
        one k-space however many values a merged counter takes. Their extents
        are the header's encoding limits.
    require_flags : tuple[int | str, ...] | AcquisitionFlag, default=()
        Flags an acquisition must all carry to be accepted. A combined
        :class:`~pulserver.mrd.AcquisitionFlag` counts as its members.
    reject_flags : tuple[int | str, ...] | AcquisitionFlag, default=()
        Flags any one of which excludes an acquisition.
    buffered : bool, default=True
        Place readouts in :attr:`ReconData.data` and :attr:`ReconData.ref`.
        Disable for streams whose header does not describe their encoding
        spaces; the plugin then reads :attr:`ReconData.acquisitions`, and a
        unit closes at the first flag, whatever its ``axes``.
    chain : Sequence[Gadget], default=None
        Deprecated alias of ``gadgets``; warns.
    branches : Mapping[Any, str], default=None
        Deprecated alias of ``triggers``, mapping ``{flag: branch}``; warns.

    Attributes
    ----------
    gadgets : tuple of Gadget
    triggers : dict
    axes, merge : tuple of str
        Read when a stream starts, so a subclass may assign them after
        ``super().__init__``.
    recon_in_worker : bool
        Run :meth:`recon` in a worker thread; ``False`` by default, so
        :meth:`receive` returns the output of every unit it closes.
    compact_buffers : bool
        Hold the imaging readouts of a non-Cartesian space each on its own
        (:class:`ReconBuffer` ``compact``) until the plugin reads the grid;
        ``False`` by default.

    Examples
    --------
    >>> import numpy as np
    >>> import pulserver.mrd as mrd
    >>> import pulserver.recon as recon
    >>> class DropNoise(recon.Gadget):
    ...     def __call__(self, acquisition, data):
    ...         noise = mrd.has_acquisition_flag(acquisition, "ACQ_IS_NOISE_MEASUREMENT")
    ...         return None if noise else data
    >>> class RootSumOfSquares(recon.ReconPlugin):
    ...     def __init__(self):
    ...         super().__init__(
    ...             gadgets=[DropNoise()],
    ...             triggers={"imaging": mrd.AcquisitionFlag.LAST_IN_SLICE},
    ...             axes=("average",),
    ...         )
    ...     def recon(self, context, branch, data):
    ...         kspace = data.data.kspace
    ...         return recon.ReconResult(np.sqrt(np.sum(np.abs(kspace) ** 2, axis=0)))
    >>> RootSumOfSquares().triggers["imaging"]
    <AcquisitionFlag.LAST_IN_SLICE: 128>
    """

    recon_in_worker = False
    compact_buffers = False

    def __init__(
        self,
        *,
        gadgets: Sequence[Gadget] = (),
        triggers: Mapping[str, Any] | None = None,
        axes: Sequence[str] = (),
        merge: Sequence[str] = (),
        require_flags: tuple[int | str, ...] | AcquisitionFlag = (),
        reject_flags: tuple[int | str, ...] | AcquisitionFlag = (),
        buffered: bool = True,
        chain: Sequence[Gadget] | None = None,
        branches: Mapping[Any, str] | None = None,
    ) -> None:
        if chain is not None:
            warnings.warn(
                "ReconPlugin(chain=...) is deprecated; pass gadgets=",
                DeprecationWarning,
                stacklevel=2,
            )
            if gadgets:
                raise TypeError("pass gadgets, not both gadgets and chain")
            gadgets = chain
        if branches is not None:
            warnings.warn(
                "ReconPlugin(branches={flag: name}) is deprecated; "
                "pass triggers={name: flag}",
                DeprecationWarning,
                stacklevel=2,
            )
            if triggers is not None:
                raise TypeError("pass triggers, not both triggers and branches")
            triggers = _triggers_of(branches)
        unknown = [name for name in axes if name not in _AXES]
        if unknown:
            raise ValueError(
                f"axes {unknown} are not counters a unit can be laid out along; "
                f"they are {list(_AXES)}"
            )
        unknown = [name for name in merge if name not in LOOP_COUNTERS]
        if unknown:
            raise ValueError(
                f"merge {unknown} are not counters that separate units; "
                f"they are {list(LOOP_COUNTERS)}"
            )
        both = sorted(set(axes) & set(merge))
        if both:
            raise ValueError(f"{both} cannot be both an axis and merged")
        self.gadgets = tuple(gadgets)
        self.triggers = dict(
            triggers or {"imaging": AcquisitionFlag.LAST_IN_MEASUREMENT}
        )
        self.axes = tuple(axes)
        self.merge = tuple(merge)
        self.require_flags = _flag_members(require_flags)
        self.reject_flags = _flag_members(reject_flags)
        self.buffered = bool(buffered)
        self._reset()

    def spawn(self) -> ReconPlugin:
        """Return the instance one stream runs on.

        A shallow copy holding its own copy of each gadget, so resources the
        configured plugin holds -- a loaded network, a compiled operator -- are
        shared. Override to isolate anything else a shallow copy would share.

        Returns
        -------
        ReconPlugin
            A new instance of the same class.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> class Null(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return None
        >>> plugin = Null(gadgets=[recon.ZeroFillAsymmetricEcho()])
        >>> stream = plugin.spawn()
        >>> stream is plugin, stream.gadgets[0] is plugin.gadgets[0]
        (False, False)
        """
        plugin = copy.copy(self)
        plugin.gadgets = tuple(copy.copy(gadget) for gadget in self.gadgets)
        return plugin

    def startup(self, context: ReconContext) -> None:
        """Start every gadget and lay out the units' encoding spaces from the header.

        Nothing is allocated until a readout is placed. Overrides call
        ``super().startup(context)``.

        Parameters
        ----------
        context : ReconContext
            The stream's scan context; its header gives the encoding spaces.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> import pulserver.mrd as mrd
        >>> import pulserver.recon as recon
        >>> class Sum(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return float(np.abs(data.data.kspace).sum())
        >>> matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
        >>> header = SimpleNamespace(
        ...     encoding=[SimpleNamespace(encodedSpace=matrix, reconSpace=matrix)]
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> bucket = mrd.AcquisitionBucket.from_arrays(
        ...     np.ones((4, 2, 8), dtype=np.complex64),
        ...     labels={"kspace_encode_step_1": np.arange(4)},
        ... )
        >>> plugin = Sum()
        >>> plugin.startup(context)
        >>> plugin.receive(bucket.acquisitions[0], context)
        []
        """
        self._reset()
        for gadget in self.gadgets:
            gadget.startup(context)
        if self.buffered:
            self._spaces = {
                space.index: space
                for space in EncodingSpace.all_from_header(context.header, self.axes)
            }
            self._merged = {
                space.index: math.prod(space.loop_sizes)
                for space in EncodingSpace.all_from_header(context.header, self.merge)
            }

    def gadget(self, kind: type) -> Any:
        """Return this stream's first gadget of type ``kind``.

        Hooks reach gadgets through this rather than through ``PLUGIN``, whose gadgets
        :meth:`spawn` copied.

        Parameters
        ----------
        kind : type
            Gadget class to look for; subclasses match.

        Returns
        -------
        Gadget
            The first gadget that is an instance of ``kind``.

        Raises
        ------
        LookupError
            If the plugin holds no gadget of that type.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> class Null(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return None
        >>> plugin = Null(gadgets=[recon.Prewhiten(), recon.ZeroFillAsymmetricEcho()])
        >>> type(plugin.gadget(recon.ZeroFillAsymmetricEcho)).__name__
        'ZeroFillAsymmetricEcho'
        """
        for gadget in self.gadgets:
            if isinstance(gadget, kind):
                return gadget
        raise LookupError(f"this plugin has no {kind.__name__}")

    def branch_for(self, acquisition: Any) -> str | None:
        """Return the branch an acquisition belongs to, or ``None`` to drop it.

        Noise measurements belong to none. Navigator readouts belong to
        ``"navigator"`` when ``triggers`` declares it, else to none. Anything
        else belongs to the first branch ``triggers`` declares.

        Parameters
        ----------
        acquisition : ismrmrd.Acquisition
            Read for its flags.

        Returns
        -------
        str or None
            The branch name, or ``None`` to drop the acquisition.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> import pulserver.mrd as mrd
        >>> import pulserver.recon as recon
        >>> class Sum(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return float(np.abs(data.data.kspace).sum())
        >>> matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
        >>> header = SimpleNamespace(
        ...     encoding=[SimpleNamespace(encodedSpace=matrix, reconSpace=matrix)]
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> bucket = mrd.AcquisitionBucket.from_arrays(
        ...     np.ones((4, 2, 8), dtype=np.complex64),
        ...     labels={"kspace_encode_step_1": np.arange(4)},
        ... )
        >>> Sum().branch_for(bucket.acquisitions[0])
        'imaging'
        """
        if has_acquisition_flag(acquisition, "ACQ_IS_NOISE_MEASUREMENT"):
            return None
        if has_acquisition_flag(acquisition, "ACQ_IS_NAVIGATION_DATA"):
            return "navigator" if "navigator" in self.triggers else None
        return next(iter(self.triggers))

    @final
    def receive(
        self, acquisition: Any, context: ReconContext
    ) -> list[tuple[ReconData | None, Any]]:
        """Take in one acquisition and reconstruct the units it completes.

        In order: the acquisition must pass ``require_flags`` and
        ``reject_flags``; the ``gadgets`` run over a copy of it, any of which may
        consume it, hold it, or give on readouts it held before it;
        :meth:`branch_for` names the branch of each readout given on; each is
        added to its unit, which places it; the units that close are removed
        from the plugin and reconstructed by :meth:`recon`, in the order they
        opened. Readouts a gadget still holds are placed by :meth:`flush`. An acquisition carrying
        ``LAST_IN_MEASUREMENT`` closes every open unit instead, as :meth:`flush`
        does, whether or not it has samples: the stream's end marker has none.

        Parameters
        ----------
        acquisition : ismrmrd.Acquisition
            The next acquisition of the stream.
        context : ReconContext
            The scan context given to :meth:`startup`.

        Returns
        -------
        list
            ``(data, output)`` for each unit :meth:`recon` returned something
            for, ``data`` being what it was given.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> import pulserver.mrd as mrd
        >>> import pulserver.recon as recon
        >>> class Sum(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return float(np.abs(data.data.kspace).sum())
        >>> matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
        >>> header = SimpleNamespace(
        ...     encoding=[SimpleNamespace(encodedSpace=matrix, reconSpace=matrix)]
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> bucket = mrd.AcquisitionBucket.from_arrays(
        ...     np.ones((4, 2, 8), dtype=np.complex64),
        ...     labels={"kspace_encode_step_1": np.arange(4)},
        ... )
        >>> plugin = Sum()
        >>> plugin.startup(context)
        >>> [plugin.receive(acquisition, context) for acquisition in bucket.acquisitions]
        [[], [], [], []]
        >>> [output for _, output in plugin.flush(context)]
        [64.0]
        """
        emitted: list[tuple[ReconData | None, Any]] = []
        if self._accepts(acquisition):
            last = has_acquisition_flag(acquisition, "ACQ_LAST_IN_MEASUREMENT")
            for received, readout, placed in self._process(acquisition):
                branch = self._place(received, readout, placed)
                if branch is not None and not last:
                    closed = self._closure.closed(self._units, received, branch)
                    emitted += self._reconstruct(closed, context)
            if last:
                emitted += self.flush(context)
        return emitted + self._collected()

    def receive_waveform(self, waveform: Any) -> None:
        """Hold a waveform for the next units that close; see :attr:`ReconData.waveforms`.

        Parameters
        ----------
        waveform : Any
            An MRD waveform, in arrival order with the acquisitions.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> import pulserver.mrd as mrd
        >>> import pulserver.recon as recon
        >>> class Waveforms(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return data.waveforms
        >>> matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
        >>> header = SimpleNamespace(
        ...     encoding=[SimpleNamespace(encodedSpace=matrix, reconSpace=matrix)]
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> bucket = mrd.AcquisitionBucket.from_arrays(
        ...     np.ones((1, 2, 8), dtype=np.complex64)
        ... )
        >>> plugin = Waveforms()
        >>> plugin.startup(context)
        >>> plugin.receive_waveform("ecg")
        >>> _ = plugin.receive(bucket.acquisitions[0], context)
        >>> [output for _, output in plugin.flush(context)]
        [('ecg',)]
        """
        self._waveforms.append(waveform)

    def flush(self, context: ReconContext) -> list[tuple[ReconData | None, Any]]:
        """Reconstruct every unit still open under its own branch, then call :meth:`~pulserver.recon.ReconPlugin.finish`.

        :meth:`receive` calls it at ``LAST_IN_MEASUREMENT`` and the runtime at
        the end of the stream; :meth:`~pulserver.recon.ReconPlugin.finish` runs the first time only.

        Parameters
        ----------
        context : ReconContext
            The scan context given to :meth:`startup`.

        Returns
        -------
        list
            As :meth:`receive`; the output of :meth:`~pulserver.recon.ReconPlugin.finish`, if any, comes last
            and with ``None`` for ``data``.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> import pulserver.mrd as mrd
        >>> import pulserver.recon as recon
        >>> class Sum(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return float(np.abs(data.data.kspace).sum())
        >>> matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
        >>> header = SimpleNamespace(
        ...     encoding=[SimpleNamespace(encodedSpace=matrix, reconSpace=matrix)]
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> bucket = mrd.AcquisitionBucket.from_arrays(
        ...     np.ones((4, 2, 8), dtype=np.complex64),
        ...     labels={"kspace_encode_step_1": np.arange(4)},
        ... )
        >>> plugin = Sum()
        >>> plugin.startup(context)
        >>> for acquisition in bucket.acquisitions:
        ...     _ = plugin.receive(acquisition, context)
        >>> [(data.branch, output) for data, output in plugin.flush(context)]
        [('imaging', 64.0)]
        >>> plugin.flush(context)
        []
        """
        for index, gadget in enumerate(self.gadgets):
            for held, data in gadget.release():
                for received, readout, placed in self._through(index + 1, held, data):
                    self._place(received, readout, placed)
        emitted = self._reconstruct(list(self._units), context)
        emitted += self._collected(wait=len(self._pending))
        if self._worker is not None:
            self._worker.shutdown()
            self._worker = None
        if not self._finished:
            self._finished = True
            output = self.finish(context)
            if output is not None:
                emitted.append((None, output))
        return emitted

    @abstractmethod
    def recon(self, context: ReconContext, branch: str, data: ReconData) -> Any:
        """Reconstruct one unit.

        Parameters
        ----------
        context : ReconContext
            The scan context.
        branch : str
            The unit's branch, ``data.branch``.
        data : ReconData
            The unit's readouts. Nothing else keeps them, so a plugin that
            wants them later keeps the parts it needs.

        Returns
        -------
        object or None
            A :class:`ReconResult`, an ``ismrmrd`` output, an array (a magnitude
            :class:`ReconResult`), a sequence of these, or ``None``.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> class SliceNumber(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return branch, data.counters["slice"]
        >>> unit = recon.ReconData("imaging", counters={"slice": 3})
        >>> SliceNumber().recon(None, "imaging", unit)
        ('imaging', 3)
        """
        ...

    def finish(self, context: ReconContext) -> Any:
        """Run once, after the last unit has been reconstructed.

        A :class:`ReconResult` takes its geometry from an acquisition of its
        unit, and this has none, so it returns ``ismrmrd`` outputs or ``None``.
        The default returns ``None``.

        Parameters
        ----------
        context : ReconContext
            The scan context given to :meth:`startup`.

        Returns
        -------
        object or None
            ``ismrmrd`` outputs, or ``None``.

        Examples
        --------
        >>> import pulserver.recon as recon
        >>> class Null(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return None
        >>> Null().finish(recon.ReconContext.offline()) is None
        True
        """
        del context
        return None

    def reconstruct_file(
        self,
        path: str,
        *,
        group: str = "dataset",
        exam_id: Hashable | None = None,
        exam_directory: str | None = None,
        config: Any = None,
        store: str | None = None,
        design: str | None = None,
        dicom: bool = False,
        dicom_dictionary: str | None = None,
        device: str | None = None,
    ) -> list[Any]:
        """Reconstruct one ISMRMRD HDF5 file in this process, through the same hooks.

        The file's waveforms are delivered before its acquisitions. With
        ``store`` or ``design``, the file is a series as the scanner sends it,
        such as :func:`pulserver.virtual.write_series` or the proxy's ``--save-data``
        writes, and is enriched from the design it was played from, at the
        field-of-view offset its header states, as the proxy enriches it.

        Parameters
        ----------
        path : str
            ISMRMRD HDF5 file.
        group : str, default='dataset'
            HDF5 group holding the scan.
        exam_id : Hashable, default=None
            Identifier of the exam cache; ``path`` when not given.
        exam_directory : str, default=None
            Directory the exam cache shares with the runs of the exam's other
            series (:class:`ExamCache`), so a series takes the coil maps or
            the susceptibility field an earlier one stored, as on the scanner;
            the cache is held in memory only when not given.
        config : str, default=None
            Configuration payload, as a stream would carry it.
        store : str, default=None
            Design store, one directory per scan, as the design calls write it;
            the design is the one the header names.
        design : str, default=None
            The design's sequence file, the first of its chain, in place of
            ``store``: ``<store>/<scan>/<id>/sequence.seq`` or a copy of it,
            with the design's manifest beside it.
        dicom : bool, default=False
            Convert every MRD image emitted to DICOM, as the proxy's
            ``--dicom`` does.
        dicom_dictionary : str, default=None
            Private DICOM dictionary the header's ``dicom:`` attributes are
            resolved against, in place of the one the header names
            (:ref:`dicom-attributes`).
        device : str, default=None
            Device the reconstruction may run its operators on, such as
            ``"cuda"`` or ``"cuda:1"``, as a proxy worker passes the GPU of its
            slot (:attr:`ReconContext.device`); ``None`` keeps it on the CPU.

        Returns
        -------
        list
            Everything emitted, in order: MRD images, named DICOM datasets for
            results with ``dicom=True`` and, under ``dicom``, for every image,
            and any other output the plugin returned.

        Raises
        ------
        FileNotFoundError
            If there is no such file, no such design, or no manifest beside
            ``design``.
        ValueError
            If the file has no MRD XML header, if both ``store`` and ``design``
            are given, if ``design`` is not a file its manifest records, if the
            header names another design, or if the series does not match its
            design's readouts.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import ismrmrd
        >>> import ismrmrd.xsd as xsd
        >>> import numpy as np
        >>> import pulserver.recon as recon
        >>> class Sum(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         return recon.ReconResult(np.abs(data.data.kspace).sum(axis=0))
        >>> matrix = xsd.matrixSizeType(x=8, y=4, z=1)
        >>> fov = xsd.fieldOfViewMm(x=200.0, y=100.0, z=5.0)
        >>> space = xsd.encodingSpaceType(matrixSize=matrix, fieldOfView_mm=fov)
        >>> header = xsd.ismrmrdHeader(
        ...     experimentalConditions=xsd.experimentalConditionsType(
        ...         H1resonanceFrequency_Hz=298_000_000
        ...     ),
        ...     acquisitionSystemInformation=xsd.acquisitionSystemInformationType(
        ...         receiverChannels=2
        ...     ),
        ...     encoding=[
        ...         xsd.encodingType(
        ...             encodedSpace=space,
        ...             reconSpace=space,
        ...             trajectory=xsd.trajectoryType.CARTESIAN,
        ...             encodingLimits=xsd.encodingLimitsType(),
        ...         )
        ...     ],
        ... )
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = str(Path(folder) / "scan.h5")
        ...     dataset = ismrmrd.Dataset(path, "dataset", create_if_needed=True)
        ...     dataset.write_xml_header(xsd.ToXML(header).encode())
        ...     for line in range(4):
        ...         acquisition = ismrmrd.Acquisition.from_array(
        ...             np.ones((2, 8), dtype=np.complex64)
        ...         )
        ...         acquisition.center_sample = 4
        ...         acquisition.idx.kspace_encode_step_1 = line
        ...         dataset.append_acquisition(acquisition)
        ...     dataset.close()
        ...     images = Sum().reconstruct_file(path)
        >>> len(images), images[0].data.shape
        (1, (1, 1, 4, 8))
        """
        from ._runtime.offline import reconstruct_file

        return reconstruct_file(
            self,
            path,
            group=group,
            exam_id=exam_id,
            exam_directory=exam_directory,
            config=config,
            store=store,
            design=design,
            dicom=dicom,
            dicom_dictionary=dicom_dictionary,
            device=device,
        )

    def __call__(self, bucket: AcquisitionBucket, context: ReconContext) -> Any:
        """Reconstruct an assembled bucket on a new :meth:`spawn`.

        Runs :meth:`startup`, delivers the bucket's waveforms, then runs
        :meth:`receive` for every acquisition in arrival order and :meth:`flush`,
        and returns the last output that was not ``None``.
        """
        plugin = self.spawn()
        plugin.startup(context)
        for waveform in bucket.waveforms:
            plugin.receive_waveform(waveform)
        output = None
        for acquisition in bucket.acquisitions:
            for _, result in plugin.receive(acquisition, context):
                output = result
        for _, result in plugin.flush(context):
            output = result
        return output

    def _reset(self) -> None:
        """Begin a stream with no unit open."""
        self._spaces: dict[int, EncodingSpace] = {}
        self._merged: dict[int, int] = {}
        self._closure: _Closure = _FlagClosure(self.triggers, self.axes, self.merge)
        self._units: dict[UnitKey, ReconUnit] = {}
        self._waveforms: list[Any] = []
        self._finished = False
        self._worker: ThreadPoolExecutor | None = None
        self._pending: collections.deque = collections.deque()

    def _accepts(self, acquisition: Any) -> bool:
        return all(
            has_acquisition_flag(acquisition, flag) for flag in self.require_flags
        ) and not any(
            has_acquisition_flag(acquisition, flag) for flag in self.reject_flags
        )

    def _process(self, acquisition: Any) -> list[tuple[Any, Any, Any]]:
        """Run the gadgets over one readout, returning the readouts they give on.

        Each is ``(received, readout, placed)``: the acquisition as received,
        the readout, and the acquisition as the gadgets left it. None when a
        gadget consumed or held the readout, or it has no samples; more than
        one when a gadget gave on readouts it held, which come first. The
        gadgets are given a copy of the acquisition, so that the header fields
        they assign reach the buffers and the received acquisition is
        unchanged; with no gadgets the acquisition is returned as it is.
        """
        data = np.asarray(acquisition.data)
        if data.size == 0:
            return []
        return self._through(0, acquisition, data, received=acquisition)

    def _through(
        self, start: int, acquisition: Any, data: Any, received: Any = None
    ) -> list[tuple[Any, Any, Any]]:
        """Run the gadgets from ``start`` over a readout, as :meth:`_process`.

        ``received`` is the acquisition as received; a readout a gadget held
        has none, and the acquisition the gadget held stands for it.
        """
        received = acquisition if received is None else received
        placed = _copy_acquisition(acquisition) if self.gadgets else acquisition
        for index in range(start, len(self.gadgets)):
            data = self.gadgets[index](placed, data)
            if data is None:
                return []
            if isinstance(data, list):
                return [
                    given
                    for held, readout in data
                    for given in self._through(
                        index + 1,
                        held,
                        readout,
                        received=received if held is placed else None,
                    )
                ]
        return [(received, data, placed)]

    def _place(self, received: Any, readout: Any, placed: Any) -> str | None:
        """Add one readout to the unit of its branch, returning the branch; ``None`` where it has none."""
        branch = None if readout is None else self.branch_for(received)
        if branch is not None:
            self._unit(branch, received).add_acquisition(received, readout, placed)
        return branch

    def _unit(self, branch: str, acquisition: Any) -> ReconUnit:
        key = unit_key(branch, acquisition, self.axes, self.merge)
        if key not in self._units:
            self._units[key] = ReconUnit(
                key,
                self._spaces,
                buffered=self.buffered,
                merged=self._merged,
                compact=self.compact_buffers,
            )
        return self._units[key]

    def _reconstruct(
        self, keys: list[UnitKey], context: ReconContext
    ) -> list[tuple[ReconData | None, Any]]:
        if not keys:
            return []
        if len(keys) > 1:
            closing = set(keys)
            keys = [key for key in self._units if key in closing]
        waveforms = tuple(self._waveforms)
        self._waveforms.clear()
        emitted: list[tuple[ReconData | None, Any]] = []
        for key in keys:
            data = self._units.pop(key).close()
            data.waveforms = waveforms
            if self.recon_in_worker:
                emitted += self._submitted(context, data)
                continue
            output = self.recon(context, data.branch, data)
            if output is not None:
                emitted.append((data, output))
        return emitted

    def _submitted(
        self, context: ReconContext, data: ReconData
    ) -> list[tuple[ReconData | None, Any]]:
        """Queue a unit's :meth:`recon` on the worker, returning the outputs of the units the backlog waited for."""
        emitted = self._collected(wait=len(self._pending) + 1 - RECON_BACKLOG)
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recon")
        future = self._worker.submit(self.recon, context, data.branch, data)
        self._pending.append((data, future))
        return emitted

    def _collected(self, wait: int = 0) -> list[tuple[ReconData | None, Any]]:
        """Return the outputs of the units the worker is done with, in the order they closed, waiting for the first ``wait`` of them."""
        emitted: list[tuple[ReconData | None, Any]] = []
        while self._pending and (wait > 0 or self._pending[0][1].done()):
            data, future = self._pending.popleft()
            wait -= 1
            try:
                output = future.result()
            except BaseException:
                if self._worker is not None:
                    self._worker.shutdown(wait=False, cancel_futures=True)
                self._worker = None
                self._pending.clear()
                raise
            if output is not None:
                emitted.append((data, output))
        return emitted


#: Counters a unit can be laid out along, as ``axes`` names them.
_AXES = (*LOOP_COUNTERS, "segment")

#: Closed units that may wait for the worker of a plugin whose ``recon`` runs
#: in one (:attr:`ReconPlugin.recon_in_worker`), the one it reconstructs
#: included; a unit closing beyond them waits for the oldest to finish.
RECON_BACKLOG = 2


# %% private module subroutines


def _copy_acquisition(acquisition: Any) -> Any:
    """Return a copy of an acquisition with its own header fields.

    The copy shares the samples and trajectory.
    """
    if isinstance(acquisition, ismrmrd.Acquisition):
        head = acquisition._head
        return ismrmrd.Acquisition(
            type(head).from_buffer_copy(head), acquisition.data, acquisition.traj
        )
    return copy.copy(acquisition)


def _flag_members(flags: Any) -> tuple[Any, ...]:
    """Return flags as a tuple, a combined :class:`~pulserver.mrd.AcquisitionFlag` split into its members.

    The members are read from the class because iterating a combined ``Flag``
    needs Python 3.11.
    """
    if isinstance(flags, AcquisitionFlag):
        return tuple(member for member in AcquisitionFlag if member in flags)
    return tuple(flags)


def _triggers_of(branches: Mapping[Any, str]) -> dict[str, Any]:
    """Return ``{branch: flag}`` for the deprecated ``{flag: branch}``."""
    triggers: dict[str, Any] = {}
    for flag, name in branches.items():
        if name in triggers:
            raise ValueError(
                f"branches maps two flags to {name!r}; declare "
                f"triggers={{{name!r}: first | second}} instead"
            )
        triggers[name] = flag
    return triggers


def _replace(path: Path, payload: bytes) -> None:
    """Write a file whole, so a reader in another process never sees part of it."""
    partial = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    partial.write_bytes(payload)
    partial.replace(path)


def _dispose(value: Any, cleanup: Callable[[Any], None] | None) -> None:
    try:
        if cleanup is not None:
            cleanup(value)
            return
        close = getattr(value, "close", None)
        if callable(close):
            close()
    except Exception:
        logging.exception("Error disposing exam-cached artifact")
