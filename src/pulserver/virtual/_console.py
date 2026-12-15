"""A scanner console's gateway to pulserver: the design calls, the exam's localizer and the virtual scanner, in process or over a WebSocket."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import json
import os
import threading
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .._plugins import PluginPath, directories, names, recon_names
from ._command import check_device, reconstruction_plugin
from ._girf import Girf, girf_arguments, system_girf
from ._motion import RigidMotion, motion_arguments, subject_motion

#: The design calls a console forwards, answered as ``pulserver design`` answers them.
DESIGN_CALLS = ("list", "validate", "generate", "import")

#: What each design call takes, as ``pulserver design`` passes it.
_CALL_INPUTS = {
    "list": ("plugins", "plugin", "input"),
    "validate": ("plugins", "plugin", "limits", "input"),
    "generate": ("plugins", "plugin", "limits", "input", "store", "scan", "push"),
    "import": ("limits", "input", "store", "scan", "push"),
}

#: Seconds a scan of the console's store is kept after its last use.
_KEEP = 86400.0


#: The environment variable naming the image a console runs in, as
#: ``<repository>@<digest>``; pulserver's launchers set it.
IMAGE_VARIABLE = "PULSERVER_IMAGE"

_MANIFESTS = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)


def published_digest(repository: str, tag: str = "latest") -> str:
    """Return the digest a registry publishes for ``repository:tag``, pulled anonymously.

    ``repository`` names its registry, as ``ghcr.io/pulserver/pulserver``.
    """
    host, name = repository.split("/", 1)
    scope = f"https://{host}/token?scope=repository:{name}:pull"
    with urllib.request.urlopen(scope, timeout=10) as answer:  # nosec B310
        token = json.load(answer)["token"]
    request = urllib.request.Request(
        f"https://{host}/v2/{name}/manifests/{tag}",
        method="HEAD",
        headers={"Authorization": f"Bearer {token}", "Accept": _MANIFESTS},
    )
    with urllib.request.urlopen(request, timeout=10) as answer:  # noqa: S310 # nosec B310
        return answer.headers["Docker-Content-Digest"]


def image_version(
    environment: Mapping[str, str] = os.environ,
    latest: Callable[[str], str] = published_digest,
) -> dict:
    """Return ``{"image": digest, "latest": digest}`` of the image a console runs in.

    Each is None where it is not known: ``image`` when the console was not
    started by a launcher, ``latest`` when the registry does not answer.
    """
    repository, _, digest = environment.get(IMAGE_VARIABLE, "").partition("@")
    if not digest:
        return {"image": None, "latest": None}
    try:
        newest = latest(repository)
    except (OSError, ValueError, KeyError):
        newest = None
    return {"image": digest, "latest": newest}


class Console:
    r"""What a scanner console asks of pulserver, answered in this process.

    A console lists a plugin's protocol, validates and generates designs with
    the text blocks the interpreter sends, starts an exam on a subject with
    one of the virtual scanner's coils, and scans a stored design on it.
    Images return as DICOM from the reconstruction proxy at ``recon``, or from
    the plugins of ``recon_plugins`` run in this process as the proxy runs
    them; with neither, a scan returns no images. A scan names its
    reconstruction plugin; without one, the design's shipped scanner sequence
    is reconstructed with the shipped reconstruction paired with it.

    Parameters
    ----------
    plugins : ``PluginPath``
        Directories of the scanner-sequence plugins, in search order: a name
        is the plugin of the first directory holding ``<name>.py``.
    limits : str
        Text of the ``[Limits]`` block every design is made under; its ``B0``
        is the virtual magnet's field.
    store : Path | str
        Design store, one directory per scan; each design a console generates or
        imports is stored for a new scan.
    recon : tuple[str, int], default=None
        ``(host, port)`` of the reconstruction proxy.
    recon_plugins : ``PluginPath``, default=None
        Directories of reconstruction plugin files, ``<plugin>.py``, in search
        order, which reconstruct each scan in this process
        (:class:`~pulserver.proxy.LocalReconstruction`).
    push : str, default=None
        Recon-side intake each design is pushed to.
    spacing : float, default=0.001
        Spacing at which the exam's phantom is sampled as tissue, in metres.
    coil : str, default='body'
        Name of the coil an exam is started with unless it names another.
    fields : Path | str, default=None
        Directory of the coils' field maps, ``<coil>.npz``, and of the VOPs of
        those that transmit, ``<coil>_vops.npz``, as mariepy writes them for
        BrainWeb's head. Every exam is then on BrainWeb, and every design is
        made under the VOPs of the exam's transmit coil. Without it, the coils
        are :data:`~pulserver.virtual.COILS`.
    speed : float, default=None
        Scan time elapsed per wall-clock second once the scan's simulation is
        far enough ahead of its clock; as fast as it is simulated without it.
    device : str, default=None
        Device a scan is simulated on, as
        ``FourierPlayer`` takes it.
    motion : RigidMotion, default=None
        How the subject moves during every scan, from each scan's start.
    girf : Girf, default=None
        The impulse response every scan's gradients play through.
    noise : float, default=None
        Standard deviation of the thermal receive noise of a channel, in the
        units of the readouts, as :meth:`ReceiveNoise.from_tissue
        <pulserver.virtual.ReceiveNoise.from_tissue>` takes it: the channels
        of an array are correlated by the overlap of their sensitivities over
        the subject. Every readout receives it, those of a noise scan included;
        without it the readouts are noiseless.

    Raises
    ------
    ValueError
        If both ``recon`` and ``recon_plugins`` are given, or ``coil`` is
        not one of the coils.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from pulserver.virtual import Console
    >>> limits = "[Limits]\nB0: 3.0\nmax_grad: 40\ngrad_unit: mT/m\nmax_slew: 150\nslew_unit: T/m/s\n[Limits End]\n"
    >>> console = Console(plugins=[], limits=limits, store=tempfile.mkdtemp())
    >>> console.field_t
    3.0
    >>> console.coil.name
    'body'
    """

    def __init__(
        self,
        *,
        plugins: PluginPath,
        limits: str,
        store: Path | str,
        recon: tuple[str, int] | None = None,
        recon_plugins: PluginPath | None = None,
        push: str | None = None,
        spacing: float = 1e-3,
        coil: str = "body",
        fields: Path | str | None = None,
        speed: float | None = None,
        device: str | None = None,
        motion: RigidMotion | None = None,
        girf: Girf | None = None,
        noise: float | None = None,
    ) -> None:
        from ..host._blocks import parse_limits
        from ..proxy import LocalReconstruction
        from ._coils import coils

        if recon is not None and recon_plugins is not None:
            raise ValueError(
                "a console reconstructs through a proxy or in this process, not both"
            )
        self.plugins = directories(plugins)
        self.limits = limits
        self.store = Path(store)
        self.recon = recon
        self.local = (
            None
            if recon_plugins is None
            else LocalReconstruction(self.store, recon_plugins)
        )
        self.push = push
        self.spacing = spacing
        self.speed = speed
        self.device = device
        self.motion = motion
        self.girf = girf
        self.noise = noise
        self.field_t = float(parse_limits(limits)["B0"])
        self.fields = None if fields is None else Path(fields)
        self._coils = coils(self.fields, field_t=self.field_t)
        self.coil = self._coil(coil)
        self.subject = ""
        # BrainWeb, kept from one exam to the next with what it has loaded, and
        # the thread its field map and the exam's tissue are computed in after
        # an exam's localizer.
        self._brainweb: Any = None
        self._warming: threading.Thread | None = None
        self.phantom = self._phantom("")
        # The exam's tissue, and how many exams have started, so that a scan
        # keeps only the tissue of the exam in progress.
        self._held = threading.Lock()
        self._tissue: Any = None
        self._exams = 0

    def design(self, call: str, plugin: str | None = None, block: str = "") -> dict:
        r"""Answer a design call; the id of a generated or imported design is ``design``.

        A generated or imported design is stored as the design of a new scan,
        named in the reply as ``scan`` and found again by :meth:`scan` from the
        design, and scans the store has not used for a day are removed.

        Parameters
        ----------
        call : str
            One of ``'list'``, ``'validate'``, ``'generate'`` or ``'import'``: the design call, as ``pulserver design`` takes it.
        plugin : str, default=None
            Plugin name; not used by ``import``.
        block : str, default=''
            The call's input text: the protocol block, or the sequence to
            import.

        Returns
        -------
        dict
            ``status`` (0 on success) and ``reply``, the call's text; after a
            successful ``generate`` or ``import`` also ``design``, the design
            identifier, and ``scan``, the store's scan holding it.

        Raises
        ------
        ValueError
            If ``call`` is not a design call.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pulserver.virtual import Console
        >>> limits = "[Limits]\nB0: 3.0\nmax_grad: 40\ngrad_unit: mT/m\nmax_slew: 150\nslew_unit: T/m/s\n[Limits End]\n"
        >>> console = Console(plugins=[], limits=limits, store=tempfile.mkdtemp())
        >>> answer = console.design("generate", "gre2d", "[Protocol]\nnx: 32\nny: 32\n[Protocol End]\n")
        >>> answer["status"], sorted(answer)
        (0, ['design', 'reply', 'scan', 'status'])
        """
        from ..host._server import answer
        from ..host._store import new_scan, prune

        if call not in DESIGN_CALLS:
            raise ValueError(
                f"a console makes the design calls {DESIGN_CALLS}, not {call!r}"
            )
        scan = new_scan()
        request = {
            "call": call,
            "plugins": [str(directory) for directory in self.plugins],
            "plugin": plugin,
            "limits": self._limits(),
            "store": str(self.store),
            "scan": scan,
            "push": self.push,
            "input": block,
        }
        status, reply = answer(
            {key: request[key] for key in ("call", *_CALL_INPUTS[call])}
        )
        answered: dict[str, Any] = {"status": status, "reply": reply}
        if status == 0 and call in ("generate", "import"):
            answered["design"] = reply.split()[1]
            answered["scan"] = scan
            prune(self.store, max_age=_KEEP)
        return answered

    def plugin_names(self) -> list[str]:
        r"""Return the names of the plugins a console can list.

        Returns
        -------
        list of str
            The shipped plugins and those of the ``plugins`` directories.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pulserver.virtual import Console
        >>> limits = "[Limits]\nB0: 3.0\nmax_grad: 40\ngrad_unit: mT/m\nmax_slew: 150\nslew_unit: T/m/s\n[Limits End]\n"
        >>> console = Console(plugins=[], limits=limits, store=tempfile.mkdtemp())
        >>> "gre2d" in console.plugin_names()
        True
        """
        return names(self.plugins)

    def recon_names(self) -> list[str]:
        r"""Return the names of the reconstruction plugins a scan can name.

        The shipped ones and those of ``recon_plugins``. A console that
        reconstructs through a proxy lists the shipped ones only; a name the
        proxy holds is used all the same.

        Returns
        -------
        list of str
            Reconstruction plugin names.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pulserver.virtual import Console
        >>> limits = "[Limits]\nB0: 3.0\nmax_grad: 40\ngrad_unit: mT/m\nmax_slew: 150\nslew_unit: T/m/s\n[Limits End]\n"
        >>> console = Console(plugins=[], limits=limits, store=tempfile.mkdtemp())
        >>> "cine" in console.recon_names()
        True
        """
        return recon_names(() if self.local is None else self.local.plugins)

    def coils(self) -> list[dict[str, Any]]:
        r"""Return each coil an exam can be started with.

        Each entry holds the coil's ``name`` and its ``transmit`` and ``receive``
        channel counts.

        Returns
        -------
        list of dict
            One ``{'name', 'transmit', 'receive'}`` per coil.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pulserver.virtual import Console
        >>> limits = "[Limits]\nB0: 3.0\nmax_grad: 40\ngrad_unit: mT/m\nmax_slew: 150\nslew_unit: T/m/s\n[Limits End]\n"
        >>> console = Console(plugins=[], limits=limits, store=tempfile.mkdtemp())
        >>> console.coils()[0]
        {'name': 'body', 'transmit': 1, 'receive': 1}
        """
        return [
            {
                "name": coil.name,
                "transmit": coil.transmit_channels,
                "receive": coil.receive_channels,
            }
            for coil in self._coils.values()
        ]

    def start_exam(self, subject: str, coil: str | None = None) -> list[bytes]:
        r"""Start an exam on a subject, in a coil; return its three-plane localizer as DICOM files.

        ``brainweb`` names BrainWeb's normal brain, and so does every subject
        of a console with field maps; any other subject, the vials. Without
        ``coil``, the exam keeps the coil it had.

        Parameters
        ----------
        subject : str
            Patient name of the exam.
        coil : str, default=None
            Name of the coil to scan with.

        Returns
        -------
        list of bytes
            The axial, coronal and sagittal images, one DICOM file each.

        Raises
        ------
        ValueError
            If ``coil`` names none of the virtual scanner's coils.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pulserver.virtual import Console
        >>> limits = "[Limits]\nB0: 3.0\nmax_grad: 40\ngrad_unit: mT/m\nmax_slew: 150\nslew_unit: T/m/s\n[Limits End]\n"
        >>> console = Console(plugins=[], limits=limits, store=tempfile.mkdtemp())
        >>> len(console.start_exam("phantom"))
        3
        """
        from ._localizer import localizer

        if coil is not None:
            self.coil = self._coil(coil)
        self.subject = subject
        self.phantom = self._phantom(subject)
        with self._held:
            self._exams += 1
            self._tissue = None
        files = [
            _dicom_bytes(dataset)
            for dataset in localizer(
                self.phantom, field_t=self.field_t, subject=subject
            )
        ]
        self._warm()
        return files

    def scan(
        self,
        design: str,
        *,
        rotation: np.ndarray,
        centre_mm: Sequence[float],
        emit: Callable[[dict], None],
        cancelled: Callable[[], bool] = lambda: False,
        sound: bool = False,
        recon: str | None = None,
    ) -> int:
        r"""Scan a stored design on the exam's phantom; return the status of the reconstruction.

        ``emit`` receives the scan clock after each span played, a span
        lasting at least ``_SPAN``, as ``{"clock": s, "duration": s}``,
        then the reconstruction's images as DICOM, ``{"dicom": base64,
        "name": file name}``, converting those it returns as MRD, and its
        texts as ``{"text": ...}``. With ``sound``, each span's sound comes
        before its clock, once the clock reaches the span's start, as
        ``{"sound": base64, "rate": Hz, "start": s}``: 16-bit little-endian
        stereo samples, the first at ``start`` on the scan clock. At a
        speed, the scan is simulated ahead of its clock, and until the clock
        starts ``emit`` receives ``{"preparing": s}`` about twice a second,
        with the wall-clock time left before it does, or ``null`` before there
        is an estimate. The status is 1 when a text reports a refused or
        failed series, or when the scan is cancelled.

        The Fourier engine simulates the scan on the phantom's tissue,
        sampled at ``spacing`` once per exam, where the excitation pulses
        excite it.

        ``recon`` names the reconstruction plugin. Without it, a design of a
        shipped scanner sequence is reconstructed with the shipped
        reconstruction paired with it in ``pulserver._zoo.ZOO_PAIRS``. A
        console that reconstructs nothing ignores it.

        Raises
        ------
        ValueError
            If the console reconstructs, ``recon`` is ``None`` and the design
            is not of a shipped scanner sequence, as an imported design is
            not.

        Parameters
        ----------
        design : str
            Identifier of a stored design, as :meth:`design` returns it.
        rotation : np.ndarray
            ``(3, 3)`` rotation of the prescription from logical to physical
            axes.
        centre_mm : Sequence[float]
            ``(3,)`` centre of the prescription along the physical axes, in
            mm.
        emit : Callable[[dict], None]
            Receives each message.
        cancelled : Callable[[], bool], default=lambda: False
            Polled during the scan; the scan stops once it returns true.
        sound : bool, default=False
            Whether to emit the sound of the gradients.
        recon : str, default=None
            Reconstruction plugin name.

        Returns
        -------
        int
            0 on success.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pulserver.virtual import Console
        >>> limits = "[Limits]\nB0: 3.0\nmax_grad: 40\ngrad_unit: mT/m\nmax_slew: 150\nslew_unit: T/m/s\n[Limits End]\n"
        >>> console = Console(plugins=[], limits=limits, store=tempfile.mkdtemp())
        >>> import numpy as np
        >>> block = "[Protocol]\nnx: 16\nny: 16\n[Protocol End]\n"
        >>> design = console.design("generate", "gre2d", block)["design"]
        >>> _ = console.start_exam("phantom")
        >>> messages = []
        >>> status = console.scan(design, rotation=np.eye(3), centre_mm=(0, 0, 0), emit=messages.append)
        >>> status, "clock" in messages[-1]
        (0, True)
        """
        from ..host import DesignStore
        from ..host._store import find_scan

        scan = find_scan(self.store, design)
        plugin = None
        if self.recon is not None or self.local is not None:
            plugin = reconstruction_plugin(
                DesignStore(self.store, scan).manifest(design).get("plugin", ""), recon
            )
        if self.speed is not None:
            emit({"preparing": None})
        rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
        return self._scan(
            scan,
            design,
            self._exam_tissue(),
            rotation,
            centre_mm,
            emit,
            cancelled,
            sound,
            plugin,
        )

    def _exam_tissue(self) -> Any:
        """Return the exam's tissue, sampling it unless the exam's warm-up has."""
        if self._warming is not None:
            self._warming.join()
        with self._held:
            tissue, exam = self._tissue, self._exams
        if tissue is None:
            tissue = self.phantom.tissue(
                self.spacing, field_t=self.field_t, coil=self.coil
            )
            with self._held:
                if exam == self._exams:
                    self._tissue = tissue
        return tissue

    def _receive_noise(self, tissue: Any) -> Any:
        from . import ReceiveNoise

        if self.noise is None:
            return None
        if tissue.coils == 1:
            return ReceiveNoise(np.eye(1), self.noise)
        return ReceiveNoise.from_tissue(tissue, self.noise)

    def _limits(self) -> str:
        """Return the limits block of a design: the console's, with the VOP entries of the exam's coil."""
        from ..host._blocks import format_limits, parse_limits

        entries = self.coil.limits()
        if not entries:
            return self.limits
        return format_limits({**parse_limits(self.limits), **entries})

    def _coil(self, name: str) -> Any:
        if name not in self._coils:
            raise ValueError(
                f"the virtual scanner's coils are {sorted(self._coils)}, not {name!r}"
            )
        return self._coils[name]

    def _phantom(self, subject: str) -> Any:
        from . import BrainWeb
        from ._command import default_phantom

        if self.fields is not None or subject.strip().lower() == "brainweb":
            if self._brainweb is None:
                self._brainweb = BrainWeb(diffusion=BrainWeb.DIFFUSION)
            return self._brainweb
        return default_phantom()

    def _warm(self) -> None:
        """Start a thread computing the exam's BrainWeb field map, if missing, and its tissue."""
        phantom, coil, earlier = self.phantom, self.coil, self._warming
        mapped = (
            phantom is not self._brainweb
            or not phantom.susceptibility
            or "field_ppm" in vars(phantom)
        )
        with self._held:
            exam = self._exams

        def compute() -> None:
            if earlier is not None:
                earlier.join()
            # A failure here is raised again by the scan that needs the map or
            # the tissue.
            with contextlib.suppress(Exception):
                if not mapped:
                    phantom.field_ppm  # noqa: B018
                tissue = phantom.tissue(self.spacing, field_t=self.field_t, coil=coil)
                with self._held:
                    if exam == self._exams:
                        self._tissue = tissue

        self._warming = threading.Thread(
            target=compute, name="pulserver-warm", daemon=True
        )
        self._warming.start()

    def _scan(
        self,
        scan_name: str,
        design: str,
        tissue: Any,
        rotation: np.ndarray,
        centre_mm: Sequence[float],
        emit: Callable[[dict], None],
        cancelled: Callable[[], bool],
        sound: bool,
        plugin: str | None,
    ) -> int:
        from ..host import DesignStore
        from . import Scan
        from ._stream import SAMPLE_RATE

        rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
        scan = Scan(
            DesignStore(self.store, scan_name).directory(design) / "sequence.seq",
            tissue,
            rotation=rotation,
            centre=1e-3 * np.asarray(centre_mm, dtype=float),
            device=self.device,
            motion=self.motion,
            girf=self.girf,
            noise=self._receive_noise(tissue),
        )
        stopped = threading.Event()

        def preparing(left: float | None) -> None:
            if cancelled():
                raise _Cancelled
            emit({"preparing": left})

        def heard(chunk: Any) -> None:
            samples = np.round(32767 * np.clip(chunk.sound.T, -1.0, 1.0))
            emit(
                {
                    "sound": base64.b64encode(samples.astype("<i2").tobytes()).decode(),
                    "rate": SAMPLE_RATE,
                    "start": chunk.start,
                }
            )

        def played() -> Iterator[np.ndarray]:
            chunks = scan.chunks(
                _SPAN,
                speed=self.speed,
                sound=sound,
                preparing=preparing,
                heard=heard if sound else None,
            )
            try:
                with contextlib.closing(chunks):
                    yield from spans(chunks)
            except _Cancelled:
                stopped.set()

        def spans(chunks: Iterator[Any]) -> Iterator[np.ndarray]:
            for chunk in chunks:
                if cancelled():
                    raise _Cancelled
                emit({"clock": chunk.stop, "duration": scan.duration})
                yield from chunk.readouts

        # Closed however the scan ends, which stops its simulation.
        with contextlib.closing(played()) as readouts:
            return self._acquire(
                scan_name, design, readouts, rotation, centre_mm, emit, stopped, plugin
            )

    def _acquire(
        self,
        scan_name: str,
        design: str,
        readouts: Iterator[np.ndarray],
        rotation: np.ndarray,
        centre_mm: Sequence[float],
        emit: Callable[[dict], None],
        stopped: threading.Event,
        plugin: str | None,
    ) -> int:
        """Send the readouts to the reconstruction ``plugin`` names, emitting what it returns; return its status."""
        import ismrmrd
        import pypulseqpp as pp

        from ..recon._runtime.mrd2dicom import DicomWithName, MrdDicomBuilder
        from . import send_series
        from ._client import _header, _series

        if self.recon is None and self.local is None:
            for _ in readouts:
                pass
            return 1 if stopped.is_set() else 0
        config = json.dumps({"parameters": {"config": plugin}})
        status = 0
        series = {
            "frequency_hz": pp.Opts().gamma * self.field_t,
            "position_mm": tuple(float(c) for c in centre_mm),
            "rotation": rotation,
        }
        convert = None

        def returned(item: Any) -> None:
            nonlocal convert, status
            if isinstance(item, ismrmrd.Image):
                if convert is None:
                    header = _header(
                        scan_name,
                        design,
                        self.coil.receive_channels,
                        series["frequency_hz"],
                        None,
                    )
                    convert = MrdDicomBuilder(ismrmrd.xsd.CreateFromDocument(header))
                item = convert(item)
            if isinstance(item, DicomWithName) and item.dset is not None:
                emit({"dicom": _dicom_base64(item.dset), "name": item.filename})
            elif isinstance(item, str):
                emit({"text": item})
                status = 1 if item.startswith("pulserver:") else status

        if self.local is None:
            for item in send_series(
                self.recon, scan_name, design, readouts, config=config, **series
            ):
                returned(item)
        else:
            header, acquisitions = _series(
                scan_name,
                design,
                readouts,
                series["frequency_hz"],
                series["position_mm"],
                rotation,
                None,
            )
            self.local.reconstruct_series(
                ismrmrd.xsd.CreateFromDocument(header),
                acquisitions,
                returned,
                config=config,
            )
        return 1 if stopped.is_set() else status

    def answer(
        self,
        request: Mapping[str, Any],
        reply: Callable[[dict], None],
        cancelled: Callable[[], bool] = lambda: False,
    ) -> None:
        r"""Answer one request of a console, handing ``reply`` each message of the answer.

        ``request`` carries its ``call`` and that call's fields, and the
        messages are those ``pulserver console`` sends over its WebSocket,
        without the request's ``id``: one for each call, except that a scan
        sends its clock, images and texts before ``{"done": status}``. A call
        that fails, or is not one of the console's, is answered with
        ``{"error": text}``. A scan stops once ``cancelled`` returns true.

        Parameters
        ----------
        request : Mapping[str, Any]
            The request, with its ``call``.
        reply : Callable[[dict], None]
            Receives each message of the answer.
        cancelled : Callable[[], bool], default=lambda: False
            Polled during a scan.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pulserver.virtual import Console
        >>> limits = "[Limits]\nB0: 3.0\nmax_grad: 40\ngrad_unit: mT/m\nmax_slew: 150\nslew_unit: T/m/s\n[Limits End]\n"
        >>> console = Console(plugins=[], limits=limits, store=tempfile.mkdtemp())
        >>> messages = []
        >>> console.answer({"call": "coils"}, messages.append)
        >>> messages[0]["coils"][0]["name"]
        'body'
        """
        call = request.get("call")
        try:
            if call == "plugins":
                reply({"plugins": self.plugin_names()})
            elif call == "recons":
                reply({"recons": self.recon_names()})
            elif call == "version":
                reply(image_version())
            elif call == "coils":
                reply({"coils": self.coils()})
            elif call in DESIGN_CALLS:
                reply(
                    self.design(call, request.get("plugin"), request.get("block", ""))
                )
            elif call == "exam":
                coil = request.get("coil")
                files = self.start_exam(
                    str(request.get("subject", "")), None if coil is None else str(coil)
                )
                reply(
                    {"localizer": [base64.b64encode(f).decode("ascii") for f in files]}
                )
            elif call == "scan":
                recon = request.get("recon")
                status = self.scan(
                    str(request["design"]),
                    rotation=np.asarray(request.get("rotation", np.eye(3).ravel())),
                    centre_mm=request.get("centre_mm", (0.0, 0.0, 0.0)),
                    emit=reply,
                    cancelled=cancelled,
                    sound=bool(request.get("sound", False)),
                    recon=None if recon is None else str(recon),
                )
                reply({"done": status})
            else:
                reply({"error": f"unknown call {call!r}"})
        except Exception as error:
            reply({"error": f"{type(error).__name__}: {error}"})


#: The scan time a span of a console's scan lasts at least, in s: its clock
#: advances, and its sound is sent, a span at a time.
_SPAN = 1.0


class _Cancelled(Exception):
    """A scan cancelled while its simulation is under way."""


def _dicom_bytes(dataset: Any) -> bytes:
    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def _dicom_base64(dataset: Any) -> str:
    return base64.b64encode(_dicom_bytes(dataset)).decode("ascii")


async def _connection(console: Console, websocket: Any) -> None:
    """Answer one connection's requests: JSON objects carrying ``call`` and an ``id`` that replies repeat."""
    loop = asyncio.get_running_loop()
    cancel = threading.Event()
    running: set[asyncio.Future] = set()

    def reply(ident: Any, message: Mapping[str, Any]) -> None:
        text = json.dumps({"id": ident, **message})
        asyncio.run_coroutine_threadsafe(websocket.send(text), loop).result()

    def work(request: Mapping[str, Any]) -> None:
        ident = request.get("id")
        if request.get("call") == "scan":
            cancel.clear()
        console.answer(request, lambda message: reply(ident, message), cancel.is_set)

    async for message in websocket:
        request = json.loads(message)
        if request.get("call") == "cancel":
            cancel.set()
            continue
        future = loop.run_in_executor(None, work, request)
        running.add(future)
        future.add_done_callback(running.discard)
    for future in list(running):
        with contextlib.suppress(Exception):
            await future


async def serve(
    console: Console, host: str, port: int, origins: Sequence[str] | None = None
) -> None:
    """Serve ``console`` on a WebSocket at ``host``:``port`` until cancelled.

    With ``origins``, a browser page is served only from one of those origins,
    such as ``https://pulserver.github.io``; a client that sends no
    ``Origin``, which a browser always sends, is served whatever they are.
    """
    import websockets

    async with websockets.serve(
        lambda websocket: _connection(console, websocket),
        host,
        port,
        max_size=None,
        origins=None if origins is None else [*origins, None],
    ):
        await asyncio.Future()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pulserver console",
        description="Serve a scanner console's calls to pulserver over a WebSocket.",
    )
    parser.add_argument(
        "--plugins",
        type=Path,
        action="append",
        required=True,
        help="plugin directory, repeatable; the first holding a plugin is used",
    )
    parser.add_argument(
        "--limits", type=Path, required=True, help="file holding a [Limits] block"
    )
    parser.add_argument("--store", type=Path, required=True, help="design store")
    recon = parser.add_mutually_exclusive_group()
    recon.add_argument("--recon", help="reconstruction proxy, HOST:PORT")
    recon.add_argument(
        "--recon-plugins",
        type=Path,
        action="append",
        help="reconstruction plugin directory, repeatable, run in this process "
        "instead of a proxy",
    )
    parser.add_argument("--push", help="recon-side intake each design is pushed to")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8765, help="port to listen on")
    parser.add_argument(
        "--origin",
        action="append",
        dest="origins",
        help="origin of the browser pages served, repeatable; every origin without it",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        default=1.0,
        help="spacing at which the exam's phantom is sampled, in mm",
    )
    parser.add_argument(
        "--coil", default="body", help="coil an exam starts with unless it names one"
    )
    parser.add_argument(
        "--fields",
        type=Path,
        help="directory of the coils' field maps and VOPs, solved in BrainWeb's "
        "head, on which every exam then is; BART's coil models without it",
    )
    parser.add_argument(
        "--speed",
        type=float,
        help="scan time per second, once the simulation is far enough ahead; "
        "as fast as it is simulated without it",
    )
    parser.add_argument(
        "--device",
        help="torch device a scan is simulated on, such as cuda; without it, a "
        "CUDA device where blochsim and bartorch can both run on one, the CPU "
        "otherwise",
    )
    motion_arguments(parser)
    girf_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run ``pulserver console`` with ``argv`` until interrupted."""
    args = _parser().parse_args(argv)
    check_device(_parser(), args.device)
    recon = None
    if args.recon is not None:
        host, _, port = args.recon.rpartition(":")
        recon = (host, int(port))
    console = Console(
        plugins=args.plugins,
        limits=args.limits.read_text(),
        store=args.store,
        recon=recon,
        recon_plugins=args.recon_plugins,
        push=args.push,
        spacing=1e-3 * args.spacing,
        coil=args.coil,
        fields=args.fields,
        speed=args.speed,
        device=args.device,
        motion=subject_motion(args),
        girf=system_girf(args),
    )
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve(console, args.host, args.port, args.origins))
    return 0
