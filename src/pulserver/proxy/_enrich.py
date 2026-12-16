"""Enrichment of an MRD stream from the sequence that produced it.

The chain's ``ReadoutTable`` rows are mapped onto MRD
counters, flags and encoding spaces, and acquisitions are matched to rows in
stream order.
"""

from __future__ import annotations

__all__ = [
    "ENRICHED",
    "SequenceTable",
    "TableSpace",
    "acceleration_per_solve",
    "enrich_acquisition",
    "enrich_header",
    "is_enriched",
]

import dataclasses
import functools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ismrmrd.xsd as xsd
import numpy as np
from pypulseqpp.io import get_diffusion_table

from .._accelerators import require
from .._labels import MRD_COUNTERS, MRD_FLAGS
from ..design._recon_parameters import RECON_PARAMETERS
from ..mrd._acquisitions import AcquisitionFlag
from ..mrd._metadata import ACCELERATION_PER_SOLVE, DIFFUSION_TABLE, user_parameter
from ..mrd._sequence import ReadoutTable, SequenceDefinitions, read_chain

_F = AcquisitionFlag
_log = logging.getLogger("pulserver.proxy")

#: Counter label, its first and last boundary flags, and whether it selects a
#: whole image rather than a position within one.
_BOUNDARY_COUNTERS = (
    ("SLC", _F.FIRST_IN_SLICE, _F.LAST_IN_SLICE, True),
    ("ECO", _F.FIRST_IN_CONTRAST, _F.LAST_IN_CONTRAST, True),
    ("PHS", _F.FIRST_IN_PHASE, _F.LAST_IN_PHASE, True),
    ("REP", _F.FIRST_IN_REPETITION, _F.LAST_IN_REPETITION, True),
    ("AVG", _F.FIRST_IN_AVERAGE, _F.LAST_IN_AVERAGE, True),
    ("SET", _F.FIRST_IN_SET, _F.LAST_IN_SET, True),
    ("LIN", _F.FIRST_IN_ENCODE_STEP1, _F.LAST_IN_ENCODE_STEP1, False),
    ("PAR", _F.FIRST_IN_ENCODE_STEP2, _F.LAST_IN_ENCODE_STEP2, False),
    ("SEG", _F.FIRST_IN_SEGMENT, _F.LAST_IN_SEGMENT, False),
)

#: Flag labels copied from the sequence, as bit masks. Boundary flags are
#: derived from the counters instead.
_SEQUENCE_FLAGS = {
    name: _F[constant.removeprefix("ACQ_")].value
    for name, constant in MRD_FLAGS.items()
    if not name.startswith(("FIRST", "LAST"))
}

#: Counter label to its ``encodingLimits`` field.
_LIMIT_FIELDS = {
    name: field.replace("encode_step", "encoding_step")
    for name, field in MRD_COUNTERS.items()
}

#: Counters every encoding space states limits for, written or not.
_STANDARD_LIMITS = ("LIN", "PAR", "AVG", "SLC", "ECO", "PHS", "REP", "SET", "SEG")


@dataclass(frozen=True)
class TableSpace:
    """One encoding space of a :class:`SequenceTable`.

    Attributes
    ----------
    subsequence
        Index of the chain file the space belongs to.
    navigator
        Whether the space holds the subsequence's ``NAV`` readouts.
    matrix
        ``(x, y, z)`` from ``Matrix``, or ``NavMatrix`` for a navigator;
        ``None`` when undefined. 1 along z in a slice stack, a file that
        writes no ``PAR`` and defines ``SlicePositions`` or writes more than
        one ``SLC``: its z counts the slices, each an image of its own.
    fov_mm
        ``(x, y, z)`` from ``FOV``, or ``NavFOV`` for a navigator, in mm;
        ``None`` when undefined. In a slice stack, z is one slice's:
        ``SliceThickness``, or the file's z shared among its slices when that
        is undefined.
    trajectory
        Whether some readout of the space keeps more than one k axis, which
        makes the space non-Cartesian.
    centre_line, centre_partition
        The ``LIN`` and ``PAR`` counter of the k-space centre, from
        ``kSpaceCenterLine`` and ``kSpaceCenterPartition``; ``None`` when
        undefined, and for a navigator.
    readout_samples
        Samples of the full echo the space's readouts are parts of, readout
        oversampling included: the largest, over its readouts, of the samples
        of the echo that is symmetric about the readout's ``center_sample``.
        ``None`` for a space with a trajectory, whose readouts are not echoes
        of one grid, and for a space with no readout.
    partitions
        Partitions the space's readouts are encoded on: twice the larger of
        ``centre_partition`` and the distance from it to the end of the
        written ``PAR`` range, so that a calibration reading only the centre
        of a slab with a margin shares its grid. ``None`` without a ``PAR``
        label or a centre partition, and for a navigator.
    ramp_sampled
        Whether the space's readouts are sampled on the ramps of their
        trapezoid, so that a Cartesian readout still carries its k as a 1D
        trajectory.
    bands
        Slices one excitation of the space's readouts excites: the
        ``MultibandFactor`` of a multiband stack, 1 elsewhere.
    """

    subsequence: int
    navigator: bool
    matrix: tuple[int, int, int] | None
    fov_mm: tuple[float, float, float] | None
    trajectory: bool
    centre_line: int | None = None
    centre_partition: int | None = None
    readout_samples: int | None = None
    partitions: int | None = None
    ramp_sampled: bool = False
    bands: int = 1


@dataclass(frozen=True, eq=False)
class SequenceTable:
    """The readouts of a sequence chain as MRD describes them, in play order.

    k-space is not tabulated: :meth:`readout_k` integrates a readout's when
    asked, through the ``ReadoutTable`` of its chain file.

    Attributes
    ----------
    counters : dict[str, ndarray]
        Every label of ``MRD_COUNTERS`` some file of the chain writes, one
        ``int32`` value per readout, 0 in a file that never writes it. A
        counter no file writes is absent, and 0 on every readout.
    flags : ndarray
        ``uint64`` ISMRMRD flag masks: the non-boundary flags the sequence
        sets, first/last flags of every counter the sequence writes, and
        ``LAST_IN_MEASUREMENT`` on the final readout of the chain. A boundary
        is read within its encoding space and the other image-selecting
        counters, so a slice closes once per echo.
    center_sample, num_samples : ndarray
        As ``ReadoutTable`` states them, over the chain.
    trajectory_dimensions : ndarray
        ``int8`` axes of k a readout carries as its trajectory: every axis its
        encoding space varies along, up to the last, including those constant
        across the readout; 0 for a readout whose k does not move and for
        every readout of a Cartesian space not ``TableSpace.ramp_sampled``.
    sample_time_us : ndarray
        ``float32`` dwell, in µs.
    encoding_space : ndarray
        ``int32`` index into :attr:`spaces`.
    slice_offset_m : ndarray
        ``float64`` centre of each readout's slice along the logical slice
        axis from the field-of-view centre, in m: the ``SlicePositions`` entry
        its ``SLC`` indexes, in a file whose readouts are slices of a stack
        (``TableSpace``), and 0 elsewhere.
    spaces : tuple of TableSpace
        Numbered in chain order: each subsequence's primary space, then its
        navigator space when it has ``NAV`` readouts; a noise prescan has none.
    sequence_parameters : dict[str, list[float]]
        From the ``SequenceDefinitions`` of the main
        sequence, the last of the chain, so that a prescan, such as the
        gradient-echo calibration ahead of an accelerated EPI, does not
        annotate the images: the ``TR`` and ``TI`` minima and every distinct
        ``TE`` in ascending order, in ms, and every distinct ``FlipAngle`` in
        ascending order, in degrees. A parameter the main sequence neither
        defines nor measures is taken over the whole chain; keys no file
        defines or measures are absent.
    fov_offset_m : tuple of float
        The field-of-view shift the scanner plays the chain at, in m, along
        the axes the design's blocks are rotated onto, as
        ``prescribe`` takes it.
    diffusion : tuple of ndarray or None
        ``(b, g)`` read from the table file the first file of the chain to
        name one names (:func:`pypulseqpp.io.get_diffusion_table`); None when
        no file names one or the table cannot be read.
    recon_parameters : dict[str, str]
        The definitions the chain's files list in ``ReconParameters``
        (:func:`pulserver.design.set_recon_parameters`), by name, their values as
        written; a later file's value replaces an earlier one's.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> from pulserver.proxy import SequenceTable
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
    >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
    >>> table = SequenceTable.read(path)
    >>> len(table), table.spaces[0].matrix
    (8, (32, 8, 1))
    >>> directory.cleanup()
    """

    counters: dict[str, np.ndarray]
    flags: np.ndarray
    center_sample: np.ndarray
    trajectory_dimensions: np.ndarray
    sample_time_us: np.ndarray
    encoding_space: np.ndarray
    num_samples: np.ndarray
    slice_offset_m: np.ndarray
    spaces: tuple[TableSpace, ...]
    sequence_parameters: dict[str, list[float]]
    _files: tuple[ReadoutTable, ...] = dataclasses.field(repr=False)
    _first_rows: np.ndarray = dataclasses.field(repr=False)
    fov_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    diffusion: tuple[np.ndarray, np.ndarray] | None = None
    recon_parameters: dict[str, str] = dataclasses.field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.num_samples.size)

    def readout_k(self, index: int) -> np.ndarray:
        """Return the k-space position of each sample of one readout, in 1/m.

        ``(3, num_samples)``, absolute, with block rotations applied.

        Parameters
        ----------
        index : int
            Readout, in play order.

        Returns
        -------
        numpy.ndarray

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import pypulseqpp as pp
        >>> from pypulseqpp import sequences
        >>> from pulserver.proxy import SequenceTable
        >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
        >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
        >>> directory = tempfile.TemporaryDirectory()
        >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
        >>> table = SequenceTable.read(path)
        >>> table.readout_k(0).shape
        (3, 64)
        >>> directory.cleanup()
        """
        last = self._last_k
        if last and last[0] == index:
            return last[1]
        file = int(np.searchsorted(self._first_rows, index, side="right")) - 1
        k = self._files[file].readout_k(index - int(self._first_rows[file]))
        last[:] = [index, k]
        return k

    @functools.cached_property
    def _last_k(self) -> list:
        """``[index, k]`` of the readout :meth:`readout_k` returned last, which enrichment asks for twice."""
        return []

    @functools.cached_property
    def _stamps(self) -> np.ndarray:
        """Per row, the header fields :func:`enrich_acquisition` writes, laid out as the MRD acquisition header holds them."""
        from ismrmrd.hdf5 import acquisition_header_dtype

        rows = np.zeros(
            len(self),
            dtype=[
                ("idx", acquisition_header_dtype["idx"]),
                ("flags", acquisition_header_dtype["flags"]),
                ("sample_time_us", acquisition_header_dtype["sample_time_us"]),
                ("encoding_space_ref", acquisition_header_dtype["encoding_space_ref"]),
            ],
        )
        for name, field in MRD_COUNTERS.items():
            values = self.counters.get(name)
            if values is None:
                continue
            if name.startswith("USER"):
                rows["idx"]["user"][:, int(name.removeprefix("USER"))] = values
            else:
                rows["idx"][field] = values
        rows["flags"] = self.flags
        rows["sample_time_us"] = self.sample_time_us
        rows["encoding_space_ref"] = self.encoding_space
        return rows

    @functools.cached_property
    def _grid_offsets(self) -> tuple[np.ndarray, ...]:
        """:meth:`grid_offset_m` of each encoding space, by its index."""
        first = {
            int(space): int(np.argmax(self.encoding_space == space))
            for space in np.unique(self.encoding_space)
        }
        return tuple(
            self._grid_offset_of(first[number]) if number in first else np.zeros(3)
            for number in range(len(self.spaces))
        )

    def grid_offset_m(self, index: int) -> np.ndarray:
        """Return where one readout's reconstruction grid puts its centre voxel, in m along the logical axes.

        An FFT places the field-of-view centre on voxel ``n // 2`` of an
        ``n``-voxel axis. The grid is centred instead, its voxel centres
        symmetric about the field-of-view centre, which puts voxel ``n // 2``
        half a voxel past it along each axis of even ``n``: ``FOV / (2 n)``,
        and 0 along an axis of odd ``n`` or one voxel. A navigator space that
        states no matrix size or field of view is on the grid of its file's
        imaging space, so its readouts carry the phase of the readouts they
        navigate; any other such space is at zero.

        Parameters
        ----------
        index : int
            Readout, in play order.

        Returns
        -------
        numpy.ndarray
            ``(3,)`` offset along the logical readout, phase and slice axes.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import pypulseqpp as pp
        >>> from pypulseqpp import sequences
        >>> from pulserver.proxy import SequenceTable
        >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
        >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
        >>> directory = tempfile.TemporaryDirectory()
        >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
        >>> table = SequenceTable.read(path)
        >>> table.grid_offset_m(0).shape
        (3,)
        >>> directory.cleanup()
        """
        return self._grid_offsets[int(self.encoding_space[index])]

    def _grid_offset_of(self, index: int) -> np.ndarray:
        number = int(self.encoding_space[index])
        space = self.spaces[number]
        if (space.matrix is None or space.fov_mm is None) and space.navigator:
            imaging = self.spaces[number - 1] if number else None
            if imaging is not None and imaging.subsequence == space.subsequence:
                space = imaging
        if space.matrix is None or space.fov_mm is None:
            return np.zeros(3)
        matrix = np.asarray(space.matrix, dtype=np.int64)
        fov_m = 1e-3 * np.asarray(space.fov_mm, dtype=np.float64)
        steps = matrix // 2 - 0.5 * (matrix - 1)
        return np.where(matrix > 1, steps * fov_m / np.maximum(matrix, 1), 0.0)

    def readout_phase_modulation(
        self, index: int, fov_offset_m: Any = None
    ) -> np.ndarray | None:
        """Return the phase one readout's samples are corrected by, in rad, or None.

        What the shift :attr:`fov_offset_m` the cache was converted at adds
        beyond the frequency and phase offsets the scanner plays: the
        curvature about the line through the middle of the sampling window,
        computed from this table's k-space. ``fov_offset_m``, in m along the
        logical axes, is the position the object is at when it differs from
        that shift: the difference is applied in full, as
        ``2 pi (fov_offset_m - self.fov_offset_m) . k``. A phase modulation
        the sequence file stores is not applied: Pulseq carries a shift
        computed at design time there, and the shift applied is the
        converted one. None when nothing is applied.

        Parameters
        ----------
        index : int
            Readout, in play order.
        fov_offset_m : array_like, default=None
            Position of the object along the logical readout, phase and slice
            axes, in m; the converted shift when None.

        Returns
        -------
        numpy.ndarray or None
            One phase per sample, in rad.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import pypulseqpp as pp
        >>> from pypulseqpp import sequences
        >>> from pulserver.proxy import SequenceTable
        >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
        >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
        >>> directory = tempfile.TemporaryDirectory()
        >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
        >>> table = SequenceTable.read(path)
        >>> table.readout_phase_modulation(0) is None
        True
        >>> table.readout_phase_modulation(0, (0.0, 0.0, 0.01)).shape
        (64,)
        >>> directory.cleanup()
        """
        converted = np.asarray(self.fov_offset_m, dtype=np.float64)
        moved = (
            np.zeros(3)
            if fov_offset_m is None
            else (np.asarray(fov_offset_m, dtype=np.float64) - converted)
        )
        if not converted.any() and not moved.any():
            return None
        return _shift_phase(self.readout_k(index), converted, moved)

    @classmethod
    def read(
        cls,
        path: Path | str,
        fov_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> SequenceTable:
        """Tabulate the ``NextSequence`` chain starting at a sequence file.

        Parameters
        ----------
        path : Path | str
            The first file of the chain.
        fov_offset_m : tuple of float, default=(0.0, 0.0, 0.0)
            Field-of-view shift the chain was converted at, in m, recorded as
            :attr:`fov_offset_m`.

        Returns
        -------
        SequenceTable

        Raises
        ------
        FileNotFoundError
            If a file of the chain does not exist.
        ValueError
            If the chain names a file it has already played.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import pypulseqpp as pp
        >>> from pypulseqpp import sequences
        >>> from pulserver.proxy import SequenceTable
        >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
        >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
        >>> directory = tempfile.TemporaryDirectory()
        >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
        >>> table = SequenceTable.read(path)
        >>> table.sequence_parameters["TE"]
        [8.0]
        >>> directory.cleanup()
        """
        parts: list[dict[str, Any]] = []
        files: list[ReadoutTable] = []
        spaces: list[TableSpace] = []
        # Per file: TR, TE, TI and flip angles, the main sequence last.
        stated: list[tuple[tuple[float, ...], ...]] = []
        diffusion = None
        recon: dict[str, str] = {}
        for subsequence, (_, seq) in enumerate(read_chain(path)):
            if diffusion is None:
                diffusion = _diffusion(seq)
            recon.update(_recon_parameters(seq))
            definitions = SequenceDefinitions.from_sequence(seq)
            readouts = ReadoutTable.from_sequence(seq)
            part, part_spaces = _map_readouts(
                readouts, definitions, subsequence, len(spaces)
            )
            files.append(readouts._for_k())
            parts.append(part)
            spaces.extend(part_spaces)
            stated.append(
                (
                    definitions.tr,
                    definitions.te,
                    definitions.ti,
                    definitions.flip_angle,
                )
            )

        def joined(name: str, dtype: Any) -> np.ndarray:
            return np.concatenate([part[name] for part in parts], dtype=dtype)

        flags = joined("flags", np.uint64)
        if flags.size:
            flags[-1] |= np.uint64(_F.LAST_IN_MEASUREMENT.value)
        encoding_space = joined("encoding_space", np.int32)
        moving = joined("trajectory_dimensions", np.int8)
        widest = np.zeros(len(spaces), dtype=np.int8)
        if spaces:
            np.maximum.at(widest, encoding_space, moving)
            widest[
                [not (space.trajectory or space.ramp_sampled) for space in spaces]
            ] = 0
            moving = np.where(moving > 0, widest[encoding_space], 0)

        # The main sequence's, where it states them, else the whole chain's.
        tr, te, ti, flip = (
            list(stated[-1][k]) or [v for file in stated for v in file[k]]
            if stated
            else []
            for k in range(4)
        )
        parameters: dict[str, list[float]] = {}
        if tr:
            parameters["TR"] = [1e3 * min(tr)]
        if te:
            parameters["TE"] = [1e3 * value for value in sorted(set(te))]
        if ti:
            parameters["TI"] = [1e3 * min(ti)]
        if flip:
            parameters["FlipAngle"] = sorted({round(value, 3) for value in flip})

        return cls(
            counters={
                name: np.concatenate(
                    [
                        part["counters"][name]
                        if name in part["counters"]
                        else np.zeros(part["flags"].size, dtype=np.int32)
                        for part in parts
                    ],
                    dtype=np.int32,
                )
                for name in MRD_COUNTERS
                if any(name in part["counters"] for part in parts)
            },
            flags=flags,
            center_sample=joined("center_sample", np.int32),
            trajectory_dimensions=moving,
            sample_time_us=joined("sample_time_us", np.float32),
            encoding_space=encoding_space,
            num_samples=joined("num_samples", np.int32),
            slice_offset_m=joined("slice_offset_m", np.float64),
            spaces=tuple(spaces),
            sequence_parameters=parameters,
            _files=tuple(files),
            _first_rows=np.cumsum([0] + [len(file) for file in files[:-1]]),
            fov_offset_m=tuple(float(value) for value in fov_offset_m),
            diffusion=diffusion,
            recon_parameters=recon,
        )


def _shift_phase(
    k: np.ndarray, converted_m: np.ndarray, moved_m: np.ndarray
) -> np.ndarray | None:
    """Return the receive phase a field-of-view shift needs applied to the samples, in rad.

    None when the phase is negligible.

    ``2 pi c . (k(t) - k(t_c) - k'(t_c) (t - t_c)) + 2 pi m . k(t)``: the
    curvature of the converted shift ``c`` about the line through the window
    centre ``t_c``, where the scanner's frequency and phase offsets take the
    rest, and the whole phase of a further displacement ``m`` no offset
    carries.
    """
    count = k.shape[1]
    phase = 2.0 * np.pi * (moved_m @ k)
    if count >= 3 and converted_m.any():
        centre = 0.5 * (count - 1)
        below = int(np.floor(centre))
        if count % 2:
            at = k[:, below]
            rate = 0.5 * (k[:, below + 1] - k[:, below - 1])
        else:
            at = 0.5 * (k[:, below] + k[:, below + 1])
            rate = k[:, below + 1] - k[:, below]
        line = at[:, None] + rate[:, None] * (np.arange(count) - centre)
        phase = phase + 2.0 * np.pi * (converted_m @ (k - line))
    return phase if np.abs(phase).max() > 1e-9 else None


def _diffusion(seq: Any) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        return get_diffusion_table(seq)
    except (OSError, ValueError) as error:
        _log.warning("the diffusion table is not stated in the header: %s", error)
        return None


#: User parameter :func:`enrich_header` marks a header with: its series is
#: enriched, so a replay plays it as it is rather than enriching it again (the
#: phase a shifted field of view puts on the samples would be applied twice).
ENRICHED = "pulserver_enriched"


def acceleration_per_solve(table: SequenceTable) -> float:
    """Return the in-plane line step times the partition step times the bands of the main sequence's imaging unit.

    The unit is the first slice group and repetition of the set that has the
    most readouts in the last imaging space of the chain; its line and
    partition steps are the most common spacings of its ``LIN`` and ``PAR``
    counters over every shot (``SEG``) it holds, as its shots are solved
    jointly. A slab that reads each line on only some of the partitions it
    reads at all, as a CAIPI pattern does (every partition read, each line on
    every second one at R 4 x 2), is further accelerated by the lines and
    partitions it reads over the line-partition pairs it reads. A unit that
    varies along no counter has an acceleration of 1.

    Parameters
    ----------
    table : SequenceTable
        The chain's readouts.

    Returns
    -------
    float
        The acceleration per joint solve; 1 where the chain has no imaging
        space.
    """
    imaging = [i for i, space in enumerate(table.spaces) if not space.navigator]
    if not imaging:
        return 1.0
    members = table.encoding_space == imaging[-1]
    counters = {name: values[members] for name, values in table.counters.items()}
    count = int(members.sum())
    if count == 0:
        return 1.0

    def counter(name: str) -> np.ndarray:
        return counters.get(name, np.zeros(count, dtype=np.int32))

    sets = counter("SET")
    chosen = np.argmax(np.bincount(sets - sets.min())) + sets.min()
    unit = sets == chosen
    for name in ("SLC", "REP"):
        values = counter(name)
        unit &= values == values[unit][0]

    def step(name: str) -> int:
        distinct = np.unique(counter(name)[unit])
        if distinct.size < 2:
            return 1
        return int(np.bincount(np.diff(distinct)).argmax())

    bands = table.spaces[imaging[-1]].bands
    if bands > 1:
        return float(step("LIN") * bands)
    lines, partitions = counter("LIN")[unit], counter("PAR")[unit]
    read = np.unique(np.stack([lines, partitions]), axis=1).shape[1]
    grid = np.unique(lines).size * np.unique(partitions).size
    return float(step("LIN") * step("PAR") * grid / read)


def is_enriched(header: Any) -> bool:
    """Whether :func:`enrich_header` has written this header."""
    return user_parameter(header, ENRICHED) is not None


def _recon_parameters(seq: Any) -> dict[str, str]:
    """Return the definitions a sequence lists in ``ReconParameters``, as strings."""

    def text(value: Any) -> str:
        if isinstance(value, (list, tuple, np.ndarray)):
            return " ".join(
                f"{item:g}" if isinstance(item, float) else str(item) for item in value
            )
        return f"{value:g}" if isinstance(value, float) else str(value)

    names = str(seq.get_definition(RECON_PARAMETERS) or "").split()
    return {
        name: text(seq.get_definition(name))
        for name in names
        if seq.get_definition(name) not in (None, "")
    }


def _set_user_string(header: Any, name: str, value: str) -> None:
    if header.userParameters is None:
        header.userParameters = xsd.userParametersType()
    strings = header.userParameters.userParameterString
    strings[:] = [entry for entry in strings if entry.name != name]
    strings.append(xsd.userParameterStringType(name=name, value=value))


def enrich_header(header: Any, table: SequenceTable) -> None:
    """Write the table's encoding spaces and sequence parameters into an MRD header, in place.

    For every space, sets ``reconSpace`` from the sequence's matrix and field
    of view when defined, and ``encodedSpace`` from them with the readout of a
    Cartesian space widened to the samples of its full echo
    (``TableSpace.readout_samples``) and its partitions to those its
    readouts encode where they exceed the matrix (``TableSpace.partitions``),
    the field of view along each growing in proportion, so that the ratio of
    the encoded to the reconstructed field of view is the oversampling. ``encodingLimits`` are the extremes of
    the counters of its readouts, with the centre the sequence defines for
    ``kspace_encoding_step_1`` and ``_2`` and the middle of the range for the
    others, and ``trajectory`` is ``OTHER`` or ``CARTESIAN``. Other fields of
    an existing encoding are kept; missing encodings are appended. Sequence
    parameters the table holds replace the header's, and its diffusion table
    becomes the ``diffusion_table`` user parameter string, one ``x y z b`` row
    per volume (:func:`pulserver.mrd.diffusion_table`). Each recon parameter
    of the table becomes a user parameter string of its name, and
    ``acceleration_per_solve`` the ``ACCELERATION_PER_SOLVE`` one.

    Parameters
    ----------
    header : ismrmrd.xsd.ismrmrdHeader
        Parsed MRD header; modified in place.
    table : SequenceTable
        Readouts of the chain the series was played from.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> from pulserver.proxy import SequenceTable
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
    >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
    >>> table = SequenceTable.read(path)
    >>> import ismrmrd.xsd
    >>> space = (
    ...     "<matrixSize><x>1</x><y>1</y><z>1</z></matrixSize>"
    ...     "<fieldOfView_mm><x>1</x><y>1</y><z>1</z></fieldOfView_mm>"
    ... )
    >>> document = (
    ...     '<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">'
    ...     "<experimentalConditions><H1resonanceFrequency_Hz>123200000"
    ...     "</H1resonanceFrequency_Hz></experimentalConditions>"
    ...     f"<encoding><encodedSpace>{space}</encodedSpace>"
    ...     f"<reconSpace>{space}</reconSpace><encodingLimits/>"
    ...     "<trajectory>cartesian</trajectory></encoding></ismrmrdHeader>"
    ... )
    >>> header = ismrmrd.xsd.CreateFromDocument(document)
    >>> from pulserver.proxy import enrich_header
    >>> enrich_header(header, table)
    >>> header.encoding[0].encodedSpace.matrixSize.y
    8
    >>> directory.cleanup()
    """
    _set_user_string(header, ENRICHED, "1")
    _set_user_string(
        header, ACCELERATION_PER_SOLVE, f"{acceleration_per_solve(table):g}"
    )
    for name, value in table.recon_parameters.items():
        _set_user_string(header, name, value)
    parameters = header.sequenceParameters
    if table.sequence_parameters and parameters is None:
        parameters = xsd.sequenceParametersType()
        header.sequenceParameters = parameters
    for key, field in (
        ("TR", "TR"),
        ("TE", "TE"),
        ("TI", "TI"),
        ("FlipAngle", "flipAngle_deg"),
    ):
        if key in table.sequence_parameters:
            setattr(parameters, field, list(table.sequence_parameters[key]))
    if table.diffusion is not None:
        b, g = table.diffusion
        _set_user_string(
            header,
            DIFFUSION_TABLE,
            "\n".join(
                f"{x:.6g} {y:.6g} {z:.6g} {value:.6g}"
                for (x, y, z), value in zip(g, b, strict=True)
            ),
        )

    encodings = list(header.encoding or ())
    for index, space in enumerate(table.spaces):
        members = table.encoding_space == index
        whole = bool(members.all())
        counters = {
            name: values if whole else values[members]
            for name, values in table.counters.items()
        }
        written = [
            name
            for name in MRD_COUNTERS
            if name in _STANDARD_LIMITS or (name in counters and counters[name].any())
        ]
        centres = {"LIN": space.centre_line, "PAR": space.centre_partition}
        absent = np.zeros(1, dtype=np.int32)
        limits = xsd.encodingLimitsType(
            **{
                _LIMIT_FIELDS[name]: _limit(
                    counters.get(name, absent), centres.get(name)
                )
                for name in written
            }
        )
        trajectory = (
            xsd.trajectoryType.OTHER
            if space.trajectory
            else xsd.trajectoryType.CARTESIAN
        )
        if index < len(encodings):
            encoding = encodings[index]
            if space.matrix is not None or space.fov_mm is not None:
                encoding.encodedSpace = _encoding_space(
                    space, encoding.encodedSpace, widened=True
                )
                encoding.reconSpace = _encoding_space(space, encoding.reconSpace)
            encoding.encodingLimits = limits
            encoding.trajectory = trajectory
        else:
            encodings.append(
                xsd.encodingType(
                    encodedSpace=_encoding_space(space, None, widened=True),
                    reconSpace=_encoding_space(space, None),
                    encodingLimits=limits,
                    trajectory=trajectory,
                )
            )
    header.encoding = encodings


def header_fov_offset_m(header: Any) -> tuple[float, float, float] | None:
    """Return the field-of-view offset an MRD header states, in m, or None.

    Read from the ``fov_offset_mm`` user parameter string, three millimetres
    along the logical readout, phase and slice axes. It is the position the
    object is at: where it differs from the offset the design was converted
    at, as after a motion update, the difference is applied to the samples in
    full (:meth:`SequenceTable.readout_phase_modulation`). None when the header
    states none, for which the converted offset is taken.
    """
    stated = user_parameter(header, "fov_offset_mm")
    if stated in (None, ""):
        return None
    x, y, z = (1e-3 * float(value) for value in str(stated).split())
    return x, y, z


def enrich_acquisition(
    acquisition: Any, table: SequenceTable, index: int, fov_offset_m: Any = None
) -> None:
    """Stamp row ``index`` of the table on one acquisition, in place.

    Sets the encoding counters, flags, ``sample_time_us`` and
    ``encoding_space_ref``, and ``center_sample`` unless k does not move
    across the readout, in which case the received value stays. A readout
    whose k moves gets it as ``traj``, trailing constant axes dropped, unless
    it is a Cartesian readout sampled on its flat top alone. The received
    ``position``, the field-of-view centre, is moved along ``slice_dir`` to
    the centre of the readout's slice (:attr:`SequenceTable.slice_offset_m`),
    and along each axis to the centre of the voxel an FFT reconstructs there,
    :meth:`SequenceTable.grid_offset_m`, so that the reconstruction grid is
    centred on the field of view.

    The samples are left as received, except where
    :meth:`SequenceTable.readout_phase_modulation` gives a phase, with the
    object at ``fov_offset_m`` when given, moved by the grid offset. That is
    the part of a shifted field of view a receiver cannot apply itself: under a
    gradient that holds one value, a shift is a phase and a frequency offset,
    but under one that does not, the phase curves over the readout and is
    applied here; and the half voxel that centres the grid.

    A readout shorter than the scanner's frame arrives padded to the frame,
    the longest readout of the scan, its own samples first: it is cut to the
    row's count.

    Parameters
    ----------
    acquisition : ismrmrd.Acquisition
        A received readout; modified in place.
    table : SequenceTable
        Readouts of the chain the series was played from.
    index : int
        Row of ``table`` the acquisition is, in play order.
    fov_offset_m : array_like, default=None
        Position of the object along the logical readout, phase and slice
        axes, in m, as for :meth:`SequenceTable.readout_phase_modulation`.

    Raises
    ------
    ValueError
        If the acquisition has fewer samples than the row.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> from pulserver.proxy import SequenceTable
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
    >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
    >>> table = SequenceTable.read(path)
    >>> import ismrmrd
    >>> import numpy as np
    >>> from pulserver.proxy import enrich_acquisition
    >>> acquisition = ismrmrd.Acquisition.from_array(
    ...     np.ones((2, int(table.num_samples[0])), np.complex64)
    ... )
    >>> enrich_acquisition(acquisition, table, 0)
    >>> acquisition.sample_time_us, acquisition.center_sample
    (10.0, 32)
    >>> directory.cleanup()
    """
    count = int(table.num_samples[index])
    if int(acquisition.number_of_samples) > count:
        data = np.array(acquisition.data)[:, :count]
        acquisition.resize(
            count,
            int(acquisition.active_channels),
            int(acquisition.trajectory_dimensions),
        )
        acquisition.data[:] = data
    if int(acquisition.number_of_samples) != count:
        raise ValueError(
            f"acquisition {index} has {acquisition.number_of_samples} samples; "
            f"the sequence plays {count}"
        )

    _stamp(acquisition, table, index)
    if table.center_sample[index] >= 0:
        acquisition.center_sample = int(table.center_sample[index])
    offset_mm = 1e3 * float(table.slice_offset_m[index])
    grid_m = table.grid_offset_m(index)
    if offset_mm or grid_m.any():
        record = _header_record(acquisition)
        if record is not None:
            position = record["position"][0].astype(np.float64)
            directions = np.stack(
                [record[name][0] for name in ("read_dir", "phase_dir", "slice_dir")]
            ).astype(np.float64)
        else:
            position = np.array(acquisition.position, dtype=np.float64)
            directions = np.array(
                [acquisition.read_dir, acquisition.phase_dir, acquisition.slice_dir],
                dtype=np.float64,
            )
        if offset_mm:
            position = position + offset_mm * directions[2]
        if grid_m.any():
            position = position + 1e3 * grid_m @ directions
            stated = table.fov_offset_m if fov_offset_m is None else fov_offset_m
            fov_offset_m = np.asarray(stated, dtype=np.float64) + grid_m
        if record is not None:
            record["position"] = position
        else:
            acquisition.position[:] = position.tolist()
    modulation = table.readout_phase_modulation(index, fov_offset_m)
    if modulation is not None:
        if modulation.size != count:
            raise ValueError(
                f"acquisition {index} carries {modulation.size} phase modulation "
                f"values for {count} samples"
            )
        data = acquisition.data
        data *= np.exp(1j * modulation).astype(data.dtype, copy=False)

    dimensions = int(table.trajectory_dimensions[index])
    if dimensions:
        _set_trajectory(acquisition, table.readout_k(index)[:dimensions].T)


# %% private module subroutines


def _set_trajectory(acquisition: Any, traj: np.ndarray) -> None:
    """Give an acquisition the ``(samples, dimensions)`` trajectory ``traj``, its samples kept."""
    record = _header_record(acquisition)
    if record is not None and hasattr(acquisition, "_Acquisition__traj"):
        # ismrmrd's resize copies the samples through np.resize to change
        # the trajectory's shape alone.
        acquisition._Acquisition__traj = np.ascontiguousarray(traj, dtype=np.float32)
        record["trajectory_dimensions"] = traj.shape[1]
        return
    data = np.array(acquisition.data)
    acquisition.resize(
        int(acquisition.number_of_samples),
        int(acquisition.active_channels),
        traj.shape[1],
    )
    acquisition.traj[:] = traj
    acquisition.data[:] = data


def _header_record(acquisition: Any) -> np.ndarray | None:
    """Return a writable one-record view of an ``ismrmrd.Acquisition``'s header; ``None`` for any other object."""
    head = getattr(acquisition, "_head", None)
    if head is None:
        return None
    from ismrmrd.hdf5 import acquisition_header_dtype

    return np.frombuffer(head, dtype=acquisition_header_dtype)


def _stamp(acquisition: Any, table: SequenceTable, index: int) -> None:
    """Write the counters, flags, dwell and encoding space of row ``index`` on an acquisition."""
    stamp = table._stamps[index]
    record = _header_record(acquisition)
    if record is not None:
        for name in stamp.dtype.names:
            record[name] = stamp[name]
        return
    counters = acquisition.idx
    for name, field in MRD_COUNTERS.items():
        if name.startswith("USER"):
            counters.user[int(name.removeprefix("USER"))] = int(
                stamp["idx"]["user"][int(name.removeprefix("USER"))]
            )
        else:
            setattr(counters, field, int(stamp["idx"][field]))
    acquisition.flags = int(stamp["flags"])
    acquisition.sample_time_us = float(stamp["sample_time_us"])
    acquisition.encoding_space_ref = int(stamp["encoding_space_ref"])


def _map_readouts(
    readouts: ReadoutTable,
    definitions: SequenceDefinitions,
    subsequence: int,
    first_space: int,
) -> tuple[dict[str, Any], list[TableSpace]]:
    """Rows and encoding spaces of one subsequence, spaces numbered from ``first_space``.

    A subsequence whose every readout is a noise measurement has no space.
    """
    count = len(readouts)
    labels = readouts.labels
    counters = {name: labels[name] for name in MRD_COUNTERS if name in labels}

    flags = np.zeros(count, dtype=np.uint64)
    for name, bit in _SEQUENCE_FLAGS.items():
        if name in labels:
            np.bitwise_or(flags, np.uint64(bit), out=flags, where=labels[name] != 0)
    navigator = (flags & np.uint64(_F.IS_NAVIGATION_DATA.value)) != 0
    reverse = (flags & np.uint64(_F.IS_REVERSE.value)) != 0
    local_space = navigator.astype(np.int32)
    _mark_boundaries(flags, counters, local_space, set(labels))
    noise = (flags & np.uint64(_F.IS_NOISE_MEASUREMENT.value)) != 0
    if count and noise.all():
        # A noise prescan encodes nothing: its readouts refer to space 0, as
        # ISMRMRD noise acquisitions do, and it adds no encoding space.
        part = {
            "counters": counters,
            "flags": flags,
            "center_sample": readouts.center_sample,
            "trajectory_dimensions": np.zeros(count, dtype=np.int8),
            "sample_time_us": 1e6 * readouts.dwell,
            "encoding_space": np.zeros(count, dtype=np.int32),
            "num_samples": readouts.num_samples,
            "slice_offset_m": np.zeros(count),
        }
        return part, []

    stack = _is_slice_stack(labels, definitions)
    bands = _multiband_stack(labels, definitions)
    spaces = []
    navigates = bool(navigator.any())
    for local, is_navigator in ((0, False), (1, True)):
        if is_navigator and not navigates:
            break
        matrix = definitions.navigator_matrix if is_navigator else definitions.matrix
        fov = definitions.navigator_fov if is_navigator else definitions.fov
        if stack:
            matrix, fov = _one_slice(matrix, fov, definitions.slice_thickness)
        elif bands is not None and not is_navigator:
            matrix, fov = _one_band_group(matrix, fov, definitions, bands)
        members = local_space == local if navigates else slice(None)
        trajectory = bool((readouts.trajectory_dimensions[members] > 1).any())
        spaces.append(
            TableSpace(
                subsequence=subsequence,
                navigator=is_navigator,
                matrix=matrix,
                fov_mm=None if fov is None else tuple(round(1e3 * v, 9) for v in fov),
                trajectory=trajectory,
                centre_line=None if is_navigator else definitions.centre_line,
                centre_partition=None if is_navigator else definitions.centre_partition,
                readout_samples=None
                if trajectory
                else _full_echo(
                    readouts.num_samples[members],
                    readouts.center_sample[members],
                    reverse[members],
                ),
                partitions=None
                if is_navigator
                else _encoded_partitions(
                    labels.get("PAR"), members, definitions.centre_partition
                ),
                ramp_sampled=not trajectory
                and (bool(members.any()) if navigates else count > 0)
                and _ramp_sampled(
                    readouts, int(np.argmax(members)) if navigates else 0
                ),
                bands=definitions.multiband
                if bands is not None and not is_navigator
                else 1,
            )
        )

    part = {
        "counters": counters,
        "flags": flags,
        "center_sample": readouts.center_sample,
        "trajectory_dimensions": readouts.trajectory_dimensions,
        "sample_time_us": 1e6 * readouts.dwell,
        "encoding_space": first_space + local_space,
        "num_samples": readouts.num_samples,
        "slice_offset_m": _slice_offsets(labels, definitions, count)
        if stack
        else _band_group_offsets(labels, definitions, bands, count)
        if bands is not None
        else np.zeros(count),
    }
    return part, spaces


def _encoded_partitions(
    partitions: np.ndarray | None, members: Any, centre: int | None
) -> int | None:
    """Return ``TableSpace.partitions`` of the readouts ``members``."""
    if partitions is None or centre is None:
        return None
    written = np.asarray(partitions)[members]
    if not written.size:
        return None
    return 2 * max(centre, int(written.max()) + 1 - centre)


def _is_slice_stack(
    labels: dict[str, np.ndarray], definitions: SequenceDefinitions
) -> bool:
    """Whether a subsequence excites its slices one by one.

    True when it writes no ``PAR`` and either defines ``SlicePositions`` or
    writes more than one ``SLC``; its ``Matrix`` and ``FOV`` along z then state
    the stack.
    """
    if "PAR" in labels:
        return False
    slices = labels.get("SLC")
    varies = slices is not None and np.unique(slices).size > 1
    return bool(definitions.slice_positions) or varies


def _multiband_stack(
    labels: dict[str, np.ndarray], definitions: SequenceDefinitions
) -> int | None:
    """Return the slice groups of a subsequence that excites its slices several at a time; ``None`` otherwise.

    A multiband stack defines ``MultibandFactor`` ``m`` above 1 and
    ``SlicePositions``, whose count ``m`` divides, and writes ``PAR`` for the
    band: ``SLC`` ``g`` excites the slices ``g + b G`` of the ``G`` groups,
    ``b`` from 0 to ``m - 1``, ``G`` slice positions apart.
    """
    m, positions = definitions.multiband, definitions.slice_positions
    if m < 2 or "PAR" not in labels or not positions or len(positions) % m:
        return None
    return len(positions) // m


def _one_band_group(
    matrix: tuple[int, int, int] | None,
    fov: tuple[float, float, float] | None,
    definitions: SequenceDefinitions,
    groups: int,
) -> tuple[tuple[int, int, int] | None, tuple[float, float, float] | None]:
    """Return the matrix and field of view of one slice group of a multiband stack, in m.

    The bands of a group are its partitions: ``MultibandFactor`` of them
    along z, each the gap between the bands of a group deep, so the partition
    grid, centred on the group, places each band on a voxel.
    """
    m = definitions.multiband
    positions = np.asarray(definitions.slice_positions, dtype=np.float64)
    gap = abs(float(positions[groups] - positions[0]))
    if matrix is not None:
        matrix = (matrix[0], matrix[1], m)
    if fov is not None:
        fov = (fov[0], fov[1], m * gap)
    return matrix, fov


def _band_group_offsets(
    labels: dict[str, np.ndarray],
    definitions: SequenceDefinitions,
    groups: int,
    count: int,
) -> np.ndarray:
    """Return the centre of the slice group each readout's ``SLC`` indexes, in m: the mean of its bands' positions."""
    positions = np.asarray(definitions.slice_positions, dtype=np.float64)
    centres = positions.reshape(definitions.multiband, groups).mean(axis=0)
    slices = labels.get("SLC")
    if slices is None:
        return np.full(count, centres[0])
    return centres[np.asarray(slices, dtype=np.int64)]


def _one_slice(
    matrix: tuple[int, int, int] | None,
    fov: tuple[float, float, float] | None,
    thickness: float | None,
) -> tuple[tuple[int, int, int] | None, tuple[float, float, float] | None]:
    """Return the matrix and field of view of one slice of a stack, in m.

    One sample along z, over ``thickness`` when the sequence defines it, else
    the stack's field of view shared among its ``Matrix`` z slices.
    """
    slices = 1 if matrix is None else max(int(matrix[2]), 1)
    if matrix is not None:
        matrix = (matrix[0], matrix[1], 1)
    if fov is not None:
        fov = (fov[0], fov[1], fov[2] / slices if thickness is None else thickness)
    return matrix, fov


def _slice_offsets(
    labels: dict[str, np.ndarray], definitions: SequenceDefinitions, count: int
) -> np.ndarray:
    """Return the ``SlicePositions`` entry each readout's ``SLC`` indexes, in m.

    Zeros where the sequence defines no ``SlicePositions``.

    Raises
    ------
    ValueError
        If a readout's ``SLC`` indexes no entry.
    """
    positions = np.asarray(definitions.slice_positions, dtype=np.float64)
    if not positions.size:
        return np.zeros(count)
    slices = labels.get("SLC", np.zeros(count, dtype=np.int32))
    outside = (slices < 0) | (slices >= positions.size)
    if outside.any():
        raise ValueError(
            f"a readout has SLC={int(slices[outside][0])}, and the sequence "
            f"defines {positions.size} SlicePositions"
        )
    return positions[slices]


def _ramp_sampled(readouts: ReadoutTable, index: int) -> bool:
    """Whether a readout's k-space samples are unevenly spaced, as sampling on the gradient ramps leaves them.

    Decided from the readout's k-space trajectory, the integral of the played
    gradients at the sample times: along the axis it travels furthest, the
    spacing of consecutive samples differs from their mean by more than
    ``_UNEVEN_SPACING`` of it. A readout whose k does not move is not ramp
    sampled.
    """
    k = readouts.readout_k(index)
    if k.shape[1] < 3:
        return False
    axis = int(np.argmax(np.ptp(k, axis=1)))
    steps = np.diff(k[axis])
    mean = float(np.mean(steps))
    if mean == 0.0:
        return False
    return bool(np.max(np.abs(steps - mean)) > _UNEVEN_SPACING * abs(mean))


#: Relative departure of a sample spacing from the mean spacing above which a
#: readout counts as ramp sampled; a plateau's spacing departs from it only by
#: rounding.
_UNEVEN_SPACING = 1e-3


def _full_echo(
    samples: np.ndarray, centre: np.ndarray, reverse: np.ndarray
) -> int | None:
    """Return the samples of the largest full echo the readouts are parts of.

    ``None`` for no readouts.

    A readout is a full echo when its ``center_sample`` is ``samples // 2``,
    which is also taken of one whose k does not move (``centre`` -1);
    otherwise the full echo is symmetric about the echo, with the longer side
    of the readout. A reversed readout is counted from its end.
    """
    if not samples.size:
        return None
    echo = np.where(reverse, samples - 1 - centre, centre)
    echo = np.where(centre < 0, samples // 2, echo)
    full = np.where(echo == samples // 2, samples, 2 * np.maximum(echo, samples - echo))
    return int(full.max())


def _mark_boundaries(
    flags: np.ndarray,
    counters: dict[str, np.ndarray],
    space: np.ndarray,
    written: set[str],
) -> None:
    """Set the first and last flags of every written counter, in place.

    A boundary is keyed by the encoding space and the other written
    image-selecting counters.
    """
    sets = []
    for name, first, last, _ in _BOUNDARY_COUNTERS:
        if name not in written:
            continue
        enclosing = [
            other
            for other, _, _, selects_image in _BOUNDARY_COUNTERS
            if selects_image and other != name and other in written
        ]
        columns = [space, *(counters[other] for other in enclosing), counters[name]]
        sets.append((columns, first.value, last.value))
    require("mark_boundaries")(sets, flags)


def _limit(values: np.ndarray, centre: int | None = None) -> Any:
    """Return the ``limitType`` of a counter's values.

    Centred on ``centre``, or on the middle of the range where it is ``None``.
    """
    minimum = int(values.min()) if values.size else 0
    maximum = int(values.max()) if values.size else 0
    return xsd.limitType(
        minimum=minimum,
        maximum=maximum,
        center=minimum + (maximum - minimum + 1) // 2 if centre is None else centre,
    )


def _encoding_space(space: TableSpace, current: Any, *, widened: bool = False) -> Any:
    """Return an ``encodingSpaceType`` from the space's definitions.

    Each field the space leaves undefined is taken from ``current``.

    With ``widened``, a defined matrix has as many samples along the readout as
    the space's full echo, and as many partitions as its readouts encode where
    those are more than it states (``TableSpace.partitions``); a defined
    field of view grows along each axis in the same proportion.
    """
    grown = 1.0
    deeper = 1.0
    if space.matrix is not None:
        samples = space.matrix[0]
        depth = space.matrix[2]
        if widened and space.readout_samples and samples > 0:
            grown = space.readout_samples / samples
            samples = space.readout_samples
        if widened and space.partitions and depth > 1 and space.partitions > depth:
            deeper = space.partitions / depth
            depth = space.partitions
        matrix = xsd.matrixSizeType(x=samples, y=space.matrix[1], z=depth)
    elif current is not None:
        matrix = current.matrixSize
    else:
        matrix = xsd.matrixSizeType()
    if space.fov_mm is not None:
        fov = xsd.fieldOfViewMm(
            x=round(space.fov_mm[0] * grown, 9),
            y=space.fov_mm[1],
            z=round(space.fov_mm[2] * deeper, 9),
        )
    elif current is not None:
        fov = current.fieldOfView_mm
    else:
        fov = xsd.fieldOfViewMm(x=0.0, y=0.0, z=0.0)
    return xsd.encodingSpaceType(matrixSize=matrix, fieldOfView_mm=fov)
