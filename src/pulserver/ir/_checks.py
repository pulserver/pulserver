"""Pre-conversion checks of a sequence chain, its SAR ratios and its sound pressure levels."""

from __future__ import annotations

import contextlib
import copy
import io
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pypulseqpp as pp
from pypulseqpp import safety

from ..mrd._sequence import read_chain
from ._source import off_raster_problems

#: Timing problems listed per file; the report counts the rest.
_LISTED = 5
_RASTERS = (
    "rf_raster_time",
    "grad_raster_time",
    "adc_raster_time",
    "block_duration_raster",
)

#: The reference pulse every pulse of a repetition is replaced by: hard,
#: 180 degrees, 1 ms, in the default channel shim.
REFERENCE_FLIP = np.pi
REFERENCE_DURATION = 1e-3

#: Window (s) the gradient spectrum is read over against the forbidden bands:
#: the memory a gradient coil's resonance is driven over, so a train shorter
#: than it drives a band less. The bands' default threshold is set for it.
RESONANCE_WINDOW = 0.02

#: Threshold (mT/m) of a forbidden band whose table states no amplitude.
RESONANCE_FLOOR = 8.0


@dataclass(frozen=True)
class CheckLimits:
    """Limits and models checked on a chain beyond those of ``pypulseqpp.Opts``.

    Nerve stimulation, mechanical resonance and acoustic limits, and the VOPs
    and SAR limits of ``sar_ratios``. The ``sar_ratios`` are reported, never
    refused on their value; VOPs written for another transmit configuration are
    refused, and a scale common to every channel of ``drive_per_hz`` cancels in
    them.

    Attributes
    ----------
    pns
        Nerve model of ``pypulseqpp.safety.check_pns``: a ``ChronaxieModel``
        or a SAFE description. ``None`` leaves out the PNS check.
    pns_limit
        Largest PNS response allowed, as a fraction of the model's threshold.
    bands
        Forbidden gradient bands of ``check_mech_resonance``, on the physical
        axes. Without any, the resonance check is left out.
    vops
        VOPs and global SAR matrices of the body models, or the ``.mat`` or
        ``.npz`` file holding them, read by ``sar_ratios``.
    drive_per_hz
        Channel drive per Hz of RF amplitude, in the VOPs' drive unit: one
        value, or one per channel.
    default_shim
        Complex channel weights of a pulse played without an RF shim, and of
        the reference pulse; equal weights whose squares sum to 1 when None.
    vop_coil
        The transmit configuration the scanner reports. When given, the VOP
        file's ``metadata["transmit"]`` must name the same one.
    vop_head_limit, vop_local_limit
        The scanner's head and local SAR limits, W/kg, in its current
        operating mode; ``sar_ratios`` needs both.
    adc_gap
        Least time in s from the end of one ADC to the start of the next.
        0 leaves the check out.
    wave_memory
        Longest arbitrary gradient in s one axis's waveform memory holds:
        its samples at the playout's raster. 0 leaves the check out.
    acoustic
        Acoustic transfer function on the physical axes, or the HDF5 file
        ``pypulseqpp.safety.read_acoustic_response`` reads. ``None``: no check.
    acoustic_interval
        Sampling interval in s the bins of an ``acoustic`` file refer to.
    spl_peak_limit
        Largest peak sound pressure level allowed, in dB re 20 µPa; that of
        IEC 60601-2-33 by default.
    spl_average_limit
        Largest A-weighted average sound pressure level allowed, in dB(A);
        that of IEC 60601-2-33 by default.
    follows_poses
        Whether the scan follows the poses its reconstruction publishes; the
        gradient and slew checks then also sum the axes.
    sequencer_timing
        How the playout's sequencer plays segment instances
        (:func:`pulserver.ir.convert`); ``None`` where the scanner states none.

    Raises
    ------
    ValueError
        If the PNS limit or a SAR limit is not positive, or an acoustic
        file comes without its interval.

    Notes
    -----
    - The receiver's start packet of a readout must not fall inside, or just after,
      the previous ADC window (``adc_gap``).
    - Under ``follows_poses`` a chain that sets ``EnablePmc`` is turned during the
      scan by rotations the check never sees, so its gradient amplitude and slew
      rate summed over the three axes are held to the per-axis limits: any rotation
      can put the whole vector on one axis.

    Examples
    --------
    >>> from pulserver import ir
    >>> limits = ir.CheckLimits(pns_limit=0.8, adc_gap=10e-6, wave_memory=2e-3)
    >>> limits.follows_poses
    False
    """

    pns: Any = None
    pns_limit: float = 1.0
    bands: tuple[safety.ForbiddenBand, ...] = ()
    vops: safety.VopModel | Path | str | None = None
    drive_per_hz: float | tuple[float, ...] = 1.0
    default_shim: tuple[complex, ...] | None = None
    vop_coil: str | None = None
    vop_head_limit: float | None = None
    vop_local_limit: float | None = None
    adc_gap: float = 0.0
    wave_memory: float = 0.0
    acoustic: safety.AcousticResponse | Path | str | None = None
    acoustic_interval: float = 0.0
    spl_peak_limit: float = 140.0
    spl_average_limit: float = 99.0
    follows_poses: bool = False
    sequencer_timing: Any = None

    def __post_init__(self) -> None:
        if self.pns_limit <= 0.0:
            raise ValueError("the PNS limit must be positive")
        for limit in (self.vop_head_limit, self.vop_local_limit):
            if limit is not None and not limit > 0.0:
                raise ValueError(f"a SAR limit must be positive, not {limit}")
        if isinstance(self.acoustic, (Path, str)) and not self.acoustic_interval > 0.0:
            raise ValueError("an acoustic file needs a positive acoustic_interval")

    def acoustic_response(self) -> safety.AcousticResponse | None:
        """Return the acoustic transfer function, read from its file where given as one.

        Returns
        -------
        pypulseqpp.safety.AcousticResponse or None
            ``None`` when ``acoustic`` is ``None``.

        Examples
        --------
        >>> from pulserver import ir
        >>> ir.CheckLimits().acoustic_response() is None
        True
        """
        if self.acoustic is None or isinstance(self.acoustic, safety.AcousticResponse):
            return self.acoustic
        return safety.read_acoustic_response(self.acoustic, self.acoustic_interval)


@dataclass(frozen=True)
class SplLevels:
    """A subsequence's sound pressure levels, its loudest repetition played without end.

    ``peak_db`` is the peak level in dB and ``average_dba`` the A-weighted
    average in dB(A), both re 20 µPa, through the gradient coil's acoustic
    transfer function on the physical axes of the prescription; ``-inf``
    without gradients. ``repetition`` is the 1-based first and last block of
    the repetition. See ``pypulseqpp.safety.check_spl``.
    """

    peak_db: float
    average_dba: float
    repetition: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class SarRatio:
    """A subsequence's RF energy per pulse, against the reference pulse at the head SAR limit.

    Each is the largest over the subsequence's repetitions, per pulse the
    repetition plays, at the drive scale where the reference pulse meets the
    head SAR limit. ``local_sar`` is the repetition's peak local energy,
    through the VOPs and times the VOP file's safety factor, over the
    reference pulse's head energy in the body model where it is smallest,
    times the head limit over the local limit. ``global_sar`` is the
    repetition's head energy over the reference pulse's, body model by body
    model. Given the time the scanner gives the reference pulse, times the
    larger of the two, each pulse of the subsequence stays within both
    limits. Both are 0 without RF.
    """

    local_sar: float
    global_sar: float


#: The ADC column of ``Sequence.libraries().blocks``.
_ADC_COLUMN = 4


def check_limits(
    seq_path: Path | str,
    system: pp.Opts,
    *,
    rotation: np.ndarray | None = None,
    limits: CheckLimits | None = None,
    designed: list[tuple[Path, pp.Sequence]] | None = None,
    spl_levels: Sequence[SplLevels] | None = None,
    readings: dict[str, float] | None = None,
) -> list[str]:
    """Return the problems of a chain under a scanner's limits, in the physical frame.

    Each file of the ``NextSequence`` chain is rotated by ``rotation``,
    composed after each block's own rotation with blocks labelled ``NOROT``
    exempt, as the scanner plays it, and checked against the limits of
    ``system`` and ``limits``. VOPs are not checked here: see ``sar_ratios``.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the chain.
    system : pypulseqpp.Opts
        The scanner's gradient limits, dead times and ringdown time.
    rotation : np.ndarray, default=None
        ``(3, 3)`` prescription rotation from logical to physical axes, a
        reflection included; the identity by default.
    limits : CheckLimits, default=None
        The nerve and resonance limits; none by default.
    designed : list[tuple[Path, pypulseqpp.Sequence]], default=None
        ``(path, sequence)`` pairs as ``mrd._sequence.designed_chain``
        returns them, checked and rotated in place of reading the files.
    spl_levels : Sequence[``SplLevels``], default=None
        One per file, as ``spl_levels`` returns them for ``rotation``,
        held to the limits instead of computed.
    readings : dict, default=None
        Filled with the largest reading over the chain, each as a fraction of
        its limit; the keys are listed in the Notes.

    Returns
    -------
    list of str
        One line per problem, naming the file when the chain has more than
        one; empty when every check passes.

    Raises
    ------
    ValueError
        If a file of the chain or the acoustic file cannot be read, or
        ``rotation`` is not orthonormal.

    Notes
    -----
    Keys of ``readings``:

    ``"grad"``, ``"slew"``
        Gradient amplitude and slew rate on a physical axis.
    ``"vector_grad"``, ``"vector_slew"``
        The same summed over the axes, under ``limits.follows_poses`` for a
        chain that sets ``EnablePmc``.
    ``"pns"``
        Nerve response over ``limits.pns_limit``, where a nerve model is given.

    Checks applied to each file:

    - ``pypulseqpp.check_timing``, gradient continuity included, and
      ``pypulseqpp.safety.check_max_grad`` and ``check_max_slew``, against the
      gradient limits, dead times and ringdown time of ``system``.
    - The RF peaks against its ``max_b1`` where it has one, and each arbitrary
      gradient's length against ``limits.wave_memory``.
    - ``check_pns``, ``check_mech_resonance`` and ``check_spl`` where ``limits``
      carries a nerve model, forbidden bands or an acoustic transfer function. The
      gradient spectrum is read over windows of ``RESONANCE_WINDOW``, a band
      stating no amplitude is held to ``RESONANCE_FLOOR``, and a stated amplitude
      limits the axis's gradient while the band holds a line.
    - Under ``limits.follows_poses``, a chain a file of which sets ``EnablePmc``
      also has its gradient amplitude and slew rate summed over the axes held to
      the per-axis limits, which is what every rotation the poses may bring keeps
      within them.
    - The waveforms are timed by the file's own rasters; a time the scanner's
      rasters cannot play (an event's delay, a trapezoid's times, the corners of
      an extended trapezoid and of an RF pulse given at time points, the span of
      an arbitrary gradient or sampled RF pulse, a block's duration, a trigger's
      delay and duration), or a raster that is neither a whole multiple nor a
      whole fraction of the scanner's, is a problem naming its block, which
      :func:`convert` refuses.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> from pulserver import ir
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
    >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
    >>> ir.check_limits(path, system)
    []
    >>> ir.check_limits(path, pp.Opts(max_grad=1, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")) != []
    True
    >>> directory.cleanup()
    """
    limits = CheckLimits() if limits is None else limits
    response = None if spl_levels is not None else limits.acoustic_response()
    chain_read = designed if designed is not None else _read(seq_path)
    turn = None if rotation is None else _prescription(rotation)
    any_rotation = limits.follows_poses and any(
        enables_pmc(sequence) for _, sequence in chain_read
    )
    problems = []
    largest = _Largest(readings)
    for index, (path, sequence) in enumerate(chain_read):
        found = _problems(
            sequence, system, turn, limits, response, any_rotation, largest
        )
        if spl_levels is not None:
            found += _spl_problems(spl_levels[index], limits)
        if len(chain_read) > 1:
            found = [f"{path.name}: {problem}" for problem in found]
        problems += found
    return problems


def _read(seq_path: Path | str) -> list[tuple[Path, pp.Sequence]]:
    try:
        return read_chain(seq_path, verify=False)
    except RuntimeError as failure:
        raise ValueError(f"cannot read {seq_path}: {failure}") from failure


def _prescription(rotation: np.ndarray) -> np.ndarray | None:
    """Return ``rotation`` as a matrix, or ``None`` for the identity."""
    turn = np.array(rotation, dtype=float)
    if turn.shape != (3, 3) or not np.allclose(turn @ turn.T, np.eye(3), atol=1e-9):
        raise ValueError(f"the rotation {turn.tolist()} is not orthonormal")
    return None if np.allclose(turn, np.eye(3)) else turn


def _problems(
    sequence: pp.Sequence,
    system: pp.Opts,
    rotation: np.ndarray | None,
    limits: CheckLimits,
    response: safety.AcousticResponse | None,
    any_rotation: bool = False,
    largest: _Largest | None = None,
) -> list[str]:
    largest = _Largest(None) if largest is None else largest
    problems = off_raster_problems(sequence, system)
    opts = copy.copy(system)
    for name in _RASTERS:
        setattr(opts, name, getattr(sequence, name))
    sequence.system = opts
    if rotation is not None:
        pp.TransformFOV(rotation=rotation).apply_to_sequence(sequence, in_place=True)
    is_ok, report = pp.check_timing(sequence)
    if not is_ok:
        problems.append(_timing(sequence, report))
    problems += _rf_with_adc(sequence)
    if limits.adc_gap > 0:
        problems += _adc_gaps(sequence, limits.adc_gap)
    if getattr(opts, "max_b1", None):
        problems += _peak_b1(sequence, opts.max_b1, opts.gamma)
    if limits.wave_memory > 0:
        problems += _long_gradients(sequence, limits.wave_memory)
    checks = [
        (
            _limit,
            safety.check_max_grad,
            "gradient amplitude",
            "mT/m",
            1e3,
            largest.into("grad"),
        ),
        (
            _limit,
            safety.check_max_slew,
            "slew rate",
            "T/m/s",
            1.0,
            largest.into("slew"),
        ),
    ]
    if any_rotation:
        checks += [
            (
                _vector,
                safety.check_max_grad,
                "gradient amplitude",
                "mT/m",
                1e3,
                largest.into("vector_grad"),
            ),
            (
                _vector,
                safety.check_max_slew,
                "slew rate",
                "T/m/s",
                1.0,
                largest.into("vector_slew"),
            ),
        ]
    if limits.pns is not None:
        checks.append((_pns, limits, largest.into("pns")))
    if limits.bands:
        checks.append((_resonance, limits))
    if response is not None:
        checks.append((_spl, response, limits))
    # The native checks read the sequence and release the GIL; check_timing
    # records TotalDuration, so it runs before them.
    with ThreadPoolExecutor(len(checks)) as pool:
        found = [pool.submit(run, sequence, opts, *args) for run, *args in checks]
    for result in found:
        problems += result.result()
    return problems


def _rf_with_adc(sequence: pp.Sequence) -> list[str]:
    """Return the problem of blocks playing an RF pulse and an ADC together, which Pulseq does not allow."""
    blocks = np.asarray(sequence.libraries().blocks)
    both = np.flatnonzero(blocks[:, 0] & blocks[:, _ADC_COLUMN])
    if not both.size:
        return []
    return [
        f"RF pulse and ADC in one block, block {int(both[0]) + 1} "
        f"({both.size} such blocks)"
    ]


def _adc_gaps(sequence: pp.Sequence, least: float) -> list[str]:
    """Return the problem of ADCs closer than ``least`` s, end to start, in play order."""
    tables = sequence.libraries()
    blocks = np.asarray(tables.blocks)
    with_adc = np.flatnonzero(blocks[:, _ADC_COLUMN])
    if with_adc.size < 2:
        return []
    durations = np.asarray(tables.block_durations, dtype=np.float64)
    starts = np.concatenate(([0.0], np.cumsum(durations)[:-1]))
    adc = np.asarray(tables.adc, dtype=np.float64).reshape(-1, 8)
    rows = adc[blocks[with_adc, _ADC_COLUMN].astype(np.int64) - 1]
    opens = starts[with_adc] + rows[:, 2]
    closes = opens + rows[:, 0] * rows[:, 1]
    gaps = opens[1:] - closes[:-1]
    # A rounding's margin: the times are sums of raster multiples.
    short = np.flatnonzero(gaps < least - 1e-9)
    if not short.size:
        return []
    first = int(short[0])
    return [
        f"ADC gap of {gaps[first] * 1e6:.1f} us before block "
        f"{int(with_adc[first + 1]) + 1} is under {least * 1e6:.0f} us "
        f"({short.size} such gaps)"
    ]


def _peak_b1(sequence: pp.Sequence, limit: float, gamma: float) -> list[str]:
    """Return the problem of RF pulses peaking above ``limit`` Hz."""
    tables = sequence.libraries()
    rf = np.atleast_2d(np.asarray(tables.rf, dtype=np.float64))
    blocks = np.asarray(tables.blocks)
    # The pulses the blocks play: the library can hold more than those.
    played = np.unique(blocks[:, 0])
    played = played[(played > 0) & (played <= rf.shape[0])]
    if not played.size:
        return []
    peaks = np.array(
        [
            abs(rf[i - 1, 0])
            * np.max(np.abs(tables.shapes[int(rf[i - 1, 1]) - 1].decompressed()))
            for i in played
        ]
    )
    # The amplitudes are written to a few significant digits.
    worst = int(np.argmax(peaks))
    if not peaks[worst] > limit * (1.0 + 1e-6):
        return []
    first = int(np.flatnonzero(blocks[:, 0] == played[worst])[0]) + 1
    return [
        f"peak B1 of {peaks[worst] / gamma * 1e6:.1f} uT in block {first} exceeds "
        f"{limit / gamma * 1e6:.1f} uT"
    ]


def _long_gradients(sequence: pp.Sequence, longest: float) -> list[str]:
    """Return the problem of arbitrary gradients longer than ``longest`` s."""
    tables = sequence.libraries()
    ids = np.asarray(tables.arbitrary_gradient_ids, dtype=np.int64)
    if not ids.size:
        return []
    rows = np.asarray(tables.arbitrary_gradients, dtype=np.float64).reshape(
        ids.size, -1
    )
    raster = sequence.grad_raster_time
    lengths = np.array([raster * _raster_steps(tables.shapes, row) for row in rows])
    over = np.flatnonzero(lengths > longest * (1.0 + 1e-9))
    if not over.size:
        return []
    blocks = np.asarray(tables.blocks)
    # The gradients the blocks play: the library can hold more than those.
    over = over[np.isin(ids[over], blocks[:, 1:4])]
    if not over.size:
        return []
    worst = int(over[np.argmax(lengths[over])])
    where = np.argwhere(blocks[:, 1:4] == ids[worst])[0]
    return [
        f"arbitrary gradient of {lengths[worst] * 1e3:.0f} ms on {'xyz'[int(where[1])]} "
        f"in block {int(where[0]) + 1} exceeds {longest * 1e3:.0f} ms of memory"
    ]


def _raster_steps(shapes: Any, row: np.ndarray) -> float:
    """Return an arbitrary gradient's length in gradient rasters.

    Its time shape is 0 for samples on the raster, -1 for samples on the half
    raster, or the shape of its sample times in rasters.
    """
    samples, times = int(row[3]), int(row[4])
    if times == 0:
        return shapes[samples - 1].num_samples
    if times == -1:
        return shapes[samples - 1].num_samples / 2
    return float(np.max(shapes[times - 1].decompressed()))


class _Largest:
    """The largest reading of each check over a chain, kept in a caller's dict from the checks' threads."""

    def __init__(self, readings: dict[str, float] | None) -> None:
        self._readings = readings
        self._lock = threading.Lock()

    def into(self, key: str) -> Any:
        """Return the call that records a reading under ``key``, or ``None`` when nothing is kept."""
        if self._readings is None:
            return None
        return partial(self._record, self._readings, key)

    def _record(self, readings: dict[str, float], key: str, value: float) -> None:
        with self._lock:
            readings[key] = max(value, readings.get(key, 0.0))


def _limit(
    sequence: pp.Sequence,
    system: pp.Opts,
    check: Any,
    name: str,
    unit: str,
    scale: float,
    record: Any = None,
) -> list[str]:
    is_ok, found = check(sequence, system)
    if record is not None and found.limit > 0:
        record(found.per_axis.value / found.limit)
    if is_ok:
        return []
    peak = found.per_axis
    return [
        f"{name} of {peak.value / system.gamma * scale:.1f} {unit} on "
        f"{peak.axis} in block {peak.block} exceeds "
        f"{found.limit / system.gamma * scale:.1f} {unit}"
    ]


def _vector(
    sequence: pp.Sequence,
    system: pp.Opts,
    check: Any,
    name: str,
    unit: str,
    scale: float,
    record: Any = None,
) -> list[str]:
    """Return the problem of a peak summed over the axes above the per-axis limit, which some rotation puts on one axis."""
    _, found = check(sequence, system)
    peak = found.vector
    if record is not None and found.limit > 0:
        record(peak.value / found.limit)
    if not found.limit > 0 or peak.value <= found.limit:
        return []
    return [
        f"{name} of {peak.value / system.gamma * scale:.1f} {unit} summed over "
        f"the axes in block {peak.block} exceeds "
        f"{found.limit / system.gamma * scale:.1f} {unit}, which a scan "
        "following motion-correction poses may turn onto one axis"
    ]


def enables_pmc(sequence: pp.Sequence) -> bool:
    """Whether a sequence sets ``EnablePmc``, asking the scan to follow the poses its reconstruction publishes."""
    value = sequence.definitions.get("EnablePmc")
    if value is None:
        return False
    return bool(np.any(np.asarray(value, dtype=float) != 0))


def _pns(
    sequence: pp.Sequence, system: pp.Opts, limits: CheckLimits, record: Any = None
) -> list[str]:
    _, found = safety.check_pns(sequence, limits.pns, system=system)
    peak = found.peak
    if record is not None:
        record(peak.value / limits.pns_limit)
    if peak.value < limits.pns_limit:
        return []
    axis = max(found.axes, key=lambda reading: reading.value).axis
    return [
        f"PNS of {peak.value:.0%} of the {found.model} threshold exceeds "
        f"{limits.pns_limit:.0%}, on {axis} in block {peak.block}"
    ]


def played_over(sequence: pp.Sequence, span: float) -> pp.Sequence:
    """Return the blocks ``sequence`` plays first, repeated from its start, until they last at least ``span`` seconds."""
    count = len(sequence.block_events)
    if not count or sequence.duration()[0] <= 0.0:
        return sequence
    played, index, duration = pp.Sequence(sequence.system), 0, 0.0
    while duration < span:
        block = sequence.get_block(index % count + 1)
        played.add_block(block)
        duration += block.block_duration
        index += 1
    return played


def _resonance(
    sequence: pp.Sequence, system: pp.Opts, limits: CheckLimits, rotation: Any = None
) -> list[str]:
    _, found = safety.check_mech_resonance(
        sequence,
        limits.bands,
        window_width=RESONANCE_WINDOW,
        min_threshold=RESONANCE_FLOOR,
        tolerance_limits="gradient",
        rotation=rotation,
        system=system,
    )
    return [
        (
            f"gradient {band.gradient:.1f} mT/m on {band.peak_axis} exceeds "
            f"{band.tolerance:.1f} mT/m, band {band.f_min:.0f}-{band.f_max:.0f} Hz "
            f"at {band.peak:.1f} mT/m"
            if band.tolerance > 0.0
            else f"{band.peak:.1f} mT/m at {band.frequency:.0f} Hz on {band.peak_axis} "
            f"exceeds {band.threshold:.1f} mT/m of band "
            f"{band.f_min:.0f}-{band.f_max:.0f} Hz"
        )
        + _clearing_periods(band.f_min, band.f_max)
        for band in found.bands
        if band.violations
    ]


def _clearing_periods(f_min: float, f_max: float) -> str:
    """Return the periods (TR, echo spacing) that put a repeating gradient's fundamental outside a band, as a clause."""
    if f_min <= 0.0:
        return f"; a repeating gradient's period must be below {1e3 / f_max:.2f} ms"
    return (
        f"; a repeating gradient's period (TR, echo spacing) below "
        f"{1e3 / f_max:.2f} ms or above {1e3 / f_min:.2f} ms moves its fundamental "
        "out of the band"
    )


def _spl(
    sequence: pp.Sequence,
    system: pp.Opts,
    response: safety.AcousticResponse,
    limits: CheckLimits,
) -> list[str]:
    return _spl_problems(_levels(sequence, response, system, None), limits)


def _levels(
    sequence: pp.Sequence,
    response: safety.AcousticResponse,
    system: pp.Opts,
    rotation: np.ndarray | None,
) -> SplLevels:
    _, found = safety.check_spl(sequence, response, rotation=rotation, system=system)
    return SplLevels(found.peak, found.average, found.repetition)


def _spl_problems(levels: SplLevels, limits: CheckLimits) -> list[str]:
    first, last = levels.repetition
    where = f"over blocks {first}-{last} played without end"
    problems = []
    if levels.peak_db > limits.spl_peak_limit:
        problems.append(
            f"peak sound pressure level of {levels.peak_db:.1f} dB {where} exceeds "
            f"{limits.spl_peak_limit:.0f} dB"
        )
    if levels.average_dba > limits.spl_average_limit:
        problems.append(
            f"A-weighted average sound pressure level of {levels.average_dba:.1f} "
            f"dB(A) {where} exceeds {limits.spl_average_limit:.0f} dB(A)"
        )
    return problems


def spl_levels(
    seq_path: Path | str,
    system: pp.Opts,
    limits: CheckLimits,
    designed: list[tuple[Path, pp.Sequence]] | None = None,
    rotation: np.ndarray | None = None,
) -> list[SplLevels]:
    """Return the sound pressure levels of each file of a chain, in the physical frame.

    Each file's loudest repetition is rotated by ``rotation`` after each
    block's own rotation and filtered by the acoustic transfer function of
    ``limits``, as ``pypulseqpp.safety.check_spl`` does; the sequences are
    not changed.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the chain.
    system : pypulseqpp.Opts
        Source of the gyromagnetic ratio.
    limits : CheckLimits
        The acoustic transfer function.
    designed : list[tuple[Path, pypulseqpp.Sequence]], default=None
        ``(path, sequence)`` pairs of the chain as ``mrd._sequence.designed_chain``
        returns them, used in place of reading the files.
    rotation : np.ndarray, default=None
        ``(3, 3)`` prescription rotation from logical to physical axes; the
        identity by default.

    Returns
    -------
    list of ``SplLevels``
        One per file, in play order.

    Raises
    ------
    ValueError
        If ``limits`` carries no acoustic transfer function, a file of the
        chain cannot be read, or ``rotation`` is not orthonormal.
    """
    response = limits.acoustic_response()
    if response is None:
        raise ValueError("sound pressure levels need an acoustic transfer function")
    chain_read = designed if designed is not None else _read(seq_path)
    turn = None if rotation is None else _prescription(rotation)
    return [_levels(sequence, response, system, turn) for _, sequence in chain_read]


def sar_ratios(
    seq_path: Path | str,
    system: pp.Opts,
    limits: CheckLimits,
    designed: list[tuple[Path, pp.Sequence]] | None = None,
) -> list[SarRatio]:
    """Return the SAR ratios of each file of a chain against the reference pulse.

    The reference pulse is hard, 180 degrees and 1 ms, played in the default
    shim of ``limits``; a pulse played in an RF shim is weighed through it. A
    repetition is a window ``pypulseqpp.safety.check_sar`` averages over: each
    repetition the block definitions repeat with, and the blocks before the
    first and after the last.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the chain.
    system : pypulseqpp.Opts
        The rasters and RF dead times the reference pulse is made with.
    limits : CheckLimits
        The VOPs, the head and local SAR limits, the channel drive, the
        default shim and, when given, the transmit configuration the VOP file
        must name.
    designed : list[tuple[Path, pypulseqpp.Sequence]], default=None
        ``(path, sequence)`` pairs of the chain as ``mrd._sequence.designed_chain``
        returns them, used in place of reading the files.

    Returns
    -------
    list of ``SarRatio``
        One per file, in play order.

    Raises
    ------
    ValueError
        If ``limits`` carries no VOPs or not both SAR limits, the VOPs carry
        no global SAR matrices, the VOP file names another transmit
        configuration than ``limits.vop_coil``, a file of the chain cannot be
        read, or a pulse or shim weighs another number of channels than the
        VOPs.
    """
    if limits.vops is None:
        raise ValueError("SAR ratios need VOPs")
    if limits.vop_head_limit is None or limits.vop_local_limit is None:
        raise ValueError("SAR ratios need the scanner's head and local SAR limits")
    vops = limits.vops
    if not isinstance(vops, safety.VopModel):
        vops = safety.read_vops(vops)
    if limits.vop_coil is not None:
        written_for = (vops.metadata or {}).get("transmit")
        if written_for != limits.vop_coil:
            raise ValueError(
                f"the VOPs are for the transmit configuration {written_for!r}, "
                f"and the scanner reports {limits.vop_coil!r}"
            )
    drive = {"drive_per_hz": limits.drive_per_hz, "default_shim": limits.default_shim}
    reference = pp.Sequence(system)
    reference.add_block(
        pp.make_block_pulse(
            flip_angle=REFERENCE_FLIP, duration=REFERENCE_DURATION, system=system
        )
    )
    limit_ratio = limits.vop_head_limit / limits.vop_local_limit
    chain_read = designed if designed is not None else _read(seq_path)
    ratios = []
    for _, sequence in chain_read:
        _, found = safety.check_sar(sequence, vops, reference=reference, **drive)
        ratios.append(_ratio(sequence, found, limit_ratio))
    return ratios


def _ratio(sequence: pp.Sequence, found: Any, limit_ratio: float) -> SarRatio:
    """Divide each window's energy against one reference pulse by the pulses it plays."""
    windows = found.windows
    rf = np.array([row[1] for row in sequence.block_events.values()], dtype=int)
    counted = np.concatenate([[0], np.cumsum(rf > 0)])
    pulses = counted[windows.last] - counted[windows.first - 1]
    if not windows.first.size or not pulses.any():
        return SarRatio(0.0, 0.0)
    with_rf = pulses > 0
    per_pulse = windows.duration / (found.reference.duration * np.maximum(pulses, 1))
    local = float((windows.local_to_head * per_pulse)[with_rf].max()) * limit_ratio
    whole = float((windows.global_ratio * per_pulse)[with_rf].max())
    return SarRatio(local, whole)


def _timing(sequence: pp.Sequence, report: list) -> str:
    """Return the first timing problem in a line the scanner console shows whole."""
    more = f" (+{len(report) - 1} more)" if len(report) > 1 else ""
    try:
        return f"timing: {_finding(report[0], sequence.system.gamma)}{more}"
    except (AttributeError, KeyError, TypeError):
        pass
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        pp.print_error_report(sequence, report, max_errors=_LISTED, colored=False)
    return "timing: " + " ".join(printed.getvalue().split())


def _finding(found: Any, gamma: float) -> str:
    """Return one ``pypulseqpp.check_timing`` finding as its value and its limit."""
    kind, block = found.error_type, found.block
    if kind == "RASTER":
        return (
            f"{found.event}.{found.field} of {found.value * 1e6:g} us in block {block} "
            f"is off {found.raster}"
        )
    if kind == "GRADIENT_DISCONTINUITY":
        return (
            f"{found.event} steps {abs(found.value - found.before) / gamma * 1e3:.1f} mT/m "
            f"into block {block}, {found.slew / gamma:.0f} > {found.limit / gamma:.0f} T/m/s"
        )
    if kind in ("ADC_DEAD_TIME", "RF_DEAD_TIME"):
        return (
            f"{found.event} delay of {found.value * 1e6:g} us in block {block} is under "
            f"the {found.dead_time * 1e6:g} us dead time"
        )
    if kind == "RF_RINGDOWN_TIME":
        return (
            f"RF ends {(found.duration - found.value) * 1e6:g} us before block {block} "
            f"ends, under the {found.ringdown_time * 1e6:g} us ringdown"
        )
    if kind == "GRADIENT_NOT_RAMPED_DOWN":
        return "the sequence ends with a gradient on"
    return f"{found.event}.{found.field} in block {block}: {kind.lower().replace('_', ' ')}"
