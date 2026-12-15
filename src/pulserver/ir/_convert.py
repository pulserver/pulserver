"""Conversion of a Pulseq sequence into the scanner's segmented binary IR."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

import pypulseqpp as pp

from .._accelerators import require
from ..mrd._sequence import read_chain
from ._checks import SarRatio, SplLevels
from ._source import conversion_payload


def _rasters(system: pp.Opts) -> tuple[float, ...]:
    """Return the RF, gradient, ADC and block rasters, in us."""
    return (
        system.rf_raster_time * 1e6,
        system.grad_raster_time * 1e6,
        system.adc_raster_time * 1e6,
        system.block_duration_raster * 1e6,
    )


class Format(IntEnum):
    """What a quantity is stored as."""

    FLOAT32 = 0
    INT16 = 1
    INT32 = 2


@dataclass(frozen=True)
class Quantity:
    """The format one quantity is stored in, and what one integer step means.

    ``step`` is the quantity's SI value of one integer step, so a stored value
    ``v`` means ``v * step``. It is 0 for a float, which is stored in its SI
    unit.
    """

    format: Format = Format.FLOAT32
    step: float = 0.0


@dataclass(frozen=True)
class VendorProfile:
    """What a cache holds its numbers as, for the machine that reads it.

    A sequencer that plays integers is given integers, already scaled, so it
    converts nothing while it plays; a reader that works in SI is given floats.
    Every quantity defaults to a float in its SI unit.

    The steps belong to the machine and arrive with its other limits. Nothing
    here supplies one.

    Attributes
    ----------
    grad_sample, grad_amplitude, rf_sample, rf_amplitude, rf_phase, rf_frequency
        Format and integer step of each quantity: gradient samples and
        amplitude, RF samples and amplitude, RF phase and RF frequency offset.

    Examples
    --------
    >>> from pulserver import ir
    >>> profile = ir.VendorProfile()
    >>> profile.grad_sample.format.name, profile.grad_sample.step
    ('FLOAT32', 0.0)
    """

    grad_sample: Quantity = field(default_factory=Quantity)
    grad_amplitude: Quantity = field(default_factory=Quantity)
    rf_sample: Quantity = field(default_factory=Quantity)
    rf_amplitude: Quantity = field(default_factory=Quantity)
    rf_phase: Quantity = field(default_factory=Quantity)
    rf_frequency: Quantity = field(default_factory=Quantity)

    def as_pairs(self) -> tuple[float, ...]:
        """Return a format and a step per quantity, as the extension takes them.

        Returns
        -------
        tuple of float
            ``(format, step)`` for each attribute in declaration order, the
            format as its integer code.

        Examples
        --------
        >>> from pulserver import ir
        >>> ir.VendorProfile().as_pairs()[:4]
        (0.0, 0.0, 0.0, 0.0)
        """
        return tuple(
            value
            for quantity in (
                self.grad_sample,
                self.grad_amplitude,
                self.rf_sample,
                self.rf_amplitude,
                self.rf_phase,
                self.rf_frequency,
            )
            for value in (float(int(quantity.format)), float(quantity.step))
        )


@dataclass(frozen=True)
class Grouping:
    """Rule by which the blocks of a repetition are grouped into virtual segments.

    The repetition is cut into contiguous runs of blocks, each a virtual
    segment the interpreter prepares once and plays as segment instances. A
    boundary may fall between two blocks only where every gradient is within
    :attr:`boundary_gradient_hz_per_m` of zero at the join, and falls only at
    the last such join between a readout and the next RF pulse: the
    preparation, excitation and refocusing pulses from the repetition's start,
    or from the first RF pulse after a readout, up to the next readout play in
    one segment with it. A boundary must fall where the ``NOROT`` or ``PMC``
    label changes, since the interpreter sets one prescription rotation per
    segment instance; conversion fails when such a change falls under a
    gradient. A section the ``PACK_START`` and ``PACK_END`` labels mark
    (``pypulseqpp.Sequence.pack_sections``) is cut at its start and at its end,
    both refused under a gradient, and nowhere inside: a ``NOROT`` or ``PMC``
    change inside it is refused, and its pure delays, however long, stay
    blocks of it. A plain pure delay right after a section that is no wait of
    its own under ``split_edge_delays`` ends the section's segment as its
    quiet tail, as it ends any other segment. ``split_by_pulses`` and ``split_by_readouts`` move no boundary:
    repetitions whose blocks play other definitions at the same positions
    (duration, RF and gradient definitions, or readouts) become variants of
    the segment; ``split_navigators`` and ``split_edge_delays`` add
    boundaries.

    The default suits an interpreter that begins a segment by setting its
    gradients, so that a boundary falls only where they are at rest.

    Attributes
    ----------
    boundary_gradient_hz_per_m
        Largest gradient amplitude at a join, in Hz/m, at which a boundary may
        fall. An interpreter that can begin a segment under a gradient states
        a large value.
    split_by_pulses, split_by_readouts
        Whether runs that play different RF events, or different ADC events,
        are different virtual segments.
    split_navigators
        Whether a navigator readout is a virtual segment of its own.
    split_edge_delays
        Whether a pure delay may be a virtual segment of its own, a wait. A
        conversion under a :class:`SequencerTiming` makes a wait of every pure
        delay at least :attr:`SequencerTiming.shortest_wait_segment_us` long,
        wherever it falls, and keeps every shorter one in the segment around
        it; without one, every pure delay at the edge of a segment is a wait.
        A pure delay that waits for an input trigger is a wait wherever it
        falls in the first case and at a segment's edge in the second. An
        interpreter that inserts transmit-to-receive switching time at every
        segment boundary needs as few segments as possible, and sets this
        False.

    Examples
    --------
    >>> from pulserver import ir
    >>> grouping = ir.Grouping(boundary_gradient_hz_per_m=1e6, split_edge_delays=False)
    >>> grouping.as_values()
    (1000000.0, 1.0, 1.0, 1.0, 0.0)
    """

    boundary_gradient_hz_per_m: float = 100.0
    split_by_pulses: bool = True
    split_by_readouts: bool = True
    split_navigators: bool = True
    split_edge_delays: bool = True

    def as_values(self) -> tuple[float, ...]:
        """Return the rule as the extension takes it, in the order C declares it.

        Returns
        -------
        tuple of float
            The boundary gradient in Hz/m, then the four flags as 0 or 1.

        Examples
        --------
        >>> from pulserver import ir
        >>> ir.Grouping().as_values()
        (100.0, 1.0, 1.0, 1.0, 1.0)
        """
        return (
            float(self.boundary_gradient_hz_per_m),
            float(self.split_by_pulses),
            float(self.split_by_readouts),
            float(self.split_navigators),
            float(self.split_edge_delays),
        )


@dataclass(frozen=True)
class WaveBudget:
    """What a playout's waveform memory affords the waves.

    A property of the playout, not of the sequence: the C library's
    ``pulseg_wave_budget``. :func:`convert` lays the waves out for it, and a
    playout refuses a cache laid out for another budget.

    Attributes
    ----------
    max_samples
        Samples each gradient axis holds for waves.
    raster_us
        The playout's gradient raster, in µs per sample.
    load_us_per_sample
        Time to sample and load one sample on one axis, in µs; 0 leaves the
        loading unchecked.
    headroom
        Share of the playout's time its loading may take.
    slots
        Slots per segment position a streamed layout rings through, at least
        2: one more than the segment instances the loading may run ahead of
        the playout.

    Raises
    ------
    ValueError
        If the raster or the headroom is not positive, the memory or the load
        rate is negative, or there are fewer than two slots.

    Examples
    --------
    >>> from pulserver import ir
    >>> budget = ir.WaveBudget(max_samples=4096, raster_us=4.0, slots=3)
    >>> budget.headroom
    0.5
    """

    max_samples: int
    raster_us: float
    load_us_per_sample: float = 0.0
    headroom: float = 0.5
    slots: int = 2

    def __post_init__(self) -> None:
        if self.raster_us <= 0.0 or self.headroom <= 0.0:
            raise ValueError("the raster and the headroom must be positive")
        if self.max_samples < 0 or self.load_us_per_sample < 0.0:
            raise ValueError("the memory and the load rate cannot be negative")
        if self.slots < 2:
            raise ValueError("a streamed layout rings through at least two slots")


def _held(budget: WaveBudget | None) -> tuple[int, float, float, float, int] | None:
    """Return the budget as the extension takes it."""
    if budget is None:
        return None
    return (
        budget.max_samples,
        budget.raster_us,
        budget.load_us_per_sample,
        budget.headroom,
        budget.slots,
    )


@dataclass(frozen=True)
class SequencerTiming:
    """How a playout's sequencer plays the segment instances of a scan.

    A property of the playout, not of the sequence: the C library's
    ``pulseg_sequencer_timing``. The sequencer takes ``gap_us`` after every
    segment instance, in no block, and plays an instance that is not a pure
    delay ``tail_us`` past its blocks. With ``quiet_margin_us`` at 0 or more
    it ends such an instance early, inside its quiet tail, the time from its
    last event to its end: by that tail less ``quiet_margin_us``, on the
    raster, at most ``gap_us`` plus ``tail_us``. An RF pulse counts as an
    event until ``rf_tail_us`` after it ends, a readout until
    ``adc_tail_us`` after its last sample and a digital output until
    ``trigger_tail_us`` after it ends, the time the playout keeps busy after
    each. A pure delay that waits for no trigger gives back its own gap and
    what the instance before it did not, playing a shorter wait, but never
    one under ``min_wait_us``.

    A conversion under a timing keeps the time its file states or is refused:
    every gap is given back by the quiet tail of the instance it follows or by
    the pure delay after that instance (:func:`convert`). It is also refused
    where a digital output keeps the playout busy past the end of its
    instance's blocks.

    Attributes
    ----------
    gap_us
        Time between two segment instances, in µs.
    tail_us
        Time an instance that is not a pure delay plays past its blocks, in µs.
    min_wait_us
        Shortest wait a pure delay plays, in µs.
    raster_us
        Raster a wait is played on, in µs.
    rf_tail_us, adc_tail_us, trigger_tail_us
        Time the playout keeps busy after an RF pulse, after a readout and
        after a digital output, in µs.
    quiet_margin_us
        Quiet tail an instance keeps when it ends early, in µs; negative, the
        default, when instances are not ended early.

    Raises
    ------
    ValueError
        If a time is negative, the raster is not positive, or the gap or the
        tail is off the raster, where no segment can end on its file's time.

    Examples
    --------
    >>> from pulserver import ir
    >>> timing = ir.SequencerTiming(gap_us=4, tail_us=8, min_wait_us=100)
    >>> timing.quiet_tail_us, timing.shortest_wait_segment_us, timing.ends_early
    (12, 116, False)
    >>> timing.as_values()
    [4, 8, 100, 1, 0, 0, -1, 0]
    """

    gap_us: int
    tail_us: int = 0
    min_wait_us: int = 0
    raster_us: int = 1
    rf_tail_us: int = 0
    adc_tail_us: int = 0
    quiet_margin_us: int = -1
    trigger_tail_us: int = 0

    @property
    def ends_early(self) -> bool:
        """Whether the sequencer ends an instance early inside its quiet tail."""
        return self.quiet_margin_us >= 0

    @property
    def quiet_tail_us(self) -> int:
        """Silence an instance that another follows at once must end on, in µs.

        ``gap_us`` plus ``tail_us`` plus ``quiet_margin_us``, counted as the
        quiet tail is: from its last gradient, and from its last RF pulse,
        readout and digital output plus ``rf_tail_us``, ``adc_tail_us`` and
        ``trigger_tail_us``. Only a sequencer that ends instances early gives
        the gap back from it.
        """
        return self.gap_us + self.tail_us + max(self.quiet_margin_us, 0)

    @property
    def shortest_wait_segment_us(self) -> int:
        """Shortest pure delay a conversion makes a wait of its own, in µs.

        ``min_wait_us`` plus twice ``gap_us`` plus ``tail_us``: the wait gives
        back its own gap and the gap and tail of an instance before it that
        ends on no silence, and still waits ``min_wait_us``.
        """
        return self.min_wait_us + 2 * self.gap_us + self.tail_us

    def as_values(self) -> list[int]:
        """Return the timing as the extension takes it, in the order C declares it.

        Returns
        -------
        list of int
            Times in µs: gap, tail, minimum wait, raster, RF, ADC, quiet
            margin, trigger tail.

        Examples
        --------
        >>> from pulserver import ir
        >>> ir.SequencerTiming(gap_us=4).as_values()
        [4, 0, 0, 1, 0, 0, -1, 0]
        """
        return [
            self.gap_us,
            self.tail_us,
            self.min_wait_us,
            self.raster_us,
            self.rf_tail_us,
            self.adc_tail_us,
            self.quiet_margin_us,
            self.trigger_tail_us,
        ]

    def __post_init__(self) -> None:
        if (
            min(
                self.gap_us,
                self.tail_us,
                self.min_wait_us,
                self.rf_tail_us,
                self.adc_tail_us,
                self.trigger_tail_us,
            )
            < 0
            or self.raster_us <= 0
        ):
            raise ValueError(
                "segment times must not be negative and the raster must be positive"
            )
        if self.gap_us % self.raster_us or self.tail_us % self.raster_us:
            raise ValueError(
                f"the sequencer's {self.gap_us} us gap and {self.tail_us} us tail "
                f"are not on its {self.raster_us} us raster, so no segment can end "
                "on the time its file states"
            )


@dataclass(frozen=True)
class PlayedTime:
    """The time a scan plays and the time its blocks take, in s.

    Attributes
    ----------
    blocks
        The blocks of the scan, prescan-only subsequences left out.
    played
        What the scan plays under a :class:`SequencerTiming`: the blocks' time,
        the gap of every pure delay that waits for an input trigger, and the
        gap and tail after the last instance where its silence leaves them.
    segment_starts
        Segment instances the scan plays, pure delays that play a wait among
        them.
    """

    blocks: float
    played: float
    segment_starts: int = 0

    @property
    def extra(self) -> float:
        """The time the scan plays past its blocks, in s."""
        return self.played - self.blocks


def played_time(
    seq_path: Path | str,
    system: pp.Opts,
    timing: SequencerTiming,
    *,
    vendor: int = 0,
    label_column_map: Sequence[int] = (0, 1, 2),
    profile: VendorProfile | None = None,
    grouping: Grouping | None = None,
    designed: list[tuple[Path, pp.Sequence]] | None = None,
    **_: Any,
) -> PlayedTime:
    """Return the time a chain plays under a sequencer's segment timing.

    The chain is segmented as :func:`convert` segments it under the same
    options and timing, without writing a cache, and walked as the scan plays
    it. Every gap but the one after the scan's last instance is given back,
    so the scan plays its blocks' time but for that one and the gaps of the
    pure delays that wait for an input trigger.
    Conversion options this does not need (``cache_ext``, ``wave_budget``)
    are accepted and ignored, so the options :func:`convert` takes can be
    passed whole.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the chain.
    system : pypulseqpp.Opts
        Limits and rasters the scan is segmented under.
    timing : SequencerTiming
        The sequencer's segment timing.
    vendor : int, default=0
        ``PULSEG_VENDOR_*`` code, as for :func:`convert`.
    label_column_map : Sequence[int]
        Label state indices of the three readout label columns, ``(0, 1, 2)``
        by default, as for :func:`convert`.
    profile : VendorProfile, default=None
        What the cache holds its numbers as, as for :func:`convert`.
    grouping : Grouping, default=None
        How a repetition's blocks are grouped into segments, as for
        :func:`convert`.
    designed : list[tuple[Path, pypulseqpp.Sequence]], default=None
        The chain as designed, segmented in place of reading the files, as
        for :func:`convert`.

    Raises
    ------
    ValueError
        If a file of the chain cannot be read or segmented, or a segment
        instance cannot keep its time or finish its digital outputs under
        ``timing``, as :func:`convert` refuses it.
    """
    payload = _payload(Path(seq_path), system, False, None, designed)
    return _played_time(
        payload,
        system,
        timing,
        vendor=vendor,
        label_column_map=label_column_map,
        profile=profile,
        grouping=grouping,
    )


def _played_time(
    payload: list[dict[str, Any]],
    system: pp.Opts,
    timing: SequencerTiming,
    *,
    vendor: int = 0,
    label_column_map: Sequence[int] = (0, 1, 2),
    profile: VendorProfile | None = None,
    grouping: Grouping | None = None,
    **_: Any,
) -> PlayedTime:
    """Segment the libraries :func:`_payload` returned and return the time they play, as :func:`played_time`.

    The libraries are copies, so the sequences they were taken from may change
    while this runs; the segmentation releases the GIL.
    """
    found = require("played_time_from_libraries")(
        payload,
        *_rasters(system),
        int(vendor),
        list(label_column_map),
        None if profile is None else profile.as_pairs(),
        None if grouping is None else grouping.as_values(),
        timing.as_values(),
    )
    return PlayedTime(
        1e-6 * found["blocks_us"],
        1e-6 * found["played_us"],
        int(found["segment_instances"]),
    )


def cache_path(seq_path: Path | str, cache_ext: str = ".pseg") -> Path:
    """Return the cache file of a sequence: its last suffix replaced by ``cache_ext``."""
    return Path(seq_path).with_suffix(cache_ext)


def chain_files(seq_path: Path | str) -> list[Path]:
    """Return the files of the ``NextSequence`` chain starting at a sequence file, in play order.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the chain.

    Returns
    -------
    list of Path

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
    >>> from pulserver import ir
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
    >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = Path(sequences.write(Path(directory.name) / "gre.seq", seq)[0])
    >>> [file.name for file in ir.chain_files(path)]
    ['gre.seq']
    >>> directory.cleanup()
    """
    return [path for path, _ in read_chain(seq_path)]


def convert(
    seq_path: Path | str,
    system: pp.Opts,
    *,
    fov_offset: Sequence[float] | None = None,
    vendor: int = 0,
    label_column_map: Sequence[int] = (0, 1, 2),
    cache_ext: str = ".pseg",
    verify_signature: bool = True,
    sar_ratios: Sequence[SarRatio] | None = None,
    spl_levels: Sequence[SplLevels] | None = None,
    wave_budget: WaveBudget | None = None,
    profile: VendorProfile | None = None,
    grouping: Grouping | None = None,
    timing: SequencerTiming | None = None,
    designed: list[tuple[Path, pp.Sequence]] | None = None,
) -> Path:
    """Segment a sequence file and write its IR cache beside it.

    The ``NextSequence`` chain starting at the file is read as the
    subsequences of one scan. An existing cache at the destination is
    replaced. RF vendor statistics are left at zero: ``vendor`` only tags the
    cache for the reader that loads it, which must be built for that vendor.

    Each file's sampled RF pulses and arbitrary gradients are resampled onto
    the rasters of ``system``, evaluated on the line their design plays at
    the centres of its raster intervals, and the cache holds those rasters.
    An RF pulse given at time points and an extended trapezoid keep their
    corners, counted in the system's rasters. A file raster must be a whole
    multiple or a whole fraction of the system's, and every time that places
    an event or ends a block, every corner among them, on the system's
    raster.

    The files are expected in the logical frame, and each is moved to
    ``fov_offset`` with ``prescribe`` before it is segmented. The
    prescription's rotation is not applied here: the scanner plays the cache
    through its rotation matrix, composed after each block's own rotation.

    ADC phase modulation is not stored in the cache. The phase the offset adds
    to a readout beyond its frequency and phase offsets is applied to the
    received samples by the reconstruction proxy, which computes it from the
    sequence and the offset (:class:`~pulserver.proxy.SequenceTable`).

    Parameters
    ----------
    seq_path : Path | str
        Text or binary Pulseq file.
    system : pypulseqpp.Opts
        Limits and rasters the scan is segmented under.
    fov_offset : Sequence[float], default=None
        Translation of the field-of-view centre along the logical readout,
        phase and slice axes, in metres. None or zero leaves the files as
        designed.
    vendor : int, default=0
        ``PULSEG_VENDOR_*`` code; 0 is vendor-neutral.
    label_column_map : Sequence[int]
        Pulseq label state indices filling the three ADC label columns, ``(0, 1, 2)`` by default:
        0 SLC, 1 PHS, 2 REP, 3 AVG, 4 SEG, 5 SET, 6 ECO, 7 PAR, 8 LIN, 9 ACQ.
    cache_ext : str, default='.pseg'
        Extension of the cache file, dot included.
    verify_signature : bool, default=True
        Refuse a file whose contents do not match the signature it carries. A
        file carrying none is read either way.
    sar_ratios : Sequence[``SarRatio``], default=None
        One per file of the chain, as ``sar_ratios`` returns them, written
        into each subsequence of the cache; zero when None.
    spl_levels : Sequence[``SplLevels``], default=None
        One per file of the chain, as ``spl_levels`` returns them, written
        into each subsequence of the cache, 0 dB for a file without
        gradients; -1 when None.
    profile : VendorProfile, default=None
        What the cache holds its numbers as; every quantity a float in its SI
        unit when left out.
    grouping : Grouping, default=None
        How the blocks of a repetition are grouped into virtual segments.
        Left out, ``Grouping()``: a boundary falls only where every gradient
        is within 100 Hz/m of zero, and must fall where the ``NOROT`` or
        ``PMC`` label changes and where a section the ``PACK_START`` and
        ``PACK_END`` labels mark starts or ends, after the pure delays that
        are its quiet tail.
    timing : SequencerTiming, default=None
        The sequencer of the playout the cache is for. A pure delay is then a
        wait of its own where it is at least
        :attr:`SequencerTiming.shortest_wait_segment_us` long, and the chain is
        refused unless every segment instance keeps its time: the gap after
        an instance that is not a pure delay falls in the silence it ends on,
        at least ``gap_us`` plus ``tail_us`` plus ``quiet_margin_us`` after
        its last gradient, RF pulse, readout and digital output and the time
        the playout keeps busy after those, or the pure delay after it gives
        the rest back and still waits ``min_wait_us``. It is refused too where
        a digital output keeps the playout busy past the end of its instance's
        blocks. Left out, nothing is refused.
    wave_budget : WaveBudget, default=None
        The waveform memory of the playout the cache is for, which the cache
        lays the waves out in (:func:`plan_waves`); None holds every wave at
        once on the gradient raster of ``system``.
    designed : list[tuple[Path, pypulseqpp.Sequence]], default=None
        ``(path, sequence)`` pairs of the chain as ``mrd._sequence.designed_chain``
        returns them, segmented in place of reading and verifying the files
        and moved to ``fov_offset`` in place.

    Returns
    -------
    Path
        The cache file.

    Raises
    ------
    ValueError
        If a file of the chain cannot be read, verified or segmented, a raster
        or a time of it does not fit the rasters of ``system`` (the message
        names the block), ``sar_ratios`` or ``spl_levels`` does not give one
        per file, the
        waves fit neither layout of ``wave_budget`` or cannot be loaded in
        time, or a segment instance cannot keep its time under ``timing``: the
        message names the segment, the file block it ends on, what its silence
        counts from and how much is missing; or a digital output keeps the
        playout busy past the end of its instance: the message names the
        output's file block and the segment.
    OSError
        If no cache was written.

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
    >>> path = Path(sequences.write(Path(directory.name) / "gre.seq", seq)[0])
    >>> ir.convert(path, system).name
    'gre.pseg'
    >>> directory.cleanup()
    """
    cache_path(Path(seq_path), cache_ext).unlink(missing_ok=True)
    payload = _payload(Path(seq_path), system, verify_signature, fov_offset, designed)
    return _write_cache(
        seq_path,
        system,
        payload,
        vendor=vendor,
        label_column_map=label_column_map,
        cache_ext=cache_ext,
        sar_ratios=sar_ratios,
        spl_levels=spl_levels,
        wave_budget=wave_budget,
        profile=profile,
        grouping=grouping,
        timing=timing,
    )


def _write_cache(
    seq_path: Path | str,
    system: pp.Opts,
    payload: list[dict[str, Any]],
    *,
    vendor: int = 0,
    label_column_map: Sequence[int] = (0, 1, 2),
    cache_ext: str = ".pseg",
    sar_ratios: Sequence[SarRatio] | None = None,
    spl_levels: Sequence[SplLevels] | None = None,
    wave_budget: WaveBudget | None = None,
    profile: VendorProfile | None = None,
    grouping: Grouping | None = None,
    timing: SequencerTiming | None = None,
) -> Path:
    """Segment the libraries :func:`_payload` returned and write the cache, as :func:`convert`.

    The libraries are copies, so the sequences they were taken from may
    change while this runs; the segmentation releases the GIL.
    """
    seq_path = Path(seq_path)
    target = cache_path(seq_path, cache_ext)
    target.unlink(missing_ok=True)
    if sar_ratios is not None:
        if len(sar_ratios) != len(payload):
            raise ValueError(
                f"expected one SAR ratio per file of the chain, {len(payload)}; "
                f"got {len(sar_ratios)}"
            )
        for libraries, ratio in zip(payload, sar_ratios, strict=True):
            libraries["reserved"]["vop_sar_ratio"] = float(ratio.local_sar)
            libraries["reserved"]["vop_global_sar_ratio"] = float(ratio.global_sar)
    if spl_levels is not None:
        if len(spl_levels) != len(payload):
            raise ValueError(
                f"expected one set of sound pressure levels per file of the chain, "
                f"{len(payload)}; got {len(spl_levels)}"
            )
        for libraries, levels in zip(payload, spl_levels, strict=True):
            libraries["reserved"]["spl_peak_db"] = max(float(levels.peak_db), 0.0)
            libraries["reserved"]["spl_average_dba"] = max(
                float(levels.average_dba), 0.0
            )
    require("convert_libraries")(
        payload,
        str(seq_path),
        *_rasters(system),
        int(vendor),
        list(label_column_map),
        cache_ext,
        _held(wave_budget),
        None if profile is None else profile.as_pairs(),
        None if grouping is None else grouping.as_values(),
        None if timing is None else timing.as_values(),
    )
    if not target.is_file():
        raise OSError(f"no cache was written for {seq_path}")
    return target


def segmentation(
    seq_path: Path | str,
    system: pp.Opts,
    *,
    cache_ext: str | None = None,
    label_column_map: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Return the segmentation of a sequence: subsequences, segments and readouts.

    Each subsequence reports:

    - ``rf``: its unique RF definitions, each with the flip angle in degrees at
      the largest amplitude it plays (``pypulseqpp.Sequence.rf_flip_angles``);
      the bandwidth at half the spectral peak, the number of bands, each band's
      offset from the carrier and the widest band's bandwidth, in Hz
      (``pypulseqpp.calc_rf_bandwidth``); and ``b1sq_integral_s``, the
      integral of the squared envelope scaled to unit peak, in s, which is
      ``pypulseqpp.calc_rf_power``'s energy over its peak power. Spectra and
      integral are summed over the channels of a dynamic pTx pulse.
    - ``vop_sar_ratio``, ``vop_global_sar_ratio``, ``spl_peak_db``,
      ``spl_average_dba``: the values the cache was written with; 0, 0, -1 and
      -1 when the chain is read and segmented again.
    - ``readout_labels``: per readout in play order, the values of the three
      labels ``label_column_map`` selects, as in force at that readout.
    - ``waves``: the subsequence's waves, indexed as :func:`played_blocks` indexes them,
      each with its point count and its largest magnitude along x, y and z over
      that of the largest gradient event it combines.
    - ``grad_raster_us``: the system's gradient raster, which the file's
      gradient shapes are resampled onto, in µs.

    Each segment reports its duration, blocks and first block, whether it is a
    pure delay or a navigator, and ``has_trigger`` and ``trigger_channel``:
    whether an instance waits for an input trigger, and the Pulseq channel
    code of that input (1 ``physio1``, 2 ``physio2``), -1 where none does.

    Parameters
    ----------
    seq_path : Path | str
        Text or binary Pulseq file, the first of its ``NextSequence`` chain.
    system : pypulseqpp.Opts
        Limits and rasters the chain is segmented under; unused with
        ``cache_ext``.
    cache_ext : str, default=None
        Extension of the cache beside the file, dot included. When given, that
        cache is loaded instead of the chain being read and segmented again;
        this build loads only vendor-neutral caches, and only when the size
        recorded in the cache matches the file.
    label_column_map : Sequence[int]
        Label state indices of the three readout label columns, ``(0, 1, 2)``
        by default, as for :func:`convert`; unused with ``cache_ext``.

    Returns
    -------
    dict[str, Any]
        ``num_subsequences``, ``num_segments``, ``max_adc_samples``,
        ``total_readouts``, ``total_duration_us`` (µs), and the per-subsequence
        and per-segment reports ``subsequences`` and ``segments``, as above.

    Raises
    ------
    ValueError
        If the file cannot be read or the cache cannot be loaded.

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
    >>> path = Path(sequences.write(Path(directory.name) / "gre.seq", seq)[0])
    >>> found = ir.segmentation(path, system)
    >>> found["num_subsequences"], found["total_readouts"]
    (1, 8)
    >>> directory.cleanup()
    """
    seq_path = Path(seq_path)
    if cache_ext is None:
        return require("summary_from_libraries")(
            _payload(seq_path, system, verify_signature=False),
            *_rasters(system),
            list(label_column_map),
        )
    return require("summary_from_cache")(
        str(cache_path(seq_path, cache_ext)), seq_path.stat().st_size
    )


def prescribe(sequence: pp.Sequence, fov_offset: Sequence[float]) -> pp.Sequence:
    """Move a logical-frame sequence to a prescribed field-of-view centre, in place.

    An offset along the slice axis becomes an RF frequency, one along the
    readout an ADC frequency, and the gradient area played since the excitation
    sets the RF and ADC phases, which carry the phase-encoding offset; blocks
    labelled ``NOPOS`` are exempt. The gradient area is counted from the
    sequence's first block. A block that carries a rotation extension is moved
    by the gradients it plays: those it draws, turned by that rotation.

    Parameters
    ----------
    sequence : pypulseqpp.Sequence
        One file of a chain, as designed.
    fov_offset : Sequence[float]
        Translation along the logical readout, phase and slice axes, in metres.

    Returns
    -------
    pypulseqpp.Sequence
        ``sequence`` itself.

    Raises
    ------
    ValueError
        If ``fov_offset`` is not three values.
    """
    transform = _translation(fov_offset)
    if transform is not None:
        transform.apply_to_sequence(sequence, in_place=True)
    return sequence


def _translation(fov_offset: Sequence[float]) -> pp.TransformFOV | None:
    """Return the translation ``prescribe`` applies; None for none.

    Applied to the files of a chain in play order, it counts the gradient area
    on from the end of the file before.
    """
    shift = tuple(float(v) for v in fov_offset)
    if len(shift) != 3:
        raise ValueError(f"fov_offset takes three values, got {len(shift)}")
    if not any(shift):
        return None
    return pp.TransformFOV(translation=shift, through_rotation=True)


def played_blocks(
    seq_path: Path | str, cache_ext: str = ".pseg", *, waveforms: bool = False
) -> dict[str, Any]:
    """Walk the cache beside a sequence file as the scanner's playout does.

    The cache is loaded by the C library a scanner links, and its execution
    stream is walked with that library's cursor: one entry per played block,
    in play order, across the subsequences of the chain. This build loads only
    vendor-neutral caches, and only when the size recorded in the cache
    matches the file.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the chain; the cache is the file beside it.
    cache_ext : str, default='.pseg'
        Extension of the cache, dot included.
    waveforms : bool, default=False
        Also return the samples and corners each block plays.

    Returns
    -------
    dict[str, ndarray]
        One entry per played block in each:

        - ``subsequence``, ``segment``: chain file and cache segment indices;
        - ``duration_us``: block duration, in µs;
        - ``rf_amp_hz``, ``rf_freq_hz``, ``rf_phase_rad``: RF amplitude
          (gamma B1) and frequency and phase offsets, with ppm offsets
          resolved at the field strength the cache was converted under; 0
          without RF;
        - ``rf_use``: the ``PULSEG_RF_USE_*`` code of the RF event, 1 for an
          excitation and 2 for a refocusing pulse; a pulse the file leaves
          unlabelled takes the use pypulseqpp detects when the chain is read,
          and an event a cache carries without one is a refocusing pulse at a
          flip angle of 162 to 198 degrees and an excitation otherwise; 0
          without RF;
        - ``rf_delay_us``: RF delay from the block's start, in µs;
        - ``rf_channels``: the transmit channels the RF waveform holds, one
          after another over one time base for a dynamic pTx pulse; 0 without
          RF;
        - ``rf_grad_constant``, ``rf_grad_level``: 1 where every instance of
          the block's position plays its RF pulse under one gradient,
          steady from the pulse's first sample to its last as
          ``pypulseqpp.Sequence.rf_gradients`` finds it, and the block
          carries no rotation, so the scanner may move the excitation by a
          carrier offset; and ``(blocks, 3)``, that gradient along x, y and z
          over the amplitude of the event playing it there;
        - ``rf_freq_variable``, ``rf_freq_mean_hz``: 1 where the repetitions
          play the RF pulse at the block's position within the repetition at
          more than one frequency offset, the slices of a stack, more than
          0.5 Hz apart; and the mean offset over them, in Hz, the
          field-of-view offset included: the centre of the positioned stack,
          at which the receive-gain prescan plays the pulse. 0 without RF;
        - ``gradient_hz_per_m``: ``(blocks, 3)``, the amplitude along the
          logical x, y and z axes: the factor on the shape of the gradient
          event, or on the wave, the block plays there, each normalised to a
          largest magnitude of one;
        - ``wave``: the wave the block plays, as indexed by the
          subsequence's ``waves`` in :func:`segmentation`, or -1 for a block that
          plays its gradient events as they are. A block plays one at every
          segment position where an instance carries a rotation other than
          the identity, or plays a gradient definition or shape other than
          the one the position's events are prepared with: its gradient
          events combined and turned by its rotation, so that the
          prescription's rotation is the only one the scanner applies;
        - ``norot``, ``nopos``: the block's NOROT and NOPOS flags;
        - ``adc``, ``adc_freq_hz``, ``adc_phase_rad``: whether the block
          acquires, and its frequency and phase offsets;
        - ``adc_delay_us``, ``adc_dwell_ns``, ``adc_samples``: the ADC delay
          from the block's start, dwell time and sample count; 0 without ADC;
        - ``trid``: the TRID group in force, 0 when ungrouped;
        - ``trigger_channel``, ``trigger_delay_us``, ``trigger_duration_us``:
          the Pulseq channel code of the output trigger the block fires (1
          ``osc0``, 2 ``osc1``, 3 ``ext1``), its delay from the block's start
          and its duration, in µs; -1, 0 and 0 where it fires none;
        - ``rf_shim``, ``rf_shim_span``: the complex weight per transmit
          channel of every RF shim played, concatenated in play order, and
          ``(blocks, 2)``, the start and stop of each block's weights in it;
          an empty span for a block without one.

        With ``waveforms``, also:

        - ``rf_center_us``: the time of the RF centre the design records, from
          the block's start, in µs; NaN without RF;
        - ``rf_time_us``, ``rf_waveform_hz``: the samples of every played RF
          pulse, or the corners of one given at time points, concatenated in
          play order: their times from the block's start, in µs, and the
          instance's amplitude times the magnitude shape and ``exp(i phase)``
          of the phase shape its definition carries, complex, in Hz. The
          pulse plays each sample turned by the phase offset and advancing at
          the frequency offset from its start. The channels of a pTx pulse
          follow one another, each over the one time base;
        - ``rf_span``: ``(blocks, 2)``, the start and stop of each block's
          RF in those arrays; empty without RF;
        - ``gradient_time_us``, ``gradient_waveform_hz_per_m``: the corners of
          every played gradient, concatenated in play order: their times from
          the block's start, in µs, and the gradient there, the amplitude
          times the shape or wave the instance plays. A waveform on the
          gradient raster holds its end values over the half raster
          intervals before its first sample and after its last. A rotated
          wave takes the corners of every gradient event it combines, or the
          raster centres across them when one is an arbitrary gradient on
          the raster;
        - ``gradient_span``: ``(blocks, 3, 2)``, the start and stop of each
          block's gradient along x, y and z in those arrays; empty without
          one;
        - ``adc_phase_modulation_rad``: the phase modulation of every played
          readout, one phase per sample in radians, concatenated in play
          order; the receiver phase of a sample is the ADC phase offset, plus
          its frequency offset times the time since the ADC's start, plus
          this. Empty for a cache converted here;
        - ``adc_modulation_span``: ``(blocks, 2)``, the start and stop of each
          block's modulation in that array; empty without one.

    Raises
    ------
    ValueError
        If the cache cannot be loaded.
    RuntimeError
        With ``waveforms``, if a block's gradient holds another number of
        samples than the segment position it plays at is prepared with, or
        its wave more points than that position reserves.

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
    >>> path = Path(sequences.write(Path(directory.name) / "gre.seq", seq)[0])
    >>> cache = ir.convert(path, system)
    >>> played = ir.played_blocks(path)
    >>> int(played["adc"].sum()), int(played["adc_samples"].max())
    (8, 64)
    >>> directory.cleanup()
    """
    seq_path = Path(seq_path)
    return require("play_cache")(
        str(cache_path(seq_path, cache_ext)), seq_path.stat().st_size, waveforms
    )


def _payload(
    seq_path: Path,
    system: pp.Opts,
    verify_signature: bool,
    fov_offset: Sequence[float] | None = None,
    designed: list[tuple[Path, pp.Sequence]] | None = None,
) -> list[dict[str, Any]]:
    """Read the chain and return each file's libraries, in play order, prescribed to ``fov_offset``.

    The gradient area the offset's phases follow is counted from the start of
    the chain, so magnetization coherent across a file boundary keeps its
    phase.

    A file the reader refuses raises ``ValueError``, whatever the reader
    itself raised.
    """
    chain_read = (
        designed if designed is not None else _read_chain(seq_path, verify_signature)
    )
    transform = None if fov_offset is None else _translation(fov_offset)
    payload = []
    for _, sequence in chain_read:
        if transform is not None:
            transform.apply_to_sequence(sequence, in_place=True)
        payload.append(conversion_payload(sequence, system))
    return payload


def _read_chain(
    seq_path: Path, verify_signature: bool
) -> list[tuple[Path, pp.Sequence]]:
    """Read the ``NextSequence`` chain; a file the reader refuses raises ``ValueError``."""
    try:
        return read_chain(seq_path, verify=verify_signature)
    except RuntimeError as failure:
        raise ValueError(f"cannot read {seq_path}: {failure}") from failure
