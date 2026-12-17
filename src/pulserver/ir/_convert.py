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
    """Numerical formats and scaling factors for a scanner-specific IR cache.

    For an integer-based sequencer, IR conversion stores pre-scaled integers
    so the interpreter need not convert them at execution. Each quantity
    defaults to a floating-point value in SI units. Integer steps are
    machine-specific and supplied with the scanner limits.

    Attributes
    ----------
    grad_sample, grad_amplitude, rf_sample, rf_amplitude, rf_phase, rf_frequency
        Storage format and integer step of gradient samples and amplitudes,
        RF samples and amplitudes, RF phase and RF frequency offset.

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
    """Rules for grouping the blocks of a repetition into virtual segments.

    A virtual segment contains consecutive blocks that can be prepared
    once by the interpreter and executed as segment instances. Boundaries
    are permitted only at joins where all gradients are within
    :attr:`boundary_gradient_hz_per_m` of zero, at the last such join
    between a readout and the next RF pulse. The default supports an
    interpreter that sets gradients at segment start. An interpreter able
    to start a segment under a gradient can specify a larger threshold.

    Attributes
    ----------
    boundary_gradient_hz_per_m
        Maximum absolute gradient amplitude at a boundary, in Hz/m.
    split_by_pulses, split_by_readouts
        Create separate virtual segments for different RF or ADC events,
        respectively.
    split_navigators
        Place a navigator readout in a separate virtual segment.
    split_edge_delays
        Allow a pure delay to form a separate waiting segment.

    Notes
    -----
    - Preparation, excitation and refocusing pulses from the start of a
      repetition (or first RF pulse following a readout) to the next readout
      form one segment together with that readout.
    - A change in the ``NOROT`` or ``PMC`` label requires a boundary because
      the interpreter sets one prescription rotation per segment instance.
      Conversion fails if the gradient at that join exceeds the threshold.
    - Packed sections delimited by ``PACK_START`` and ``PACK_END``
      (``pypulseqpp.Sequence.pack_sections``) require boundaries at their
      start and end, subject to the same gradient condition. Internal
      boundaries, including changes in ``NOROT`` or ``PMC``, are not
      permitted; pure delays remain internal. A pure delay immediately
      after the packed section that does not constitute a separate waiting
      segment forms the quiet tail, as for any other segment.
    - ``split_by_pulses`` and ``split_by_readouts`` preserve existing
      boundaries: different block definitions at corresponding positions
      (duration, RF, gradient or ADC) create segment variants.
      ``split_navigators`` and ``split_edge_delays`` add boundaries.
    - With ``split_edge_delays`` and a :class:`SequencerTiming`, each pure
      delay of at least :attr:`SequencerTiming.shortest_wait_segment_us`
      forms a waiting segment irrespective of its position. Shorter delays
      remain in the surrounding segment. Without sequencer timing, pure
      delays at segment edges form separate waiting segments. An input-trigger
      wait forms a waiting segment anywhere in the first case, and at an edge
      in the second. Interpreters requiring transmit-to-receive switching
      time at every boundary may disable this rule to minimize segment count.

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
    """Waveform-memory capacity and loading constraints of a scanner sequencer.

    Corresponds to the C library's ``pulseg_wave_budget``.
    :func:`convert` computes a waveform layout for the supplied budget.
    The scanner rejects an IR cache converted for a different budget.

    Attributes
    ----------
    max_samples
        Gradient waveform-memory capacity in samples per axis.
    raster_us
        Scanner gradient raster in µs per sample.
    load_us_per_sample
        Time to sample and load one point on one axis, in µs; 0 disables
        loading-time verification.
    headroom
        Fraction of execution time available for loading.
    slots
        Ring-buffer slots per segment position in the streamed layout (at
        least 2); one more than the maximum instance loading look-ahead.

    Raises
    ------
    ValueError
        If raster or headroom is not positive, memory capacity or loading
        time is negative, or the slot count is below two.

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
    """Scanner sequencer timing constraints for segment instances.

    Corresponds to the C library's ``pulseg_sequencer_timing``. The
    sequencer inserts ``gap_us`` after each segment instance, outside
    the block durations, and ``tail_us`` after the blocks of a non-delay
    instance. Conversion must preserve the timing in the sequence file
    under these constraints (:func:`convert``).

    Attributes
    ----------
    gap_us
        Time between segment instances, in µs.
    tail_us
        Duration after the blocks of a non-delay instance, in µs.
    min_wait_us
        Minimum duration of a pure-delay wait, in µs.
    raster_us
        Timing raster for waits, in µs.
    rf_tail_us, adc_tail_us, trigger_tail_us
        Sequencer busy time after an RF pulse, readout or digital output,
        respectively, in µs.
    quiet_margin_us
        Minimum quiet tail after early termination, in µs; a negative
        value (default) disables early termination.

    Raises
    ------
    ValueError
        If a required time is negative, the raster is not positive, or the gap
        or tail is not a multiple of the raster.

    Notes
    -----
    - With non-negative ``quiet_margin_us``, the sequencer may end a segment
      early within its quiet tail (the time from the last event to the segment
      end). The reduction is the quiet tail minus the margin, rounded to the
      raster and capped at ``gap_us + tail_us``.
    - RF, ADC and digital-output event ends include their respective busy
      times ``rf_tail_us``, ``adc_tail_us`` and ``trigger_tail_us``.
    - A pure delay without an input-trigger wait compensates for its own gap
      and any uncompensated gap of the preceding instance, shortening the
      wait but preserving at least ``min_wait_us``.
    - Conversion fails unless each gap can be accommodated in the preceding
      segment's quiet tail or following pure delay. Conversion also fails if
      a digital output remains busy beyond the blocks of its instance.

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
        """Minimum quiet tail before an immediately following segment, in µs.

        The duration is ``gap_us + tail_us + quiet_margin_us``, measured from
        the latest gradient end, RF end plus RF busy time, readout end plus ADC
        busy time and digital output end plus trigger busy time. Only sequencers
        with early termination can compensate for the gap within this tail.
        """
        return self.gap_us + self.tail_us + max(self.quiet_margin_us, 0)

    @property
    def shortest_wait_segment_us(self) -> int:
        """Minimum pure-delay duration forming a separate waiting segment, in µs.

        The sum ``min_wait_us + 2 * gap_us + tail_us`` accommodates the
        minimum wait, its own gap, and the gap and tail of a preceding instance
        without a quiet tail.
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
    label_column_map : Sequence[int], default=(0, 1, 2)
        Label state indices of the three readout label columns, as for
        :func:`convert`.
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
    """Return the files of a Pulseq NextSequence chain in acquisition order.

    Parameters
    ----------
    seq_path : Path | str
        First file of the sequence chain.

    Returns
    -------
    list of Path

    Raises
    ------
    FileNotFoundError
        If a sequence-chain file does not exist.
    ValueError
        If the chain references a previously encountered file, forming a cycle.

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
    """Convert a Pulseq sequence chain into a segmented IR cache.

    Read the ``NextSequence`` chain as the subsequences of one scan, apply
    the requested field-of-view translation using ``prescribe``, segment
    the sequences according to ``grouping``, and write the adjacent
    IR cache, replacing an existing cache. The input files are in the
    logical frame. The interpreter, not conversion, applies the prescription
    rotation after each block's rotation.

    Parameters
    ----------
    seq_path : Path | str
        Text or binary Pulseq file.
    system : pypulseqpp.Opts
        Limits and rasters for sequence segmentation and conversion.
    fov_offset : Sequence[float], default=None
        Field-of-view centre translation along logical readout, phase and slice
        axes, in metres; ``None`` preserves the designed position.
    vendor : int, default=0
        ``PULSEG_VENDOR_*`` code; 0 is vendor-neutral.
    label_column_map : Sequence[int], default=(0, 1, 2)
        Pulseq label indices for the three ADC label columns: 0 SLC, 1 PHS,
        2 REP, 3 AVG, 4 SEG, 5 SET, 6 ECO, 7 PAR, 8 LIN, 9 ACQ.
    cache_ext : str, default='.pseg'
        Extension of the IR cache file, including the dot.
    verify_signature : bool, default=True
        Reject a file with a signature mismatch. Files without a signature
        are accepted in either case.
    sar_ratios : Sequence[``SarRatio``], default=None
        SAR ratios per file, stored by subsequence; zero if omitted.
    spl_levels : Sequence[``SplLevels``], default=None
        Sound pressure levels per file, stored by subsequence (0 dB without
        gradients); -1 if omitted.
    profile : pulserver.ir.VendorProfile, default=None
        Numerical representation of cached quantities; SI floating-point
        values if omitted.
    grouping : pulserver.ir.Grouping, default=None
        Rules for grouping a repetition into virtual segments; defaults to
        ``Grouping()``.
    timing : pulserver.ir.SequencerTiming, default=None
        Scanner sequencer timing; conversion fails if segment timing cannot
        be preserved. No such check when omitted.
    wave_budget : pulserver.ir.WaveBudget, default=None
        Waveform-memory constraints for :func:`plan_waves`; ``None``
        uses a resident layout.
    designed : list[tuple[Path, pypulseqpp.Sequence]], default=None
        In-memory ``(path, sequence)`` pairs for segmentation in place of
        file input.

    Returns
    -------
    Path
        IR cache file.

    Raises
    ------
    ValueError
        If a file cannot be read, verified or segmented; file rasters or
        timings do not match system rasters; the length of the SAR or SPL
        results differs from the chain length; neither waveform-memory
        layout fits or can be loaded in time; or sequencer timing cannot
        be preserved. Raster diagnostics name the block; sequencer timing
        diagnostics identify the segment, its final block, the end of its
        last event and the missing quiet time. A digital output extending
        beyond its segment identifies its block and segment.
    OSError
        If no cache was written.

    Notes
    -----
    - RF vendor statistics are initialized to zero. The vendor tag identifies
      the compatible reader build.
    - Sampled RF pulses and arbitrary gradients are resampled onto the
      scanner rasters, using the design's interpolation at raster-interval
      centres. RF pulses specified by time points and extended trapezoids
      retain their corner times, expressed in scanner raster units.
      Each file raster must be an integer multiple or fraction of its
      system raster; event locations, block ends and corner times must
      be representable on the corresponding system raster.
    - ADC phase modulation is not stored in the IR cache. The reconstruction
      proxy calculates additional readout phase modulation due to the
      prescription offset, beyond frequency and phase offsets, from the
      sequence and offset and applies it to the acquired samples
      (:class:`~pulserver.proxy.SequenceTable`).
    - Given sequencer timing, a pure delay of at least
      :attr:`SequencerTiming.shortest_wait_segment_us` forms a waiting segment.
      Each non-delay instance must accommodate the gap in its quiet tail
      (at least ``gap_us + tail_us + quiet_margin_us`` after the last event
      including the relevant busy time), or the following pure delay must
      compensate for the remaining gap while preserving ``min_wait_us``.
      A digital output extending its busy time beyond the instance causes
      conversion to fail.
    - Without a waveform budget, all waveforms are stored concurrently at
      the gradient raster of ``system``.
    - With ``designed``, supplied sequences are segmented without reading or
      verifying their files, and are translated in place to ``fov_offset``.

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
    """Return sequence-chain segmentation, including subsequences, segments and readouts.

    A cache is loaded only when its recorded size matches the file size.
    Returned subsequence and segment fields are described in Notes.

    Parameters
    ----------
    seq_path : Path | str
        Text or binary Pulseq file, first in its ``NextSequence`` chain.
    system : pypulseqpp.Opts
        Limits and rasters for segmentation; unused when ``cache_ext``
        selects an existing cache.
    cache_ext : str, default=None
        Adjacent cache extension (including the dot). Loads the cache
        instead of the chain; only vendor-neutral caches are supported.
    label_column_map : Sequence[int], default=(0, 1, 2)
        Three ADC label-state indices, as in :func:`convert`; unused with
        ``cache_ext``.

    Returns
    -------
    dict[str, Any]
        ``num_subsequences``, ``num_segments``, ``max_adc_samples``,
        ``total_readouts``, ``total_duration_us`` (µs), ``subsequences``, ``segments``.

    Raises
    ------
    ValueError
        If the sequence file cannot be read or the cache cannot be loaded.

    Notes
    -----
    Each subsequence reports:

    - ``rf``: unique RF definitions, with flip angle in degrees at the
      highest instance amplitude (``pypulseqpp.Sequence.rf_flip_angles``);
      half-peak spectral bandwidth, number of bands, each band's frequency
      offset from the carrier, and the widest bandwidth in Hz
      (``pypulseqpp.calc_rf_bandwidth``). ``b1sq_integral_s`` is the integral
      of the squared peak-normalized RF envelope, in s, calculated as the
      pulse energy divided by its peak power (``pypulseqpp.calc_rf_power``).
      Spectra and integrals are summed over transmit channels for dynamic
      pTx pulses.
    - ``vop_sar_ratio``, ``vop_global_sar_ratio``, ``spl_peak_db``,
      ``spl_average_dba``: values recorded in the cache (0, 0, -1 and -1
      when the sequence chain is segmented from input files).
    - ``readout_labels``: the three label states selected by
      ``label_column_map`` at each readout, in acquisition order.
    - ``waves``: waveforms of the subsequence, indexed as in
      :func:`played_blocks``, with point count and maximum absolute amplitude
      per axis relative to the largest constituent gradient event.
    - ``grad_raster_us``: system gradient raster for resampling, in µs.

    Each segment reports its duration, block count and first block index,
    pure-delay and navigator status, and ``has_trigger`` and
    ``trigger_channel`` (whether an instance waits for an input trigger and
    its Pulseq input channel code: 1 for ``physio1``, 2 for ``physio2``,
    otherwise -1).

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
    """Read the blocks of a sequence chain in scanner execution order.

    The C library used by the scanner loads the cache and traverses its execution
    stream with the playout cursor. This build accepts only vendor-neutral caches
    whose recorded sequence file size matches the actual file.

    Parameters
    ----------
    seq_path : Path | str
        Path to the first sequence file in the chain, alongside its cache.
    cache_ext : str, default='.pseg'
        Cache file extension, including the leading dot.
    waveforms : bool, default=False
        Include RF and gradient waveform samples or corners, and ADC modulation.

    Returns
    -------
    dict[str, ndarray]
        Arrays indexed by block in execution order, as described in Notes.

    Raises
    ------
    ValueError
        If the cache cannot be loaded.
    RuntimeError
        With ``waveforms``, if event sample counts do not match the prepared
        segment position or a wave exceeds the number of points reserved for it.

    Notes
    -----
    The returned dictionary contains the following arrays, with one entry per
    played block unless otherwise stated:

    - ``subsequence``, ``segment``: indices of the sequence file in the chain and
      the segment in its cache.
    - ``duration_us``: block duration in µs.
    - ``rf_amp_hz``, ``rf_freq_hz``, ``rf_phase_rad``: RF amplitude (gamma B1),
      frequency offset and phase offset. Offsets in ppm are converted at the
      field strength used to generate the cache. Zero without RF.
    - ``rf_use``: ``PULSEG_RF_USE_*`` code, including 1 for excitation and 2 for
      refocusing. If the sequence does not specify the use, pypulseqpp detects it
      when reading the chain. For a cached RF event without a use code, flip
      angles from 162 to 198 degrees identify refocusing pulses; other angles
      identify excitation pulses. Zero without RF.
    - ``rf_delay_us``: RF delay from the start of the block, in µs.
    - ``rf_channels``: number of transmit channels. In a dynamic pTx pulse the
      channel waveforms are stored consecutively on a shared time base. Zero
      without RF.
    - ``rf_grad_constant``, ``rf_grad_level``: the flag is 1 if every instance of
      this segment position plays RF under a common gradient that remains constant
      from the first to the last RF sample (as determined by
      ``pypulseqpp.Sequence.rf_gradients``), and the block carries no rotation.
      The scanner can then shift the excitation by adjusting the RF carrier
      frequency. The level array, of shape ``(blocks, 3)``, gives the gradient
      along x, y and z relative to the amplitude of the corresponding event.
    - ``rf_freq_variable``, ``rf_freq_mean_hz``: the flag is 1 if the RF frequency
      offsets at the corresponding position across repetitions differ by more
      than 0.5 Hz (e.g. slices in a stack). The mean offset in Hz includes the
      field-of-view offset, corresponding to the stack centre used for the
      receive-gain prescan. Zero without RF.
    - ``gradient_hz_per_m``: array of shape ``(blocks, 3)`` giving gradient
      amplitude on the logical x, y and z axes. Each value scales an event shape
      or wave normalised to unit peak magnitude.
    - ``wave``: index into the subsequence's ``waves`` in :func:`segmentation`,
      or -1 if the block uses the original gradient events. A position uses
      waves if any instance has a non-identity rotation or a different gradient
      definition or shape from the prepared events. A wave combines and rotates
      the events in advance, leaving only prescription rotation for the scanner.
    - ``norot``, ``nopos``: NOROT and NOPOS flags of the block.
    - ``adc``, ``adc_freq_hz``, ``adc_phase_rad``: whether the block acquires
      data, and the ADC frequency and phase offsets.
    - ``adc_delay_us``, ``adc_dwell_ns``, ``adc_samples``: ADC delay from the
      block start, dwell time and sample count. Zero without ADC.
    - ``trid``: active TRID group, or 0 if ungrouped.
    - ``trigger_channel``, ``trigger_delay_us``, ``trigger_duration_us``: Pulseq
      output trigger channel code (1 ``osc0``, 2 ``osc1``, 3 ``ext1``), delay
      from the block start and duration in µs. Respectively -1, 0 and 0 if no
      output trigger is fired.
    - ``rf_shim``, ``rf_shim_span``: complex transmit-channel weights for all RF
      shims, concatenated in execution order, and a ``(blocks, 2)`` array of
      start and stop indices into those weights. Empty span without a shim.

    With ``waveforms=True``, the dictionary also contains:

    - ``rf_center_us``: design-specified RF centre time relative to the start of
      each block, in µs. NaN without RF.
    - ``rf_time_us``, ``rf_waveform_hz``: RF samples (or corners for pulses
      defined at explicit time points), concatenated in execution order. Times
      are relative to the start of each block, in µs; complex waveform values
      are the instance amplitude times the magnitude shape and ``exp(i phase)``
      of the event's phase shape, in Hz. During playout, the phase offset rotates
      each sample and the frequency offset advances its phase from the start of
      the pulse. Channels of a pTx pulse are concatenated on a shared time base.
    - ``rf_span``: array of shape ``(blocks, 2)`` giving start and stop indices
      for the RF waveform of each block. Empty without RF.
    - ``gradient_time_us``, ``gradient_waveform_hz_per_m``: gradient corners,
      concatenated in execution order. Times are relative to the block start,
      in µs; gradient values are instance amplitudes times event shapes or waves.
      Raster-sampled waveforms hold their end values over the half raster
      intervals before the first and after the last sample. A rotated wave
      combines the corners of its source events, or uses raster centres if any
      source is an arbitrary gradient on the raster.
    - ``gradient_span``: array of shape ``(blocks, 3, 2)`` giving start and stop
      indices for each block and logical gradient axis. Empty without gradient.
    - ``adc_phase_modulation_rad``: readout phase modulation in radians,
      concatenated in execution order, one value per ADC sample. The receiver
      phase also includes the ADC phase offset and the phase accumulated at its
      frequency offset since ADC start. Empty for caches converted here.
    - ``adc_modulation_span``: array of shape ``(blocks, 2)`` giving start and
      stop indices for each block's phase modulation. Empty without modulation.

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
