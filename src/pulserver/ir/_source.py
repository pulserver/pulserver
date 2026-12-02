"""Event, shape and specification libraries of a sequence, read from pypulseqpp for the IR conversion."""

from __future__ import annotations

__all__ = [
    "SequenceLibraries",
    "Shape",
    "SpecificationLibraries",
    "conversion_payload",
    "sequence_libraries",
    "specification_libraries",
]

from dataclasses import dataclass
from typing import Any

import numpy as np
import pypulseqpp as pp
from numpy.typing import NDArray

from .._accelerators import require

#: Use tag of an RF event, as a Pulseq file writes it. A pulse the file does
#: not label is 0, which is what a reader that switches on the tag treats as
#: "unknown"; "undefined" is what pypulseqpp calls the same thing.
_RF_USE = {
    "": 0,
    "undefined": 0,
    "excitation": 1,
    "refocusing": 2,
    "inversion": 3,
    "saturation": 4,
    "preparation": 5,
    "other": 6,
}

_TRAPEZOID = 0
_ARBITRARY = 1

#: Bands an RF spectrum row has room for, as the cache stores them.
MAX_BANDS = 8

#: Flags the IR keeps per block, in the order of the payload's block_flags
#: columns.
_BLOCK_FLAGS = ("NOROT", "NOPOS", "PMC", "NAV", "TRID", "NOPRESCAN")

#: Labels the IR records per readout, in the order of the converter's label
#: state, which label_column_map indexes.
_READOUT_LABELS = (
    "SLC",
    "PHS",
    "REP",
    "AVG",
    "SEG",
    "SET",
    "ECO",
    "PAR",
    "LIN",
    "ACQ",
    "OFF",
)

#: Label ids the raw library rows carry. Past ACQ these are the scanner
#: converter's own numbering, which is not pypulseqpp's: a file names its
#: labels, so only the number they are held under differs.
LABEL_IDS = {
    "SLC": 1,
    "SEG": 2,
    "REP": 3,
    "AVG": 4,
    "SET": 5,
    "ECO": 6,
    "PHS": 7,
    "LIN": 8,
    "PAR": 9,
    "ACQ": 10,
    "NAV": 11,
    "REV": 12,
    "SMS": 13,
    "REF": 14,
    "IMA": 15,
    "NOISE": 16,
    "PMC": 17,
    "NOROT": 18,
    "NOPOS": 19,
    "NOSCL": 20,
    "ONCE": 21,
    "TRID": 22,
    "OFF": 23,
}

#: Kind each extension specification is, as the converter numbers the kinds.
_EXTENSION_KINDS = {
    "TRIGGERS": 1,
    "ROTATIONS": 2,
    "LABELSET": 3,
    "LABELINC": 4,
    "RF_SHIMS": 5,
    "DELAYS": 6,
}


#: Hint a soft delay names, as a Pulseq file numbers it; anything else is -1.
_HINTS = {
    "TE": 1,
    "TR": 2,
    "TI": 3,
    "ESP": 4,
    "RECTIME": 5,
    "T2PREP": 6,
    "TE2": 7,
}


#: The layout of ``pypulseqpp.io.SequenceLibraries`` this module reads.
_LAYOUT = 1


@dataclass(frozen=True)
class Shape:
    """One entry of the shape library.

    Attributes
    ----------
    num_uncompressed_samples
        Samples :attr:`samples` stands for.
    samples
        As pypulseqpp stores the shape: run-length encoded on its derivative
        when there are fewer values than samples, the samples themselves when
        there are as many.
    """

    num_uncompressed_samples: int
    samples: NDArray[np.float64]


@dataclass(frozen=True)
class SequenceLibraries:
    """The libraries of one sequence, in the layout the IR conversion keys on.

    Event and shape ids are the sequence's own, so a row's position is the id
    a block names and row 0 is id 1. Every row the sequence holds is here,
    played or not. An arbitrary gradient sampled every half raster plays its
    raster-centre samples, which are appended to the shapes as a shape of
    their own.

    Attributes
    ----------
    blocks : NDArray[np.float64]
        ``(N, 7)``: duration in block-duration rasters, then the rf, gx, gy,
        gz, adc and extension ids, 0 for an event the block does not play.
    rf : NDArray[np.float64]
        ``(R, 10)``: amplitude in Hz; the magnitude, phase and time shape ids;
        centre and delay in µs; the frequency and phase ppm offsets; the
        frequency offset in Hz and the phase offset in rad.
    rf_use : NDArray[np.int32]
        ``(R,)``: 0 unknown, 1 excitation, 2 refocusing, 3 inversion,
        4 saturation, 5 preparation, 6 other.
    rf_spectra : NDArray[np.float64]
        ``(R, 3 + MAX_BANDS)``: bandwidth in Hz, number of bands, widest band's
        bandwidth in Hz, then each band's offset from the carrier in Hz, as
        ``pypulseqpp.calc_rf_bandwidth`` measures them; unused offsets are 0,
        and so is every row whose shapes no block plays at a nonzero amplitude.
    rf_flip_deg : NDArray[np.float64]
        ``(R,)``: each row's flip angle in degrees, as
        ``pypulseqpp.Sequence.rf_flip_angles`` gives it.
    rf_channels : NDArray[np.int32]
        ``(R,)``: the transmit channels each row holds, as
        ``pypulseqpp.Sequence.rf_channels`` counts them.
    rf_b1sq_integral : NDArray[np.float64]
        ``(R,)``: the integral of each row's squared envelope scaled to unit
        peak, in s: ``pypulseqpp.calc_rf_power``'s energy over its peak power,
        both summed over the channels; 0 for every row whose shapes no block
        plays at a nonzero amplitude.
    grad : NDArray[np.float64]
        ``(G, 7)``, by type in column 0. A trapezoid (0): amplitude in Hz/m,
        rise, flat and fall times in µs, delay in µs. An arbitrary gradient
        (1): amplitude in Hz/m, the waveform's first and last values in Hz/m,
        the waveform and time shape ids, delay in µs.
    grad_statistics : NDArray[np.float64]
        ``(G, 3)``: the steepest slew rate in Hz/m/s, and the integrals of the
        squared gradient in (Hz/m)^2 s and of the squared slew rate in
        (Hz/m/s)^2 s, of the waveform each row plays, as
        ``pypulseqpp.Sequence.gradient_statistics`` measures them.
    adc : NDArray[np.float64]
        ``(A, 8)``: sample count; dwell in ns; delay in µs; the frequency and
        phase ppm offsets; the frequency offset in Hz; the phase offset in
        rad; 0 for the phase modulation shape id. The cache carries no phase
        modulation, and the shapes only it names are empty.
    rf_definitions, grad_definitions, adc_definitions : NDArray[np.int32]
        ``(R,)``, ``(G,)``, ``(A,)``: the definition each row was
        deduplicated onto, counted from 1, as
        ``pypulseqpp.Sequence.event_definitions`` gives them. Rows sharing a
        definition play the same thing at different amplitudes, offsets or
        phases, so waveform memory is materialised once per definition.
    block_definitions : NDArray[np.int32]
        ``(N,)``: the definition each block was deduplicated onto, counted
        from 1. The ADC does not enter it, so a preparation shot playing an
        imaging shot's gradients with the digitiser off shares the shot's
        definition; a block carrying a trigger is never a plain wait.
    shapes : tuple[Shape, ...]
        Indexed by shape id minus one.
    """

    blocks: NDArray[np.float64]
    rf: NDArray[np.float64]
    rf_use: NDArray[np.int32]
    rf_spectra: NDArray[np.float64]
    rf_flip_deg: NDArray[np.float64]
    rf_channels: NDArray[np.int32]
    rf_b1sq_integral: NDArray[np.float64]
    grad: NDArray[np.float64]
    grad_statistics: NDArray[np.float64]
    adc: NDArray[np.float64]
    rf_definitions: NDArray[np.int32]
    grad_definitions: NDArray[np.int32]
    adc_definitions: NDArray[np.int32]
    block_definitions: NDArray[np.int32]
    shapes: tuple[Shape, ...]


def sequence_libraries(sequence: Any) -> SequenceLibraries:
    """Read one ``pypulseqpp.Sequence`` into the libraries the IR conversion keys on.

    Raises
    ------
    ValueError
        If pypulseqpp exports its tables in another layout, or an ADC's phase
        modulation has not one phase per sample.
    """
    return _sequence_libraries(sequence, _tables(sequence))


@dataclass(frozen=True)
class SpecificationLibraries:
    """The specification tables of a sequence, indexed by its ids.

    Row 0 is id 1, as in :class:`SequenceLibraries`, and every row the
    sequence holds is here.

    Attributes
    ----------
    rotations : NDArray[np.float64]
        ``(R, 4)``: the quaternion turning the block's gradients.
    triggers : NDArray[np.float64]
        ``(T, 4)``: control code, channel code, delay in µs, duration in µs.
    rf_shims : tuple[NDArray[np.float64], ...]
        Per row, magnitude and phase alternating, one pair per transmit
        channel; phase in rad.
    soft_delays : NDArray[np.float64]
        ``(S, 4)``: the delay's number, offset in µs, factor, and the id of
        the hint it names; -1 for a hint the format does not number.
    labelset, labelinc : NDArray[np.float64]
        ``(L, 2)``: the value and the label it applies to, numbered as
        :data:`LABEL_IDS` numbers it; -1 for a label it does not number.
    referenced : dict[str, tuple[int, ...]]
        Per table, the ids some block's chain points at.
    """

    rotations: NDArray[np.float64]
    triggers: NDArray[np.float64]
    rf_shims: tuple[NDArray[np.float64], ...]
    soft_delays: NDArray[np.float64]
    labelset: NDArray[np.float64]
    labelinc: NDArray[np.float64]
    referenced: dict[str, tuple[int, ...]]


def specification_libraries(sequence: Any) -> SpecificationLibraries:
    """Read the specification tables of a sequence and the rows its chains name."""
    return _specification_libraries(_tables(sequence))


def conversion_payload(
    sequence: Any, system: pp.Opts, *, spectra: bool = True
) -> dict[str, Any]:
    """Everything one sequence file contributes to a conversion.

    The libraries, the specification tables and the chain rows that link a
    block to them, in the layout a parsed file holds: times in µs, fields of
    view in cm, rasters in µs. The chain rows are the sequence's own, and
    each block names the head of its chain. The block table, the ADC rows and
    the event definitions are pypulseqpp's own, with a map from each library
    id to the played rows; the converter renumbers, converts and densifies
    them per block natively.

    RF and ADC frequency and phase offsets are absolute: the ppm offsets are
    resolved at the gamma and B0 of ``system`` by
    ``pypulseqpp.io.SequenceLibraries.absolute_offsets``, and the ppm columns
    are zero. The repetition the conversion segments is the one
    ``pypulseqpp.Sequence.repetition`` finds. Each block's rotation and shim,
    the flags in force at it, the gradient its RF pulse plays under and the
    labels at each readout are pypulseqpp's ``block_rotations``,
    ``block_shims``, ``evaluate_labels``, ``rf_gradients`` and
    ``label_blocks``; the conversion reads the chain rows for triggers alone.
    Without ``spectra``, no RF pulse's bandwidth, bands or power integral is
    measured, and the RF rows carry zero for them.

    Raises
    ------
    ValueError
        If pypulseqpp exports its tables in another layout, an ADC's phase
        modulation has not one phase per sample, the repetition does not
        start at the first block, or ``NumGainCalibrationReadouts`` ends
        inside a repetition.
    """
    tables = _tables(sequence)
    rasters = _system_rasters(sequence, system)
    problems = _off_raster(sequence, tables, rasters)
    if problems:
        raise ValueError("; ".join(problems))
    events = tables.blocks
    played_rf, rf_map = _played(events, (0,))
    played_grad, grad_map = _played(events, (1, 2, 3))
    _, adc_map = _played(events, (4,))
    shapes = _ShapeTable(tables.shapes)
    rf, rf_use, rf_spectra, rf_b1sq = _rf_library(
        sequence, tables, played_rf if spectra else played_rf[:0]
    )
    rf_offsets, adc_offsets = tables.absolute_offsets(system)
    rf[:, 8:10] = rf_offsets
    rf[:, 6:8] = 0.0
    grad = _grad_library(tables, shapes)
    _resample(sequence, tables, shapes, rasters, rf, played_rf, grad, played_grad)
    shapes.empty(_receiver_only(tables))
    interned = sequence.event_definitions()
    specifications = _specification_libraries(tables)
    declared = sequence.definitions
    repetition = _repetition_size(sequence)
    states = _block_states(sequence)
    calibrates = np.asarray(events)[:, 4] > 0
    calibrates &= np.broadcast_to(
        np.asarray(states["flag_labels"][_BLOCK_FLAGS.index("NOPRESCAN")]) == 0,
        calibrates.shape,
    )

    return {
        "version": [
            sequence.version_major,
            sequence.version_minor,
            sequence.version_revision,
        ],
        "rasters": [1e6 * raster for raster in rasters],
        "reserved": {
            "fov": [100.0 * value for value in _numbers(declared, "FOV", 3)],
            "matrix": _numbers(declared, "Matrix", 3),
            "nav_fov": [100.0 * value for value in _numbers(declared, "NavFOV", 3)],
            "nav_matrix": _numbers(declared, "NavMatrix", 3),
            "total_duration": _numbers(declared, "TotalDuration", 1)[0],
            "enable_pmc": int(_numbers(declared, "EnablePmc", 1)[0]),
            "num_gain_cal_readouts": _gain_calibration_readouts(
                declared, calibrates, repetition
            ),
            "enable_sar_burst_mode": int(
                _numbers(declared, "EnableSarBurstMode", 1)[0]
            ),
            "vop_sar_ratio": 0.0,
            "vop_global_sar_ratio": 0.0,
            "spl_peak_db": -1.0,
            "spl_average_dba": -1.0,
            "repetition_size": repetition,
            "prescan_only": int(_numbers(declared, "PrescanOnly", 1)[0]),
            "name": str(declared.get("Name", "")),
            "next_sequence": str(declared.get("NextSequence", "")),
        },
        "definitions": {name: _texts(value) for name, value in declared.items()},
        "block_events": events,
        "block_durations": tables.block_durations,
        "block_duration_raster": rasters[3],
        "rf_map": rf_map,
        "grad_map": grad_map,
        "adc_map": adc_map,
        "rf": rf[played_rf],
        "rf_use": rf_use[played_rf],
        "rf_spectra": rf_spectra[played_rf],
        "rf_flip_deg": np.asarray(sequence.rf_flip_angles(), dtype=np.float64)[
            played_rf
        ],
        "rf_channels": np.asarray(sequence.rf_channels(), dtype=np.int32)[played_rf],
        "rf_b1sq_integral": rf_b1sq[played_rf],
        "grad": grad[played_grad],
        "grad_statistics": _grad_statistics(sequence)[played_grad],
        "adc": tables.adc,
        "adc_offsets": adc_offsets,
        "shape_sizes": [shape.num_samples for shape in tables.shapes],
        "rf_definitions": interned.rf,
        "grad_definitions": interned.gradient,
        "adc_definitions": interned.adc,
        "block_definitions": sequence.block_definitions(),
        "shapes": [
            (shape.num_uncompressed_samples, shape.samples)
            for shape in shapes.entries()
        ],
        "extensions": np.asarray(tables.extensions, dtype=np.float64).reshape(-1, 3),
        "extension_map": _extension_map(tables),
        "triggers": specifications.triggers,
        "rotations": specifications.rotations,
        "labelset": specifications.labelset,
        "labelinc": specifications.labelinc,
        "soft_delays": specifications.soft_delays,
        "rf_shims": list(specifications.rf_shims),
        **states,
    }


# %% private module subroutines


def _tables(sequence: Any) -> Any:
    tables = sequence.libraries()
    if tables.layout != _LAYOUT:
        raise ValueError(
            f"pypulseqpp exports its libraries in layout {tables.layout}; the IR "
            f"conversion reads layout {_LAYOUT}"
        )
    return tables


def _micro(seconds: Any) -> Any:
    return np.rint(np.asarray(seconds, dtype=np.float64) * 1e6)


def _sequence_libraries(sequence: Any, tables: Any) -> SequenceLibraries:
    blocks = np.zeros((tables.blocks.shape[0], 7), dtype=np.float64)
    blocks[:, 0] = np.rint(tables.block_durations / sequence.block_duration_raster)
    blocks[:, 1:] = tables.blocks

    shapes = _ShapeTable(tables.shapes)
    played, _ = _played(tables.blocks, (0,))
    rf, rf_use, rf_spectra, rf_b1sq = _rf_library(sequence, tables, played)
    grad = _grad_library(tables, shapes)
    grad_statistics = _grad_statistics(sequence)
    adc = _adc_library(tables)
    shapes.empty(_receiver_only(tables))
    adc[:, 7] = 0
    interned = sequence.event_definitions()
    return SequenceLibraries(
        blocks,
        rf,
        rf_use,
        rf_spectra,
        np.asarray(sequence.rf_flip_angles(), dtype=np.float64),
        np.asarray(sequence.rf_channels(), dtype=np.int32),
        rf_b1sq,
        grad,
        grad_statistics,
        adc,
        np.asarray(interned.rf, dtype=np.int32),
        np.asarray(interned.gradient, dtype=np.int32),
        np.asarray(interned.adc, dtype=np.int32),
        np.asarray(sequence.block_definitions(), dtype=np.int32),
        shapes.entries(),
    )


class _ShapeTable:
    """pypulseqpp's shapes under its own ids, then the decimated shapes appended after them."""

    def __init__(self, exported: Any) -> None:
        self._exported = exported
        self._entries = [
            Shape(int(shape.num_samples), np.asarray(shape.data, dtype=np.float64))
            for shape in exported
        ]
        self._decimated: dict[int, int] = {}

    def samples(self, identifier: int) -> NDArray[np.float64]:
        """Return shape ``identifier``'s samples, decompressed."""
        if identifier <= len(self._exported):
            return np.asarray(
                self._exported[identifier - 1].decompressed(), dtype=np.float64
            )
        return self._entries[identifier - 1].samples

    def add(self, samples: NDArray[np.float64]) -> int:
        """Append a shape of ``samples`` and return its id."""
        values = np.asarray(samples, dtype=np.float64)
        self._entries.append(Shape(values.size, values))
        return len(self._entries)

    def raster_centres(self, identifier: int, exported: Any) -> int:
        """Return the id of shape ``identifier``'s samples at the raster centres.

        The shape is sampled every half raster from the first raster centre,
        so the raster centres are its even samples.
        """
        if identifier not in self._decimated:
            samples = np.asarray(exported.decompressed(), dtype=np.float64)[0::2]
            self._entries.append(Shape(samples.size, samples))
            self._decimated[identifier] = len(self._entries)
        return self._decimated[identifier]

    def empty(self, identifiers: set[int]) -> None:
        """Replace the shapes with these ids by empty ones."""
        for identifier in identifiers:
            self._entries[identifier - 1] = Shape(0, np.zeros(0))

    def entries(self) -> tuple[Shape, ...]:
        return tuple(self._entries)


def _grad_statistics(sequence: Any) -> NDArray[np.float64]:
    measured = sequence.gradient_statistics()
    return np.stack(
        (measured.peak_slew, measured.energy, measured.slew_energy), axis=1
    ).reshape(-1, 3)


def _receiver_only(tables: Any) -> set[int]:
    """Return the shapes only ADC phase modulation names.

    The cache carries neither the modulation nor them.
    """
    modulation = np.asarray(tables.adc)[:, 7].astype(np.int64)
    named = _present(modulation[modulation > 0])
    rf = np.asarray(tables.rf, dtype=np.int64).reshape(-1, 10)[:, 1:4].ravel()
    arbitrary = (
        np.asarray(tables.arbitrary_gradients, dtype=np.int64).reshape(-1, 6)[:, 3:5]
    ).ravel()
    for other in (rf, arbitrary):
        other = other[(other > 0) & (other < named.size)]
        named[other] = False
    return set(np.flatnonzero(named).tolist())


def _rf_library(
    sequence: Any, tables: Any, played: NDArray[np.int64]
) -> tuple[
    NDArray[np.float64], NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]
]:
    rows = np.array(tables.rf, dtype=np.float64).reshape(-1, 10)
    rows[:, 4:6] = _micro(rows[:, 4:6])
    uses = np.fromiter(
        map(_RF_USE.__getitem__, tables.rf_use),
        dtype=np.int32,
        count=len(tables.rf_use),
    )
    spectra = np.zeros((rows.shape[0], 3 + MAX_BANDS), dtype=np.float64)
    integrals = np.zeros(rows.shape[0], dtype=np.float64)
    raster = sequence.rf_raster_time
    # The bands and the unit-peak integral depend on the waveform alone: the
    # amplitude scales the spectrum and cancels from the integral, and a
    # frequency offset only moves the spectrum. Both are measured once per set
    # of shapes, on a row that plays something: a pulse of zero amplitude has
    # no spectrum, and its row keeps none.
    # The magnitude, phase and time shape ids of each played row, as one integer.
    shapes = rows[played, 1:4].astype(np.int64)
    shapes -= shapes.min(initial=0)
    base = int(shapes.max(initial=0)) + 1
    keys, which = np.unique(
        (shapes[:, 0] * base + shapes[:, 1]) * base + shapes[:, 2], return_inverse=True
    )
    # The first played row of each set of shapes that plays something.
    first = np.full(keys.shape[0], -1, dtype=np.int64)
    live = np.flatnonzero(rows[played, 0] != 0.0)[::-1]
    first[which[live]] = played[live]
    measured = np.flatnonzero(first >= 0)
    key_spectra = np.zeros((keys.shape[0], 3 + MAX_BANDS), dtype=np.float64)
    key_integrals = np.zeros(keys.shape[0], dtype=np.float64)
    column = tables.blocks[:, 0]
    for key in measured:
        block = int(np.argmax(column == first[key] + 1)) + 1
        event = sequence.get_block(block).rf
        energy, peak, _ = pp.calc_rf_power(event, dt=raster)
        key_spectra[key] = _spectrum_row(event, raster)
        key_integrals[key] = energy / peak if peak else 0.0
    spectra[played] = key_spectra[which]
    integrals[played] = key_integrals[which]
    return rows, uses, spectra, integrals


def _spectrum_row(event: Any, raster: float) -> NDArray[np.float64]:
    """Bandwidth, band count, widest band and band offsets of one RF event, in Hz.

    Measured at the carrier: the event's frequency offsets are zeroed, which
    is harmless because a decoded event is a snapshot the sequence does not
    hold, and its offsets are already in the library row.
    """
    event.freq_offset = 0.0
    event.freq_ppm = 0.0
    result = pp.calc_rf_bandwidth(event, dt=raster, compat=False)
    row = np.zeros(3 + MAX_BANDS, dtype=np.float64)
    count = min(result.num_bands, MAX_BANDS)
    row[0] = result.bandwidth
    row[1] = max(result.num_bands, 1)
    row[2] = result.band_bandwidths.max() if result.num_bands else result.bandwidth
    # Measured on 10 Hz bins; below a millihertz an offset is the float32 of a
    # binary file's shape samples, not a property of the pulse; adding zero
    # folds the -0.0 a small negative offset rounds to.
    row[3 : 3 + count] = np.round(result.band_offsets[:count], 3) + 0.0
    return row


def _grad_library(tables: Any, shapes: _ShapeTable) -> NDArray[np.float64]:
    count = tables.trapezoid_ids.size + tables.arbitrary_gradient_ids.size
    rows = np.zeros((count, 7), dtype=np.float64)
    trapezoids = np.zeros((tables.trapezoid_ids.size, 7), dtype=np.float64)
    trapezoids[:, 0] = _TRAPEZOID
    trapezoids[:, 1] = tables.trapezoids[:, 0]
    trapezoids[:, 2:6] = _micro(tables.trapezoids[:, 1:5])
    rows[tables.trapezoid_ids - 1] = trapezoids
    identifiers = np.asarray(tables.arbitrary_gradient_ids, dtype=np.int64)
    if not identifiers.size:
        return rows
    arbitrary = np.asarray(tables.arbitrary_gradients, dtype=np.float64).reshape(-1, 6)
    shape = arbitrary[:, 3].astype(np.int64)
    time_shape = arbitrary[:, 4].astype(np.int64)
    centred = time_shape == -1
    if centred.any():
        # Raster-centred shapes are decimated in order of first use, which
        # numbers the shapes they add.
        found, first = np.unique(shape[centred], return_index=True)
        decimated = {
            int(identifier): shapes.raster_centres(
                int(identifier), tables.shapes[int(identifier) - 1]
            )
            for identifier in found[np.argsort(first)]
        }
        shape[centred] = [decimated[int(identifier)] for identifier in shape[centred]]
        time_shape[centred] = 0
    rows[identifiers - 1] = np.column_stack(
        (
            np.full(identifiers.size, _ARBITRARY, dtype=np.float64),
            arbitrary[:, 0:3],
            shape,
            time_shape,
            _micro(arbitrary[:, 5]),
        )
    )
    return rows


def _adc_library(tables: Any) -> NDArray[np.float64]:
    rows = np.array(tables.adc, dtype=np.float64).reshape(-1, 8)
    rows[:, 1] = np.rint(rows[:, 1] * 1e9)
    rows[:, 2] = _micro(rows[:, 2])
    modulation = rows[:, 7].astype(np.int64)
    sizes = np.array([shape.num_samples for shape in tables.shapes] or [0])
    size = np.where(modulation > 0, sizes[np.maximum(modulation - 1, 0)], 0)
    wrong = np.flatnonzero((size > 0) & (size != rows[:, 0]))
    if wrong.size:
        identifier = int(wrong[0])
        raise ValueError(
            f"ADC {identifier + 1} acquires {rows[identifier, 0]:g} samples but "
            f"its phase modulation has {size[identifier]}"
        )
    return rows


def _declared_types(tables: Any) -> dict[str, int]:
    """Return the type number the sequence gives each specification; -1 for none."""
    return {name: tables.extension_types.get(name, -1) for name in _EXTENSION_KINDS}


def _links(extensions: NDArray[np.int32], head: int) -> list[tuple[int, int]]:
    """Return the ``(type, row)`` of every link of the chain from ``head``, in order.

    A chain ends at a next of 0, and at a link it has already visited.
    """
    links: list[tuple[int, int]] = []
    seen: set[int] = set()
    node = head
    while 0 < node <= len(extensions) and node not in seen:
        seen.add(node)
        kind, row, node = (int(value) for value in extensions[node - 1])
        links.append((kind, row))
    return links


def _specification_libraries(tables: Any) -> SpecificationLibraries:
    kinds = _declared_types(tables)
    referenced: dict[str, set[int]] = {kind: set() for kind in _EXTENSION_KINDS}
    numbers = {number: kind for kind, number in kinds.items() if number >= 0}
    heads = require("played")(tables.blocks, [5])
    for head in np.flatnonzero(heads).tolist():
        for kind, row in _links(tables.extensions, head):
            if kind in numbers:
                referenced[numbers[kind]].add(row)

    triggers = np.array(tables.triggers, dtype=np.float64).reshape(-1, 4)
    triggers[:, 2:4] = _micro(triggers[:, 2:4])
    soft_delays = np.zeros((len(tables.soft_delay_hints), 4), dtype=np.float64)
    soft_delays[:, 0] = tables.soft_delays[:, 0]
    soft_delays[:, 1] = _micro(tables.soft_delays[:, 1])
    soft_delays[:, 2] = tables.soft_delays[:, 2]
    soft_delays[:, 3] = [_HINTS.get(hint, -1) for hint in tables.soft_delay_hints]

    return SpecificationLibraries(
        rotations=np.array(tables.rotations, dtype=np.float64).reshape(-1, 4),
        triggers=triggers,
        rf_shims=tuple(np.array(row, dtype=np.float64) for row in tables.rf_shims),
        soft_delays=soft_delays,
        labelset=_label_rows(tables.label_set_values, tables.label_set_labels),
        labelinc=_label_rows(tables.label_inc_values, tables.label_inc_labels),
        referenced={
            table: tuple(sorted(referenced[kind]))
            for kind, table in (
                ("ROTATIONS", "rotations"),
                ("TRIGGERS", "triggers"),
                ("RF_SHIMS", "rf_shims"),
                ("DELAYS", "soft_delays"),
                ("LABELSET", "labelset"),
                ("LABELINC", "labelinc"),
            )
        },
    )


def _label_rows(values: Any, labels: Any) -> NDArray[np.float64]:
    rows = np.zeros((len(labels), 2), dtype=np.float64)
    rows[:, 0] = values
    rows[:, 1] = [LABEL_IDS.get(label, -1) for label in labels]
    return rows


def _block_states(sequence: Any) -> dict[str, Any]:
    """Return the per-block state pypulseqpp evaluates, for the converter to lay out per block and per readout.

    ``flag_labels`` and ``readout_labels`` hold, in the order of
    :data:`_BLOCK_FLAGS` and :data:`_READOUT_LABELS`, the values in force once
    each block's own labels apply, PMC starting at 1 and every other label at
    0; the converter keeps the readout labels at acquiring blocks, with OFF as
    0 or 1. ``trid_blocks`` are the blocks that set TRID, which is where a
    repetition of that group starts even when it sets the value already in
    force. ``rf_pulsed``, ``rf_steady`` and ``rf_gradient`` are
    ``pypulseqpp.Sequence.rf_gradients``: per RF block, whether the gradient
    holds one value along each channel axis and its value at the pulse's
    centre, in Hz/m. ``block_rotations`` and ``block_shims`` count from 1, 0
    for none. ``pack_sections`` are ``pypulseqpp.Sequence.pack_sections``: the
    first and last 1-based block of each section the ``PACK_START`` and
    ``PACK_END`` labels mark, none with a pypulseqpp that does not read them.
    """
    start = dict.fromkeys((*_BLOCK_FLAGS, *_READOUT_LABELS), 0)
    start["PMC"] = 1
    found = sequence.evaluate_labels(init=start, evolution="blocks")
    under = sequence.rf_gradients()
    return {
        "flag_labels": [found[name] for name in _BLOCK_FLAGS],
        "readout_labels": [found[name] for name in _READOUT_LABELS],
        "trid_blocks": np.asarray(sequence.label_blocks("TRID")).tolist(),
        "rf_pulsed": under.block,
        "rf_steady": under.steady,
        "rf_gradient": under.gradient,
        "block_rotations": sequence.block_rotations(),
        "block_shims": sequence.block_shims(),
        "pack_sections": _pack_sections(sequence),
    }


def _pack_sections(sequence: Any) -> NDArray[np.int32]:
    sections = getattr(sequence, "pack_sections", None)
    if sections is None:
        return np.zeros((0, 2), dtype=np.int32)
    return np.asarray(sections(), dtype=np.int32).reshape(-1, 2)


def played_rf(sequence: Any) -> tuple[tuple[int, float], ...]:
    """Return the definition and designed angle of each RF row a sequence plays.

    One entry per row of the RF library some block names, in the order the
    conversion keeps them. Rows sharing a definition play one shape at
    different amplitudes or offsets, so a refocusing train is several entries
    naming the one definition.

    Definitions are numbered as the IR numbers them, densely from 0, so a
    scanner reading the cache of this design names the same pulse by the same
    number.

    Returns
    -------
    tuple of (int, float)
        The definition, and the angle the row turns the magnetisation through
        in degrees.
    """
    rows, _ = _played(_tables(sequence).blocks, (0,))
    definitions = _densified(sequence.event_definitions().rf, rows)
    flips = np.asarray(sequence.rf_flip_angles(), dtype=np.float64)
    return tuple(
        (int(definition), float(flips[row]))
        for definition, row in zip(definitions, rows, strict=True)
    )


def _repetition_size(sequence: Any) -> int:
    size, start = sequence.repetition()
    if start != 1:
        raise ValueError(
            f"the sequence repeats from block {start}; the IR segments a "
            "repetition that starts at the first block"
        )
    return int(size)


def _gain_calibration_readouts(
    declared: dict[str, Any], calibrates: NDArray[np.bool_], repetition: int
) -> int:
    """Return the readouts the receive-gain prescan acquires.

    ``calibrates`` marks, per block, a readout the prescan acquires: one its
    NOPRESCAN label does not exempt. The count is
    ``NumGainCalibrationReadouts``, which must end with a repetition: the
    prescan plays from the first block, and stopping inside a repetition sets
    the gain on part of one. A sequence that states none plays through the
    first repetition that acquires. A sequence with no such readout is not
    checked.

    Raises
    ------
    ValueError
        If the stated count is not a whole number of at least one, or ends
        inside a repetition.
    """
    stated = declared.get("NumGainCalibrationReadouts")
    acquires = np.cumsum(calibrates)
    if not acquires.size or not acquires[-1]:
        return int(_numbers(declared, "NumGainCalibrationReadouts", 1)[0])
    ends = np.unique(np.append(acquires[repetition - 1 :: repetition], acquires[-1]))
    ends = ends[ends > 0]
    if stated is None:
        return int(ends[0])
    count = _numbers(declared, "NumGainCalibrationReadouts", 1)[0]
    if count in ends:
        return int(count)
    shown = ", ".join(str(int(end)) for end in ends[:4])
    raise ValueError(
        f"NumGainCalibrationReadouts={count:g} ends inside a repetition: the "
        f"sequence's repetitions of {repetition} blocks end after {shown}"
        f"{', ...' if ends.size > 4 else ''} readouts, and its first repetition "
        f"that acquires holds {int(ends[0])}; state a whole number of repetitions"
    )


def _densified(
    definitions: NDArray[np.int32], played: NDArray[np.int64]
) -> NDArray[np.int32]:
    """Return the definitions of the played rows, numbered densely from 0.

    Dropping the rows no block plays leaves gaps in the numbering, and the
    conversion indexes its definition tables by these, so they are handed out
    again in order of first appearance.
    """
    values = np.asarray(definitions, dtype=np.int64)[played]
    if not values.size:
        return values.astype(np.int32)
    first = np.full(int(values.max()) + 1, values.size, dtype=np.int64)
    np.minimum.at(first, values, np.arange(values.size))
    present = np.flatnonzero(first < values.size)
    rank = np.empty(first.size, dtype=np.int32)
    rank[present[np.argsort(first[present], kind="stable")]] = np.arange(
        present.size, dtype=np.int32
    )
    return rank[values]


def _played(
    events: NDArray[np.int32], columns: tuple[int, ...]
) -> tuple[NDArray[np.int64], NDArray[np.int32]]:
    """Return the 0-based rows some block names, and the new id of each old id.

    ``events`` is pypulseqpp's block table. The new ids number the named rows
    from 1 in order; id 0 stays 0.
    """
    mapping = require("played")(events, list(columns))
    return np.flatnonzero(mapping) - 1, mapping


def _present(ids: NDArray[np.integer]) -> NDArray[np.bool_]:
    """Return a mask over ``0..max(ids)`` that is True at every id in ``ids``, which are non-negative."""
    present = np.zeros(int(ids.max(initial=0)) + 1, dtype=bool)
    present[ids] = True
    return present


def _extension_map(tables: Any) -> list[int]:
    """Return the type number the sequence gives each kind of specification, -1 for absent."""
    mapping = [-1] * 8
    for name, number in _declared_types(tables).items():
        mapping[_EXTENSION_KINDS[name]] = number
    return mapping


def _numbers(declared: dict[str, Any], name: str, count: int) -> list[float]:
    value = declared.get(name)
    if value is None or isinstance(value, str):
        return [0.0] * count
    values = list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value]
    return [float(values[i]) if i < len(values) else 0.0 for i in range(count)]


def _texts(value: Any) -> list[str]:
    """Return a definition's values as the text a file carries them in."""
    if isinstance(value, str):
        return [value]
    values = list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value]
    return [item if isinstance(item, str) else repr(float(item)) for item in values]


#: The rasters a cache is laid out on: the attribute both a sequence and the
#: system state it under, and the name a refusal gives it.
_RASTER_NAMES = (
    ("rf_raster_time", "RF"),
    ("grad_raster_time", "gradient"),
    ("adc_raster_time", "ADC"),
    ("block_duration_raster", "block duration"),
)

#: How far, in rasters, a time may lie from a raster edge and be on it.
_ON_RASTER = 1e-6


def _system_rasters(sequence: Any, system: pp.Opts) -> tuple[float, ...]:
    """Return the system's RF, gradient, ADC and block rasters, in s, the sequence's checked against them.

    Raises
    ------
    ValueError
        If a raster of the sequence is neither a whole multiple nor a whole
        fraction of the system's.
    """
    rasters = []
    for attribute, name in _RASTER_NAMES:
        design = float(getattr(sequence, attribute))
        target = float(getattr(system, attribute))
        ratio = max(design, target) / min(design, target)
        if abs(ratio - round(ratio)) > _ON_RASTER * ratio:
            raise ValueError(
                f"the sequence's {name} raster of {design * 1e6:g} us is neither a "
                f"whole multiple nor a whole fraction of the system's "
                f"{target * 1e6:g} us"
            )
        rasters.append(target)
    return tuple(rasters)


def off_raster_problems(sequence: Any, system: pp.Opts) -> list[str]:
    """Return the times of a sequence the system's rasters cannot play, each naming its block.

    A shape sampled on a raster is resampled onto the system's; a time that
    places an event or ends a block is not. A trapezoid's times, the corners
    of an extended trapezoid and of an RF pulse given at time points, every
    event's delay, the span of an arbitrary gradient or sampled RF pulse, a
    block's duration and a trigger's delay and duration must lie on the
    system raster they are played on. A raster of the sequence that is
    neither a whole multiple nor a whole fraction of the system's is the one
    problem returned.
    """
    try:
        rasters = _system_rasters(sequence, system)
    except ValueError as problem:
        return [str(problem)]
    return _off_raster(sequence, _tables(sequence), rasters)


def _off(seconds: Any, raster: float) -> NDArray[np.bool_]:
    steps = np.asarray(seconds, dtype=np.float64) / raster
    return np.abs(steps - np.rint(steps)) > _ON_RASTER


def _off_raster(sequence: Any, tables: Any, rasters: tuple[float, ...]) -> list[str]:
    """Return the problems of :func:`off_raster_problems`, one per kind, at the first block showing it."""
    rf_raster, grad_raster, adc_raster, block_raster = rasters
    events = np.asarray(tables.blocks)
    problems: list[str] = []

    def first_block(columns: list[int], identifier: int) -> int:
        return int(np.argmax((events[:, columns] == identifier).any(axis=1))) + 1

    def refuse(block: int, what: str, seconds: float, raster: float, kind: str) -> None:
        problems.append(
            f"block {block}: {what} {seconds * 1e6:g} us, off the system's "
            f"{raster * 1e6:g} us {kind} raster"
        )

    durations = np.asarray(tables.block_durations, dtype=np.float64)
    wrong = np.flatnonzero(_off(durations, block_raster))
    if wrong.size:
        refuse(
            int(wrong[0]) + 1,
            "its duration is",
            durations[wrong[0]],
            block_raster,
            "block duration",
        )

    rf = np.asarray(tables.rf, dtype=np.float64).reshape(-1, 10)
    channels = np.asarray(sequence.rf_channels(), dtype=np.int64)
    played = np.unique(events[:, 0][events[:, 0] > 0])
    placed: dict[tuple[int, int, int], tuple[str, float]] = {}
    names: list[str] = []
    times = np.zeros((played.size, 2))
    for k, identifier in enumerate(played.tolist()):
        row = rf[identifier - 1]
        key = (int(row[1]), int(row[3]), int(channels[identifier - 1]))
        if key not in placed:
            placed[key] = _rf_placement(sequence, tables, row, key[2], rf_raster)
        names.append(placed[key][0])
        times[k] = (row[5], placed[key][1])
    wrong = np.argwhere(_off(times, rf_raster))
    if wrong.size:
        k, which = wrong[0]
        identifier = int(played[k])
        refuse(
            first_block([0], identifier),
            f"RF event {identifier} {('starts at', names[k])[which]}",
            times[k, which],
            rf_raster,
            "RF",
        )

    trapezoid_rows = np.asarray(tables.trapezoids, dtype=np.float64).reshape(-1, 5)
    wrong = np.argwhere(_off(trapezoid_rows[:, 1:5], grad_raster))
    if wrong.size:
        row, column = wrong[0]
        identifier = int(tables.trapezoid_ids[row])
        if (events[:, 1:4] == identifier).any():
            what = (
                "its rise time is",
                "its flat time is",
                "its fall time is",
                "it starts at",
            )[column]
            refuse(
                first_block([1, 2, 3], identifier),
                f"gradient event {identifier}: {what}",
                trapezoid_rows[row, 1 + column],
                grad_raster,
                "gradient",
            )
    off = _off_arbitrary(sequence, tables, events, grad_raster)
    if off is not None:
        identifier, what, seconds = off
        refuse(
            first_block([1, 2, 3], identifier),
            f"gradient event {identifier}: {what}",
            seconds,
            grad_raster,
            "gradient",
        )

    adc = np.asarray(tables.adc, dtype=np.float64).reshape(-1, 8)
    played = np.unique(events[:, 4][events[:, 4] > 0])
    wrong = played[_off(adc[played - 1, 2], adc_raster)]
    if wrong.size:
        identifier = int(wrong[0])
        refuse(
            first_block([4], identifier),
            f"ADC event {identifier} starts at",
            adc[identifier - 1, 2],
            adc_raster,
            "ADC",
        )

    triggers = np.asarray(tables.triggers, dtype=np.float64).reshape(-1, 4)
    for index, row in enumerate(triggers):
        for what, seconds in (("starts at", row[2]), ("lasts", row[3])):
            if _off(seconds, block_raster):
                refuse(
                    _trigger_block(tables, events, index + 1),
                    f"trigger {index + 1} {what}",
                    seconds,
                    block_raster,
                    "block duration",
                )
                break
        else:
            continue
        break
    return problems


def _off_arbitrary(
    sequence: Any, tables: Any, events: NDArray[np.int32], raster: float
) -> tuple[int, str, float] | None:
    """Return the first played arbitrary gradient, in table order, with a time off ``raster``, what that time is and its value in s; ``None`` where none has one.

    Its delay is read before the times of its shape (:func:`_arbitrary_times`).
    """
    identifiers = np.asarray(tables.arbitrary_gradient_ids, dtype=np.int64)
    played = np.flatnonzero(np.isin(identifiers, events[:, 1:4][events[:, 1:4] > 0]))
    if not played.size:
        return None
    rows = np.asarray(tables.arbitrary_gradients, dtype=np.float64).reshape(-1, 6)
    rows = rows[played]
    keys, kind = np.unique(rows[:, 3:5].astype(np.int64), axis=0, return_inverse=True)
    shaped: list[tuple[str, float] | None] = []
    for key in keys:
        shaped.append(None)
        for what, seconds in _arbitrary_times(sequence, tables, key):
            values = np.atleast_1d(np.asarray(seconds, dtype=np.float64))
            wrong = np.flatnonzero(_off(values, raster))
            if wrong.size:
                shaped[-1] = (what, float(values[wrong[0]]))
                break
    late = _off(rows[:, 5], raster)
    wrong = late | np.array([found is not None for found in shaped])[kind.ravel()]
    if not wrong.any():
        return None
    first = int(np.argmax(wrong))
    identifier = int(identifiers[played[first]])
    if late[first]:
        return identifier, "it starts at", float(rows[first, 5])
    what, seconds = shaped[int(kind.ravel()[first])]
    return identifier, what, seconds


def _arbitrary_times(
    sequence: Any, tables: Any, key: NDArray[np.float64]
) -> list[tuple[str, Any]]:
    """Return the times that place an arbitrary gradient of shape ``key``, ``(shape, time shape)``, each with its name, in s."""
    raster = sequence.grad_raster_time
    time_shape = int(key[1])
    if time_shape > 0:
        return [("it has a corner at", _decompressed(tables, time_shape) * raster)]
    count = tables.shapes[int(key[0]) - 1].num_samples
    span = count if time_shape == 0 else 0.5 * (count + 1)
    return [("it lasts", span * raster)]


def _decompressed(tables: Any, identifier: int) -> NDArray[np.float64]:
    return np.asarray(tables.shapes[identifier - 1].decompressed(), dtype=np.float64)


def _rf_span(
    sequence: Any, tables: Any, row: NDArray[np.float64], channels: int
) -> float:
    """Return how long an RF row's waveform lasts, in s, as pypulseqpp counts it.

    Its samples on the RF raster, or its last time point rounded up onto it.
    """
    raster = sequence.rf_raster_time
    if int(row[3]) > 0:
        last = float(_decompressed(tables, int(row[3]))[-1])
        return float(np.ceil(last - _ON_RASTER)) * raster
    count = tables.shapes[int(row[1]) - 1].num_samples // max(channels, 1)
    return count * raster


#: How far, in rasters, an RF time point may lie from the centre of a dwell
#: interval and be a sample there.
_AT_CENTRE = 1e-3


def _rf_dwell(times: NDArray[np.float64], channels: int) -> float:
    """Return the dwell, in rasters, an RF time shape samples its pulse at; 0 for corners.

    A shape placing one point at the centre of each dwell interval from the
    pulse's start states a sampled pulse, as a pulse without one is sampled
    at the raster; any other gives corners joined by straight lines. A pTx
    pulse's time shape repeats one time base per channel.
    """
    base = times.reshape(max(channels, 1), -1)
    count = base.shape[1]
    dwell = (base[0, -1] - base[0, 0]) / (count - 1) if count > 1 else 2 * base[0, 0]
    centres = (np.arange(count) + 0.5) * dwell
    if dwell > 0 and np.all(np.abs(base - centres) <= _AT_CENTRE):
        return float(dwell)
    return 0.0


def _rf_placement(
    sequence: Any,
    tables: Any,
    row: NDArray[np.float64],
    channels: int,
    raster: float,
) -> tuple[str, float]:
    """Return the time, in s, that places an RF row's waveform on ``raster``, with its name.

    A sampled pulse is placed by its span; one given by corners by every
    corner, of which the first off ``raster`` is returned, or its last when
    none is.
    """
    time_shape = int(row[3])
    if time_shape > 0:
        times = _decompressed(tables, time_shape)
        if not _rf_dwell(times, channels):
            corners = times * sequence.rf_raster_time
            wrong = np.flatnonzero(_off(corners, raster))
            return "has a corner at", float(corners[wrong[0] if wrong.size else -1])
    return "lasts", _rf_span(sequence, tables, row, channels)


def _trigger_block(tables: Any, events: NDArray[np.int32], trigger: int) -> int:
    """Return the first block whose extension chain plays trigger row ``trigger``; 0 for none."""
    number = tables.extension_types.get("TRIGGERS", -1)
    extensions = np.asarray(tables.extensions, dtype=np.int32).reshape(-1, 3)
    for block, head in enumerate(events[:, 5]):
        if head > 0 and (number, trigger) in _links(extensions, int(head)):
            return block + 1
    return 0


def _on_raster_centres(
    times: NDArray[np.float64],
    values: NDArray[np.float64],
    span: float,
    raster: float,
    edges: tuple[float, float] | None = None,
) -> NDArray[np.float64]:
    """Return the line through ``(times, values)`` at the centres of the raster intervals of ``span``.

    With ``edges``, the line starts at the first at 0 and ends at the second
    at ``span``; otherwise it holds its first and last values.
    """
    centres = (np.arange(round(span / raster)) + 0.5) * raster
    if edges is not None:
        times = np.concatenate(([0.0], times, [span]))
        values = np.concatenate(([edges[0]], values, [edges[1]]))
    return np.interp(centres, times, values)


def _resample(
    sequence: Any,
    tables: Any,
    shapes: _ShapeTable,
    rasters: tuple[float, ...],
    rf: NDArray[np.float64],
    played_rf: NDArray[np.int64],
    grad: NDArray[np.float64],
    played_grad: NDArray[np.int64],
) -> None:
    """Resample the played RF and arbitrary gradient rows in place onto the system's rasters.

    A shape sampled off the system's raster, an RF pulse whose time shape
    states another dwell among them, is evaluated on the line its design
    plays at the centres of the system's raster intervals: an RF pulse's
    complex samples joined by straight lines, a gradient's raster-centre
    samples joined by straight lines from its first value at its start to its
    last at its end. Corners are kept, counted in the system's rasters, which
    they lie on: those of an RF pulse given at time points (each pTx channel
    repeating them) and of an extended trapezoid. A row keeps the design's
    amplitude, which bounds the resampled samples. Rows on the system's
    rasters stay as they are; a time shape stating samples at its raster
    centres is dropped.
    """
    rf_raster, grad_raster = rasters[0], rasters[1]
    design = sequence.rf_raster_time
    same_rf = np.isclose(design, rf_raster, rtol=_ON_RASTER, atol=0)
    channels = np.asarray(sequence.rf_channels(), dtype=np.int64)
    done: dict[tuple[float, ...], tuple[int, int, int]] = {}
    for index in played_rf.tolist():
        row = rf[index]
        magnitude, phase, time_shape = (int(value) for value in row[1:4])
        if time_shape == 0 and same_rf:
            continue
        key = (magnitude, phase, time_shape, int(channels[index]))
        if key not in done:
            times = shapes.samples(time_shape) if time_shape > 0 else np.zeros(0)
            dwell = _rf_dwell(times, key[3]) if times.size else 1.0
            if not dwell:
                if not same_rf:
                    time_shape = shapes.add(np.rint(times * (design / rf_raster)))
                done[key] = (magnitude, phase, time_shape)
            elif same_rf and abs(dwell - 1.0) <= _AT_CENTRE:
                done[key] = (magnitude, phase, 0)
            else:
                done[key] = _resampled_rf(
                    sequence, tables, shapes, row, key[3], rf_raster
                )
        row[1:4] = done[key]

    ratio = sequence.grad_raster_time / grad_raster
    if np.isclose(ratio, 1.0, rtol=_ON_RASTER, atol=0):
        return
    done = {}
    for index in played_grad.tolist():
        row = grad[index]
        if row[0] != _ARBITRARY:
            continue
        shape, time_shape = int(row[4]), int(row[5])
        if time_shape > 0:
            key = (shape, time_shape)
            if key not in done:
                corners = np.rint(shapes.samples(time_shape) * ratio)
                done[key] = (shape, shapes.add(corners))
        else:
            edges = (row[2] / row[1], row[3] / row[1]) if row[1] else (0.0, 0.0)
            key = (shape, 0, round(edges[0], 9), round(edges[1], 9))
            if key not in done:
                samples = shapes.samples(shape)
                design = sequence.grad_raster_time
                line = _on_raster_centres(
                    (np.arange(samples.size) + 0.5) * design,
                    samples,
                    samples.size * design,
                    grad_raster,
                    edges,
                )
                done[key] = (shapes.add(line), 0)
        row[4:6] = done[key]


def _resampled_rf(
    sequence: Any,
    tables: Any,
    shapes: _ShapeTable,
    row: NDArray[np.float64],
    channels: int,
    raster: float,
) -> tuple[int, int, int]:
    """Return the magnitude, phase and time shape ids of a sampled RF row resampled onto ``raster``."""
    magnitude, phase, time_shape = (int(value) for value in row[1:4])
    design = sequence.rf_raster_time
    span = _rf_span(sequence, tables, row, channels)
    per_channel = shapes.samples(magnitude).reshape(max(channels, 1), -1)
    cycles = (
        shapes.samples(phase).reshape(per_channel.shape)
        if phase > 0
        else np.zeros_like(per_channel)
    )
    signal = per_channel * np.exp(2j * np.pi * cycles)
    # The channels of a pTx pulse share one time base, which its time shape
    # repeats for each.
    times = (
        shapes.samples(time_shape).reshape(per_channel.shape)[0] * design
        if time_shape > 0
        else (np.arange(per_channel.shape[1]) + 0.5) * design
    )
    resampled = np.stack(
        [
            _on_raster_centres(times, channel.real, span, raster)
            + 1j * _on_raster_centres(times, channel.imag, span, raster)
            for channel in signal
        ]
    )
    return (
        shapes.add(np.abs(resampled).ravel()),
        shapes.add(np.angle(resampled).ravel() / (2.0 * np.pi)),
        0,
    )
