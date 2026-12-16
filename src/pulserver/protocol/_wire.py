"""Text form of a protocol on the interpreter wire.

The block grammar is the one ``pulseg_protocol_parse`` reads: listings carry
``name: kind|…`` schema lines, value blocks carry ``name: value`` lines. Keys
and values are typed everywhere else: this module is where they become text,
and where text becomes them.

The RF blocks, ``[RfDefinitions]`` and ``[RfLayout]``, and the
``[GradLayout]`` block hold lists of numbers rather than entries. A number is
ASCII decimal, numbers are separated by single spaces, and each list is one
line, so a reader takes tokens and not lines of a fixed size.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._keys import WIRE_NAMES, ProtocolKey
from ._prescription import PRESCRIPTION
from ._schema import InputMode, Kind, Parameter

if TYPE_CHECKING:
    import pypulseqpp as pp

    from ..design import GradLayout, RfLayout

#: First and last lines of every protocol block, listing or values.
PROTOCOL_BEGIN = "[Protocol]"
PROTOCOL_END = "[Protocol End]"

# Delimiters of the alternative spelling of the block. An interpreter and a
# server are deployed separately, so both spellings are read; only the one
# above is written.
_FORMER_BEGIN = "[NimPulseqGUI Protocol]"
_FORMER_END = "[NimPulseqGUI Protocol End]"


@dataclass(frozen=True)
class Display:
    """What a design states about itself that a console shows and nobody sets.

    A valid ``validate`` reply carries the figures stated in its ``[Display]``
    block.

    Attributes
    ----------
    echo_spacing
        The spacing of the echoes of the train the protocol plays, in
        seconds; ``None`` where the design states none.
    pixel_bandwidth
        The receive bandwidth across one pixel of the readout field of view,
        in Hz; ``None`` where the design states none.
    frame_time
        The time one frame of a scan of several takes, in seconds; ``None``
        where the design states none.
    """

    echo_spacing: float | None = None
    pixel_bandwidth: float | None = None
    frame_time: float | None = None


#: The names of the figures of a ``[Display]`` block, by attribute of
#: :class:`Display`.
_DISPLAY_NAMES = {
    "echo_spacing": "EchoSpacing",
    "pixel_bandwidth": "PixelBandwidth",
    "frame_time": "FrameTime",
}

_DISPLAY = ("[Display]", "[Display End]")


_PERIOD_NAME = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class DesignPeriod:
    """A period of the design that a scanner may lengthen: the repetition time of a prescan the console does not set.

    A plugin states it in :class:`~pulserver.design.Evaluation` ``periods``.
    A scanner whose safety models find the subsequences at this period over
    a limit asks a longer one back as the design limit
    ``design_period_<name>_us``, which :func:`~pulserver.design.design_period`
    reads from the design limits; the protocol's TR is never one. A period
    asked back lengthens what is played, not ``period``.

    Attributes
    ----------
    name
        Letters, digits and underscores.
    subsequences
        The files of the generated chain that repeat at this period, numbered
        from 0 in chain order, prescans first.
    period
        The period in seconds the protocol prescribes, its shortest where it
        prescribes none.

    Raises
    ------
    ValueError
        If the name is not a token, no subsequence is given, a subsequence is
        negative or the period is not positive.

    Examples
    --------
    >>> from pulserver.design import DesignPeriod
    >>> DesignPeriod("field_pair", (1, 2), 1.5)
    DesignPeriod(name='field_pair', subsequences=(1, 2), period=1.5)
    """

    name: str
    subsequences: tuple[int, ...]
    period: float

    def __post_init__(self) -> None:
        if not _PERIOD_NAME.fullmatch(self.name):
            raise ValueError(
                f"a period is named by letters, digits and underscores, not {self.name!r}"
            )
        if not self.subsequences or any(
            int(i) != i or i < 0 for i in self.subsequences
        ):
            raise ValueError(
                f"a period names one or more subsequences from 0, not {self.subsequences!r}"
            )
        if not self.period > 0:
            raise ValueError(
                f"the period {self.name} must be positive, not {self.period!r}"
            )


@dataclass(frozen=True)
class Validation:
    """Reply of the ``validate`` design call.

    Attributes
    ----------
    valid
        Whether the protocol is valid.
    duration
        Scan time in seconds; ``None`` when the plugin reports none.
    info
        A note, or the reason the request is invalid.
    values
        The resolved protocol for a valid request, the request itself for an
        invalid one, as wire values by key.
    rf_layout
        The RF layout of a valid evaluation; ``None`` where the plugin states
        none or plays no RF, for an invalid request, and for a reply read from
        text. Excluded from equality and from the representation.
    display
        The figures the evaluation states for a console to show; none for an
        invalid request.
    grad_layout
        The gradient layout of a valid evaluation; ``None`` where the plugin
        states none, for an invalid request, and for a reply read from text.
        Excluded from equality and from the representation.
    periods
        The periods of a valid evaluation a scanner may lengthen; none for an
        invalid request and for a reply read from text.
    """

    valid: bool
    duration: float | None
    info: str
    values: dict[ProtocolKey, float | int | bool | str]
    rf_layout: RfLayout | None = field(default=None, compare=False, repr=False)
    display: Display = field(default_factory=Display)
    grad_layout: GradLayout | None = field(default=None, compare=False, repr=False)
    periods: tuple[DesignPeriod, ...] = ()


def _key(name: str) -> ProtocolKey | str:
    """Return the key a wire name stands for; a name the interpreter does not know stays text."""
    return WIRE_NAMES.get(name, name)


def _number(value: float) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    value = float(value)
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return repr(value)


def _listing_line(name: ProtocolKey, p: Parameter) -> str:
    if p.kind in (Kind.FLOAT, Kind.INT):
        fields = [
            p.kind.value,
            p.mode.value,
            _number(p.value),
            _number(p.range_min),
            _number(p.range_max),
            _number(p.range_incr),
            p.unit,
        ]
        if p.mode is InputMode.DROPDOWN:
            fields += [_number(o) for o in p.options]
    elif p.kind is Kind.BOOL:
        fields = ["bool", "true" if p.value else "false"]
    elif p.kind is Kind.STRINGLIST:
        fields = ["stringlist", str(p.options.index(p.value)), *p.options]
    elif p.kind is Kind.CONFIG:
        fields = ["config", str(p.value)]
    else:
        fields = ["description", str(p.value).replace("\n", "\\n")]
    return f"{name}: {'|'.join(fields)}"


def _block_lines(text: str) -> list[tuple[str, str]]:
    """Return the name and value of each line in a protocol block.

    Lines may be commented out with ``#``, as in a ``.seq`` file header.
    """
    entries, inside = [], False
    for raw in text.splitlines():
        line = raw.strip().lstrip("#").strip()
        if PROTOCOL_END in line or _FORMER_END in line:
            break
        if PROTOCOL_BEGIN in line or _FORMER_BEGIN in line:
            inside = True
            continue
        if inside and ": " in line:
            name, value = line.split(": ", 1)
            entries.append((name.strip(), value.strip()))
    return entries


def format_listing(parameters: Mapping[ProtocolKey, Parameter]) -> str:
    """Format a protocol with its schema, as the ``list`` design call replies it.

    Parameters
    ----------
    parameters : dict[str, ``Parameter``]
        The entries in reply order.

    Returns
    -------
    str
        The ``[Protocol]`` block, one ``name: kind|...`` line per entry.

    Examples
    --------
    >>> from pulserver.protocol import UIParam, SequenceType, format_listing
    >>> from pulserver.protocol._schema import InputMode, Kind, Parameter
    >>> listing = {
    ...     UIParam.NX: Parameter(Kind.INT, 128, InputMode.TYPEIN, 64, 512, 2),
    ...     UIParam.FAT_SAT: Parameter(Kind.BOOL, True),
    ...     UIParam.SEQUENCE_TYPE: Parameter(
    ...         Kind.STRINGLIST,
    ...         SequenceType.SPIN_ECHO,
    ...         InputMode.DROPDOWN,
    ...         options=tuple(SequenceType),
    ...     ),
    ... }
    >>> print(format_listing(listing))
    [Protocol]
    nx: int|typein|128|64|512|2|
    FatSat: bool|true
    sequence_type: stringlist|0|spin_echo|gradient_echo
    [Protocol End]
    <BLANKLINE>
    """
    lines = [_listing_line(name, p) for name, p in parameters.items()]
    return "\n".join([PROTOCOL_BEGIN, *lines, PROTOCOL_END]) + "\n"


def parse_listing(text: str) -> dict[ProtocolKey, Parameter]:
    r"""Read a protocol with its schema from a listing block.

    Parameters
    ----------
    text : str
        A block as :func:`~pulserver.protocol.format_listing` writes it; lines may be commented
        out with ``#``. A name outside the interpreter's table is kept as text.

    Returns
    -------
    dict[str, ``Parameter``]
        The entries in block order.

    Examples
    --------
    >>> from pulserver.protocol import parse_listing
    >>> listing = parse_listing("[Protocol]\nnx: int|typein|128|64|512|2|\n[Protocol End]")
    >>> listing
    {<IntKey.NX: 'nx'>: Parameter(kind=<Kind.INT: 'int'>, value=128, mode=<InputMode.TYPEIN: 'typein'>, range_min=64, range_max=512, range_incr=2, unit='', options=())}
    """
    parameters = {}
    for wire_name, value in _block_lines(text):
        name = _key(wire_name)
        kind, *fields = value.split("|")
        kind = Kind(kind)
        if kind in (Kind.FLOAT, Kind.INT):
            cast = float if kind is Kind.FLOAT else int
            mode, number, low, high, incr, unit, *options = fields
            parameters[name] = Parameter(
                kind,
                cast(number),
                InputMode(mode),
                cast(low),
                cast(high),
                cast(incr),
                unit,
                tuple(cast(o) for o in options if o),
            )
        elif kind is Kind.BOOL:
            parameters[name] = Parameter(kind, fields[0] == "true")
        elif kind is Kind.STRINGLIST:
            index, *options = fields
            parameters[name] = Parameter(
                kind, options[int(index)], InputMode.DROPDOWN, options=tuple(options)
            )
        elif kind is Kind.CONFIG:
            parameters[name] = Parameter(kind, int(fields[0]), InputMode.OFF)
        else:
            text_value = "|".join(fields).replace("\\n", "\n")
            parameters[name] = Parameter(kind, text_value)
    return parameters


def format_values(
    values: Mapping[ProtocolKey, float | int | bool | str],
    listing: Mapping[ProtocolKey, Parameter],
) -> str:
    """Format a value block, as requests and replies carry it.

    A stringlist travels as its option index, as the interpreter sends it.
    Read-only entries are left out.

    Parameters
    ----------
    values : dict[str, float | int | bool | str]
        Values to send; each key must be in ``listing``.
    listing : dict[str, ``Parameter``]
        The schema that gives each value its kind and options.

    Returns
    -------
    str
        The ``[Protocol]`` block, one ``name: value`` line per editable entry.

    Examples
    --------
    >>> from pulserver.protocol import UIParam, SequenceType, format_values
    >>> from pulserver.protocol._schema import InputMode, Kind, Parameter
    >>> listing = {
    ...     UIParam.NX: Parameter(Kind.INT, 128, InputMode.TYPEIN, 64, 512, 2),
    ...     UIParam.FAT_SAT: Parameter(Kind.BOOL, True),
    ...     UIParam.SEQUENCE_TYPE: Parameter(
    ...         Kind.STRINGLIST,
    ...         SequenceType.SPIN_ECHO,
    ...         InputMode.DROPDOWN,
    ...         options=tuple(SequenceType),
    ...     ),
    ... }
    >>> values = {UIParam.NX: 256, UIParam.FAT_SAT: False,
    ...           UIParam.SEQUENCE_TYPE: SequenceType.GRADIENT_ECHO}
    >>> print(format_values(values, listing))
    [Protocol]
    nx: 256
    FatSat: false
    sequence_type: 1
    [Protocol End]
    <BLANKLINE>
    """
    lines = []
    for name, value in values.items():
        p = listing[name]
        if not p.editable:
            continue
        if p.kind is Kind.BOOL:
            text = "true" if value else "false"
        elif p.kind is Kind.STRINGLIST:
            text = str(p.options.index(value))
        else:
            text = _number(int(value) if p.kind is Kind.INT else float(value))
        lines.append(f"{name}: {text}")
    return "\n".join([PROTOCOL_BEGIN, *lines, PROTOCOL_END]) + "\n"


def parse_values(
    text: str,
    listing: Mapping[ProtocolKey, Parameter],
    unlisted: Literal["refuse", "skip"] = "refuse",
) -> dict[ProtocolKey, float | int | bool | str]:
    r"""Read a value block against the listing it was edited from.

    Lines for read-only entries are ignored, and with ``unlisted="skip"`` so
    are lines naming a parameter the listing does not declare. A stringlist's
    value is the option object the listing holds, which is a member of the
    choices' enum where the listing comes from a scanner sequence.

    Parameters
    ----------
    text : str
        A block as :func:`~pulserver.protocol.format_values` writes it.
    listing : dict[str, ``Parameter``]
        The schema the values are read against.
    unlisted : str, default="refuse"
        ``"refuse"`` or ``"skip"``: what to do with a line naming a parameter ``listing`` does not declare.

    Returns
    -------
    dict[str, float | int | bool | str]
        Values of the editable entries named in ``text``.

    Raises
    ------
    ValueError
        If a line names a parameter the listing does not declare and
        ``unlisted`` is ``"refuse"``, or carries a value that parameter cannot
        take, which the message names.

    Examples
    --------
    >>> from pulserver.protocol import UIParam, SequenceType, parse_values
    >>> from pulserver.protocol._schema import InputMode, Kind, Parameter
    >>> listing = {
    ...     UIParam.NX: Parameter(Kind.INT, 128, InputMode.TYPEIN, 64, 512, 2),
    ...     UIParam.FAT_SAT: Parameter(Kind.BOOL, True),
    ...     UIParam.SEQUENCE_TYPE: Parameter(
    ...         Kind.STRINGLIST,
    ...         SequenceType.SPIN_ECHO,
    ...         InputMode.DROPDOWN,
    ...         options=tuple(SequenceType),
    ...     ),
    ... }
    >>> parse_values("[Protocol]\nnx: 256\nsequence_type: 1\n[Protocol End]", listing)
    {<IntKey.NX: 'nx'>: 256, <EnumKey.SEQUENCE_TYPE: 'sequence_type'>: <SequenceType.GRADIENT_ECHO: 'gradient_echo'>}
    """
    values = {}
    for name, value in _block_lines(text):
        if name not in listing:
            if unlisted == "skip":
                continue
            raise ValueError(f"{name!r} is not a parameter of this protocol")
        p = listing[name]
        if p.editable:
            try:
                values[_key(name)] = p.coerce(value)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from None
    return values


def format_prescription(values: Mapping[ProtocolKey, float]) -> list[str]:
    """Format prescription entries as the ``name: value`` lines of a block.

    The offset is in mm and the rotation unitless, as the entries of a
    protocol carry them.
    """
    return [f"{name}: {_number(value)}" for name, value in values.items()]


def parse_prescription(text: str) -> dict[ProtocolKey, float]:
    """Read the prescription entries out of the ``name: value`` lines of a block.

    Other lines are left out.

    Raises
    ------
    ValueError
        If a prescription line is not a number.
    """
    found = {}
    for line in text.splitlines():
        name, _, value = line.partition(": ")
        if name in PRESCRIPTION:
            found[_key(name)] = float(value)
    return found


def format_validation(
    validation: Validation,
    listing: Mapping[ProtocolKey, Parameter],
    *,
    rf_layout: bool = False,
    listed_peak_hz: Sequence[float] = (),
    grad_layout: bool = False,
    tr_padding: bool | None = None,
) -> str:
    """Format a ``validate`` reply: status line, info line, value block.

    Whitespace in the info text, newlines included, is folded to single spaces.
    A valid reply whose evaluation states a figure for display ends with a
    ``[Display]`` block of ``Name: value`` lines, one per figure stated:
    ``EchoSpacing`` and ``FrameTime`` in seconds, ``PixelBandwidth`` in Hz.

    Parameters
    ----------
    validation : ``Validation``
        The reply to format.
    listing : dict[str, ``Parameter``]
        The schema of ``validation.values``.
    rf_layout : bool, default=False
        Append the ``[RfLayout]`` block.
    listed_peak_hz : sequence of float, default=()
        Peak RF amplitude in Hz the listing states per RF definition.
    grad_layout : bool, default=False
        Append the ``[GradLayout]`` block.
    tr_padding : bool or None, default=None
        Whether the ``[Padding]`` block states TR padding; ``None`` omits the
        block.

    Returns
    -------
    str
        ``VALID <duration in s>`` or ``INVALID``, an ``INFO`` line and the
        value block, then any optional blocks.

    Notes
    -----
    Blocks a valid reply continues with, before ``[Display]``:

    - With ``rf_layout``, the ``[RfLayout]`` block of a reply that holds an RF
      layout, as ``format_rf_layout`` formats it over ``listed_peak_hz``.
    - With ``grad_layout``, the ``[GradLayout]`` block of a reply that holds a
      gradient layout, as ``format_grad_layout`` formats it.
    - With ``tr_padding`` not ``None``, the ``[Padding]`` block
      (``format_tr_padding``), with the evaluation's periods.

    Examples
    --------
    >>> from pulserver.protocol import UIParam, SequenceType, format_validation
    >>> from pulserver.protocol._schema import InputMode, Kind, Parameter
    >>> from pulserver.protocol._wire import Validation
    >>> listing = {
    ...     UIParam.NX: Parameter(Kind.INT, 128, InputMode.TYPEIN, 64, 512, 2),
    ...     UIParam.FAT_SAT: Parameter(Kind.BOOL, True),
    ...     UIParam.SEQUENCE_TYPE: Parameter(
    ...         Kind.STRINGLIST,
    ...         SequenceType.SPIN_ECHO,
    ...         InputMode.DROPDOWN,
    ...         options=tuple(SequenceType),
    ...     ),
    ... }
    >>> reply = Validation(True, 12.5, "ok", {UIParam.NX: 256})
    >>> print(format_validation(reply, listing))
    VALID 12.5
    INFO ok
    [Protocol]
    nx: 256
    [Protocol End]
    <BLANKLINE>
    """
    if validation.valid:
        duration = "?" if validation.duration is None else repr(validation.duration)
        status = f"VALID {duration}"
    else:
        status = "INVALID"
    info = " ".join(validation.info.split())
    text = f"{status}\nINFO {info}\n" + format_values(validation.values, listing)
    if rf_layout and validation.valid and validation.rf_layout is not None:
        text += format_rf_layout(validation.rf_layout, listed_peak_hz)
    if grad_layout and validation.valid and validation.grad_layout is not None:
        text += format_grad_layout(validation.grad_layout)
    if tr_padding is not None and validation.valid:
        text += format_tr_padding(tr_padding, validation.periods)
    if validation.valid:
        text += _format_display(validation.display)
    return text


def _format_display(display: Display) -> str:
    """Return the ``[Display]`` block of the figures ``display`` states, empty where it states none."""
    lines = [
        f"{name}: {_number(value)}"
        for attribute, name in _DISPLAY_NAMES.items()
        if (value := getattr(display, attribute)) is not None
    ]
    if not lines:
        return ""
    return "\n".join([_DISPLAY[0], *lines, _DISPLAY[1]]) + "\n"


def parse_display(text: str) -> Display:
    """Read the ``[Display]`` block of a ``validate`` reply; a reply without one states no figure."""
    attributes = {name: attribute for attribute, name in _DISPLAY_NAMES.items()}
    found: dict[str, float] = {}
    inside = False
    for line in text.splitlines():
        line = line.strip()
        if line == _DISPLAY[0]:
            inside = True
        elif line == _DISPLAY[1]:
            break
        elif inside:
            name, _, value = line.partition(": ")
            if name in attributes:
                found[attributes[name]] = float(value)
    return Display(**found)


def parse_validation(text: str, listing: Mapping[ProtocolKey, Parameter]) -> Validation:
    r"""Read a ``validate`` reply.

    The ``[RfLayout]``, ``[GradLayout]`` and ``[Padding]`` blocks are left
    to ``parse_rf_layout``, ``parse_grad_layout`` and
    ``parse_tr_padding``; the ``[Display]`` block is read into
    ``Validation.display``.

    Parameters
    ----------
    text : str
        A reply as :func:`~pulserver.protocol.format_validation` writes it.
    listing : dict[str, ``Parameter``]
        The schema the value block is read against.

    Returns
    -------
    ``Validation``
        ``duration`` is ``None`` for ``VALID ?``; ``rf_layout``,
        ``grad_layout`` and ``periods`` are not read.

    Examples
    --------
    >>> from pulserver.protocol import UIParam, SequenceType, parse_validation
    >>> from pulserver.protocol._schema import InputMode, Kind, Parameter
    >>> listing = {
    ...     UIParam.NX: Parameter(Kind.INT, 128, InputMode.TYPEIN, 64, 512, 2),
    ...     UIParam.FAT_SAT: Parameter(Kind.BOOL, True),
    ...     UIParam.SEQUENCE_TYPE: Parameter(
    ...         Kind.STRINGLIST,
    ...         SequenceType.SPIN_ECHO,
    ...         InputMode.DROPDOWN,
    ...         options=tuple(SequenceType),
    ...     ),
    ... }
    >>> reply = parse_validation(
    ...     "VALID 12.5\nINFO ok\n[Protocol]\nnx: 256\n[Protocol End]\n", listing
    ... )
    >>> reply.valid, reply.duration, reply.info
    (True, 12.5, 'ok')
    >>> reply.values
    {<IntKey.NX: 'nx'>: 256}
    """
    status, info, block = text.split("\n", 2)
    word, _, duration = status.partition(" ")
    valid = word == "VALID"
    return Validation(
        valid=valid,
        duration=float(duration) if valid and duration not in ("", "?") else None,
        info=info.removeprefix("INFO").strip(),
        values=parse_values(block, listing),
        display=parse_display(block),
    )


@dataclass(frozen=True, eq=False)
class RfDefinitionRecord:
    """One RF definition of an ``[RfDefinitions]`` block.

    Attributes
    ----------
    index
        The number of the definition, from 0, that the runs of an RF layout
        name it by.
    use
        The RF use word of pypulseqpp.
    flip_deg
        The flip angle of the base instance, in degrees.
    peak_hz
        The peak RF amplitude of the base instance, in Hz.
    bandwidth_hz
        The bandwidth :func:`pypulseqpp.calc_rf_bandwidth` measures on the sum
        of the channels, in Hz; ``0.0`` where the sum is zero.
    delay
        The delay of the RF event in its block, in seconds.
    center
        The pulse centre, in seconds from the start of the event.
    duration
        The shape duration, in seconds from the start of the event.
    time
        ``(samples,)``: the sample times, in seconds from the start of the event.
    waveform
        ``(channels, samples)``: the complex waveform of each channel at unit
        peak magnitude.
    """

    index: int
    use: str
    flip_deg: float
    peak_hz: float
    bandwidth_hz: float
    delay: float
    center: float
    duration: float
    time: np.ndarray
    waveform: np.ndarray


@dataclass(frozen=True)
class RfLayoutRecord:
    """The contents of an ``[RfLayout]`` block, one entry per instance of one TR in play order.

    Attributes
    ----------
    period
        The TR in seconds.
    definition
        The number of the definition each instance plays.
    amplitude
        The peak RF amplitude of each instance over the ``peak_hz`` the listing
        states for its definition.
    """

    period: float
    definition: tuple[int, ...]
    amplitude: tuple[float, ...]


_RF_DEFINITIONS = ("[RfDefinitions]", "[RfDefinitions End]")
_RF_LAYOUT = ("[RfLayout]", "[RfLayout End]")


def _g(value: float) -> str:
    """Return a number as the RF blocks write it: nine significant digits, no negative zero."""
    return f"{float(value) + 0.0:.9g}"


def _numbers(values: np.ndarray) -> str:
    return " ".join(_g(value) for value in values)


def _duration(time: np.ndarray) -> float:
    """Return the shape duration of an RF event from its sample times.

    A time base starting at zero ends with the shape. Samples centred on the
    raster extend half a step beyond the last.
    """
    if time.size == 1:
        return 2.0 * float(time[0])
    if time[0] == 0.0:
        return float(time[-1])
    return float(time[-1] + (time[-1] - time[-2]) / 2)


def _bandwidth(definition: pp.RfDefinition) -> float:
    """Return the bandwidth of the sum of the channels of a definition about its stated centre, ``0.0`` for a zero sum."""
    from pypulseqpp import calc_rf_bandwidth

    signal = definition.waveform.sum(axis=0)
    if not signal.any():
        return 0.0
    event = SimpleNamespace(
        t=definition.time,
        signal=signal,
        center=definition.center,
        freq_offset=0.0,
        freq_ppm=0.0,
        phase_offset=0.0,
    )
    return float(calc_rf_bandwidth(event))


def format_rf_definitions(instances: pp.RfInstances) -> str:
    """Format the RF definitions of an evaluation, as the ``list`` design call replies them.

    One ``definition`` line per definition gives its number, use, flip angle,
    peak amplitude, bandwidth, delay, centre, duration, channel count and
    sample count. The lines after it list the sample times, then the real and
    the imaginary parts of each channel, one line each. Returns an empty string
    for no definitions.
    """
    if not instances.definitions:
        return ""
    begin, end = _RF_DEFINITIONS
    lines = [begin]
    for index, definition in enumerate(instances.definitions):
        channels, samples = definition.waveform.shape
        fields = [
            str(index),
            definition.use,
            _g(definition.flip_deg),
            _g(definition.peak_hz),
            _g(_bandwidth(definition)),
            _g(definition.delay),
            _g(definition.center),
            _g(_duration(definition.time)),
            str(channels),
            str(samples),
        ]
        lines.append("definition " + " ".join(fields))
        lines.append(_numbers(definition.time))
        for channel in definition.waveform:
            lines.append(_numbers(channel.real))
            lines.append(_numbers(channel.imag))
    lines.append(end)
    return "\n".join(lines) + "\n"


def _over_listed_peaks(
    layout: RfLayout, listed_peak_hz: Sequence[float]
) -> list[float]:
    """Return per definition the ratio of the layout's ``peak_hz`` to the listed one.

    The ratio is 1.0 where no peak is listed for the definition, or the listed
    peak is zero.
    """
    factors = []
    for index, definition in enumerate(layout.instances.definitions):
        listed = listed_peak_hz[index] if index < len(listed_peak_hz) else 0.0
        factors.append(definition.peak_hz / listed if listed > 0 else 1.0)
    return factors


def format_rf_layout(layout: RfLayout, listed_peak_hz: Sequence[float] = ()) -> str:
    """Format the RF layout of a validation, as the ``validate`` design call replies it.

    The instances are run-length encoded in play order: consecutive instances
    of one definition, with amplitudes that print alike, are one
    ``run`` line holding their count, so a train of equal pulses is one line.
    No samples are carried; a run names its definition by the number the
    ``[RfDefinitions]`` block of the listing gives it.

    The amplitude of a run is the peak RF amplitude of its instances over
    ``listed_peak_hz[definition]``, the ``peak_hz`` in Hz the listing states for
    the definition, so ``amplitude * peak_hz * waveform`` is what the instance
    plays. A definition that ``listed_peak_hz`` does not reach, or lists as zero,
    keeps the amplitude of the layout, which is over the ``peak_hz`` of the
    layout's own definition. Returns an empty string for a layout without
    instances.
    """
    instances = layout.instances
    if not len(instances.definition):
        return ""
    numbers = instances.definition.tolist()
    factors = _over_listed_peaks(layout, listed_peak_hz)
    rows = zip(
        (str(number) for number in numbers),
        (
            _g(amplitude * factors[number])
            for amplitude, number in zip(instances.amplitude, numbers, strict=True)
        ),
        strict=True,
    )
    begin, end = _RF_LAYOUT
    lines = [begin, f"period {_g(layout.period)}"]
    for row, group in itertools.groupby(rows):
        lines.append("run " + " ".join(row) + f" {len(list(group))}")
    lines.append(end)
    return "\n".join(lines) + "\n"


def _block(text: str, begin: str, end: str) -> list[str] | None:
    """Return the stripped lines between the first ``begin`` line and ``end``, ``None`` where there is no such block."""
    lines: list[str] = []
    inside = False
    for raw in text.splitlines():
        line = raw.strip()
        if not inside:
            inside = line == begin
        elif line == end:
            return lines
        else:
            lines.append(line)
    if inside:
        raise ValueError(f"{begin} is not closed by {end}")
    return None


def parse_rf_definitions(text: str) -> list[RfDefinitionRecord]:
    """Read the ``[RfDefinitions]`` block of a ``list`` reply.

    Blocks other than the one it reads are ignored. Returns an empty list where
    the text holds none.

    Raises
    ------
    ValueError
        If the block is not closed, a definition line is not ten values, or
        the lines of a definition are not the ones its channel and sample
        counts state.
    """
    lines = _block(text, *_RF_DEFINITIONS)
    found = []
    at = 0
    while lines is not None and at < len(lines):
        head = lines[at].split()
        if head[:1] != ["definition"] or len(head) != 11:
            raise ValueError(f"not a definition line of an RF block: {lines[at]!r}")
        channels, samples = int(head[9]), int(head[10])
        rows = lines[at + 1 : at + 2 + 2 * channels]
        if len(rows) != 1 + 2 * channels:
            raise ValueError(f"definition {head[1]} is cut short")
        values = [np.array(row.split(), dtype=float) for row in rows]
        if any(row.size != samples for row in values):
            raise ValueError(f"definition {head[1]} does not hold {samples} samples")
        flip, peak, bandwidth, delay, center, duration = (float(v) for v in head[3:9])
        found.append(
            RfDefinitionRecord(
                index=int(head[1]),
                use=head[2],
                flip_deg=flip,
                peak_hz=peak,
                bandwidth_hz=bandwidth,
                delay=delay,
                center=center,
                duration=duration,
                time=values[0],
                waveform=np.array(values[1::2]) + 1j * np.array(values[2::2]),
            )
        )
        at += 2 + 2 * channels
    return found


def parse_rf_layout(text: str) -> RfLayoutRecord | None:
    """Read the ``[RfLayout]`` block of a ``validate`` reply.

    The runs are decoded to one entry per instance. Blocks other than the one
    it reads are ignored. Returns ``None`` where the text holds none.

    Raises
    ------
    ValueError
        If the block is not closed, states no period, or holds a line that is
        neither the period nor a run of three values with a positive count.
    """
    lines = _block(text, *_RF_LAYOUT)
    if lines is None:
        return None
    period = None
    definition: list[int] = []
    amplitude: list[float] = []
    for line in filter(None, lines):
        word, *fields = line.split()
        if word == "period" and len(fields) == 1:
            period = float(fields[0])
        elif word == "run" and len(fields) == 3 and int(fields[2]) > 0:
            count = int(fields[2])
            definition += [int(fields[0])] * count
            amplitude += [float(fields[1])] * count
        else:
            raise ValueError(f"not a line of an RF layout: {line!r}")
    if period is None:
        raise ValueError("an RF layout states its period")
    return RfLayoutRecord(period, tuple(definition), tuple(amplitude))


@dataclass(frozen=True, eq=False)
class GradShapeRecord:
    """One shape of a ``[GradLayout]`` block: the corner points of one repetition at unit peak.

    Attributes
    ----------
    duration_us
        The repetition's duration, in µs; no gradient plays after the last
        corner.
    time_us
        ``(points,)``: the corner times, in µs from the repetition's start.
    gradient
        ``(points, 3)``: the gradient at each corner along the logical x, y
        and z, linear in between, over the largest magnitude of the shape on
        any axis; all zero for a repetition that plays no gradient.
    """

    duration_us: float
    time_us: np.ndarray
    gradient: np.ndarray


@dataclass(frozen=True)
class GradRepetitionRecord:
    """One repetition of a ``[GradLayout]`` block.

    Attributes
    ----------
    name
        The subsequence it stands for; ``main``'s period is the protocol's TR.
    period_us
        The period, in µs.
    shape
        The number of the shape it plays, from 0.
    amplitude_hz_per_m
        The largest gradient magnitude it plays, in Hz/m: what the shape's
        unit peak stands for.
    copies
        How many times it plays back to back in a group.
    groups
        The groups a period plays, each its copies and then no gradient
        until its share of the period ends.
    """

    name: str
    period_us: float
    shape: int
    amplitude_hz_per_m: float
    copies: int
    groups: int = 1


@dataclass(frozen=True)
class GradLayoutRecord:
    """The contents of a ``[GradLayout]`` block.

    Attributes
    ----------
    shapes
        The distinct shapes, numbered from 0.
    repetitions
        One per subsequence costed.
    """

    shapes: tuple[GradShapeRecord, ...]
    repetitions: tuple[GradRepetitionRecord, ...]

    def corner_points(
        self, index: int, period_us: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the corner points a scanner costs for repetition ``index``: one group, over its share of a period.

        The copies of its shape play back to back at its amplitude, then no
        gradient until ``period_us`` over the groups, ``period_us`` being its
        own period where omitted.

        Returns
        -------
        time_us : ndarray
            ``(points,)``, in µs from the group's start.
        gradient : ndarray
            ``(points, 3)``, in Hz/m along the logical axes.
        """
        repetition = self.repetitions[index]
        shape = self.shapes[repetition.shape]
        period = repetition.period_us if period_us is None else period_us
        period /= repetition.groups
        times = [
            shape.time_us + copy * shape.duration_us
            for copy in range(repetition.copies)
        ]
        gradients = [shape.gradient * repetition.amplitude_hz_per_m] * repetition.copies
        end = repetition.copies * shape.duration_us
        times.append(np.array([end, max(period, end)]))
        gradients.append(np.zeros((2, 3)))
        time = np.concatenate(times)
        gradient = np.concatenate(gradients)
        # Where one copy's last corner meets the next copy's first, the later
        # one stands, as a scanner joins blocks.
        later = np.append(np.diff(time) > 1e-6, True)
        return time[later], gradient[later]


_GRAD_LAYOUT = ("[GradLayout]", "[GradLayout End]")


def _unit(values: np.ndarray) -> str:
    """Return a list of a shape's values at unit peak: seven significant digits, a float32's."""
    return " ".join(f"{float(value) + 0.0:.7g}" for value in values)


def format_grad_layout(layout: GradLayout) -> str:
    """Format the gradient layout of a validation, as the ``validate`` design call replies it.

    Each distinct repetition is one ``shape``: its duration and the corner
    times in µs, then the gradient along x, y and z at each corner over its
    largest magnitude on any axis, one line each. Repetitions whose shapes
    print alike share one. A ``repetition`` line per subsequence names its
    shape and gives its name, period in µs, amplitude in Hz/m,
    copies and groups. Returns an empty string for a layout without
    repetitions.
    """
    if not layout.repetitions:
        return ""
    shapes: dict[str, int] = {}
    lines: list[str] = []
    played: list[str] = []
    for repetition in layout.repetitions:
        shape = repetition.shape
        peak = shape.peak
        unit = shape.gradient / peak if peak > 0 else shape.gradient * 0.0
        body = "\n".join(
            [
                _numbers(1e6 * shape.time),
                *(_unit(unit[:, axis]) for axis in range(3)),
            ]
        )
        head = f"{len(shape.time)} {_g(1e6 * shape.duration)}"
        number = shapes.setdefault(f"{head}\n{body}", len(shapes))
        if number == len(lines):
            lines.append(f"shape {number} {head}\n{body}")
        played.append(
            f"repetition {repetition.name} {_g(1e6 * repetition.period)} "
            f"{number} {_g(peak)} {repetition.copies} {repetition.groups}"
        )
    begin, end = _GRAD_LAYOUT
    return "\n".join([begin, *lines, *played, end]) + "\n"


def parse_grad_layout(text: str) -> GradLayoutRecord | None:
    """Read the ``[GradLayout]`` block of a ``validate`` reply.

    Blocks other than the one it reads are ignored. Returns ``None`` where
    the text holds none.

    Raises
    ------
    ValueError
        If the block is not closed, a shape is cut short or does not hold the
        corners its line states, or a line is neither a shape, a list of a
        shape nor a repetition of six values naming a shape stated before it.
    """
    lines = _block(text, *_GRAD_LAYOUT)
    if lines is None:
        return None
    lines = [line for line in lines if line]
    shapes: list[GradShapeRecord] = []
    repetitions: list[GradRepetitionRecord] = []
    at = 0
    while at < len(lines):
        word, *fields = lines[at].split()
        if word == "shape" and len(fields) == 3 and int(fields[0]) == len(shapes):
            points = int(fields[1])
            rows = lines[at + 1 : at + 5]
            values = [np.array(row.split(), dtype=float) for row in rows]
            if len(values) != 4 or any(v.size != points for v in values):
                raise ValueError(f"shape {fields[0]} does not hold {points} corners")
            shapes.append(
                GradShapeRecord(
                    float(fields[2]), values[0], np.column_stack(values[1:])
                )
            )
            at += 5
        elif word == "repetition" and len(fields) == 6 and int(fields[2]) < len(shapes):
            repetitions.append(
                GradRepetitionRecord(
                    name=fields[0],
                    period_us=float(fields[1]),
                    shape=int(fields[2]),
                    amplitude_hz_per_m=float(fields[3]),
                    copies=int(fields[4]),
                    groups=int(fields[5]),
                )
            )
            at += 1
        else:
            raise ValueError(f"not a line of a gradient layout: {lines[at]!r}")
    return GradLayoutRecord(tuple(shapes), tuple(repetitions))


_PADDING = ("[Padding]", "[Padding End]")
_TR_PADDING = {True: "allowed", False: "none"}


def format_tr_padding(allowed: bool, periods: Sequence[DesignPeriod] = ()) -> str:
    """Format the ``[Padding]`` block of a ``validate`` reply.

    The first line is ``tr_padding: allowed`` where a longer TR lengthens only
    the pure delay that closes each repetition of the plugin's design, so a
    scanner may pad the TR without moving another timing, else
    ``tr_padding: none``. One line ``period <name> <subsequences> <period_us>``
    follows per period a scanner may lengthen, the subsequences separated by
    commas.
    """
    lines = [_PADDING[0], f"tr_padding: {_TR_PADDING[allowed]}"]
    for period in periods:
        files = ",".join(str(int(i)) for i in period.subsequences)
        lines.append(f"period {period.name} {files} {round(1e6 * period.period)}")
    return "\n".join([*lines, _PADDING[1]]) + "\n"


def parse_tr_padding(text: str) -> bool | None:
    """Read the ``[Padding]`` block of a ``validate`` reply: whether the TR may be padded, ``None`` where the text holds no block.

    Raises
    ------
    ValueError
        If the block is malformed (``parse_design_periods``).
    """
    found = _padding(text)
    return None if found is None else found[0]


def parse_design_periods(text: str) -> tuple[DesignPeriod, ...]:
    """Read the periods of the ``[Padding]`` block of a ``validate`` reply; none where the text holds no block.

    Raises
    ------
    ValueError
        If the block is not closed, its first line is not ``tr_padding:
        allowed`` or ``tr_padding: none``, or a later line is not a period.
    """
    found = _padding(text)
    return () if found is None else found[1]


def _padding(text: str) -> tuple[bool, tuple[DesignPeriod, ...]] | None:
    lines = _block(text, *_PADDING)
    if lines is None:
        return None
    entries = [line for line in lines if line]
    words = {value: allowed for allowed, value in _TR_PADDING.items()}
    name, _, value = (entries[0] if entries else "").partition(": ")
    if name != "tr_padding" or value not in words:
        raise ValueError(f"not a padding block: {entries!r}")
    periods = []
    for line in entries[1:]:
        fields = line.split()
        try:
            if len(fields) != 4 or fields[0] != "period":
                raise ValueError
            files = tuple(int(i) for i in fields[2].split(","))
            periods.append(DesignPeriod(fields[1], files, 1e-6 * float(fields[3])))
        except ValueError:
            raise ValueError(f"not a period of a padding block: {line!r}") from None
    return words[value], tuple(periods)
