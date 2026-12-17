"""Protocol entry definitions and values in sequence-function units."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import pypulseqpp as pp

from ..protocol import TEPreset, TRPreset, UIParam
from ..protocol._keys import TIME_KEYS, ProtocolKey, StrEnum, UserNameKey
from ..protocol._prescription import PRESCRIPTION
from ..protocol._schema import InputMode, Kind, Parameter

Preset = float | Callable[[pp.Opts], float] | None

# FLT_DIG: the significant decimal digits a float32 parameter holds through a round trip.
_SIGNIFICANT_DIGITS = 6
_MICROSECOND = Decimal("1e-6")


_UNLIMITED_INT = 2**31 - 1


@dataclass(frozen=True)
class Float:
    """Floating-point protocol entry bound to a sequence-function argument.

    The console displays the argument divided by ``scale``, in ``unit``, with
    manual entry and optional preset numeric values. For time keys (``TE``,
    ``TE2``, ``TR``, ``Trecovery``, ``prep_time``), wire values are integer
    microseconds and sequence-function arguments are in seconds, regardless of
    ``unit``. The ``presets`` mapping defines named timing choices.

    Parameters
    ----------
    argument : str, optional
        Sequence-function argument name; ``None`` leaves the value accessible
        only by protocol key.
    unit : str, default=""
        Unit of the console value.
    scale : float, default=1.0
        Argument units per console unit: ``1e-3`` for mm to m or ms to s.
    range_min, range_max : float
        Limits of the console value.
    range_incr : float, optional
        Step of the console value; ``None`` defaults to 1 (1 µs for time keys).
    options : tuple of float, default=()
        Up to five numeric choices in console units.
    presets : mapping, default={}
        Timing choices mapping TEPreset or TRPreset to seconds; time keys only.
        ``None`` selects the minimum; a callable receives the scanner limits.
    default : float, TEPreset or TRPreset, optional
        Initial console value or preset; required for a bound argument,
        otherwise defaults to ``range_min``.
    description : str, optional
        Console label; required for a ``UserKey`` entry and invalid otherwise.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Float, Protocol
    >>> from pulserver.protocol import TEPreset, UIParam
    >>> entries = {
    ...     UIParam.FOV: Float("fov", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0),
    ...     UIParam.TE: Float("te", unit="ms", scale=1e-3, presets={TEPreset.MINIMUM: None}),
    ... }
    >>> Protocol.from_wire(entries, {UIParam.FOV: 240.0, UIParam.TE: 8000}, pp.Opts()).arguments
    {'fov': 0.24, 'te': 0.008}
    >>> Protocol.from_wire(entries, {UIParam.FOV: 240.0, UIParam.TE: TEPreset.MINIMUM}, pp.Opts()).arguments
    {'fov': 0.24, 'te': None}
    """

    argument: str | None = None
    unit: str = ""
    scale: float = 1.0
    range_min: float = 0.0
    range_max: float = math.inf
    range_incr: float | None = None
    options: tuple[float, ...] = ()
    presets: Mapping[int, Preset] = field(default_factory=dict)
    default: float | None = None
    description: str | None = None


@dataclass(frozen=True)
class Int:
    """Integer protocol entry or sequence-plugin option.

    The console provides manual entry and up to five numeric choices. With
    ``reload=True``, a user entry defines a plugin option rather than a
    sequence-function argument. The option value is passed to
    :meth:`~pulserver.design.SequencePlugin.protocol_entries` and stored in
    ``SequencePlugin.options`` under ``argument``. A request changing the
    value causes the plugin to reload.

    Parameters
    ----------
    argument : str, optional
        Name of the sequence-function argument or plugin option.
    unit : str, default=""
        Unit of the value.
    range_min, range_max, range_incr : int
        Limits and step.
    options : tuple of int, default=()
        Up to five numeric choices.
    default : int, optional
        Initial value; required for a bound argument without ``automatic``
        and for a plugin option.
    automatic : int, optional
        Wire value converted to ``None`` in the sequence function; the initial
        protocol value if the argument default is ``None``.
    description : str, optional
        Console label; required for a user entry and invalid otherwise.
    reload : bool, default=False
        Whether the entry defines a sequence-plugin option.

    Notes
    -----
    - At ``UIParam.NEX`` without an argument, the entry specifies the number of
      signal averages. The block table of the main sequence is expanded with
      :meth:`pypulseqpp.Sequence.expand_repeats`; ``AVG`` numbers each repetition
      after the first. The interpreter exchanges this integer-valued parameter
      as a float.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Int, Protocol
    >>> from pulserver.protocol import UIParam
    >>> entries = {UIParam.NX: Int("n_x", range_min=32, range_max=512, automatic=-1)}
    >>> Protocol.from_wire(entries, {UIParam.NX: 128}, pp.Opts()).arguments
    {'n_x': 128}
    >>> Protocol.from_wire(entries, {UIParam.NX: -1}, pp.Opts()).arguments
    {'n_x': None}
    """

    argument: str | None = None
    unit: str = ""
    range_min: int = 0
    range_max: int = _UNLIMITED_INT
    range_incr: int = 1
    options: tuple[int, ...] = ()
    default: int | None = None
    automatic: int | None = None
    description: str | None = None
    reload: bool = False


@dataclass(frozen=True)
class Choice:
    """Enumeration-based protocol entry bound to a sequence-function argument.

    The sequence function receives the selected ``StrEnum`` member, whose
    string value equals the option name. The wire representation uses the
    index in definition order. For keys such as ``UIParam.EXCITATION``, the
    interpreter maps the console setting to the native scanner controls.

    Parameters
    ----------
    argument : str
        Name of the sequence-function argument.
    choices : type of StrEnum
        Enumeration of available settings.
    default : StrEnum, optional
        Initial member or its value; required.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Choice, Protocol
    >>> from pulserver.protocol import Excitation, UIParam
    >>> entries = {UIParam.EXCITATION: Choice("excitation", Excitation)}
    >>> Protocol.from_wire(entries, {UIParam.EXCITATION: "spsp"}, pp.Opts()).arguments
    {'excitation': <Excitation.SPSP: 'spsp'>}
    """

    argument: str
    choices: type[StrEnum]
    default: StrEnum | None = None


@dataclass(frozen=True)
class Flag:
    """Boolean protocol entry bound to a sequence-function argument.

    A plugin without an explicit ``UIParam.SWAP_PHASE_FREQ`` entry receives
    ``Flag(default=True)`` for that key. The interpreter encodes the exchange
    of readout and phase-encoding axes in the prescription rotation, so the
    plugin does not need to handle this flag.

    Parameters
    ----------
    argument : str, optional
        Name of the sequence-function argument; ``None`` binds no argument.
    default : bool, optional
        Initial value; required for a bound argument, otherwise ``False``.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Flag, Protocol
    >>> from pulserver.protocol import UIParam
    >>> entries = {UIParam.FAT_SAT: Flag("fat_sat")}
    >>> Protocol.from_wire(entries, {UIParam.FAT_SAT: 1}, pp.Opts()).arguments
    {'fat_sat': True}
    """

    argument: str | None = None
    default: bool | None = None


#: An entry of a plugin's protocol. A ``StrEnum`` member is a choice the
#: sequence states without binding an argument, such as
#: ``UIParam.IMAGING_MODE: ImagingMode.THREE_D``; an ``int`` is a value the
#: interpreter reads once and never shows, such as
#: ``ConfigKey.ENABLE_SAR_BURST_MODE: 1``.
Entry = Float | Int | Choice | Flag | StrEnum | int


def is_option(entry: Any) -> bool:
    """Whether an entry is a plugin option: a :class:`Int` with ``reload``."""
    return isinstance(entry, Int) and entry.reload


def _is_stated(entry: Any) -> bool:
    return isinstance(entry, StrEnum)


def _is_config(entry: Any) -> bool:
    return isinstance(entry, int) and not isinstance(entry, StrEnum)


def _binds(entry: Any) -> str | None:
    """Return the argument an entry passes to the sequence function, or ``None``."""
    if entry is None or _is_stated(entry) or _is_config(entry) or is_option(entry):
        return None
    return entry.argument


def _ui_float(value: float) -> float:
    return float(f"{value:.{_SIGNIFICANT_DIGITS}g}")


def _to_ui(value: float, scale: float) -> float:
    return _ui_float(float(Decimal(repr(float(value))) / Decimal(repr(scale))))


def _to_si(value: float, scale: float) -> float:
    return float(Decimal(repr(_ui_float(value))) * Decimal(repr(scale)))


def _to_microseconds(seconds: float) -> int:
    """Round to the nearest microsecond, ties to even."""
    return int((Decimal(repr(float(seconds))) / _MICROSECOND).to_integral_value())


def _to_seconds(microseconds: int) -> float:
    return float(Decimal(int(microseconds)) * _MICROSECOND)


def _console_microseconds(key: ProtocolKey, value: float, scale: float) -> int:
    """Return a console time, ``value`` times ``scale`` seconds, in whole microseconds.

    Raises
    ------
    ValueError
        If it is not a whole number of microseconds.
    """
    if math.isinf(value):
        return _UNLIMITED_INT
    exact = Decimal(repr(float(value))) * Decimal(repr(scale)) / _MICROSECOND
    if exact != exact.to_integral_value():
        raise ValueError(f"{key}: {value} is not a whole number of microseconds")
    return int(exact)


def _member(key: ProtocolKey, entry: Choice, value: Any) -> StrEnum:
    """Return the member of the entry's choices that ``value`` is or names."""
    try:
        return entry.choices(value)
    except ValueError:
        options = ", ".join(entry.choices)
        raise ValueError(f"{key}: {value!r} is not one of {options}") from None


def _averages(key: ProtocolKey, entry: Int, value: Any) -> int:
    """Return the number of averages a value states.

    Raises
    ------
    ValueError
        If it is not a whole number within the entry's range.
    """
    count = float(value)
    if count != round(count) or not entry.range_min <= count <= entry.range_max:
        raise ValueError(
            f"{key} is a whole number of averages from {entry.range_min} to "
            f"{entry.range_max}, not {value}"
        )
    return int(count)


def _option(key: ProtocolKey, entry: Int, value: Any) -> int:
    """Return the option value a wire value states.

    Raises
    ------
    ValueError
        If it is not a whole number within the entry's range.
    """
    number = float(value)
    if number != round(number) or not entry.range_min <= number <= entry.range_max:
        raise ValueError(
            f"{key}: {entry.argument} is a whole number from {entry.range_min} to "
            f"{entry.range_max}, not {value}"
        )
    return int(number)


def _loaded_option(key: ProtocolKey, entry: Int, value: Any) -> int:
    """Return an option's value, the one the plugin is loaded with.

    Raises
    ------
    ValueError
        If it names another value than the one the plugin is loaded with.
    """
    number = _option(key, entry, value)
    if number != entry.default:
        raise ValueError(
            f"{key} asks for {entry.argument} {number}, and the plugin is loaded "
            f"with {entry.default}"
        )
    return number


def _stated(key: ProtocolKey, entry: StrEnum, value: Any) -> StrEnum:
    """Return the stated member a value names, by value or index.

    Raises
    ------
    ValueError
        If the value names another member, or none.
    """
    members = list(type(entry))
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value < len(members)
    ):
        value = members[value]
    if value != entry:
        raise ValueError(f"{key} is {entry}, not {value}")
    return entry


def _parameter(key: ProtocolKey, entry: Entry) -> Parameter:
    if _is_stated(entry):
        return Parameter(
            Kind.STRINGLIST, entry, InputMode.DROPDOWN, options=tuple(type(entry))
        )
    if _is_config(entry):
        return Parameter(Kind.CONFIG, int(entry), InputMode.OFF)
    default = None
    if isinstance(entry, Float) and key in TIME_KEYS:
        return _time_parameter(key, entry, default)
    if isinstance(entry, Float):
        return _float_parameter(entry, default)
    if isinstance(entry, Int):
        return _int_parameter(key, entry, default)
    if isinstance(entry, Flag):
        value = default if entry.default is None else entry.default
        return Parameter(Kind.BOOL, bool(value))
    default = default if entry.default is None else entry.default
    return Parameter(
        Kind.STRINGLIST,
        _member(key, entry, default),
        InputMode.DROPDOWN,
        options=tuple(entry.choices),
    )


def _preset(
    key: ProtocolKey, entry: Float, code: Any, system: pp.Opts
) -> tuple[TEPreset | TRPreset, Any]:
    """Return the preset a negative time code selects and the value it requests, in seconds or ``None``.

    Raises
    ------
    ValueError
        If the entry does not offer the preset.
    """
    found = next((c for c in entry.presets if c == code), None)
    if found is None:
        raise ValueError(f"{key} does not offer preset {code}")
    preset = entry.presets[found]
    return found, preset(system) if callable(preset) else preset


def _time_parameter(key: ProtocolKey, entry: Float, default: Any) -> Parameter:
    presets = entry.presets
    choices = entry.options
    options = (
        *presets,
        *(_console_microseconds(key, option, entry.scale) for option in choices),
    )
    if isinstance(entry.default, TEPreset | TRPreset):
        if entry.default not in presets:
            raise ValueError(
                f"{key} defaults to preset {entry.default!r}, which it does not offer"
            )
        value = entry.default
    elif entry.default is not None:
        value = _console_microseconds(key, entry.default, entry.scale)
    elif default is None:
        shortest = [code for code, preset in presets.items() if preset is None]
        if not shortest:
            raise ValueError(
                f"{key} defaults to None but offers no preset requesting it"
            )
        value = shortest[0]
    else:
        value = _to_microseconds(default)
    if entry.range_incr is None:
        step = 1
    else:
        step = _console_microseconds(key, entry.range_incr, entry.scale)
    return Parameter(
        Kind.INT,
        value,
        InputMode.DROPDOWN if options else InputMode.TYPEIN,
        _console_microseconds(key, entry.range_min, entry.scale),
        _console_microseconds(key, entry.range_max, entry.scale),
        step,
        "us",
        options,
    )


def _float_parameter(entry: Float, default: Any) -> Parameter:
    if entry.presets:
        raise ValueError(f"{entry.argument}: presets are offered at time keys only")
    options = entry.options
    if entry.default is not None:
        value = _ui_float(entry.default)
    elif default is None:
        value = _ui_float(entry.range_min)
    else:
        value = _to_ui(default, entry.scale)
    return Parameter(
        Kind.FLOAT,
        value,
        InputMode.DROPDOWN if options else InputMode.TYPEIN,
        entry.range_min,
        entry.range_max,
        1.0 if entry.range_incr is None else entry.range_incr,
        entry.unit,
        options,
    )


def _int_parameter(key: ProtocolKey, entry: Int, default: Any) -> Parameter:
    options = entry.options
    value = default if entry.default is None else int(entry.default)
    if value is None:
        value = entry.automatic
    if value is None and _binds(entry) is None:
        value = entry.range_min
    if key == UIParam.NEX and _binds(entry) is None:
        return Parameter(
            Kind.FLOAT,
            float(value),
            InputMode.TYPEIN,
            float(entry.range_min),
            float(entry.range_max),
            float(entry.range_incr),
            entry.unit,
        )
    return Parameter(
        Kind.INT,
        value,
        InputMode.DROPDOWN if options else InputMode.TYPEIN,
        entry.range_min,
        entry.range_max,
        entry.range_incr,
        entry.unit,
        options,
    )


def _is_averages(key: ProtocolKey, entry: Any) -> bool:
    return key == UIParam.NEX and isinstance(entry, Int) and entry.argument is None


class Protocol(Mapping[ProtocolKey, Any]):
    """Immutable mapping of protocol keys to values in sequence-function units.

    Time values use seconds, and floating-point values use the units of the
    bound argument (metres for length). Integer and option values are
    integers, flags are Boolean values, and choices are enumeration members.

    Notes
    -----
    - Wire time values use integer microseconds; other floating-point values
      use console units and six significant digits.
      :meth:`~pulserver.design.Protocol.from_wire` and :meth:`to_wire` convert
      between wire and argument representations.
    - A timing preset resolves to seconds or to ``None`` for the shortest
      duration selectable by the sequence function. :meth:`preset` identifies
      the selected preset.
    - Prescription entries bind no sequence-function argument and retain wire
      units: millimetres for offsets and a dimensionless rotation matrix.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Protocol, Float
    >>> from pulserver.protocol import UIParam
    >>> entries = {
    ...     UIParam.TE: Float("te"),
    ...     UIParam.FOV: Float("fov", unit="mm", scale=1e-3),
    ... }
    >>> protocol = Protocol.from_wire(entries, {UIParam.TE: 8000, UIParam.FOV: 240.0}, pp.Opts())
    >>> protocol[UIParam.TE], protocol.arguments
    (0.008, {'te': 0.008, 'fov': 0.24})
    >>> protocol.to_wire()[UIParam.TE]
    8000

    Parameters
    ----------
    entries : Mapping[``ProtocolKey``, ``Entry``]
        The declared entries the values belong to, as
        :attr:`SequencePlugin.protocol` holds them.
    values : Mapping[``ProtocolKey``, Any]
        The value of each key, in argument units.
    presets : Mapping[``ProtocolKey``, TEPreset | TRPreset], default=None
        The preset each time key shows, by the key its entry declares it with.
    """

    def __init__(
        self,
        entries: Mapping[ProtocolKey, Entry],
        values: Mapping[ProtocolKey, Any],
        presets: Mapping[ProtocolKey, TEPreset | TRPreset] | None = None,
    ) -> None:
        self._entries = entries
        self._values = dict(values)
        self._presets = dict(presets or {})

    def __getitem__(self, key: ProtocolKey) -> Any:
        return self._values[key]

    def __iter__(self) -> Iterator[ProtocolKey]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        items = ", ".join(f"{key}: {value!r}" for key, value in self._values.items())
        return f"Protocol({{{items}}})"

    @classmethod
    def from_wire(
        cls,
        entries: Mapping[ProtocolKey, Entry],
        values: Mapping[ProtocolKey, Any],
        system: pp.Opts,
    ) -> Protocol:
        """Convert wire values to protocol values.

        Configuration keys and user-entry description keys have no corresponding
        protocol value and are skipped.

        Parameters
        ----------
        entries : Mapping[``ProtocolKey``, ``Entry``]
            Entry definitions from :attr:`SequencePlugin.protocol`.
        values : Mapping[``ProtocolKey``, Any]
            Values by key: integer microseconds or preset codes for times,
            console units for floats, and option values for choices.
        system : pypulseqpp.Opts
            Scanner limits supplied to callable timing presets.

        Returns
        -------
        pulserver.design.Protocol
            Values in sequence-function units.

        Raises
        ------
        ValueError
            If a key is neither declared nor reserved for the prescription, a
            preset or choice is not available, or a requested plugin option
            differs from the value used to instantiate the plugin.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import Protocol, Float
        >>> from pulserver.protocol import UIParam
        >>> Protocol.from_wire({UIParam.TE: Float("te")}, {UIParam.TE: 8000}, pp.Opts())
        Protocol({TE: 0.008})
        """
        converted: dict[ProtocolKey, Any] = {}
        presets: dict[ProtocolKey, TEPreset | TRPreset] = {}
        for key, value in values.items():
            entry = entries.get(key)
            if isinstance(key, UserNameKey) or _is_config(entry):
                continue
            if entry is None:
                if key not in PRESCRIPTION:
                    raise ValueError(f"{key} is not an entry of this protocol")
                converted[key] = float(value)
            elif _is_stated(entry):
                converted[key] = _stated(key, entry, value)
            elif isinstance(entry, Float) and entry.presets and value < 0:
                presets[key], converted[key] = _preset(key, entry, value, system)
            elif isinstance(entry, Float) and key in TIME_KEYS:
                converted[key] = _to_seconds(value)
            elif isinstance(entry, Float):
                converted[key] = _to_si(value, entry.scale)
            elif is_option(entry):
                converted[key] = _loaded_option(key, entry, value)
            elif _is_averages(key, entry):
                converted[key] = _averages(key, entry, value)
            elif isinstance(entry, Int):
                automatic = entry.automatic
                if automatic is not None and int(value) == automatic:
                    converted[key] = None
                else:
                    converted[key] = int(value)
            elif isinstance(entry, Flag):
                converted[key] = bool(value)
            else:
                converted[key] = _member(key, entry, value)
        return cls(entries, converted, presets)

    def to_wire(self) -> dict[ProtocolKey, float | int | bool | str]:
        """Convert protocol values to their wire representation.

        This is the inverse of :meth:`~pulserver.design.Protocol.from_wire`.
        A timing preset is represented by its code. Other time values are rounded
        to integer microseconds, ties to even. Floats are rounded to six significant
        digits for compatibility with float32 scanner parameters.

        Returns
        -------
        dict
            Wire values by protocol key.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import Protocol, Float
        >>> from pulserver.protocol import UIParam
        >>> protocol = Protocol({UIParam.TE: Float("te")}, {UIParam.TE: 0.008})
        >>> protocol.to_wire()[UIParam.TE]
        8000
        """
        wire: dict[ProtocolKey, Any] = {}
        for key, value in self._values.items():
            entry = self._entries.get(key)
            if key in self._presets:
                wire[key] = self._presets[key]
            elif isinstance(entry, Float) and key in TIME_KEYS:
                wire[key] = _to_microseconds(value)
            elif isinstance(entry, Float):
                wire[key] = _to_ui(value, entry.scale)
            elif _is_averages(key, entry):
                wire[key] = float(value)
            elif isinstance(entry, Int):
                automatic = entry.automatic
                wire[key] = automatic if value is None else int(value)
            elif isinstance(entry, Flag):
                wire[key] = bool(value)
            else:
                wire[key] = value
        return wire

    @property
    def arguments(self) -> dict[str, Any]:
        """Protocol values indexed by sequence-function argument name.

        Prescription entries are excluded because they bind no argument.
        """
        arguments = {}
        for key, value in self._values.items():
            argument = _binds(self._entries.get(key))
            if argument is not None:
                arguments[argument] = value
        return arguments

    def preset(self, key: ProtocolKey) -> TEPreset | TRPreset | None:
        """Return the selected timing preset, if any.

        The return value is the member of :class:`~pulserver.protocol.TEPreset` or
        :class:`~pulserver.protocol.TRPreset` selected by the wire value from
        the entry's ``presets`` mapping.

        Parameters
        ----------
        key : ``ProtocolKey``
            Time-entry key.

        Returns
        -------
        pulserver.protocol.TEPreset or pulserver.protocol.TRPreset or None
            Selected preset, or ``None`` if no preset is selected.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import Float, Protocol
        >>> from pulserver.protocol import TEPreset, UIParam
        >>> entries = {UIParam.TE: Float("te", presets={TEPreset.MINIMUM: None})}
        >>> protocol = Protocol.from_wire(entries, {UIParam.TE: TEPreset.MINIMUM}, pp.Opts())
        >>> protocol.preset(UIParam.TE)
        <TEPreset.MINIMUM: -2>
        >>> protocol.replace({UIParam.TE: 0.008}).preset(UIParam.TE) is None
        True
        """
        return self._presets.get(key)

    def replace(self, changes: Mapping[ProtocolKey, Any]) -> Protocol:
        """Return a new protocol with selected values replaced.

        Replacement values use sequence-function units. Replacing a time value
        with seconds clears its timing preset.

        Parameters
        ----------
        changes : Mapping[``ProtocolKey``, Any]
            Replacement values in sequence-function units, by protocol key.

        Returns
        -------
        pulserver.design.Protocol
            New protocol; the original is unchanged.

        Raises
        ------
        ValueError
            If a key is absent from the protocol or a choice is not available.

        Examples
        --------
        >>> from pulserver.design import Protocol, Float
        >>> from pulserver.protocol import UIParam
        >>> protocol = Protocol({UIParam.TE: Float("te")}, {UIParam.TE: 0.008})
        >>> protocol.replace({UIParam.TE: 0.01})[UIParam.TE]
        0.01
        """
        unknown = sorted(key for key in changes if key not in self._values)
        if unknown:
            raise ValueError(f"not entries of this protocol: {', '.join(unknown)}")
        values, presets = dict(self._values), dict(self._presets)
        for key, value in changes.items():
            entry = self._entries.get(key)
            if isinstance(entry, Choice):
                value = _member(key, entry, value)
            elif _is_stated(entry):
                value = _stated(key, entry, value)
            elif _is_averages(key, entry):
                value = _averages(key, entry, value)
            elif is_option(entry):
                value = _loaded_option(key, entry, value)
            values[key] = value
            presets.pop(key, None)
        return Protocol(self._entries, values, presets)
