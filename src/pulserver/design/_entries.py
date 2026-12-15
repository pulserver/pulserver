"""The entries a scanner-sequence plugin declares its protocol with, and the values they hold."""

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
class TypeInFloat:
    """A type-in number bound to an argument of the sequence function.

    The console shows the argument divided by ``scale``, in ``unit``. At a time
    key (``TE``, ``TE2``, ``TR``, ``Trecovery``, ``prep_time``) the wire carries
    integer microseconds whatever the unit, and the argument is in seconds.

    Parameters
    ----------
    argument : str, optional
        Name of the sequence function argument it binds; ``None`` binds none,
        and the hooks read the value from the protocol by key.
    unit : str, default=""
        Unit of the console value.
    scale : float, default=1.0
        Argument units per console unit: ``1e-3`` for mm to m or ms to s.
    range_min, range_max : float
        Limits of the console value.
    range_incr : float, optional
        Step of the console value; ``None`` is 1, or 1 us at a time key.
    default : float, optional
        Console value the protocol starts at; ``None`` starts it at the
        sequence function's default.
    description : str, optional
        Name the console shows beside a user entry (``UserKey``); required
        there and refused elsewhere.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Protocol, TypeInFloat
    >>> from pulserver.protocol import UIParam
    >>> entries = {
    ...     UIParam.FOV: TypeInFloat("fov", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0),
    ...     UIParam.TE: TypeInFloat("te", unit="ms", scale=1e-3, range_min=1.0, range_max=80.0),
    ... }
    >>> Protocol.from_wire(entries, {UIParam.FOV: 240.0, UIParam.TE: 8000}, pp.Opts()).arguments
    {'fov': 0.24, 'te': 0.008}
    """

    argument: str | None = None
    unit: str = ""
    scale: float = 1.0
    range_min: float = 0.0
    range_max: float = math.inf
    range_incr: float | None = None
    default: float | None = None
    description: str | None = None


@dataclass(frozen=True)
class DropdownFloat:
    """A number chosen from a dropdown, bound to an argument of the sequence function.

    As :class:`TypeInFloat`, with up to five ``options`` in console units. At a
    time key, ``presets`` adds the words the console shows for a time the
    design chooses: each key is a :class:`~pulserver.protocol.TEPreset` or
    :class:`~pulserver.protocol.TRPreset`, its value the time it requests, in
    seconds, ``None`` for the sequence function's own shortest choice, or a
    function of the scanner limits.

    Parameters
    ----------
    argument : str, optional
        Name of the sequence function argument it binds.
    unit : str, default=""
        Unit of the console value.
    scale : float, default=1.0
        Argument units per console unit.
    range_min, range_max : float
        Limits of the console value.
    range_incr : float, optional
        Step of the console value; ``None`` is 1, or 1 us at a time key.
    options : tuple of float, default=()
        Dropdown values, in console units.
    presets : mapping, default={}
        Preset to the time it requests; time keys only.
    default : float, TEPreset or TRPreset, optional
        Console value or preset the protocol starts at; ``None`` starts it at
        the sequence function's default, a preset requesting ``None`` where
        that default is ``None``.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import DropdownFloat, Protocol
    >>> from pulserver.protocol import TEPreset, UIParam
    >>> te = DropdownFloat("te", unit="ms", scale=1e-3, presets={TEPreset.MINIMUM: None})
    >>> entries = {UIParam.TE: te}
    >>> shortest = Protocol.from_wire(entries, {UIParam.TE: TEPreset.MINIMUM}, pp.Opts())
    >>> shortest.arguments, shortest.preset(UIParam.TE)
    ({'te': None}, <TEPreset.MINIMUM: -2>)
    >>> Protocol.from_wire(entries, {UIParam.TE: 8000}, pp.Opts()).arguments
    {'te': 0.008}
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


@dataclass(frozen=True)
class TypeInInt:
    """A type-in integer bound to an argument of the sequence function.

    At ``UIParam.NEX`` with no argument it is the number of signal averages:
    the main sequence of the design is played that many times, written into
    its block table (:meth:`pypulseqpp.Sequence.expand_repeats`), each
    repetition past the first numbered by ``AVG``; it travels as a float, as
    the interpreter's NEX does, and holds a whole number.

    With ``reload``, the entry is a plugin option: a user entry whose value
    is passed to :meth:`~pulserver.design.SequencePlugin.protocol_entries`
    and kept in ``SequencePlugin.options`` under
    ``argument``, binds no argument of the sequence function, and reloads the
    plugin when a request changes it.

    Parameters
    ----------
    argument : str, optional
        Name of the sequence function argument it binds, or of the option.
    unit : str, default=""
        Unit of the value.
    range_min, range_max, range_incr : int
        Limits and step.
    default : int, optional
        Value the protocol starts at; ``None`` starts it at the sequence
        function's default. Required with ``reload``.
    automatic : int, optional
        Value a console sends for the sequence function's own choice, which
        the function takes as ``None``: where its default is ``None``, the
        protocol starts at it.
    description : str, optional
        Name the console shows beside a user entry; required there and
        refused elsewhere.
    reload : bool, default=False
        Whether the entry is a plugin option.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Protocol, TypeInInt
    >>> from pulserver.protocol import UIParam
    >>> entries = {UIParam.NX: TypeInInt("n_x", range_min=32, range_max=512, automatic=-1)}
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
    default: int | None = None
    automatic: int | None = None
    description: str | None = None
    reload: bool = False


@dataclass(frozen=True)
class DropdownInt:
    """An integer chosen from a dropdown, bound to an argument of the sequence function.

    Parameters
    ----------
    argument : str, optional
        Name of the sequence function argument it binds.
    unit : str, default=""
        Unit of the value.
    range_min, range_max, range_incr : int
        Limits and step.
    options : tuple of int
        Dropdown values, at most five.
    default : int, optional
        Value the protocol starts at; ``None`` starts it at the sequence
        function's default.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import DropdownInt, Protocol
    >>> from pulserver.protocol import UIParam
    >>> entries = {UIParam.NUM_ECHOES: DropdownInt("n_echoes", range_min=1, range_max=8, options=(1, 2, 4, 8))}
    >>> Protocol.from_wire(entries, {UIParam.NUM_ECHOES: 4}, pp.Opts()).arguments
    {'n_echoes': 4}
    """

    argument: str | None = None
    unit: str = ""
    range_min: int = 0
    range_max: int = _UNLIMITED_INT
    range_incr: int = 1
    options: tuple[int, ...] = ()
    default: int | None = None


@dataclass(frozen=True)
class Dropdown:
    """A choice among the members of a ``StrEnum``, bound to an argument of the sequence function.

    The argument receives the chosen member, a ``str`` equal to its value. The
    options are the members in definition order, and the wire carries the index
    of the chosen one.

    Parameters
    ----------
    argument : str
        Name of the sequence function argument it binds.
    choices : type of StrEnum
        The enum whose members are the options.
    default : StrEnum, optional
        Member the protocol starts at; ``None`` starts it at the sequence
        function's default, which has to be a member or the value of one.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Dropdown, Protocol
    >>> from pulserver.protocol import Excitation, UIParam
    >>> entries = {UIParam.EXCITATION: Dropdown("excitation", Excitation)}
    >>> Protocol.from_wire(entries, {UIParam.EXCITATION: "spsp"}, pp.Opts()).arguments
    {'excitation': <Excitation.SPSP: 'spsp'>}
    """

    argument: str
    choices: type[StrEnum]
    default: StrEnum | None = None


@dataclass(frozen=True)
class Checkbox:
    """A checkbox bound to an argument of the sequence function.

    ``UIParam.SWAP_PHASE_FREQ: Checkbox(default=True)`` is added to every
    plugin that does not declare its own: the swap exchanges the physical axes
    the readout and phase-encode directions run along and reaches the design as
    the prescription rotation, so no plugin acts on its value.

    Parameters
    ----------
    argument : str, optional
        Name of the sequence function argument it binds; ``None`` binds none.
    default : bool, optional
        Value the protocol starts at; ``None`` starts it at the sequence
        function's default, or ``False`` where it binds none.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Checkbox, Protocol
    >>> from pulserver.protocol import UIParam
    >>> entries = {UIParam.FAT_SAT: Checkbox("fat_sat")}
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
Entry = (
    TypeInFloat
    | DropdownFloat
    | TypeInInt
    | DropdownInt
    | Dropdown
    | Checkbox
    | StrEnum
    | int
)

_FLOATS = (TypeInFloat, DropdownFloat)
_INTS = (TypeInInt, DropdownInt)


def is_option(entry: Any) -> bool:
    """Whether an entry is a plugin option: a :class:`TypeInInt` with ``reload``."""
    return isinstance(entry, TypeInInt) and entry.reload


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


def _member(key: ProtocolKey, entry: Dropdown, value: Any) -> StrEnum:
    """Return the member of the entry's choices that ``value`` is or names."""
    try:
        return entry.choices(value)
    except ValueError:
        options = ", ".join(entry.choices)
        raise ValueError(f"{key}: {value!r} is not one of {options}") from None


def _averages(key: ProtocolKey, entry: TypeInInt, value: Any) -> int:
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


def _option(key: ProtocolKey, entry: TypeInInt, value: Any) -> int:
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


def _loaded_option(key: ProtocolKey, entry: TypeInInt, value: Any) -> int:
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


def _parameter(
    key: ProtocolKey, entry: Entry, defaults: Mapping[str, Any]
) -> Parameter:
    if _is_stated(entry):
        return Parameter(
            Kind.STRINGLIST, entry, InputMode.DROPDOWN, options=tuple(type(entry))
        )
    if _is_config(entry):
        return Parameter(Kind.CONFIG, int(entry), InputMode.OFF)
    argument = _binds(entry)
    # An entry that states its default may bind a name the app does not take,
    # for the plugin's own hooks to read.
    if argument is not None and argument not in defaults and entry.default is None:
        raise ValueError(f"{key} binds {argument!r}, which the app does not take")
    default = defaults.get(argument) if argument is not None else None
    if isinstance(entry, _FLOATS) and key in TIME_KEYS:
        return _time_parameter(key, entry, default)
    if isinstance(entry, _FLOATS):
        return _float_parameter(entry, default)
    if isinstance(entry, _INTS):
        return _int_parameter(key, entry, default)
    if isinstance(entry, Checkbox):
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
    key: ProtocolKey, entry: DropdownFloat, code: Any, system: pp.Opts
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


def _time_parameter(
    key: ProtocolKey, entry: TypeInFloat | DropdownFloat, default: Any
) -> Parameter:
    presets = getattr(entry, "presets", {})
    choices = getattr(entry, "options", ())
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


def _float_parameter(entry: TypeInFloat | DropdownFloat, default: Any) -> Parameter:
    if getattr(entry, "presets", None):
        raise ValueError(f"{entry.argument}: presets are offered at time keys only")
    options = getattr(entry, "options", ())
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


def _int_parameter(
    key: ProtocolKey, entry: TypeInInt | DropdownInt, default: Any
) -> Parameter:
    options = getattr(entry, "options", ())
    value = default if entry.default is None else int(entry.default)
    if value is None:
        value = getattr(entry, "automatic", None)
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
    return (
        key == UIParam.NEX and isinstance(entry, TypeInInt) and entry.argument is None
    )


class Protocol(Mapping[ProtocolKey, Any]):
    """The values of a plugin's protocol, in the units of the sequence function's arguments.

    An immutable mapping from ``ProtocolKey`` to value.
    A time is in seconds and a float in the unit of the argument it binds,
    metres for a length; an integer is an ``int``, a checkbox a ``bool``, a
    choice a member of its enum and an option an ``int``. A time entry showing a preset holds what the
    preset requests, a number of seconds or ``None`` for the sequence function's
    own shortest choice, and :meth:`preset` names the preset. The prescription
    entries bind no argument and keep the units of the wire: mm for the
    offset, unitless for the rotation.

    The wire carries integer microseconds for a time and the entry's own unit
    for a float, to six significant digits. :meth:`~pulserver.design.Protocol.from_wire` and
    :meth:`to_wire` are the only conversions between the two.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Protocol, TypeInFloat
    >>> from pulserver.protocol import UIParam
    >>> entries = {
    ...     UIParam.TE: TypeInFloat("te"),
    ...     UIParam.FOV: TypeInFloat("fov", unit="mm", scale=1e-3),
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
        """Return the protocol that wire values stand for.

        Parameters
        ----------
        entries : Mapping[``ProtocolKey``, ``Entry``]
            The declared entries: :attr:`SequencePlugin.protocol`.
        values : Mapping[``ProtocolKey``, Any]
            Wire values by key: integer microseconds or a preset code for a
            time, the entry's unit for a float, an option for a choice. A key
            of a configuration value or a user entry's name, which hold no value, is left
            out.
        system : pypulseqpp.Opts
            The scanner limits a callable preset is a function of.

        Returns
        -------
        Protocol
            The values in argument units.

        Raises
        ------
        ValueError
            If a key is neither a declared entry nor a prescription entry, a
            time is a preset its entry does not offer, a choice is not one
            of its options, or an option names another choice than the one
            the plugin is loaded with.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import Protocol, TypeInFloat
        >>> from pulserver.protocol import UIParam
        >>> Protocol.from_wire({UIParam.TE: TypeInFloat("te")}, {UIParam.TE: 8000}, pp.Opts())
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
            elif isinstance(entry, DropdownFloat) and entry.presets and value < 0:
                presets[key], converted[key] = _preset(key, entry, value, system)
            elif isinstance(entry, _FLOATS) and key in TIME_KEYS:
                converted[key] = _to_seconds(value)
            elif isinstance(entry, _FLOATS):
                converted[key] = _to_si(value, entry.scale)
            elif is_option(entry):
                converted[key] = _loaded_option(key, entry, value)
            elif _is_averages(key, entry):
                converted[key] = _averages(key, entry, value)
            elif isinstance(entry, _INTS):
                automatic = getattr(entry, "automatic", None)
                if automatic is not None and int(value) == automatic:
                    converted[key] = None
                else:
                    converted[key] = int(value)
            elif isinstance(entry, Checkbox):
                converted[key] = bool(value)
            else:
                converted[key] = _member(key, entry, value)
        return cls(entries, converted, presets)

    def to_wire(self) -> dict[ProtocolKey, float | int | bool | str]:
        """Return the wire values of the protocol, the inverse of :meth:`~pulserver.design.Protocol.from_wire`.

        A time showing a preset is its preset code. A float is rounded to six
        significant digits, the precision of a float32 parameter, and a time
        to the nearest microsecond, ties to even.

        Returns
        -------
        dict
            Wire value by key.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import Protocol, TypeInFloat
        >>> from pulserver.protocol import UIParam
        >>> protocol = Protocol({UIParam.TE: TypeInFloat("te")}, {UIParam.TE: 0.008})
        >>> protocol.to_wire()[UIParam.TE]
        8000
        """
        wire: dict[ProtocolKey, Any] = {}
        for key, value in self._values.items():
            entry = self._entries.get(key)
            if key in self._presets:
                wire[key] = self._presets[key]
            elif isinstance(entry, _FLOATS) and key in TIME_KEYS:
                wire[key] = _to_microseconds(value)
            elif isinstance(entry, _FLOATS):
                wire[key] = _to_ui(value, entry.scale)
            elif _is_averages(key, entry):
                wire[key] = float(value)
            elif isinstance(entry, _INTS):
                automatic = getattr(entry, "automatic", None)
                wire[key] = automatic if value is None else int(value)
            elif isinstance(entry, Checkbox):
                wire[key] = bool(value)
            else:
                wire[key] = value
        return wire

    @property
    def arguments(self) -> dict[str, Any]:
        """The values by the name of the sequence function argument each binds.

        The prescription entries bind no argument and are left out.
        """
        arguments = {}
        for key, value in self._values.items():
            argument = _binds(self._entries.get(key))
            if argument is not None:
                arguments[argument] = value
        return arguments

    def preset(self, key: ProtocolKey) -> TEPreset | TRPreset | None:
        """Return the preset a time key shows, or ``None`` where it shows none.

        The preset is the key of the entry's ``presets`` the wire value
        selected: a :class:`~pulserver.protocol.TEPreset` or
        :class:`~pulserver.protocol.TRPreset` member.

        Parameters
        ----------
        key : ``ProtocolKey``
            A time entry's key.

        Returns
        -------
        TEPreset or TRPreset or None
            The preset the wire value selected.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import DropdownFloat, Protocol
        >>> from pulserver.protocol import TEPreset, UIParam
        >>> entries = {UIParam.TE: DropdownFloat("te", presets={TEPreset.MINIMUM: None})}
        >>> protocol = Protocol.from_wire(entries, {UIParam.TE: TEPreset.MINIMUM}, pp.Opts())
        >>> protocol.preset(UIParam.TE)
        <TEPreset.MINIMUM: -2>
        >>> protocol.replace({UIParam.TE: 0.008}).preset(UIParam.TE) is None
        True
        """
        return self._presets.get(key)

    def replace(self, changes: Mapping[ProtocolKey, Any]) -> Protocol:
        """Return a protocol holding ``changes`` in place of the values they name.

        The values are in argument units, and a time given in seconds no
        longer shows a preset.

        Parameters
        ----------
        changes : Mapping[``ProtocolKey``, Any]
            New values by key, in argument units.

        Returns
        -------
        Protocol
            A new protocol; this one is unchanged.

        Raises
        ------
        ValueError
            If a key is not in the protocol, or a choice is not one of its
            options.

        Examples
        --------
        >>> from pulserver.design import Protocol, TypeInFloat
        >>> from pulserver.protocol import UIParam
        >>> protocol = Protocol({UIParam.TE: TypeInFloat("te")}, {UIParam.TE: 0.008})
        >>> protocol.replace({UIParam.TE: 0.01})[UIParam.TE]
        0.01
        """
        unknown = sorted(key for key in changes if key not in self._values)
        if unknown:
            raise ValueError(f"not entries of this protocol: {', '.join(unknown)}")
        values, presets = dict(self._values), dict(self._presets)
        for key, value in changes.items():
            entry = self._entries.get(key)
            if isinstance(entry, Dropdown):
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
