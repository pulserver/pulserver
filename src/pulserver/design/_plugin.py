"""Scanner-sequence plugins: a sequence function bound to the scanner protocol."""

from __future__ import annotations

import dataclasses
import difflib
import functools
import importlib.util
import inspect
import logging
import sys
from collections.abc import Callable, Hashable, Mapping, MutableMapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pypulseqpp as pp

from ..protocol import UIParam
from ..protocol._keys import WIRE_NAMES, ProtocolKey, UserKey, UserNameKey
from ..protocol._prescription import (
    FOV_OFFSET,
    FOV_ROTATION,
    PRESCRIPTION,
    prescribed_rotation,
)
from ..protocol._schema import InputMode, Kind, Parameter
from ..protocol._wire import DesignPeriod, Display, Validation
from . import _costs
from ._entries import (
    Checkbox,
    Entry,
    Protocol,
    TypeInFloat,
    TypeInInt,
    _is_averages,
    _option,
    _parameter,
    is_option,
)
from ._grad import MAIN, GradLayout
from ._rf import RfLayout

_log = logging.getLogger("pulserver.design")

#: Range of each prescription entry, in mm either side of the isocentre.
OFFSET_LIMIT_MM = 1000.0

# What pypulseqpp and PyPulseq raise for an event or a timing they cannot
# realize: ValueError, and AssertionError from PyPulseq's feasibility checks,
# such as an area that does not fit its duration.
_INFEASIBLE = (ValueError, AssertionError)

_FIRST_FILE = "sequence.seq"


def design_period(system: pp.Opts, name: str) -> float | None:
    """Return the period a scanner asked back for the :class:`DesignPeriod` named ``name``.

    The design limits carry it as ``design_period_<name>_us``; a plugin plays
    the subsequences of that period at no shorter a period.

    Parameters
    ----------
    system : pypulseqpp.Opts
        The design limits of the call.
    name : str
        The name of a period the plugin's evaluation states.

    Returns
    -------
    float or None
        The period in seconds; ``None`` where the scanner asked none.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import design_period
    >>> design_period(pp.Opts(), "field_pair") is None
    True
    """
    return getattr(system, "design_periods", {}).get(name)


@dataclass(frozen=True)
class Evaluation:
    """The outcome of :meth:`SequencePlugin.evaluate` for a valid protocol.

    Attributes
    ----------
    protocol
        The protocol the console shows back, holding the values the design
        achieves, such as the shortest echo time.
    duration
        Scan time in seconds. ``0.0`` states no estimate and is not invalid;
        the reply then reports an unknown scan time.
    info
        A note shown with the valid protocol. Whitespace, newlines included, is
        folded to single spaces on the wire.
    rf_layout
        The RF one TR of the protocol plays, from which a scanner estimates the
        RF of a protocol before it is designed. ``()`` or ``[]``, the default,
        states no estimate and is not invalid. Every control of the layout must
        be an entry of :attr:`SequencePlugin.protocol` whose value in
        ``protocol`` is positive, or the protocol is invalid.
    grad_layout
        The gradients a scanner estimates the heating of a protocol from: per
        subsequence it costs, the repetition of most gradient energy and the
        period it repeats at. ``()`` or ``[]``, the default, states no estimate,
        is not invalid, and leaves the gradient heating to the check of the
        stored design. A period whose control is the TR must be the TR of
        ``protocol``, an entry of :attr:`SequencePlugin.protocol`, or the
        protocol is invalid.
    sequence
        A representative design of the protocol, such as the repetitions or
        the echo train the evaluation designed, in the logical frame: the
        ones whose gradients are the largest of the scan, such as the views
        at the edges of k-space, so that what is read on it bounds what the
        scan plays. The
        design service checks nerve stimulation and slew rate on it before
        the scan is designed, and lowers the slew rate the protocol is
        designed under where they exceed their limits, so that the console
        shows what will play. ``None``, the default, states none: the slew
        rate is then lowered only when the generated design fails the check.
    echo_spacing
        The spacing of the echoes of the train the protocol plays, in
        seconds, which a console shows; ``None``, the default, states none.
        An EPI or FSE train states it; a gradient-echo train does not.
    pixel_bandwidth
        The receive bandwidth across one pixel of the readout field of view,
        in Hz: the sampling rate over the samples that span it. ``None``, the
        default, leaves a console to divide the bandwidth by the readout
        matrix, which only an oversampled readout needs to correct.
    frame_time
        The time one frame of a scan of several takes, in seconds: the volume
        TR of a time series, the frame of a cine. ``None``, the default,
        states none.
    periods
        The periods of the design a scanner may lengthen
        (:class:`DesignPeriod`), each at most once by name; ``()``, the
        default, states none.

    Examples
    --------
    >>> from pulserver.design import Evaluation, Protocol, TypeInFloat
    >>> from pulserver.protocol import UIParam
    >>> protocol = Protocol({UIParam.TE: TypeInFloat("te")}, {UIParam.TE: 0.008})
    >>> Evaluation(protocol, duration=12.5, info="shortest TE").duration
    12.5
    """

    protocol: Protocol
    duration: float = 0.0
    info: str = ""
    rf_layout: RfLayout | tuple[()] = ()
    grad_layout: GradLayout | tuple[()] = ()
    sequence: pp.Sequence | None = None
    echo_spacing: float | None = None
    pixel_bandwidth: float | None = None
    frame_time: float | None = None
    periods: tuple[DesignPeriod, ...] = ()


def _keyed_entries(name: str, entries: Mapping[str, Entry]) -> dict[ProtocolKey, Entry]:
    """Return ``entries`` by protocol key.

    Raises
    ------
    ValueError
        If a name is not a key the interpreter knows, or is a prescription
        entry.
    """
    unknown = sorted(key for key in entries if key not in WIRE_NAMES)
    if unknown:
        names = {key.lower(): key for key in WIRE_NAMES}
        close = sorted(
            {
                names[m]
                for n in unknown
                for m in difflib.get_close_matches(n.lower(), names)
            }
        )
        hint = f"; did you mean {close}?" if close else ""
        raise ValueError(
            f"{name} declares entries the interpreter does not know: {unknown}{hint}"
        )
    keyed = {WIRE_NAMES[key]: entry for key, entry in entries.items()}
    reserved = sorted(key.value for key in keyed if key in PRESCRIPTION)
    if reserved:
        raise ValueError(
            f"{name} binds the prescription entries {reserved}, which "
            "pulserver applies when it builds the IR"
        )
    return keyed


class OptionError(ValueError):
    """An option a plugin is loaded with that it does not declare, or a value it does not take."""


def _check_entries(name: str, keyed: Mapping[ProtocolKey, Entry]) -> None:
    """Check the user entries and options of a protocol.

    Raises
    ------
    ValueError
        If a user entry is not a type-in entry with a ``description``, another
        entry has one, or an option is not a user entry stating its default.
    """
    for key, entry in keyed.items():
        description = getattr(entry, "description", None)
        if isinstance(key, UserKey):
            if not isinstance(entry, TypeInFloat | TypeInInt) or not description:
                raise ValueError(
                    f"{name}: {key} is a user entry, a TypeInFloat or TypeInInt "
                    "with a description"
                )
        elif description is not None:
            raise ValueError(
                f"{name}: {key} is not a user entry and has no description"
            )
        if is_option(entry) and (not isinstance(key, UserKey) or entry.default is None):
            raise ValueError(
                f"{name}: the option {entry.argument} is a user entry stating its default"
            )


def _name_key(key: UserKey) -> UserNameKey:
    return UserNameKey[key.name]


class SequencePlugin:
    """A sequence function bound to the entries of the scanner protocol.

    A subclass sets :attr:`app` and, for the arguments the operator edits,
    :attr:`protocol`; without ``protocol`` the sequence function plays its
    defaults. Entries a request omits keep their initial values, the entry's
    ``default`` or else the sequence function's. Times travel as integer
    microseconds and other floats to six significant digits, the precision of a
    float32 parameter, so a reply stored in scanner parameters and sent back
    evaluates to itself.

    :meth:`~pulserver.design.SequencePlugin.validate` evaluates a request with :meth:`~pulserver.design.SequencePlugin.evaluate`, and
    :meth:`~pulserver.design.SequencePlugin.design` generates and writes it with :meth:`~pulserver.design.SequencePlugin.generate`. A subclass
    overrides the hooks :meth:`~pulserver.design.SequencePlugin.evaluate` and :meth:`~pulserver.design.SequencePlugin.generate`, and does not
    override :meth:`~pulserver.design.SequencePlugin.validate` or :meth:`~pulserver.design.SequencePlugin.design`.

    Attributes
    ----------
    app : callable
        The sequence function, ``app(system, **arguments)``. It takes the
        scanner limits, a :class:`pypulseqpp.Opts`, and the keyword arguments
        the entries of :attr:`protocol` bind, and returns a
        :class:`pypulseqpp.Sequence` or a list of them, which is a chain: the
        prescans first and the main sequence last. The defaults the listing
        shows are those of its signature, so a :func:`functools.partial` is a
        sequence function too. :meth:`~pulserver.design.SequencePlugin.generate` calls it, and so does an
        :meth:`~pulserver.design.SequencePlugin.evaluate` that designs the sequence; the default
        :meth:`~pulserver.design.SequencePlugin.evaluate` does not.
    protocol : mapping
        The entries the operator edits, by key: the interpreter's parameter
        names, which are the members of
        ``ProtocolKey`` that
        :class:`~pulserver.protocol.UIParam` collects. A plain string naming an
        entry is stored as its member. Empty by default. An entry that states
        its ``default`` may bind a name the app does not take; it is then read
        by the plugin's own :meth:`~pulserver.design.SequencePlugin.evaluate` and :meth:`~pulserver.design.SequencePlugin.generate`, which do
        not pass it to the app. A user entry (``UserKey``) is a
        :class:`~pulserver.design.TypeInFloat` or
        :class:`~pulserver.design.TypeInInt` with a ``description``, which
        the console shows as its name. A :class:`~pulserver.design.TypeInInt`
        with ``reload`` is an option: :meth:`protocol_entries` receives its
        value and returns the entries the plugin lists with it.
    options : dict
        The value of each option the plugin was loaded with, by name.
    strict_limits : bool
        Whether a design that exceeds a limit is refused as designed. By
        default, ``False``, the design service lowers the slew rate a design
        exceeding the nerve-stimulation or slew-rate limit is made under and
        designs it again; a strict plugin's design is never adjusted, and each
        file it writes sets the ``StrictLimits`` definition. A design whose
        sequence sets ``StrictLimits`` itself is held strictly too.

    Raises
    ------
    ValueError
        When a subclass is defined with a ``protocol`` key the interpreter does
        not know, which its parser would drop, with one of the prescription
        entries, which pulserver applies itself, or with a user entry that is
        not a type-in entry with a description.
    TypeError
        When a subclass is defined with a class as ``app``.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Evaluation, SequencePlugin, TypeInFloat
    >>> from pulserver.protocol import UIParam
    >>> def app(system, te=8e-3):
    ...     seq = pp.Sequence(system)
    ...     seq.add_block(pp.make_delay(te))
    ...     return seq
    >>> class Plugin(SequencePlugin):
    ...     app = app
    ...     protocol = {UIParam.TE: TypeInFloat("te", unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
    ...
    ...     def evaluate(self, system, protocol):
    ...         return Evaluation(protocol, self.app(system, **protocol.arguments).duration()[0])
    >>> reply = Plugin().validate(pp.Opts(), {UIParam.TE: 5000})
    >>> reply.valid, reply.duration, reply.values[UIParam.TE]
    (True, 0.005, 5000)
    """

    app: ClassVar[Callable[..., Any]]
    protocol: ClassVar[Mapping[ProtocolKey, Entry]] = {}
    strict_limits: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared = cls.__dict__
        app = declared.get("app")
        if inspect.isclass(app):
            raise TypeError(
                f"{cls.__name__} binds the class {app.__name__} as app; app is a "
                "function returning a sequence or a list of them"
            )
        if inspect.isfunction(app) or isinstance(app, functools.partial):
            cls.app = staticmethod(app)
        if "protocol" not in declared:
            return
        keyed = _keyed_entries(cls.__name__, declared["protocol"])
        _check_entries(cls.__name__, keyed)
        keyed.setdefault(UIParam.SWAP_PHASE_FREQ, Checkbox(default=True))
        cls.protocol = keyed

    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        declared = {
            entry.argument: (key, entry)
            for key, entry in type(self).protocol.items()
            if is_option(entry)
        }
        given = dict(options or {})
        unknown = sorted(set(given) - set(declared))
        if unknown:
            raise OptionError(
                f"{type(self).__name__} declares no option {', '.join(unknown)}"
            )
        self.options: dict[str, int] = {}
        for name, (key, entry) in declared.items():
            try:
                self.options[name] = _option(key, entry, given.get(name, entry.default))
            except ValueError as error:
                raise OptionError(str(error)) from None
        entries = self.protocol_entries(dict(self.options))
        keyed = _keyed_entries(type(self).__name__, entries)
        _check_entries(type(self).__name__, keyed)
        swap = type(self).protocol.get(UIParam.SWAP_PHASE_FREQ)
        if swap is not None:
            keyed.setdefault(UIParam.SWAP_PHASE_FREQ, swap)
        for name, (key, entry) in declared.items():
            if not is_option(keyed.get(key)):
                raise ValueError(
                    f"{type(self).__name__}.protocol_entries drops the option {name}"
                )
            keyed[key] = dataclasses.replace(entry, default=self.options[name])
        self.protocol = keyed

    def protocol_entries(self, options: dict[str, int]) -> dict[ProtocolKey, Entry]:  # noqa: ARG002 -- the signature of the hook a subclass overrides
        """Return the entries the plugin lists with the given options.

        The hook a subclass overrides when an option adds, removes or changes
        entries. The default returns :attr:`protocol`. The entries it returns
        keep every option of :attr:`protocol`.

        Parameters
        ----------
        options : dict
            The value of each option, by name.

        Returns
        -------
        dict
            Entry by protocol key.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, TypeInInt
        >>> from pulserver.protocol import UserKey
        >>> def app(system, n_extra=0):
        ...     return pp.Sequence(system)
        >>> class Plugin(SequencePlugin):
        ...     app = app
        ...     protocol = {
        ...         UserKey.USER40: TypeInInt("extra", range_max=1, default=0, reload=True, description="Extra delays (0 off, 1 on)"),
        ...     }
        ...
        ...     def protocol_entries(self, options):
        ...         entries = dict(self.protocol)
        ...         if options["extra"]:
        ...             entries[UserKey.USER12] = TypeInInt("n_extra", range_max=8, description="Extra delays")
        ...         return entries
        >>> UserKey.USER12 in Plugin().protocol, UserKey.USER12 in Plugin({"extra": 1}).protocol
        (False, True)
        """
        return dict(self.protocol)

    def listing(self) -> dict[ProtocolKey, Parameter]:
        """Return the protocol with its schema, at the sequence function's defaults.

        An argument defaulting to ``None`` shows the preset that requests
        ``None``. The ``PRESCRIPTION`` entries of ``pulserver.protocol``
        follow the declared ones, not editable in the UI: the offset at zero
        (mm), the rotation at the identity.

        Returns
        -------
        dict
            ``pulserver.protocol.Parameter`` by key, in the order the
            interpreter lists them.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, TypeInFloat
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     app = app
        ...     protocol = {UIParam.TE: TypeInFloat("te", unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        >>> plugin, system = Plugin(), pp.Opts()
        >>> listing = plugin.listing()
        >>> listing[UIParam.TE].value, listing[UIParam.TE].unit
        (8000, 'us')
        """
        defaults = self._defaults()
        listing = {}
        for key, entry in self.protocol.items():
            if isinstance(key, UserKey):
                listing[_name_key(key)] = Parameter(Kind.DESCRIPTION, entry.description)
            listing[key] = _parameter(key, entry, defaults)
        for key in FOV_OFFSET:
            listing[key] = Parameter(
                Kind.FLOAT,
                0.0,
                InputMode.OFF,
                -OFFSET_LIMIT_MM,
                OFFSET_LIMIT_MM,
                0.1,
                "mm",
            )
        for key, value in zip(FOV_ROTATION, np.eye(3).ravel(), strict=True):
            listing[key] = Parameter(
                Kind.FLOAT, float(value), InputMode.OFF, -1.0, 1.0, 1e-6, ""
            )
        return listing

    def evaluate(self, system: pp.Opts, protocol: Protocol) -> Evaluation | None:  # noqa: ARG002 -- the signature of the hook a subclass overrides
        """Evaluate a requested protocol, or refuse it by raising.

        The hook a subclass overrides to check a protocol and to state what the
        console shows with it. Returning ``None`` is returning
        ``Evaluation(protocol)``. An exception makes the protocol invalid, as
        :meth:`~pulserver.design.SequencePlugin.validate` describes.

        The default accepts the protocol unchanged with no scan time estimate,
        and does not call the sequence function.

        A console waits for each evaluation, so an override is a simplified
        design: it states the scan time exactly, an upper bound of the RF
        and a repetition whose gradients stand for the scan's, and leaves to
        :meth:`~pulserver.design.SequencePlugin.generate` what takes a solve, an optimization or the whole
        scan.

        Parameters
        ----------
        system : pypulseqpp.Opts
            The scanner limits the sequence is designed under.
        protocol : Protocol
            The requested protocol, in the units of the sequence function's arguments.

        Returns
        -------
        Evaluation or None
            The protocol to show back, the scan time and a note.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, TypeInFloat
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     app = app
        ...     protocol = {UIParam.TE: TypeInFloat("te", unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        >>> plugin, system = Plugin(), pp.Opts()
        >>> from pulserver.design import Protocol
        >>> protocol = Protocol.from_wire(plugin.protocol, {UIParam.TE: 5000}, system)
        >>> plugin.evaluate(system, protocol).protocol is protocol
        True
        """
        return Evaluation(protocol)

    def generate(
        self, system: pp.Opts, protocol: Protocol
    ) -> pp.Sequence | list[pp.Sequence]:
        """Return what :meth:`~pulserver.design.SequencePlugin.design` writes for a protocol.

        The hook a subclass overrides to build the sequence. The default
        returns ``app(system, **protocol.arguments)``.

        Parameters
        ----------
        system : pypulseqpp.Opts
            The scanner limits the sequence is designed under.
        protocol : Protocol
            The requested protocol, in the units of the sequence function's arguments.

        Returns
        -------
        pypulseqpp.Sequence or list of pypulseqpp.Sequence
            A sequence, or a chain of them, prescans first and the main
            sequence last.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, TypeInFloat
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     app = app
        ...     protocol = {UIParam.TE: TypeInFloat("te", unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        >>> plugin, system = Plugin(), pp.Opts()
        >>> from pulserver.design import Protocol
        >>> protocol = Protocol.from_wire(plugin.protocol, {UIParam.TE: 5000}, system)
        >>> plugin.generate(system, protocol).duration()[0]
        0.005
        """
        return self.app(system, **protocol.arguments)

    def validate(
        self,
        system: pp.Opts,
        request: Mapping[ProtocolKey, Any],
        exam: Path | str | None = None,
    ) -> Validation:
        """Return the validation of a request, as the wire carries it.

        The request is in wire values, completed with the initial values of the
        entries it omits. It is converted to a :class:`Protocol`, its
        prescription rotation is checked to be orthonormal, and :meth:`~pulserver.design.SequencePlugin.evaluate`
        runs; nothing is generated. This is the one boundary between a request
        and the code of a plugin.

        A valid reply carries the evaluated protocol, the duration of the
        evaluation times the protocol's averages (``nex``), ``None`` where it
        is ``0.0``, its note, its RF layout,
        ``None`` where it states none or plays no RF, and its gradient
        layout, ``None`` where it states none. An exception raised by
        any of these steps makes the reply invalid, carrying the request, and
        is logged with its traceback. A control of the RF layout that is not an
        entry of :attr:`protocol`, or whose value in the evaluated protocol is
        not positive, is a ``ValueError`` naming it, and so is a period of the
        gradient layout that follows a TR :attr:`protocol` does not declare or
        is not the evaluated TR. ``ValueError`` and
        ``AssertionError``, which pypulseqpp and PyPulseq raise for a protocol
        they cannot realize, are logged at WARNING and the message is the
        reply's ``info``. Any other exception is logged at ERROR, and the
        ``info`` is ``"<ExceptionType> in <Plugin>.evaluate"``.

        ``exam``, the directory of the current exam's cache, is passed to
        :meth:`~pulserver.design.SequencePlugin.evaluate` as its ``exam`` argument where it takes one, and read
        with :func:`load_exam`.

        Parameters
        ----------
        system : pypulseqpp.Opts
            The scanner limits the sequence is designed under.
        request : Mapping[``ProtocolKey``, Any]
            Wire values by key; keys it omits keep their initial values.
        exam : Path or str, default=None
            Directory of the current exam's cache.

        Returns
        -------
        ``Validation``
            The evaluated protocol in wire values, scan time, note and
            layouts where valid; the request and the reason where not.

        Raises
        ------
        ValueError
            If the declared entries are inconsistent with the sequence function, as
            :meth:`listing` reports; this is a defect of the plugin and not of
            the request.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, TypeInFloat
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     app = app
        ...     protocol = {UIParam.TE: TypeInFloat("te", unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        >>> plugin, system = Plugin(), pp.Opts()
        >>> reply = plugin.validate(system, {UIParam.TE: 5000})
        >>> reply.valid, reply.values[UIParam.TE]
        (True, 5000)
        """
        return self._validated(system, request, exam)[0]

    def design(
        self,
        system: pp.Opts,
        request: Mapping[ProtocolKey, Any],
        directory: Path | str,
        exam: Path | str | None = None,
    ) -> tuple[Validation, list[str]]:
        """Write the sequence of a request into ``directory`` as signed binary Pulseq.

        The request is evaluated as in :meth:`~pulserver.design.SequencePlugin.validate`, :meth:`~pulserver.design.SequencePlugin.generate`
        builds the sequence of the requested protocol, and each sequence is
        written into ``directory``, which must exist. The request is designed
        as it stands: a request that evaluates to other values is designed
        from the values it was given, so a design that is a function of the
        evaluated protocol is made from ``validate(...).values``.

        The main sequence, the last of a chain, is played as many times as
        the protocol's averages (``nex``) ask, written into its block table
        after it is deduplicated (:meth:`pypulseqpp.Sequence.expand_repeats`),
        each repetition past the first numbered by ``AVG``; one average writes
        it as designed.

        The first file is ``sequence.seq``. Each later file of a chain is
        ``sequence_prescan<n>.seq``, ``n`` counting from 2, or
        ``sequence_main.seq`` for the last, and each file names the next as its
        ``NextSequence`` definition, so the chain is one scan. ``exam`` is
        passed to :meth:`~pulserver.design.SequencePlugin.evaluate` and :meth:`~pulserver.design.SequencePlugin.generate` as :meth:`~pulserver.design.SequencePlugin.validate`
        passes it.

        Parameters
        ----------
        system : pypulseqpp.Opts
            The scanner limits the sequence is designed under.
        request : Mapping[``ProtocolKey``, Any]
            Wire values by key, as :meth:`~pulserver.design.SequencePlugin.validate` takes them.
        directory : Path or str
            Existing directory the files are written into.
        exam : Path or str, default=None
            Directory of the current exam's cache.

        Returns
        -------
        ``Validation``
            As :meth:`~pulserver.design.SequencePlugin.validate` returns it.
        list of str
            Written paths in play order, prescans first; empty for an invalid
            request, for which nothing is written.

        Raises
        ------
        TypeError
            If ``app`` returns neither a sequence nor a list of them.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, TypeInFloat
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     app = app
        ...     protocol = {UIParam.TE: TypeInFloat("te", unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        >>> plugin, system = Plugin(), pp.Opts()
        >>> import os, tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     reply, paths = plugin.design(system, {UIParam.TE: 5000}, directory)
        ...     written = [os.path.basename(path) for path in paths]
        >>> reply.valid, written
        (True, ['sequence.seq'])
        """
        validation, paths, _ = self._design(system, request, directory, exam)
        return validation, paths

    def _design(
        self,
        system: pp.Opts,
        request: Mapping[ProtocolKey, Any],
        directory: Path | str,
        exam: Path | str | None = None,
        definitions: Mapping[str, Any] | None = None,
    ) -> tuple[Validation, list[str], list[tuple[Path, pp.Sequence]]]:
        """Return what :meth:`~pulserver.design.SequencePlugin.design` returns, with each written path and its sequence as written.

        Each file also sets ``definitions``, where given.
        """
        validation, protocol = self._validated(system, request, exam)
        if protocol is None:
            return validation, [], []
        built = _hook(self.generate, system, protocol, exam)
        paths = _write(
            built,
            Path(directory) / _FIRST_FILE,
            _averages(self.protocol, protocol),
            definitions,
        )
        chain = [built] if isinstance(built, pp.Sequence) else built
        return validation, paths, list(zip(map(Path, paths), chain, strict=True))

    def _defaults(self) -> dict[str, Any]:
        """Return the default of each argument of the sequence function, ``inspect.Parameter.empty`` for none."""
        # The first parameter is the scanner limits.
        arguments = list(inspect.signature(self.app).parameters.values())[1:]
        return {
            argument.name: argument.default
            for argument in arguments
            if argument.kind not in (argument.VAR_POSITIONAL, argument.VAR_KEYWORD)
        }

    @property
    def reads_exam(self) -> bool:
        """Whether :meth:`~pulserver.design.SequencePlugin.evaluate` or :meth:`~pulserver.design.SequencePlugin.generate` takes ``exam``."""
        return any(_takes_exam(hook) for hook in (self.evaluate, self.generate))

    def _validated(
        self,
        system: pp.Opts,
        request: Mapping[ProtocolKey, Any],
        exam: Path | str | None = None,
    ) -> tuple[Validation, Protocol | None]:
        """Return the validation of a request and the protocol it requests, ``None`` where invalid."""
        validation, protocol, _ = self._evaluated(system, request, exam)
        return validation, protocol

    def _evaluated(
        self,
        system: pp.Opts,
        request: Mapping[ProtocolKey, Any],
        exam: Path | str | None = None,
    ) -> tuple[Validation, Protocol | None, pp.Sequence | None]:
        """Return what :meth:`_validated` returns and the evaluation's representative sequence, ``None`` where it states none."""
        listing = self.listing()
        values = {key: p.value for key, p in listing.items() if p.editable}
        values.update(request)
        name = type(self).__name__
        try:
            prescribed_rotation(values)
            protocol = Protocol.from_wire(self.protocol, values, system)
            with _costs.recording() as recorded:
                evaluation = _hook(self.evaluate, system, protocol, exam)
            if evaluation is None:
                evaluation = Evaluation(protocol)
            _costs.log_costs(name, recorded, evaluation)
            layout = _stated_layout(evaluation)
            grad = _stated_grad_layout(self.protocol, evaluation)
            periods = _stated_periods(evaluation)
            wire = evaluation.protocol.to_wire()
            duration = float(evaluation.duration) * _averages(
                self.protocol, evaluation.protocol
            )
            info = evaluation.info
            sequence = evaluation.sequence
            display = Display(
                evaluation.echo_spacing,
                evaluation.pixel_bandwidth,
                evaluation.frame_time,
            )
        except _INFEASIBLE as error:
            message = str(error) or type(error).__name__
            _log.warning(
                "infeasible protocol in %s.evaluate: %s",
                name,
                message,
                exc_info=_log.isEnabledFor(logging.DEBUG),
            )
        except Exception as error:
            message = f"{type(error).__name__} in {name}.evaluate"
            _log.error("%s", message, exc_info=True)
        else:
            valid = Validation(
                True, duration or None, info, wire, layout, display, grad, periods
            )
            return valid, protocol, sequence
        asked = {key: value for key, value in values.items() if key in listing}
        return Validation(False, None, message, asked), None, None


def requested_options(
    protocol: Mapping[ProtocolKey, Entry], values: Mapping[ProtocolKey, Any]
) -> dict[str, int]:
    """Return the options wire values state at the option entries of ``protocol``, by name.

    An option entry ``values`` does not hold is left out. ``protocol`` is
    the protocol of any load of the plugin: an option is at the same user
    entry in all of them.

    Raises
    ------
    ValueError
        If a value is not a whole number within the option's range.
    """
    found = {}
    for key, entry in protocol.items():
        if is_option(entry) and key in values:
            found[entry.argument] = _option(key, entry, values[key])
    return found


def _takes_exam(hook: Callable[..., Any]) -> bool:
    return "exam" in inspect.signature(hook).parameters


def _hook(
    hook: Callable[..., Any],
    system: pp.Opts,
    protocol: Protocol,
    exam: Path | str | None,
) -> Any:
    if exam is not None and _takes_exam(hook):
        return hook(system, protocol, exam=Path(exam))
    return hook(system, protocol)


def load_exam(exam: Path | str) -> MutableMapping[Hashable, Any]:
    """Return the cache of the exam whose directory a design hook was given.

    The values the exam's reconstructions stored, such as ``b0_map``,
    ``b1_map`` and ``coil_sensitivities``, as a
    :class:`~pulserver.recon.ExamCache` over ``exam``. A key no
    reconstruction stored raises ``KeyError``. The values are those of the
    series that measured them, on their own grid.

    Parameters
    ----------
    exam : Path or str
        Directory of the exam's cache.

    Returns
    -------
    MutableMapping
        The cache; reads and writes go to ``exam``.

    Examples
    --------
    >>> import tempfile
    >>> from pulserver.design import load_exam
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     "b0_map" in load_exam(directory)
    False
    """
    from ..recon import ExamCache

    exam = Path(exam)
    return ExamCache(exam.name, exam)


def _stated_layout(evaluation: Evaluation) -> RfLayout | None:
    """Return the RF layout of an evaluation, ``None`` where it states none or plays no RF.

    Raises
    ------
    TypeError
        If ``rf_layout`` is neither an :class:`RfLayout` nor empty.
    """
    layout = evaluation.rf_layout
    if not isinstance(layout, RfLayout):
        if isinstance(layout, tuple | list) and not layout:
            return None
        raise TypeError(
            f"rf_layout is an RfLayout or empty, not {type(layout).__name__}"
        )
    return layout if len(layout.instances.definition) else None


def _stated_periods(evaluation: Evaluation) -> tuple[DesignPeriod, ...]:
    """Return the evaluation's periods.

    Raises
    ------
    TypeError
        If a period is not a :class:`DesignPeriod`.
    ValueError
        If two periods share a name.
    """
    periods = tuple(evaluation.periods)
    for period in periods:
        if not isinstance(period, DesignPeriod):
            raise TypeError(f"a period is a DesignPeriod, not {type(period).__name__}")
    names = [period.name for period in periods]
    if len(set(names)) != len(names):
        raise ValueError(f"a period is stated once by name, not {names}")
    return periods


def _stated_grad_layout(
    declared: Mapping[ProtocolKey, Entry], evaluation: Evaluation
) -> GradLayout | None:
    """Return the gradient layout of an evaluation, ``None`` where it states none.

    Raises
    ------
    TypeError
        If ``grad_layout`` is neither a :class:`GradLayout` nor empty.
    ValueError
        If the ``main`` repetition's period is not the evaluated TR to the
        microsecond, or the TR is not an entry of ``declared``.
    """
    layout = evaluation.grad_layout
    if not isinstance(layout, GradLayout):
        if isinstance(layout, tuple | list) and not layout:
            return None
        raise TypeError(
            f"grad_layout is a GradLayout or empty, not {type(layout).__name__}"
        )
    for repetition in layout.repetitions:
        if repetition.name != MAIN:
            continue
        if UIParam.TR not in declared:
            raise ValueError(
                "the main gradient period is the TR, which is not an entry of the "
                "protocol"
            )
        value = evaluation.protocol.get(UIParam.TR)
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or abs(value - repetition.period) > 1e-6
        ):
            raise ValueError(
                f"the main gradient period, {repetition.period!r} s, is not the "
                f"evaluated TR {value!r}"
            )
    return layout if layout.repetitions else None


def _averages(entries: Mapping[ProtocolKey, Entry], protocol: Protocol) -> int:
    """Return how many times the design plays its main sequence: NEX where it binds no argument, else 1.

    A plugin that binds NEX to an argument of its own plays its averages itself.
    """
    if not _is_averages(UIParam.NEX, entries.get(UIParam.NEX)):
        return 1
    return int(protocol[UIParam.NEX])


def _write(
    built: pp.Sequence | list[pp.Sequence],
    first: Path,
    averages: int = 1,
    definitions: Mapping[str, Any] | None = None,
) -> list[str]:
    """Write a sequence or a chain of them as signed binary Pulseq; return the paths in play order.

    Each sequence sets ``definitions`` and is deduplicated in place before it
    is written, and the main sequence, the last, then played ``averages``
    times in its block table.
    """
    chain = [built] if isinstance(built, pp.Sequence) else built
    if (
        not isinstance(chain, list | tuple)
        or not chain
        or not all(isinstance(seq, pp.Sequence) for seq in chain)
    ):
        raise TypeError(
            "the app returned neither a Sequence nor a list of Sequences: "
            f"{type(built).__name__}"
        )
    later = [f"prescan{n}" for n in range(2, len(chain))] + ["main"]
    paths = [first] + [
        first.with_name(f"{first.stem}_{name}.seq") for name in later[: len(chain) - 1]
    ]
    for seq, path, following in zip(chain, paths, [*paths[1:], None], strict=True):
        for key, value in (definitions or {}).items():
            seq.set_definition(key=key, value=value)
        if following is not None:
            seq.set_definition(key="NextSequence", value=following.name)
        seq.remove_duplicates(in_place=True)
        if following is None and averages > 1:
            seq.expand_repeats(averages)
        pp.io.write(seq, str(path), binary=True, remove_duplicates=False)
    return [str(path) for path in paths]


def load_sequence_plugin(
    path: Path, options: Mapping[str, Any] | None = None
) -> SequencePlugin:
    """Import a plugin file and instantiate the one SequencePlugin it defines.

    The module is registered as ``pulserver_plugin_<file stem>``; loading
    another file with the same stem replaces it. The plugin is instantiated at
    ``options``, its option values by name (``SequencePlugin.options``),
    the defaults of its options for those left out.

    Parameters
    ----------
    path : Path
        The plugin file.
    options : Mapping[str, int], default=None
        Option values by name.

    Returns
    -------
    SequencePlugin
        An instance of the plugin class the file defines.

    Raises
    ------
    ValueError
        If the file defines no SequencePlugin subclass, or more than one; or
        if ``options`` names an option the plugin does not declare, or gives
        one a value it does not take.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> from pulserver.design import load_sequence_plugin
    >>> source = '''
    ... import pypulseqpp as pp
    ... from pulserver.design import SequencePlugin
    ...
    ... def app(system):
    ...     return pp.Sequence(system)
    ...
    ... class Empty(SequencePlugin):
    ...     app = app
    ... '''
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     file = pathlib.Path(directory) / "empty.py"
    ...     _ = file.write_text(source)
    ...     plugin = load_sequence_plugin(file)
    >>> type(plugin).__name__
    'Empty'
    """
    path = Path(path)
    from .._site_packages import requirements

    requirements(path)
    name = f"pulserver_plugin_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    found = [
        obj
        for obj in vars(module).values()
        if inspect.isclass(obj)
        and issubclass(obj, SequencePlugin)
        and obj.__module__ == name
    ]
    if len(found) != 1:
        raise ValueError(
            f"{path} defines {len(found)} SequencePlugin subclasses; a plugin defines one"
        )
    return found[0](options)
