"""Scanner-sequence plugins: a sequence function bound to the scanner protocol."""

from __future__ import annotations

import dataclasses
import difflib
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
    Entry,
    Flag,
    Float,
    Int,
    Protocol,
    _binds,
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
    """Return the scanner-requested duration of a named :class:`DesignPeriod`.

    The design limits specify the duration as ``design_period_<name>_us``.
    The plugin must not generate the associated subsequences with a shorter
    period.

    Parameters
    ----------
    system : pypulseqpp.Opts
        Design limits for the call.
    name : str
        Name of a period specified in the plugin evaluation.

    Returns
    -------
    float or None
        Requested period in seconds, or ``None`` if unspecified.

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
    """Result of protocol evaluation by :meth:`SequencePlugin.evaluate`.

    The default values of ``duration``, ``rf_layout``, ``grad_layout``,
    ``sequence``, ``echo_spacing``, ``pixel_bandwidth``, ``frame_time`` and
    ``periods`` indicate unavailable estimates, not an invalid protocol. A
    representative sequence contains the repetitions or echo train with the
    largest gradients (e.g. at the edges of k-space), so their checks bound
    the corresponding quantities for the complete scan.

    Attributes
    ----------
    protocol
        Resolved protocol returned to the console, including achieved design
        values such as the shortest echo time.
    duration
        Estimated scan duration in seconds; ``0.0`` means unknown.
    info
        Status message returned with the protocol; whitespace is collapsed
        to single spaces on the wire.
    rf_layout
        RF definitions and instances of one TR for scanner RF estimates.
        ``()`` or ``[]`` indicates no estimate.
    grad_layout
        Highest-gradient-energy repetition and period of each subsequence for
        heating estimates. ``()`` or ``[]`` indicates no estimate.
    sequence
        Representative sequence in the logical frame, checked for PNS and
        slew rate. ``None`` indicates no representative sequence.
    echo_spacing
        Echo spacing in seconds, e.g. for EPI or FSE; ``None`` if unspecified.
    pixel_bandwidth
        Receiver bandwidth per pixel in the readout direction, in Hz.
        With ``None``, the console divides bandwidth by readout matrix size.
    frame_time
        Frame duration in seconds (e.g. volume TR in a time series or cine
        frame duration); ``None`` if unspecified.
    periods
        Design periods that the scanner may lengthen (:class:`DesignPeriod`),
        with distinct names.

    Notes
    -----
    - Every RF layout control must correspond to an entry of
      :attr:`SequencePlugin.protocol` with a positive resolved value. A
      gradient layout period controlled by TR must equal the resolved TR.
      Otherwise, the protocol is invalid.
    - If the gradient layout is empty, the service estimates gradient heating
      from the stored design.
    - The design service checks PNS and slew rate on the representative sequence
      before scan generation. If a limit is exceeded, it reduces the slew-rate
      limit for sequence design, allowing the console to display the resulting
      protocol. Without a representative sequence, this adjustment occurs only
      if the generated design fails the check.

    Examples
    --------
    >>> from pulserver.design import Evaluation, Protocol, Float
    >>> from pulserver.protocol import UIParam
    >>> protocol = Protocol({UIParam.TE: Float("te")}, {UIParam.TE: 0.008})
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
        If a user entry is not a ``Float`` or ``Int`` with a ``description``, another
        entry has one, or an option is not a user entry stating its default.
    """
    for key, entry in keyed.items():
        description = getattr(entry, "description", None)
        if isinstance(key, UserKey):
            if not isinstance(entry, Float | Int) or not description:
                raise ValueError(
                    f"{name}: {key} is a user entry, a Float or Int with a description"
                )
        elif description is not None:
            raise ValueError(
                f"{name}: {key} is not a user entry and has no description"
            )
        if (
            _binds(entry) is not None
            and entry.default is None
            and getattr(entry, "automatic", None) is None
        ):
            raise ValueError(
                f"{name}: {key} binds {entry.argument!r} and states no default"
            )
        if is_option(entry) and (not isinstance(key, UserKey) or entry.default is None):
            raise ValueError(
                f"{name}: the option {entry.argument} is a user entry stating its default"
            )


def _name_key(key: UserKey) -> UserNameKey:
    return UserNameKey[key.name]


class SequencePlugin:
    """Sequence plugin binding scanner protocol entries to a sequence function.

    A subclass declares the editable entries in :attr:`protocol` and implements
    :meth:`~pulserver.design.SequencePlugin.generate` to construct the sequence.
    It may override :meth:`~pulserver.design.SequencePlugin.evaluate` but must
    not override :meth:`~pulserver.design.SequencePlugin.validate` or
    :meth:`~pulserver.design.SequencePlugin.design`. Omitted request entries
    retain their default values.

    Attributes
    ----------
    protocol : mapping
        Editable protocol entries by protocol key, as enumerated by
        :class:`~pulserver.protocol.UIParam`; empty by default.
    options : dict
        Plugin option values used at instantiation, by name.
    strict_limits : bool
        Whether to reject a design exceeding a limit without adjustment;
        ``False`` by default.
    enable_pmc : bool
        Whether prospective motion correction requires design limits valid
        for arbitrary rotations on a site that follows head poses.

    Raises
    ------
    ValueError
        When a subclass declares an unknown or reserved prescription key,
        a user entry other than a ``Float`` or ``Int`` with a description, or
        a bound entry without a default.

    Notes
    -----
    - ``validate`` invokes ``evaluate`` and ``design`` invokes ``generate``.
    - Time values are exchanged as integer microseconds and other floats to
      six significant digits, so a resolved protocol stored in float32 scanner
      parameters is unchanged when evaluated again.
    - String protocol keys are converted to their enumeration members.
      A bound entry must specify its default. User entries (UserKey) use
      :class:`~pulserver.design.Float` or :class:`~pulserver.design.Int` with
      a console label in ``description``. An ``Int`` with ``reload=True``
      defines an option: :meth:`protocol_entries` returns the protocol entries
      for its value.
    - By default, the design service reduces the slew-rate limit and redesigns
      a sequence that exceeds the PNS or slew-rate limit. Strict plugins do
      not permit this adjustment and set the Pulseq ``StrictLimits`` definition
      in every sequence file. Sequences explicitly setting this definition
      are also subject to strict limits.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import Evaluation, SequencePlugin, Float
    >>> from pulserver.protocol import UIParam
    >>> def app(system, te=8e-3):
    ...     seq = pp.Sequence(system)
    ...     seq.add_block(pp.make_delay(te))
    ...     return seq
    >>> class Plugin(SequencePlugin):
    ...     protocol = {UIParam.TE: Float("te", default=8.0, unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
    ...
    ...     def evaluate(self, system, protocol):
    ...         return Evaluation(protocol, app(system, **protocol.arguments).duration()[0])
    ...
    ...     def generate(self, system, protocol):
    ...         return app(system, **protocol.arguments)
    >>> reply = Plugin().validate(pp.Opts(), {UIParam.TE: 5000})
    >>> reply.valid, reply.duration, reply.values[UIParam.TE]
    (True, 0.005, 5000)
    """

    protocol: ClassVar[Mapping[ProtocolKey, Entry]] = {}
    strict_limits: ClassVar[bool] = False
    enable_pmc: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared = cls.__dict__
        if "protocol" not in declared:
            return
        keyed = _keyed_entries(cls.__name__, declared["protocol"])
        _check_entries(cls.__name__, keyed)
        keyed.setdefault(UIParam.SWAP_PHASE_FREQ, Flag(default=True))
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
        """Return the protocol entries for the supplied plugin options.

        A subclass overrides this hook when options add, remove or change
        protocol entries. By default it returns :attr:`protocol`. All declared
        plugin options must remain in the returned mapping.

        Parameters
        ----------
        options : dict
            Plugin option values by name.

        Returns
        -------
        dict
            Entry definitions indexed by protocol key.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, Int
        >>> from pulserver.protocol import UserKey
        >>> def app(system, n_extra=0):
        ...     return pp.Sequence(system)
        >>> class Plugin(SequencePlugin):
        ...     protocol = {
        ...         UserKey.USER40: Int("extra", range_max=1, default=0, reload=True, description="Extra delays (0 off, 1 on)"),
        ...     }
        ...
        ...     def protocol_entries(self, options):
        ...         entries = dict(self.protocol)
        ...         if options["extra"]:
        ...             entries[UserKey.USER12] = Int("n_extra", default=0, range_max=8, description="Extra delays")
        ...         return entries
        ...
        ...     def generate(self, system, protocol):
        ...         return app(system, **protocol.arguments)
        >>> UserKey.USER12 in Plugin().protocol, UserKey.USER12 in Plugin({"extra": 1}).protocol
        (False, True)
        """
        return dict(self.protocol)

    def listing(self) -> dict[ProtocolKey, Parameter]:
        """Return the protocol schema and initial values.

        The non-editable ``PRESCRIPTION`` entries from ``pulserver.protocol``
        follow the declared entries, with zero field-of-view offset (mm)
        and the identity rotation matrix.

        Returns
        -------
        dict
            ``pulserver.protocol.Parameter`` by key, in console listing order.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, Float
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     protocol = {UIParam.TE: Float("te", default=8.0, unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        ...
        ...     def generate(self, system, protocol):
        ...         return app(system, **protocol.arguments)
        >>> plugin, system = Plugin(), pp.Opts()
        >>> listing = plugin.listing()
        >>> listing[UIParam.TE].value, listing[UIParam.TE].unit
        (8000, 'us')
        """
        listing = {}
        for key, entry in self.protocol.items():
            if isinstance(key, UserKey):
                listing[_name_key(key)] = Parameter(Kind.DESCRIPTION, entry.description)
            listing[key] = _parameter(key, entry)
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
        """Evaluate a requested protocol or raise an exception if infeasible.

        A subclass overrides this hook to evaluate a requested protocol and
        supply the figures displayed at the console. Returning ``None`` is
        equivalent to ``Evaluation(protocol)``. Exception handling is defined
        by :meth:`~pulserver.design.SequencePlugin.validate`. The default accepts
        the protocol unchanged, without estimating scan time or generating a sequence.

        Parameters
        ----------
        system : pypulseqpp.Opts
            Scanner limits used for sequence design.
        protocol : pulserver.design.Protocol
            Requested protocol in sequence-function units.

        Returns
        -------
        pulserver.design.Evaluation or None
            Resolved protocol, scan duration and status message.

        Notes
        -----
        - Evaluation is required at each console edit. An override implements a
          representative design that provides exact scan duration, an upper bound
          on RF load and a representative gradient repetition. Calculations
          requiring a solve, optimization or the complete scan belong in
          :meth:`~pulserver.design.SequencePlugin.generate`.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, Float
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     protocol = {UIParam.TE: Float("te", default=8.0, unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        ...
        ...     def generate(self, system, protocol):
        ...         return app(system, **protocol.arguments)
        >>> plugin, system = Plugin(), pp.Opts()
        >>> from pulserver.design import Protocol
        >>> protocol = Protocol.from_wire(plugin.protocol, {UIParam.TE: 5000}, system)
        >>> plugin.evaluate(system, protocol).protocol is protocol
        True
        """
        return Evaluation(protocol)

    def generate(
        self, system: pp.Opts, protocol: Protocol
    ) -> pp.Sequence | list[pp.Sequence] | tuple[pp.Sequence, ...]:
        """Generate a sequence or sequence chain for a requested protocol.

        A subclass implements this hook, typically by invoking its sequence
        function with ``protocol.arguments``. The result is written by
        :meth:`~pulserver.design.SequencePlugin.design`.

        Parameters
        ----------
        system : pypulseqpp.Opts
            Scanner limits used for sequence design.
        protocol : pulserver.design.Protocol
            Requested protocol in sequence-function units.

        Returns
        -------
        pypulseqpp.Sequence or list or tuple of pypulseqpp.Sequence
            Single sequence or sequence chain, with prescans first and the
            main sequence last.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, Float
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     protocol = {UIParam.TE: Float("te", default=8.0, unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        ...
        ...     def generate(self, system, protocol):
        ...         return app(system, **protocol.arguments)
        >>> plugin, system = Plugin(), pp.Opts()
        >>> from pulserver.design import Protocol
        >>> protocol = Protocol.from_wire(plugin.protocol, {UIParam.TE: 5000}, system)
        >>> plugin.generate(system, protocol).duration()[0]
        0.005
        """
        raise NotImplementedError(f"{type(self).__name__} implements generate()")

    def validate(
        self,
        system: pp.Opts,
        request: Mapping[ProtocolKey, Any],
        exam: Path | str | None = None,
    ) -> Validation:
        """Evaluate a requested protocol and return the wire-format result.

        Omitted request entries retain their initial values. The wire values
        are converted to a :class:`Protocol`, the prescription rotation is
        checked for orthonormality, and
        :meth:`~pulserver.design.SequencePlugin.evaluate` is invoked. The complete
        sequence is not generated. If the hook accepts ``exam``, the cache
        directory is supplied for opening with :func:`load_exam`.

        Parameters
        ----------
        system : pypulseqpp.Opts
            Scanner limits used for sequence design.
        request : Mapping[``ProtocolKey``, Any]
            Requested wire values by key; omitted keys retain initial values.
        exam : Path or str, default=None
            Directory of the current exam cache.

        Returns
        -------
        ``Validation``
            Resolved protocol in wire units, scan time, status and layouts if
            valid; the request and diagnostic otherwise.

        Raises
        ------
        ValueError
            If the declared protocol entries are inconsistent with the sequence
            function, as reported by :meth:`listing`; this indicates a plugin defect.

        Notes
        -----
        - The valid reply includes the evaluated protocol, scan duration multiplied
          by the number of averages (``nex``), status message and RF and gradient
          layouts. An unknown duration (``0.0``) is represented by ``None``; an
          omitted RF or gradient layout is also represented by ``None``, as is the
          RF layout when no RF is played.
        - Exceptions during protocol evaluation produce an invalid reply with the
          requested values and are logged with their traceback.
        - An RF layout control must be a declared protocol entry with positive
          resolved value. A gradient layout period following TR requires a declared
          TR and must equal the evaluated TR. Each violation raises a
          ``ValueError`` identifying the offending quantity.
        - ``ValueError`` and ``AssertionError``, including infeasibility errors from
          pypulseqpp and PyPulseq, are logged at WARNING; the reply's ``info``
          contains the exception message. Other exceptions are logged at ERROR
          and reported as ``"<ExceptionType> in <Plugin>.evaluate"``.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, Float
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     protocol = {UIParam.TE: Float("te", default=8.0, unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        ...
        ...     def generate(self, system, protocol):
        ...         return app(system, **protocol.arguments)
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
        """Generate a requested sequence and write signed binary Pulseq files.

        The request is evaluated as in
        :meth:`~pulserver.design.SequencePlugin.validate`, then
        :meth:`~pulserver.design.SequencePlugin.generate` constructs the sequence
        from the requested protocol. To generate from resolved values, pass
        ``validate(...).values`` as the request. The output directory must exist.
        The exam cache directory is supplied to hooks that accept ``exam``.

        Parameters
        ----------
        system : pypulseqpp.Opts
            Scanner limits used for sequence design.
        request : Mapping[``ProtocolKey``, Any]
            Wire values by key, as accepted by :meth:`~pulserver.design.SequencePlugin.validate`.
        directory : Path or str
            Existing output directory.
        exam : Path or str, default=None
            Directory of the current exam cache.

        Returns
        -------
        ``Validation``
            Protocol evaluation result, as returned by :meth:`~pulserver.design.SequencePlugin.validate`.
        list of str
            Written file paths in acquisition order, prescans first; empty for
            an invalid protocol (no files are written).

        Raises
        ------
        TypeError
            If :meth:`~pulserver.design.SequencePlugin.generate` returns neither a sequence nor a non-empty list or tuple of sequences.

        Notes
        -----
        - The main sequence, last in the chain, is repeated according to
          ``nex``. :meth:`pypulseqpp.Sequence.expand_repeats` expands the
          deduplicated block table and labels each repetition after the first
          with ``AVG``. One average requires no expansion.
        - The initial sequence file is ``sequence.seq``. Subsequent prescans
          are named ``sequence_prescan<n>.seq`` with numbering starting at 2,
          and the last file is ``sequence_main.seq``. The ``NextSequence``
          definition in each preceding file links the chain into one scan.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> from pulserver.design import SequencePlugin, Float
        >>> from pulserver.protocol import UIParam
        >>> def app(system, te=8e-3):
        ...     seq = pp.Sequence(system)
        ...     seq.add_block(pp.make_delay(te))
        ...     return seq
        >>> class Plugin(SequencePlugin):
        ...     protocol = {UIParam.TE: Float("te", default=8.0, unit="ms", scale=1e-3, range_min=1.0, range_max=80.0)}
        ...
        ...     def generate(self, system, protocol):
        ...         return app(system, **protocol.arguments)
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
    """Open the current exam cache from a design hook.

    The :class:`~pulserver.recon.ExamCache` provides values stored by
    reconstruction plugins, such as ``b0_map``, ``b1_map`` and
    ``coil_sensitivities``. Retrieved values retain the grid of the series
    from which they were measured. A missing key raises ``KeyError``.

    Parameters
    ----------
    exam : Path or str
        Directory of the exam cache.

    Returns
    -------
    MutableMapping
        Cache mapping; reads and writes access ``exam``.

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
    built: pp.Sequence | list[pp.Sequence] | tuple[pp.Sequence, ...],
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
            "generate() returned neither a Sequence nor a list or tuple of Sequences: "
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
    path: Path | str, options: Mapping[str, Any] | None = None
) -> SequencePlugin:
    """Import a plugin file and instantiate its unique SequencePlugin subclass.

    The module is registered as ``pulserver_plugin_<file stem>``; loading
    another file with the same stem replaces the registered module. The
    instance receives the requested option values by name, accessible via
    ``SequencePlugin.options``. Unspecified options retain their defaults.

    Parameters
    ----------
    path : Path or str
        Plugin file.
    options : Mapping[str, int], default=None
        Plugin option values by name.

    Returns
    -------
    pulserver.design.SequencePlugin
        Instance of the subclass defined in the file.

    Raises
    ------
    ValueError
        If the file defines zero or multiple SequencePlugin subclasses,
        or an option name or value is not declared by the plugin.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> from pulserver.design import load_sequence_plugin
    >>> source = '''
    ... import pypulseqpp as pp
    ... from pulserver.design import SequencePlugin
    ...
    ... class Empty(SequencePlugin):
    ...     def generate(self, system, protocol):
    ...         return pp.Sequence(system)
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
