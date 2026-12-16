"""The gradients an evaluation plays, from which a scanner estimates their heating before the design."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pypulseqpp as pp

_log = logging.getLogger("pulserver.design")

#: The name of the main sequence's repetition, whose period is the protocol's TR.
MAIN = "main"

#: The characters of the name of a repetition: one wire token.
_NAME = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True, eq=False)
class GradShape:
    """The gradients of one repetition, as corner points along the logical axes.

    Attributes
    ----------
    time
        ``(points,)``: the corner times in seconds from the repetition's
        start, increasing.
    gradient
        ``(points, 3)``: the gradient at each corner along x, y and z, in
        Hz/m, linear in between.
    duration
        The repetition's played duration in seconds, at least the last corner
        time; no gradient plays after the last corner.

    Raises
    ------
    ValueError
        If the arrays do not hold one gradient per corner, the times do not
        increase from zero or the duration ends before the last corner.
    """

    time: np.ndarray
    gradient: np.ndarray
    duration: float

    def __post_init__(self) -> None:
        time = np.asarray(self.time, dtype=float)
        gradient = np.asarray(self.gradient, dtype=float).reshape(-1, 3)
        if time.ndim != 1 or len(gradient) != len(time):
            raise ValueError(
                "a gradient shape holds one gradient per corner: "
                f"{len(gradient)} gradients for {time.size} corners"
            )
        if time.size and (time[0] < 0 or np.any(np.diff(time) <= 0)):
            raise ValueError("the corner times of a gradient shape increase from zero")
        if time.size and self.duration < time[-1] * (1 - 1e-9):
            raise ValueError(
                f"a gradient shape of {self.duration!r} s ends before its last "
                f"corner at {time[-1]!r} s"
            )
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "duration", float(self.duration))

    @property
    def peak(self) -> float:
        """The largest gradient magnitude on any axis, in Hz/m."""
        return float(np.abs(self.gradient).max(initial=0.0))

    @classmethod
    def heaviest(cls, sequence: pp.Sequence) -> GradShape:
        """Return the repetition of most gradient energy of ``sequence``, as a scanner chooses it.

        The rule of ``heaviest_repetitions``, the one the
        stretch a scanner evaluates its gradient-heating model on starts at;
        each block plays at its own duration.

        Raises
        ------
        ValueError
            If ``sequence`` cannot be segmented.
        """
        return _heaviest(sequence)


def _heaviest(sequence: pp.Sequence) -> GradShape:
    from ..ir._waves import heaviest_repetitions

    (found,) = heaviest_repetitions([sequence], sequence.system)
    return GradShape(
        1e-6 * np.asarray(found["time_us"], dtype=float),
        np.asarray(found["gradient_hz_per_m"], dtype=float),
        1e-6 * float(found["duration_us"]),
    )


@dataclass(frozen=True)
class GradRepetition:
    """A subsequence's heaviest repetition and the period it repeats at.

    A period plays ``groups`` alike groups, each ``copies`` copies of ``shape``
    back to back and then no gradient until its share of the period ends, such
    as the shots of a volume each closed by its own wait. A scanner costs one
    group over ``period / groups``, as if it played without end.

    Attributes
    ----------
    name
        The subsequence: letters, digits and underscores.
    shape
        The repetition's gradients.
    period
        The period in seconds, at least the copies' duration.
    copies
        The repetitions one group plays, all costed as ``shape``.
    groups
        The groups one period plays.

    Raises
    ------
    ValueError
        If the name is not a token, ``copies`` or ``groups`` is below one, or
        the period is shorter than the copies of every group.

    Notes
    -----
    - The period of the repetition named ``main`` is the protocol's TR, which a
      scanner can raise where it does not fit.
    - Any other period is the design's own, such as a prescan's, which the
      design limits it is made under set.

    Examples
    --------
    >>> import math
    >>> import pypulseqpp as pp
    >>> system = pp.Opts()
    >>> seq = pp.Sequence(system)
    >>> pulse = pp.make_block_pulse(flip_angle=math.pi / 2, duration=1e-3, system=system)
    >>> readout = pp.make_trapezoid(channel="x", area=1000, system=system)
    >>> for block in (pulse, readout, pp.make_delay(5e-3)):
    ...     _ = seq.add_block(block)
    >>> seq.set_definition("TR", [10e-3])
    >>> from pulserver.design import GradRepetition
    >>> repetition = GradRepetition.from_sequence(seq, "main", period=10e-3)
    >>> repetition.name, repetition.period
    ('main', 0.01)
    >>> round(repetition.shape.peak)
    1666667
    """

    name: str
    shape: GradShape
    period: float
    copies: int = 1
    groups: int = 1

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(
                "a repetition is named by letters, digits and underscores, not "
                f"{self.name!r}"
            )
        for count, what in ((self.copies, "copy"), (self.groups, "group")):
            if int(count) != count or count < 1:
                raise ValueError(f"a period plays at least one {what}, not {count!r}")
        played = self.groups * self.copies * self.shape.duration
        if not self.period > 0 or self.period < played * (1 - 1e-9):
            raise ValueError(
                f"the period {self.period!r} s of {self.name} is shorter than the "
                f"{played!r} s its {self.groups} groups of {self.copies} copies play"
            )

    @classmethod
    def from_sequence(
        cls,
        sequence: pp.Sequence,
        name: str,
        period: float | None = None,
        *,
        copies: int = 1,
        groups: int = 1,
        duration: float | None = None,
    ) -> GradRepetition | None:
        """Return the heaviest repetition of ``sequence`` (``GradShape.heaviest``), ``groups`` groups of ``copies`` a period.

        A repetition that lasts up to one block raster more than its share of
        the period, the rounding of the delay closing it, is costed over its
        share where no gradient plays in that excess. On ``None``,
        :meth:`GradLayout.from_repetitions` leaves the repetition out and the
        check of the stored design costs its heating.

        Parameters
        ----------
        sequence : pypulseqpp.Sequence
            A designed sequence holding the repetition.
        name : str
            The subsequence: ``"main"`` for the main sequence, whose period is
            the protocol's TR.
        period : float, default=None
            The period in seconds; the copies' duration where omitted.
        copies, groups : int, default=1
            The repetitions one group plays and the groups one period plays.
        duration : float, default=None
            The repetition's shortest duration in seconds, where ``sequence``
            plays it longer and no gradient plays past it.

        Returns
        -------
        GradRepetition or None
            ``None`` (logged) where ``sequence`` cannot be segmented or the
            period cannot hold the copies.

        Examples
        --------
        >>> import math
        >>> import pypulseqpp as pp
        >>> system = pp.Opts()
        >>> seq = pp.Sequence(system)
        >>> pulse = pp.make_block_pulse(flip_angle=math.pi / 2, duration=1e-3, system=system)
        >>> readout = pp.make_trapezoid(channel="x", area=1000, system=system)
        >>> for block in (pulse, readout, pp.make_delay(5e-3)):
        ...     _ = seq.add_block(block)
        >>> seq.set_definition("TR", [10e-3])
        >>> from pulserver.design import GradRepetition
        >>> GradRepetition.from_sequence(seq, "main", period=10e-3, copies=1).shape.duration
        0.00684
        """
        from . import _costs

        try:
            shape = _heaviest(sequence)
            if duration is not None:
                shape = _shortened(shape, duration)
            if period is None:
                period = groups * copies * shape.duration
            share = period / (groups * copies)
            excess = shape.duration - share
            if 0 < excess <= sequence.system.block_duration_raster * (1 + 1e-9) and (
                shape.time.size == 0 or shape.time[-1] <= share
            ):
                shape = GradShape(shape.time, shape.gradient, share)
            _costs.note_subsequence(sequence, name, share)
            return cls(name, shape, period, copies, groups)
        except ValueError as error:
            _log.info("no gradient period is stated for %s: %s", name, error)
            return None


def _shortened(shape: GradShape, duration: float) -> GradShape:
    """Return ``shape`` ending at ``duration``, the corners past it dropped.

    Raises
    ------
    ValueError
        If a gradient plays past ``duration``.
    """
    kept = shape.time <= duration * (1 + 1e-9)
    if np.any(shape.gradient[~kept]) or (
        kept.any() and np.any(shape.gradient[kept][-1])
    ):
        raise ValueError(
            f"a gradient plays past the repetition's shortest duration, {duration!r} s"
        )
    return GradShape(shape.time[kept], shape.gradient[kept], duration)


@dataclass(frozen=True)
class GradLayout:
    """The gradients of a protocol a scanner estimates their heating from: one period per subsequence it costs.

    Attributes
    ----------
    repetitions
        One per subsequence, by distinct name, in chain order.

    Raises
    ------
    ValueError
        If two repetitions share a name.

    Examples
    --------
    >>> import math
    >>> import pypulseqpp as pp
    >>> system = pp.Opts()
    >>> seq = pp.Sequence(system)
    >>> pulse = pp.make_block_pulse(flip_angle=math.pi / 2, duration=1e-3, system=system)
    >>> readout = pp.make_trapezoid(channel="x", area=1000, system=system)
    >>> for block in (pulse, readout, pp.make_delay(5e-3)):
    ...     _ = seq.add_block(block)
    >>> seq.set_definition("TR", [10e-3])
    >>> from pulserver.design import GradLayout, GradRepetition
    >>> layout = GradLayout.from_repetitions([GradRepetition.from_sequence(seq, "main", period=10e-3)])
    >>> [repetition.name for repetition in layout.repetitions]
    ['main']
    """

    repetitions: tuple[GradRepetition, ...]

    def __post_init__(self) -> None:
        names = [repetition.name for repetition in self.repetitions]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(
                f"a gradient layout names each repetition once: {repeated}"
            )
        object.__setattr__(self, "repetitions", tuple(self.repetitions))

    @classmethod
    def from_repetitions(
        cls, repetitions: Sequence[GradRepetition | None]
    ) -> GradLayout | tuple[()]:
        """Return the layout of the repetitions given, ``None`` left out; empty where none is given.

        Parameters
        ----------
        repetitions : sequence of GradRepetition or None
            Typically the results of :meth:`GradRepetition.from_sequence`, in chain order.

        Returns
        -------
        GradLayout or tuple
            ``()``, the layout that states no estimate, where every item is
            ``None`` or none is given.

        Examples
        --------
        >>> from pulserver.design import GradLayout
        >>> GradLayout.from_repetitions([None])
        ()
        """
        kept = tuple(r for r in repetitions if r is not None)
        return cls(kept) if kept else ()

    @classmethod
    def from_sequence(
        cls,
        sequence: pp.Sequence,
        tr: float | None = None,
        *,
        copies: int = 1,
        groups: int = 1,
    ) -> GradLayout | tuple[()]:
        """Return the layout of a protocol whose only costed subsequence is the main sequence.

        Parameters
        ----------
        sequence : pypulseqpp.Sequence
            A designed sequence holding the heaviest repetition of the main
            sequence.
        tr : float, default=None
            The protocol's TR in seconds; the copies' duration where omitted.
        copies, groups : int, default=1
            The repetitions one group plays and the groups one TR plays.

        Returns
        -------
        GradLayout or tuple
            ``()`` where ``sequence`` cannot be segmented or the TR cannot hold
            the copies, as :meth:`GradRepetition.from_sequence` states.

        Examples
        --------
        >>> import math
        >>> import pypulseqpp as pp
        >>> system = pp.Opts()
        >>> seq = pp.Sequence(system)
        >>> pulse = pp.make_block_pulse(flip_angle=math.pi / 2, duration=1e-3, system=system)
        >>> readout = pp.make_trapezoid(channel="x", area=1000, system=system)
        >>> for block in (pulse, readout, pp.make_delay(5e-3)):
        ...     _ = seq.add_block(block)
        >>> seq.set_definition("TR", [10e-3])
        >>> from pulserver.design import GradLayout
        >>> GradLayout.from_sequence(seq, 10e-3).repetitions[0].name
        'main'
        """
        return cls.from_repetitions(
            [
                GradRepetition.from_sequence(
                    sequence, "main", tr, copies=copies, groups=groups
                )
            ]
        )
