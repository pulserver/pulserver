"""The gradients an evaluation plays, from which a scanner estimates their heating before the design."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..protocol import FloatKey

if TYPE_CHECKING:
    import pypulseqpp as pp

#: What a period follows: the protocol's TR, or, for ``None``, the design
#: option of the host named after the repetition.
GradControl = Literal[FloatKey.TR] | None

#: The characters of the name of a repetition: one wire token, and the
#: suffix of a design-option key.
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

        The rule of :func:`pulserver.ir.heaviest_repetitions`, the one the
        stretch a scanner evaluates its gradient-heating model on starts at;
        each block plays at its own duration.

        Raises
        ------
        ValueError
            If ``sequence`` cannot be segmented.
        """
        return _heaviest(sequence)[0]


def _heaviest(sequence: pp.Sequence) -> tuple[GradShape, bool]:
    """Return the heaviest repetition of ``sequence`` and whether its first repetition plays less gradient energy."""
    from ..ir import heaviest_repetitions

    (found,) = heaviest_repetitions([sequence], sequence.system)
    shape = GradShape(
        1e-6 * np.asarray(found["time_us"], dtype=float),
        np.asarray(found["gradient_hz_per_m"], dtype=float),
        1e-6 * float(found["duration_us"]),
    )
    return shape, lighter(float(found["first_energy"]), float(found["energy"]))


def lighter(energy: float, heaviest: float) -> bool:
    """Whether a repetition of gradient ``energy`` plays less than the ``heaviest``, beyond the float32 rounding of a cache."""
    return energy < heaviest * (1.0 - 1e-6)


@dataclass(frozen=True)
class GradRepetition:
    """A subsequence's heaviest repetition and the period it repeats at.

    A period plays ``groups`` alike groups, each ``copies`` copies of
    ``shape`` back to back and then no gradient until its share of the
    period ends, such as the shots of a volume each closed by its own wait.
    A scanner costs one group over ``period / groups``, as if it played
    without end, and with ``idle_first`` the group as its idle followed by
    its copies too, keeping the longer least period: the stretch of most
    gradient energy the check of the stored design costs starts at the idle
    closing a repetition where the subsequence's first repetition is lighter
    than its heaviest, and a heating model need not cost the two orders
    alike. Where it does not fit, the period is what a server-mode scanner
    lengthens: the protocol's TR, or the design option named ``name``.

    Attributes
    ----------
    name
        The subsequence: letters, digits and underscores. For a period
        without a control, the design option a scanner returns its least
        period under.
    shape
        The repetition's gradients.
    period
        The period in seconds, at least the copies' duration.
    copies
        The repetitions one group plays, all costed as ``shape``.
    groups
        The groups one period plays.
    idle_first
        Whether a scanner costs the order that starts with the idle too.
    control
        ``FloatKey.TR`` where the period is the protocol's TR; ``None``
        where it is a design option of the host.

    Raises
    ------
    ValueError
        If the name is not a token, ``copies`` or ``groups`` is below one, or
        the period is shorter than the copies of every group.
    TypeError
        If ``control`` is neither ``FloatKey.TR`` nor ``None``.
    """

    name: str
    shape: GradShape
    period: float
    copies: int = 1
    control: GradControl = None
    groups: int = 1
    idle_first: bool = False

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(
                "a repetition is named by letters, digits and underscores, not "
                f"{self.name!r}"
            )
        if self.control is not None and self.control is not FloatKey.TR:
            raise TypeError(
                f"a gradient period follows the TR or a design option, not {self.control!r}"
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
    def of(
        cls,
        sequence: pp.Sequence,
        name: str,
        *,
        copies: int = 1,
        period: float | None = None,
        control: GradControl = None,
        groups: int = 1,
        idle_first: bool | None = None,
    ) -> GradRepetition:
        """Return the heaviest repetition of ``sequence`` (:meth:`GradShape.heaviest`), ``groups`` groups of ``copies`` a period.

        ``period`` is the copies' duration where omitted. ``idle_first``
        where omitted is whether the first repetition of ``sequence`` is
        lighter than its heaviest, as the check of the stored design finds
        where ``sequence`` is the subsequence as it plays.
        """
        shape, first = _heaviest(sequence)
        if period is None:
            period = groups * copies * shape.duration
        if idle_first is None:
            idle_first = first
        return cls(name, shape, period, copies, control, groups, idle_first)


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
    def of(cls, repetitions: Sequence[GradRepetition | None]) -> GradLayout | tuple[()]:
        """Return the layout of the repetitions given, ``None`` left out; empty where none is given."""
        kept = tuple(r for r in repetitions if r is not None)
        return cls(kept) if kept else ()


def design_period(system: pp.Opts, name: str) -> float | None:
    """Return the least period in seconds a scanner asks of the repetition named ``name``, ``None`` where it asks none.

    A scanner in server mode costs each repetition of a :class:`GradLayout`
    without a control and returns the least period that fits as the design
    limit ``design_period_<name>_us``. The scanner limits the host designs
    under carry it, and a plugin passes it to its sequence function.
    """
    return getattr(system, "design_periods", {}).get(name)
