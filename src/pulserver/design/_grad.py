"""Representative gradient waveforms for scanner heating estimates."""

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
    """Representative gradient repetition and period of one subsequence.

    The period comprises ``groups`` identical groups, each containing
    ``copies`` consecutive repetitions and a gradient-free delay in the
    remaining interval. For example, each shot of a volume can end with its
    own delay. The scanner evaluates heating for one group repeated at the
    interval ``period / groups``.

    Attributes
    ----------
    name
        Subsequence name containing letters, digits and underscores.
    shape
        Gradient waveforms of the highest-energy repetition.
    period
        Period in seconds, at least the combined duration of all groups.
    copies
        Repetitions per group; each uses ``shape`` for heating estimates.
    groups
        Groups per period.

    Raises
    ------
    ValueError
        If the name contains invalid characters, the number of copies or
        groups is not a positive integer, or the period cannot accommodate
        all repetitions.

    Notes
    -----
    - The period named ``main`` is the protocol TR. The scanner can increase
      the TR when required.
    - Other periods, such as a prescan period, follow the applicable design
      limits.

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
        """Return a representative highest-energy gradient repetition.

        The period contains ``groups`` groups of ``copies`` repetitions each.
        If the repetition exceeds its share of the period by at most one block
        raster and no gradient extends into the excess interval, the duration is
        shortened to that share. :meth:`GradLayout.from_repetitions` omits
        ``None`` results; the stored design is then used for heating estimates.

        Parameters
        ----------
        sequence : pypulseqpp.Sequence
            Designed sequence containing the representative repetition.
        name : str
            Subsequence name; ``"main"`` uses the protocol TR as its period.
        period : float, default=None
            Period in seconds; defaults to the total duration of all repetitions.
        copies, groups : int, default=1
            Repetitions per group and groups per period.
        duration : float, default=None
            Shortest repetition duration in seconds, if no gradient extends
            beyond it.

        Returns
        -------
        pulserver.design.GradRepetition or None
            Representative repetition, or ``None`` (logged) if segmentation
            fails or all repetitions do not fit within the period.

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
    """Gradient waveform layout for estimating scanner heating.

    Attributes
    ----------
    repetitions
        One representative repetition per subsequence, with distinct names,
        in sequence-chain order.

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
        """Construct a gradient layout, omitting unavailable repetitions.

        Parameters
        ----------
        repetitions : sequence of pulserver.design.GradRepetition or None
            Typically the results of :meth:`GradRepetition.from_sequence`, in chain order.

        Returns
        -------
        pulserver.design.GradLayout or tuple
            Gradient layout, or ``()`` if no repetition is available.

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
        """Construct a gradient layout for the main sequence alone.

        Parameters
        ----------
        sequence : pypulseqpp.Sequence
            Designed sequence containing the highest-energy repetition.
        tr : float, default=None
            Protocol TR in seconds; defaults to the combined repetition duration.
        copies, groups : int, default=1
            Repetitions per group and groups per TR.

        Returns
        -------
        pulserver.design.GradLayout or tuple
            ``()`` if segmentation fails or the TR cannot accommodate the
            repetitions; see :meth:`GradRepetition.from_sequence`.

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
