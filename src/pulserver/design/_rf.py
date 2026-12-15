"""The RF an evaluation plays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pypulseqpp as pp


@dataclass(frozen=True)
class RfLayout:
    """The RF definitions a plugin plays and the instances of one TR.

    An instance plays the RF amplitude ``amplitude * peak_hz * waveform`` of its
    definition, as :meth:`pypulseqpp.Sequence.rf_instances` states.

    Attributes
    ----------
    instances
        The definitions, numbered by first play, and the instances of one TR in
        play order.
    period
        The TR in seconds.

    Raises
    ------
    ValueError
        If ``period`` is not positive.
    """

    instances: pp.RfInstances
    period: float

    def __post_init__(self) -> None:
        if not self.period > 0:
            raise ValueError(
                f"the period of an RF layout is positive, not {self.period!r}"
            )

    @classmethod
    def of(cls, repetition: pp.Sequence, *, period: float | None = None) -> RfLayout:
        """Return the layout of the RF instances of one TR.

        Parameters
        ----------
        repetition : pypulseqpp.Sequence
            One TR: the sequence whose RF instances are the layout.
        period : float, default=None
            The TR in seconds. The duration of ``repetition`` where omitted.
        """
        return cls(
            repetition.rf_instances(),
            repetition.duration()[0] if period is None else period,
        )
