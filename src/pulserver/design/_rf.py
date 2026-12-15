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
    >>> from pulserver.design import RfLayout
    >>> layout = RfLayout.from_sequence(seq)
    >>> layout.period, len(layout.instances.definition)
    (0.01, 1)
    """

    instances: pp.RfInstances
    period: float

    def __post_init__(self) -> None:
        if not self.period > 0:
            raise ValueError(
                f"the period of an RF layout is positive, not {self.period!r}"
            )

    @classmethod
    def from_sequence(
        cls,
        sequence: pp.Sequence,
        *,
        period: float | None = None,
        start: float = 0.0,
        copies: int = 1,
        banded: bool = False,
    ) -> RfLayout:
        """Return the layout of the RF of one TR of ``sequence``.

        The TR holds the pulses whose centre lies within one ``TR`` definition
        of ``sequence`` from ``start``, or every pulse where the sequence
        states no ``TR``, played ``copies`` times over in play order.
        Definitions are numbered by first play in the TR.

        Parameters
        ----------
        sequence : pypulseqpp.Sequence
            The designed sequence that holds the TR: one TR, or more.
        period : float, default=None
            The period in seconds. The ``TR`` definition where omitted, else
            the duration of ``sequence``.
        start : float, default=0.0
            Where the TR begins in ``sequence``, in seconds.
        copies : int, default=1
            How many times one period plays the TR, such as the slices of a
            packet.
        banded : bool, default=False
            Number the definitions of saturation pulses after the others, so
            a saturation band placed or removed leaves the numbers of the
            others as the listing, made with every band placed, states them.

        Returns
        -------
        RfLayout
            The pulses of one TR, played ``copies`` times over, and the period.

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
        >>> from pulserver.design import RfLayout
        >>> RfLayout.from_sequence(seq, copies=3).instances.amplitude.tolist()
        [1.0, 1.0, 1.0]
        """
        import numpy as np
        import pypulseqpp as pp

        definitions = sequence.definitions
        tr = definitions["TR"][0] if "TR" in definitions else None
        tables = sequence.libraries()
        rf = tables.blocks[:, 0]
        pulses = np.flatnonzero(rf)
        if tr is None:
            in_tr = pulses
        else:
            starts = np.cumsum(tables.block_durations) - tables.block_durations
            centres = (
                starts[pulses]
                + tables.rf[rf[pulses] - 1, 5]
                + tables.rf[rf[pulses] - 1, 4]
            )
            in_tr = pulses[(centres >= start) & (centres < start + tr)]
        if in_tr.size == pulses.size:
            instances = sequence.rf_instances()
        else:
            one_tr = pp.Sequence(sequence.system)
            for index in in_tr:
                one_tr.add_block(sequence.get_block(int(index) + 1))
            instances = one_tr.rf_instances()
        played = instances.definitions
        order = sorted(
            range(len(played)),
            key=lambda d: (banded and played[d].use == "saturation", d),
        )
        number = np.argsort(order)
        instances = pp.RfInstances(
            tuple(played[d] for d in order),
            np.tile(number[instances.definition], copies),
            np.tile(instances.amplitude, copies),
        )
        if period is None:
            period = sequence.duration()[0] if tr is None else tr
        return cls(instances, period)
