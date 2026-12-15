"""Fast spin echo on the scanner: Busse trains in an evaluation, and the RF layout of trains that differ in length and TR."""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pypulseqpp as pp

from pulserver.design import RfLayout
from pulserver.host import _memo


def check_centre_first(args: Mapping[str, Any]) -> None:
    """Refuse a request the ``busse_radial`` view order cannot play.

    The order acquires the centre of k-space at the first acquired echo of
    every train, and pypulseqpp's ``fse3d`` refuses any other centre echo when
    the sequence is designed; a Busse train must prescribe that echo as its
    centre. Checked in the evaluation, a request the design would refuse is
    refused when it is prescribed rather than when it is downloaded. ``args``
    holds the arguments of the full design.

    Raises
    ------
    ValueError
        If ``args`` orders its views ``busse_radial`` and asks for another
        centre echo.
    """
    if args.get("ordering") == "busse_radial" and args.get("busse_centre_echo") != 0:
        raise ValueError(
            "the busse radial view order acquires the centre of k-space at "
            "the first echo: the centre acquired echo must be 0"
        )


def bounding_train(args: Mapping[str, Any], peak_deg: float) -> dict[str, Any]:
    """Return the arguments that design the constant train standing for a Busse train.

    A Busse train plays its startup echoes and then its acquired ones at
    angles an inverse extended-phase-graph solve finds, none above
    ``peak_deg``. The train of as many pulses at ``peak_deg`` lasts as long,
    its pulses and gradients being the same but for the angles: an
    evaluation designs it for its scan time, its gradients and the pulses
    its RF layout plays, and asks the solve for the effective TE and the
    angles' root mean square (:func:`solved_train`), which the layout plays
    them at (:func:`echo_train_layout`). ``args`` holds the arguments of the
    full design.
    """
    return {
        "flip_modulation": "constant",
        "refocusing_angle_deg": peak_deg,
        "etl": args["etl"] + args["busse_startup_echoes"],
        "busse_centre_echo": None,
        "busse_effective_te": None,
        "busse_optimize": False,
    }


def one_train(
    app: Callable[..., Any],
    system: pp.Opts,
    designed: Mapping[str, Any],
    args: Mapping[str, Any],
) -> tuple[pp.Sequence, pp.Sequence]:
    """Return one echo train of an FSE scan, and the representative sequence of its evaluation.

    ``designed`` are the arguments of the centre and edge views
    (:func:`~pulserver.tools.edge_arguments`), which one train holds where it has
    the echoes for them: that train is both. Where they take more than one
    train, with few echoes, the trains are the representative
    sequence, and the centre view alone, designed again, is the one train.
    ``args`` holds the arguments of the full design.
    """
    trains = app(system, **designed)
    if round(trains.duration()[0] / trains.definitions["TR"][0]) == 1:
        return trains, trains
    centre = dict(designed) | {"ry": args["n_y"], "rz": args["n_z"]}
    return app(system, **centre), trains


class SolvedTrain(NamedTuple):
    """What the solve of a Busse train tells its evaluation."""

    #: The effective TE the train reaches, in s.
    te: float
    #: The root mean square of the refocusing angles the train plays, its
    #: startup echoes among them, in degrees.
    rms_deg: float
    #: The acquired echo at the k-space centre, from 0, as the design orders
    #: its views by.
    centre_echo: int = 0


def solved_train(
    app: Callable[..., Any], system: pp.Opts, designed: Mapping[str, Any]
) -> SolvedTrain:
    """Return the effective TE and the RMS refocusing angle of a Busse train, as its design finds them.

    ``designed`` are the arguments of one train of the prescription, its
    angles as the inverse solve of pypulseqpp gives them without fitting:
    the centre echo nearest the TE asked for, or the midpoint, and the
    contrast-equivalent TE there, the ``EffectiveEchoTime`` of the design;
    the angles are its ``RefocusingFlipAngles``. The fit a design may make
    afterwards keeps the train's RF energy within that of the train solved
    here. A prescription no train realizes is refused as the design refuses
    it.

    Under a warm design server the answer is kept for the calls after this
    one (:mod:`pulserver.host._memo`), under the arguments and the limits, so
    a train is solved for once however often its protocol is evaluated.

    Raises
    ------
    ValueError
        With the message of the design, where it refuses the prescription.
    """
    key = json.dumps(
        [
            sorted((name, repr(value)) for name, value in designed.items()),
            sorted((name, repr(value)) for name, value in vars(system).items()),
        ]
    )
    found, kept = _memo.read(_TRAINS, key)
    if (
        not found
        or not isinstance(kept, dict)
        or not {"refused", "centre_echo"} & set(kept)
    ):
        try:
            train = app(system, **designed)
        except (ValueError, AssertionError) as error:
            kept = {"refused": str(error) or type(error).__name__}
        else:
            definitions = train.definitions
            angles = np.asarray(definitions["RefocusingFlipAngles"], dtype=float)
            kept = {
                "te": float(definitions["EffectiveEchoTime"][0]),
                "rms_deg": float(np.sqrt(np.mean(np.square(angles)))),
                "centre_echo": int(definitions.get("BusseCentreEcho", [0])[0]),
            }
        _memo.write(_TRAINS, key, kept)
    if "refused" in kept:
        raise ValueError(kept["refused"])
    return SolvedTrain(kept["te"], kept["rms_deg"], kept["centre_echo"])


# The entries of :mod:`pulserver.host._memo` the solved trains are.
_TRAINS = "fse-train"


def echo_train_layout(
    train: pp.Sequence,
    lengths: Sequence[int],
    times: Sequence[float],
    peak_deg: float | None = None,
    rms_deg: Sequence[float] | None = None,
) -> RfLayout:
    """Return the RF layout of the train of an FSE scan that plays the most RF power.

    ``train`` is one train as long as the longest, which an evaluation
    designs: its excitation, its first refocusing pulse and the rest of the
    refocusing pulses, its startup echoes among them. Shot ``i`` plays
    ``lengths[i]`` acquired echoes in ``times[i]`` s; dummy and reference
    trains play shot 0's. Each shot plays the train's excitation and first
    pulse as designed, each later pulse of its own length at the largest
    amplitude of the train's later pulses, or of ``peak_deg`` where that is
    larger, and those past its length at zero, as the scan does; no train's
    energy is underestimated wherever its angles lie below that peak. The
    layout is the shot whose energy over its TR is the largest, which bounds
    the mean power over any run of whole trains, and its period is that TR.

    ``rms_deg``, the root mean square of the angles a solve gives a Busse
    train (:func:`solved_train`), one per shot, states each shot's
    energy rather than as many pulses at its peak: every refocusing pulse of
    shot ``i``'s length plays at ``rms_deg[i]`` but the second, which plays
    at the peak above, so the layout states both the energy and the largest
    angle.

    Parameters
    ----------
    train : pypulseqpp.Sequence
        One train as long as the longest, startup echoes included.
    lengths : sequence of int
        Acquired echoes of each shot.
    times : sequence of float
        TR of each shot, in seconds.
    peak_deg : float, optional
        Largest refocusing angle a later pulse plays at, in degrees.
    rms_deg : sequence of float, optional
        Root mean square refocusing angle of each shot, in degrees.

    Returns
    -------
    RfLayout
        The layout of the shot of most RF energy over its TR; its period is
        that shot's TR.

    Examples
    --------
    >>> import math
    >>> import pypulseqpp as pp
    >>> from pulserver.tools import echo_train_layout
    >>> system = pp.Opts()
    >>> train = pp.Sequence(system)
    >>> _ = train.add_block(
    ...     pp.make_block_pulse(math.pi / 2, duration=1e-3, system=system, use="excitation")
    ... )
    >>> for _echo in range(4):
    ...     pulse = pp.make_block_pulse(math.pi, duration=1e-3, system=system, use="refocusing")
    ...     _ = train.add_block(pulse, pp.make_delay(2e-3))
    >>> layout = echo_train_layout(train, lengths=[3, 2], times=[0.1, 0.1])
    >>> layout.period, len(layout.instances.definition)
    (0.1, 5)
    """
    base = RfLayout.of(train, period=float(times[0]))
    instances = base.instances
    definitions = instances.definitions
    definition = np.asarray(instances.definition)
    amplitude = np.asarray(instances.amplitude, dtype=float)
    refocusing = np.flatnonzero(
        [definitions[d].use == "refocusing" for d in definition]
    )
    startup = len(refocusing) - max(lengths)
    later = refocusing[1:]
    top = float(amplitude[later].max()) if later.size else 0.0
    if peak_deg is not None and later.size:
        top = max(top, peak_deg / definitions[definition[later[0]]].flip_deg)
    energy = np.array([_energy(d) for d in definitions])[definition]

    # Shot i plays refocusing pulse j at fixed[j] + rms[i] * scaled[j], the
    # pulses past its length at zero, so its energy is a sum over the first
    # of them that cumulative sums give for every shot at once.
    fixed = np.full(refocusing.size, top)
    scaled = np.zeros(refocusing.size)
    rms = np.zeros(len(lengths))
    if rms_deg is None:
        fixed[:1] = amplitude[refocusing[:1]]
    else:
        rms = np.asarray(rms_deg, dtype=float)
        scaled = 1.0 / np.array(
            [definitions[d].flip_deg for d in definition[refocusing]]
        )
        fixed[2:] = fixed[:1] = 0.0
        scaled[1:2] = 0.0
    others = np.ones(amplitude.size, dtype=bool)
    others[refocusing] = False
    held = float(energy[others] @ amplitude[others] ** 2)
    pulse = energy[refocusing]

    def summed(values: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(pulse * values)])

    count = np.clip(startup + np.asarray(lengths), 0, refocusing.size)
    power = (
        held
        + summed(fixed**2)[count]
        + 2 * rms * summed(fixed * scaled)[count]
        + rms**2 * summed(scaled**2)[count]
    ) / np.asarray(times, dtype=float)
    best = int(np.argmax(power))
    played = amplitude.copy()
    played[refocusing] = fixed + rms[best] * scaled
    played[refocusing[count[best] :]] = 0.0
    period = float(times[best])
    kept = np.flatnonzero(played != 0.0)
    return RfLayout(
        pp.RfInstances(definitions, definition[kept], played[kept]),
        period,
    )


def _energy(definition: pp.RfDefinition) -> float:
    """Return the RF energy of one instance at amplitude one, in Hz^2 s."""
    if definition.time.size < 2:
        return 0.0
    power = (np.abs(definition.waveform) ** 2).sum(0)
    return float(definition.peak_hz**2 * np.trapezoid(power, definition.time))
