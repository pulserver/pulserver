"""Fast spin echo on the scanner: SAR burst limits, and the RF layout of trains that differ in length and TR."""

import functools
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pypulseqpp as pp

from pulserver.design import RfLayout
from pulserver.host import _memo

from ._evaluation import rf_layout


def sar_burst(app: Callable[..., Any]) -> Callable[..., Any]:
    """Return ``app``, its main sequence setting ``EnableSarBurstMode``.

    The definition asks the scanner to cost the scan under its SAR burst
    limits, which a long refocusing train at a short TR reaches first; the
    plugin declares the same to the console with
    ``ConfigKey.ENABLE_SAR_BURST_MODE``.
    """

    @functools.wraps(app)
    def design(*args: Any, **kwargs: Any) -> Any:
        designed = app(*args, **kwargs)
        main = designed if isinstance(designed, pp.Sequence) else designed[-1]
        main.set_definition(key="EnableSarBurstMode", value=1)
        return designed

    return design


def check_centre_first(a: Mapping[str, Any]) -> None:
    """Refuse a request the ``busse_radial`` view order cannot play.

    The order acquires the centre of k-space at the first acquired echo of
    every train, and pypulseqpp's ``fse3d`` refuses any other centre echo when
    the sequence is designed. A Busse train must prescribe that echo as its
    centre; a PD train must prescribe it, or neither a centre echo nor a TE;
    any other train must leave its TE at the shortest. Checked in the
    evaluation, a request the design would refuse is refused when it is
    prescribed rather than when it is downloaded. ``a`` holds the arguments
    of the full design.

    Raises
    ------
    ValueError
        If ``a`` orders its views ``busse_radial`` and asks for another
        centre echo.
    """
    if a.get("ordering") != "busse_radial":
        return
    modulation = a.get("flip_modulation")
    centre = a.get("busse_centre_echo")
    if modulation == "busse":
        first = centre == 0
    elif modulation == "pd":
        first = centre == 0 or (centre is None and a.get("pd_effective_te") is None)
    else:
        first = a.get("te") is None
    if not first:
        if modulation in ("busse", "pd"):
            what = "centre acquired echo must be 0"
        else:
            what = "TE must be Minimum"
        raise ValueError(
            "the busse radial view order acquires the centre of k-space at "
            f"the first echo: the {what}"
        )


def bounding_train(a: Mapping[str, Any], peak_deg: float) -> dict[str, Any]:
    """Return the arguments that design the constant train standing for a train whose angles a prescribed signal fixes.

    A Busse or PD train plays its startup echoes and then its acquired ones
    at angles an inverse extended-phase-graph solve finds, none above
    ``peak_deg``. The train of as many pulses at ``peak_deg`` lasts as long,
    its pulses and gradients being the same but for the angles: an
    evaluation designs it for its scan time, its gradients and the pulses
    its RF layout plays, and asks the solve for the effective TE and the
    angles' root mean square (:func:`solved_train`), which the layout plays
    them at (:func:`echo_train_layout`). ``a`` holds the arguments of the
    full design.
    """
    startup = a["busse_startup_echoes"]
    periphery = a["etl_periphery"]
    return {
        "flip_modulation": "constant",
        "refocusing_angle_deg": peak_deg,
        "etl": a["etl"] + startup,
        "etl_periphery": None if periphery is None else periphery + startup,
        "busse_centre_echo": None,
        "busse_effective_te": None,
        "busse_optimize": False,
        "pd_effective_te": None,
        "pd_optimize": False,
    }


def one_train(
    app: Callable[..., Any],
    system: pp.Opts,
    designed: Mapping[str, Any],
    a: Mapping[str, Any],
) -> tuple[pp.Sequence, pp.Sequence]:
    """Return one echo train of an FSE scan, and the representative sequence of its evaluation.

    ``designed`` are the arguments of the centre and edge views
    (:func:`~pulserver._zoo._evaluation.extremes`), which one train holds
    where it has the echoes for them: that train is both. Where they take
    more than one train -- few echoes, or trains that differ from the centre
    of k-space to its periphery -- the trains are the representative
    sequence, and the centre view alone, designed again, is the one train.
    ``a`` holds the arguments of the full design.
    """
    trains = app(system, **designed)
    if round(trains.duration()[0] / trains.definitions["TR"][0]) == 1:
        return trains, trains
    centre = dict(designed) | {"ry": a["n_y"], "rz": a["n_z"]}
    return app(system, **centre), trains


class SolvedTrain(NamedTuple):
    """What the solve of a Busse or PD train tells its evaluation."""

    #: The effective TE the train reaches, in s.
    te: float
    #: The root mean square of the refocusing angles the train plays, its
    #: startup echoes among them, in degrees.
    rms_deg: float
    #: The same of the train at the periphery of a dual-region prescription,
    #: and ``rms_deg`` where every train is the centre's.
    rms_periphery_deg: float


def solved_train(
    app: Callable[..., Any], system: pp.Opts, designed: Mapping[str, Any]
) -> SolvedTrain:
    """Return the effective TE and the RMS refocusing angles of the trains of a Busse or PD prescription, as its design finds them.

    ``designed`` are the arguments of one train of the prescription, its
    angles as the inverse solve of pypulseqpp gives them without fitting:
    the centre echo nearest the TE asked for, or the midpoint, and the
    contrast-equivalent TE there, the ``EffectiveEchoTime`` of the design;
    the angles are its ``RefocusingFlipAngles``. A dual-region prescription
    whose periphery differs in its train length or its angle controls has
    the periphery's train solved as well, from the endpoint controls the
    design states, with pypulseqpp's schedule of its modulation
    (:func:`_periphery_angles`). The fits a design may make afterwards keep
    each endpoint's RF energy within that of the train solved here. A
    prescription no train realizes is refused as the design refuses it.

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
    if not found or not isinstance(kept, dict):
        try:
            train = app(system, **designed)
        except (ValueError, AssertionError) as error:
            kept = {"refused": str(error) or type(error).__name__}
        else:
            definitions = train.definitions
            angles = np.asarray(definitions["RefocusingFlipAngles"], dtype=float)
            periphery = _periphery_angles(app, definitions, designed)
            kept = {
                "te": float(definitions["EffectiveEchoTime"][0]),
                "rms_deg": _rms(angles),
                "rms_periphery_deg": _rms(angles if periphery is None else periphery),
            }
        _memo.write(_TRAINS, key, kept)
    if "refused" in kept:
        raise ValueError(kept["refused"])
    return SolvedTrain(kept["te"], kept["rms_deg"], kept["rms_periphery_deg"])


def _rms(angles: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(angles))))


def _periphery_angles(
    app: Callable[..., Any],
    definitions: Mapping[str, Any],
    designed: Mapping[str, Any],
) -> np.ndarray | None:
    """Return the refocusing angles, in degrees, of the train at the periphery of a dual-region prescription; ``None`` where it is the centre's.

    ``definitions`` are those of the design of one centre train
    (:func:`solved_train`), which state the endpoint controls
    (``BusseEndpointControlAngles``, ``PDEndpointControls``), the periphery's
    train length, the startup echoes and the centre echo. The periphery
    plays the schedule of those controls, as the design solves it for its
    periphery shot: pypulseqpp's :func:`~pypulseqpp.make_busse_schedule`,
    :func:`~pypulseqpp.make_pd_schedule` or
    :func:`~pypulseqpp.make_pd_target_schedule`, a fraction of a millisecond
    where designing the train takes tens.
    """
    if "EchoTrainLengthPeriphery" not in definitions:
        return None
    startup = int(definitions["StartupEchoes"][0])
    acquired = int(definitions["EchoTrainLengthPeriphery"][0])
    modulation = definitions["FlipModulation"]
    if modulation == "busse":
        controls = np.reshape(definitions["BusseEndpointControlAngles"], (2, -1))
        centre = int(definitions["BusseCentreEcho"][0])
    else:
        controls = np.reshape(definitions["PDEndpointControls"], (2, -1))
        centre = int(definitions["PDCentreEcho"][0])
    if acquired == int(definitions["EchoTrainLength"][0]) and np.array_equal(
        controls[0], controls[1]
    ):
        return None
    length = acquired + startup
    periphery = controls[1]
    if modulation == "busse":
        angles = pp.make_busse_schedule(
            length,
            minimum_flip_angle=np.deg2rad(periphery[0]),
            centre_flip_angle=np.deg2rad(periphery[1]),
            maximum_flip_angle=np.deg2rad(periphery[2]),
            centre_echo=startup + centre,
            startup_echoes=startup,
            initial_decay=float(definitions["BusseInitialDecay"][0]),
        )
        return np.rad2deg(angles)
    esp = float(definitions["EchoSpacing"][0])
    # The echoes are an echo spacing apart, and the TE is the centre echo's.
    first_echo = float(definitions["TE"][0]) - (startup + centre) * esp
    if modulation == "pd_target":
        names = str(definitions["PDControlColumns"]).split()
        targets = dict(zip(names, map(float, periphery), strict=True))
        targets["first_flip_angle"] = np.deg2rad(targets.pop("first_angle_deg"))
        maximum = designed.get("pd_target_maximum_angle_deg")
        if maximum is not None:
            targets["maximum_flip_angle"] = np.deg2rad(maximum)
        angles = pp.make_pd_target_schedule(
            length, esp, first_echo_time=first_echo, **targets
        )
        return np.rad2deg(angles)
    decay = designed.get("busse_initial_decay")
    if decay is None:
        decay = inspect.signature(app).parameters["busse_initial_decay"].default
    angles = pp.make_pd_schedule(
        length,
        esp,
        first_echo_time=first_echo,
        first_flip_angle=np.deg2rad(periphery[0]),
        maximum_flip_angle=np.deg2rad(periphery[1]),
        final_flip_angle=np.deg2rad(periphery[2]),
        plateau_fraction=float(periphery[3]),
        startup_echoes=startup,
        initial_decay=float(decay),
    )
    return np.rad2deg(angles)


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
    or PD train (:func:`solved_train`), one per shot, states each shot's
    energy rather than as many pulses at its peak: every refocusing pulse of
    shot ``i``'s length plays at ``rms_deg[i]`` but the second, which plays
    at the peak above, so the layout states both the energy and the largest
    angle.
    """
    base = rf_layout(train, scaled=False, period=float(times[0]))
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
        tuple(None for _ in kept),
        period,
    )


def _energy(definition: pp.RfDefinition) -> float:
    """Return the RF energy of one instance at amplitude one, in Hz^2 s."""
    if definition.time.size < 2:
        return 0.0
    power = (np.abs(definition.waveform) ** 2).sum(0)
    return float(definition.peak_hz**2 * np.trapezoid(power, definition.time))
