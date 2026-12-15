"""
=======================
3. Efficient evaluate()
=======================

In lesson 2 the operator saw no TE, TR or scan time while editing, and an
unreachable TE passed until *Scan*. A product sequence answers every edit at
once. That is ``evaluate()``.

**Learning objectives**

- Write an ``evaluate()`` that designs one TR, not the scan.
- Report the achieved TE, TR and scan time.
- Give the scanner what it needs to preview SAR, peak B1, gradient heating
  and nerve stimulation.
- Check that ``evaluate()`` agrees with ``generate()``, and time it.

Previous: :doc:`02_three_hooks`. Next: :doc:`04_scanner_representation`.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

# validate logs a refused request with its traceback; the page prints the reply.
logging.disable(logging.WARNING)
# sphinx_gallery_end_ignore

# %%
# The plugin from lesson 2
# ------------------------
#
# The sequence functions of lesson 2, unchanged.
import math

import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences import steady_state_dummies

from pulserver.design import (
    DropdownFloat,
    RfLayout,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
)
from pulserver.protocol import TEPreset, TRPreset, UIParam

system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")


def receive_dwell(system, bandwidth_hz):
    """Dwell time in s of a receive bandwidth (1 / dwell) in Hz, on the ADC raster."""
    raster = system.adc_raster_time
    return raster * round(1 / (bandwidth_hz * raster))


def gre2d(
    system,
    *,
    flip_deg=12.0,
    te=None,
    tr=None,
    n_lines=128,
    n_readout=128,
    fov=0.22,
    readout_bandwidth_hz=100e3,
    slice_thickness=5e-3,
    n_dummy=None,
    lines=None,
):
    """2D RF-spoiled gradient echo, one TR per phase-encode line.

    te, tr: in s; None plays the shortest the events allow.
    fov: in m, square in-plane.
    readout_bandwidth_hz: receive bandwidth 1 / dwell of the 2x oversampled readout.
    n_dummy: TRs without ADC before the first line; None reaches the steady state.
    lines: the phase-encode lines to play; all of them by default.
    """
    # Events every TR shares
    rf, gz, gz_rephase = pp.make_sinc_pulse(
        math.radians(flip_deg), duration=1e-3, slice_thickness=slice_thickness,
        return_gz=True, system=system, use="excitation")  # fmt: skip
    dwell = receive_dwell(system, readout_bandwidth_hz)
    readout = pp.make_trapezoid(
        "x", flat_area=n_readout / fov, flat_time=2 * n_readout * dwell, system=system
    )
    adc = pp.make_adc(  # 2x oversampled
        2 * n_readout,
        dwell=dwell,
        delay=readout.rise_time,
        system=system,
    )
    prephase = pp.make_trapezoid(
        "x", area=-readout.area / 2, duration=1e-3, system=system
    )
    spoiler = pp.make_trapezoid(
        "z", area=2 * n_readout / fov, duration=2e-3, system=system
    )
    # The largest phase encode, line 0; every line plays it scaled.
    phase = pp.make_trapezoid(
        "y", area=-n_lines / 2 / fov, duration=1e-3, system=system
    )

    # Shortest TE: from the RF centre to the centre of the readout.
    raster = system.block_duration_raster
    te_min = (
        pp.calc_duration(rf, gz) - rf.delay - pp.calc_rf_center(rf)[0]
        + pp.calc_duration(gz_rephase, prephase)
        + adc.delay + adc.num_samples / 2 * adc.dwell
    )  # fmt: skip
    te_min = raster * math.ceil(te_min / raster - 1e-6)
    if te is None:
        te = te_min
    if te < te_min - 1e-9:
        raise ValueError(
            f"the requested TE of {te * 1e3:.3f} ms is shorter than the "
            f"{te_min * 1e3:.3f} ms this readout can achieve"
        )
    te_fill = pp.make_delay(raster * round((te - te_min) / raster))

    # Shortest TR: the blocks of one TR, back to back.
    busy = (pp.calc_duration(rf, gz) + pp.calc_duration(gz_rephase, prephase)
            + pp.calc_duration(te_fill) + pp.calc_duration(readout, adc)
            + pp.calc_duration(spoiler))  # fmt: skip
    if tr is None:
        tr = busy
    if tr < busy - 1e-9:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{busy * 1e3:.3f} ms one TR takes at this TE"
        )
    fill = pp.make_delay(raster * round((tr - busy) / raster))  # the rest of the TR

    if n_dummy is None:
        n_dummy = steady_state_dummies(tr, flip_deg)
    if lines is None:
        lines = range(n_lines)
    plays = [None] * n_dummy + list(lines)  # None: a dummy TR
    rf_phases = pp.make_rf_spoiling_schedule(len(plays), increment=math.radians(117))

    seq = pp.Sequence(system)
    for line, rf_phase in zip(plays, rf_phases, strict=True):
        rf.phase_offset = adc.phase_offset = rf_phase  # RF spoiling
        scale = 0.0 if line is None else 1 - 2 * line / n_lines
        encode = pp.scale_grad(phase, scale)
        seq.add_block(rf, gz)  # excite the slice
        seq.add_block(gz_rephase, prephase, encode)  # encode the line
        seq.add_block(te_fill)
        if line is None:
            seq.add_block(readout)  # dummy: no ADC
        else:
            seq.add_block(
                readout, adc, pp.make_label(type="SET", label="LIN", value=line)
            )
        seq.add_block(spoiler, pp.scale_grad(encode, -1))  # rewind, spoil
        seq.add_block(fill)

    seq.set_definition("FOV", [fov, fov, slice_thickness])
    seq.set_definition("Matrix", [n_readout, n_lines, 1])
    seq.set_definition("Name", "gre2d")
    seq.set_definition("TE", te)
    seq.set_definition("TR", tr)
    return seq


def noise_scan(system, readout_bandwidth_hz=100e3, n_readouts=32, n_samples=256):
    seq = pp.Sequence(system)
    dwell = receive_dwell(system, readout_bandwidth_hz)
    adc = pp.make_adc(n_samples, dwell=dwell, system=system)
    noise = pp.make_label(type="SET", label="NOISE", value=True)
    for _ in range(n_readouts):
        seq.add_block(adc, noise)
    seq.set_definition("Name", "noise")
    return seq


# %%
# Choice of the TR
# ----------------
#
# ``evaluate()`` runs on every edit and must answer in a few tens of
# milliseconds, whatever the protocol. A 3D protocol has a hundred times the
# TRs of this one. So ``evaluate()`` designs one TR and counts the rest.
#
# Every TR plays the same RF. The gradients differ only in the phase encode,
# largest on line 0. That TR bounds the gradient heating and nerve
# stimulation of the scan. ``evaluate()`` designs it with ``gre2d`` itself,
# ``lines=[0]``, no dummies, so preview and scan cannot drift apart. The scan
# time is counted: noise scan, dummies, one TR per line.
#
# ``evaluate()``
# --------------
#
# ``evaluate()`` returns an :class:`~pulserver.design.Evaluation`:
#
# - the achieved protocol: *Minimum* comes back as a number;
# - the scan time in seconds;
# - ``rf_layout``: the RF of one TR, for SAR and peak B1;
# - ``grad_layout``: the gradients of one TR and their period, for gradient
#   heating; the repetition ``"main"`` has the operator's TR as period;
# - ``sequence``: the TR itself, on which pulserver checks nerve stimulation
#   and slew rate.
#
# An impossible protocol raises; the operator reads the message. Only
# ``evaluate()`` and a shared noise-scan size are new.
from pulserver.design import Evaluation, GradLayout

NOISE = {"n_readouts": 32, "n_samples": 256}


class Gre2D(SequencePlugin):
    protocol = {
        UIParam.FLIP: TypeInFloat(
            "flip_deg", default=12.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: DropdownFloat(
            "te",
            default=TEPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: DropdownFloat(
            "tr",
            default=TRPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=5000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.NY: TypeInInt(
            "n_lines", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NX: TypeInInt(
            "n_readout", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.FOV: TypeInFloat(
            "fov",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=100.0,
            range_max=400.0,
        ),
        UIParam.BANDWIDTH: TypeInFloat(
            "readout_bandwidth_hz",
            default=100e3,
            unit="Hz",
            range_min=10e3,
            range_max=500e3,
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
    }

    def generate(self, system, protocol):
        args = protocol.arguments  # the arguments of gre2d, in SI units
        return [
            noise_scan(system, args["readout_bandwidth_hz"], **NOISE),
            gre2d(system, **args),
        ]

    def evaluate(self, system, protocol):
        args = protocol.arguments
        n_lines = args["n_lines"]

        # One TR on line 0: the largest phase encode. Its TE and TR are the scan's.
        one_tr = gre2d(system, **{**args, "n_dummy": 0, "lines": [0]})
        te, tr = one_tr.definitions["TE"][0], one_tr.definitions["TR"][0]

        # Scan time: the noise scan, then the dummies and one TR per line.
        dwell = receive_dwell(system, args["readout_bandwidth_hz"])
        noise_adc = pp.make_adc(NOISE["n_samples"], dwell=dwell, system=system)
        noise = NOISE["n_readouts"] * pp.calc_duration(noise_adc)
        n_dummy = steady_state_dummies(tr, args["flip_deg"])
        duration = noise + (n_dummy + n_lines) * tr

        return Evaluation(  # the reply to the console
            protocol.replace({UIParam.TE: te, UIParam.TR: tr}),  # Minimum -> ms
            duration,  # scan time on the console
            rf_layout=RfLayout.from_sequence(one_tr),  # SAR, peak B1
            grad_layout=GradLayout.from_sequence(one_tr, tr),  # gradient heating
            sequence=one_tr,  # PNS and slew, checked before generate()
        )


plugin = Gre2D()

# %%
# Console values
# --------------
#
# The edits of lesson 2, now answered. A preset travels as a negative code
# (``TEPreset.MINIMUM.value``).
for typed, value in (
    ("8 ms", 8000),
    ("2 ms", 2000),
    ("Minimum", TEPreset.MINIMUM.value),
):
    validation = plugin.validate(system, {UIParam.TE: value})
    if validation.valid:
        te = validation.values[UIParam.TE] / 1e3
        tr = validation.values[UIParam.TR] / 1e3
        print(
            f"TE {typed}: valid, TE {te:.2f} ms, TR {tr:.2f} ms, "
            f"scan time {validation.duration:.1f} s"
        )
    else:
        print(f"TE {typed}: refused, {validation.info}")

# %%
# 2 ms is refused as it is typed, with your function's message. *Minimum*
# returns the shortest TE, and the TR the shortest at that TE.
#
# RF and gradient layouts
# -----------------------
#
# From the layouts the scanner computes SAR, peak B1 and gradient heating, as
# a product sequence's timing calculation does, and refuses the protocol or
# stretches its TR before *Scan*.
validation = plugin.validate(system, {UIParam.FLIP: 30})
rf = validation.rf_layout
n_pulses = len(rf.instances.definition)
print(f"RF layout: {n_pulses} pulse per TR of {rf.period * 1e3:.2f} ms")
for repetition in validation.grad_layout.repetitions:
    print(
        f"gradient layout: '{repetition.name}', one TR every "
        f"{repetition.period * 1e3:.2f} ms"
    )

# %%
# One pulse per TR and one gradient repetition at the TR: all the scanner
# needs to cost the protocol.
#
# A repetition's name says what to lengthen when heating does not fit:
#
# - ``"main"``: the operator's TR. On *Minimum* the scanner validates again at
#   the longer TR, and the console shows it.
# - any other name: a subsequence's own period, such as a prescan's. The
#   scanner lengthens that period or lowers the gradients at download.
#
# System limits
# -------------
#
# ``evaluate()`` computes no SAR, heating or nerve response. It chooses what
# pulserver and the scanner compute them on, and designs within ``system``.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 18 30 26 26
#
#    * - Limit
#      - ``evaluate()``
#      - pulserver
#      - scanner
#    * - Gradient amplitude, slew rate, peak B1
#      - designs within ``system``
#      - lowers the slew rate when the nerve check fails
#      - derates gradient amplitude and peak B1
#    * - Nerve stimulation
#      - ``sequence``: the repetition with the largest gradients
#      - checks it, evaluates again at a lower slew rate until it passes;
#        checks the whole scan at predownload
#      - sends its nerve model
#    * - Mechanical resonance
#      - designs within ``system``, which carries the forbidden bands; EPI,
#        spectral-spatial and arbitrary-gradient modules avoid them;
#        ``design_clear_of_forbidden_bands`` steps a *Minimum* TR past a band
#      - refuses ``sequence`` if it drives a band; checks the whole scan at
#        predownload
#      - sends its forbidden bands
#    * - Gradient heating
#      - ``grad_layout``: the heaviest repetition per subsequence
#      - checks that the ``"main"`` period is the TR
#      - lengthens a *Minimum* TR or refuses; lengthens a subsequence's
#        period or lowers its gradients
#    * - SAR, RF amplifier
#      - ``rf_layout``: the RF of one TR
#      - passes it on
#      - as for heating
#    * - TE, TR, scan time
#      - the achieved values; raises where it cannot
#      - passes them on
#      - shows them
#
# The TR shown can therefore be longer than the one designed first. A typed
# TR in a resonance band is refused, not lengthened. ``evaluate()`` must pick
# the heaviest repetition: a lighter one lets the preview pass a protocol the
# final checks refuse. Lesson 5 builds the heaviest echo train.
#
# ``evaluate()`` against ``generate()``
# -------------------------------------
#
# pulserver passes on what ``evaluate()`` reports. A wrong preview is worse
# than none. For a few protocols, compare the evaluated TR and scan time with
# what ``generate()`` wrote.
import tempfile
from pathlib import Path

print(f"{'protocol':>26}  {'evaluate':>21}  {'generate':>21}")
for request in (
    {UIParam.NY: 64},
    {UIParam.NY: 256, UIParam.TE: 8000},
    {UIParam.NY: 128, UIParam.TR: 50_000, UIParam.FLIP: 30},
):
    folder = Path(tempfile.mkdtemp())
    validation, files = plugin.design(system, request, folder)
    chain = []
    for name in files:
        written = pp.Sequence()
        written.read(folder / name)
        chain.append(written)
    main = chain[-1]
    described = ", ".join(f"{key.value} {value}" for key, value in request.items())
    evaluated = (
        f"TR {validation.values[UIParam.TR] / 1e3:.2f} ms, {validation.duration:.3f} s"
    )
    generated = (
        f"TR {main.definitions['TR'][0] * 1e3:.2f} ms, "
        f"{sum(seq.duration()[0] for seq in chain):.3f} s"
    )
    print(f"{described:>26}  {evaluated:>21}  {generated:>21}")

# %%
# Identical. Put this check in your plugin's tests.
#
# Latency
# -------
#
# Time an edit (``plugin.validate``) and *Scan* (``plugin.design``) as lines
# are added.
import time


def milliseconds(run, repeat=5):
    best = np.inf
    for _ in range(repeat):
        start = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - start)
    return 1e3 * best


lines = (32, 64, 128, 256, 512)
on_edit = [
    milliseconds(lambda n=n: plugin.validate(system, {UIParam.NY: n})) for n in lines
]
on_scan = [
    milliseconds(
        lambda n=n: plugin.design(system, {UIParam.NY: n}, Path(tempfile.mkdtemp())),
        repeat=1,
    )
    for n in lines
]

# sphinx_gallery_start_ignore
from figure_style import PAGE_WIDTH, SERIES

fig, ax = plt.subplots(figsize=(0.75 * PAGE_WIDTH, 0.42 * PAGE_WIDTH))
ax.plot(lines, on_scan, "o-", color=SERIES[1], label="generate (on Scan)")
ax.plot(lines, on_edit, "o-", color=SERIES[0], label="validate (on every edit)")
ax.set_xscale("log", base=2)
ax.set_xticks(lines, [str(n) for n in lines])
ax.set_ylim(0, None)
ax.set_xlabel("phase-encoding lines")
ax.set_ylabel("time (ms)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
plt.show()
# sphinx_gallery_end_ignore

# %%
# An edit costs the same at any number of lines; *Scan* grows with the scan.
# The shapes carry over to 3D; the numbers depend on the machine. When even
# one TR is too slow to design, ``evaluate()`` approximates, as the 3D fast
# spin echo of lesson 5 does.
#
# Exercise
# --------
#
# Expose ``UIParam.NX`` (``n_readout``, 64 to 256, even) and ask for the
# *Minimum* TE at 64, 128 and 256. Why does it grow, and why does
# ``evaluate()`` need no change?

# %%
# .. raw:: html
#
#    <details><summary>Solution</summary>
#
# .. code-block:: python
#
#    class Gre2DNx(Gre2D):
#        protocol = Gre2D.protocol | {
#            UIParam.NX: TypeInInt("n_readout", range_min=64, range_max=256, range_incr=2),
#        }
#
#    plugin = Gre2DNx()
#    for n_readout in (64, 128, 256):
#        validation = plugin.validate(
#            system, {UIParam.NX: n_readout, UIParam.TE: TEPreset.MINIMUM.value}
#        )
#        print(n_readout, validation.values[UIParam.TE] / 1e3, "ms")
#
# At fixed dwell, the readout doubles with the matrix and the echo sits at
# its centre: the TE grows by half the extra readout. ``evaluate()`` designs
# one TR at whatever ``n_readout`` is typed.
#
# .. raw:: html
#
#    </details>
#

# %%
# Listing and validating a protocol
# ---------------------------------
#
#
# :meth:`~pulserver.design.SequencePlugin.listing` is the protocol with its
# schema, as ``list`` replies it:
#
# .. code-block:: pycon
#
#    >>> from pulserver.protocol import format_listing
#    >>> print(format_listing(Gre2D().listing()), end="")
#    [Protocol]
#    TE: int|dropdown|8000|1000|80000|10|us|-2
#    TR: int|dropdown|250000|1000|5000000|1|us|-1
#    fov: float|typein|220.0|50.0|500.0|1.0|mm
#    nx: int|typein|128|32|512|2|
#    nex: float|typein|1.0|1.0|16.0|1.0|
#    swap_phase_freq: bool|true
#    fov_offset_x: float|off|0.0|-1000.0|1000.0|0.1|mm
#    fov_offset_y: float|off|0.0|-1000.0|1000.0|0.1|mm
#    fov_offset_z: float|off|0.0|-1000.0|1000.0|0.1|mm
#    fov_rotation_11: float|off|1.0|-1.0|1.0|1e-06|
#    fov_rotation_12: float|off|0.0|-1.0|1.0|1e-06|
#    fov_rotation_13: float|off|0.0|-1.0|1.0|1e-06|
#    fov_rotation_21: float|off|0.0|-1.0|1.0|1e-06|
#    fov_rotation_22: float|off|1.0|-1.0|1.0|1e-06|
#    fov_rotation_23: float|off|0.0|-1.0|1.0|1e-06|
#    fov_rotation_31: float|off|0.0|-1.0|1.0|1e-06|
#    fov_rotation_32: float|off|0.0|-1.0|1.0|1e-06|
#    fov_rotation_33: float|off|1.0|-1.0|1.0|1e-06|
#    [Protocol End]
#
#
#
# The last twelve entries are the prescription, filled by the interpreter: the
# field-of-view offset in mm and the logical-to-physical rotation
# (:doc:`/explanations/protocol`). A plugin cannot bind them.
#
# ``nex`` is the number of averages. With ``UIParam.NEX: TypeInInt(range_min=1,
# range_max=16)``, an entry that binds no argument, the main sequence plays that many
# times, numbered by ``AVG``, and the scan time counts each. A plugin that binds
# ``nex`` to an argument, as ``PulseAcquire`` does, plays its averages itself.
#
# ``swap_phase_freq`` is the console's phase/frequency swap, listed by every
# plugin. It enters the prescription rotation; the design stays in its logical
# frame. A plugin binds no argument to it.
#
# :meth:`~pulserver.design.SequencePlugin.validate` evaluates a request and
# returns the protocol the design plays; omitted entries keep their initial
# values. The default evaluation accepts the request unchanged, preset included,
# with no scan time:
#
# .. code-block:: pycon
#
#    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
#    >>> reply = Gre2D().validate(system, {"TE": TEPreset.MINIMUM, "nx": 96})
#    >>> reply.valid, reply.duration, reply.info
#    (True, None, '')
#    >>> reply.values["TE"] is TEPreset.MINIMUM, reply.values["nx"]
#    (True, 96)
#
#
#
# An evaluation that designs the sequence states the achieved values. The ``TE``
# and ``TR`` definitions record them; ``pypulseqpp.sequences.chain_duration`` sums a
# chain's durations:
#
# .. code-block:: pycon
#
#    >>> from pypulseqpp import sequences
#    >>> from pulserver.design import Evaluation
#    >>> class Resolved(Gre2D):
#    ...     def evaluate(self, system, protocol):
#    ...         seq = gre2d(system, **protocol.arguments)
#    ...         achieved = {UIParam.TE: seq.definitions["TE"][0],
#    ...                     UIParam.TR: seq.definitions["TR"][0]}
#    ...         return Evaluation(protocol.replace(achieved), sequences.chain_duration(seq))
#    >>> reply = Resolved().validate(system, {"TE": TEPreset.MINIMUM, "nx": 96})
#    >>> reply.valid, round(reply.duration, 3), reply.info
#    (True, 41.0, '')
#    >>> {name: reply.values[name] for name in ("TE", "TR", "fov", "nx")}
#    {'TE': 3080, 'TR': 250000, 'fov': 220.0, 'nx': 96}
#
#
#
# The preset resolves to the shortest echo time. Values are rounded to the
# scanner's precision, so a resolved protocol resolves to itself. A rejected
# protocol is invalid, with the error message as ``info``:
#
# .. code-block:: pycon
#
#    >>> reply = Resolved().validate(system, {"TE": 1000})
#    >>> reply.valid, reply.info
#    (False, 'the requested TE of 1.000 ms is shorter than the 3.400 ms this readout can achieve')
#
#
#
# ``duration`` is the scan time in seconds; ``0.0`` means unknown (``None`` in the
# reply).
#
# :meth:`~pulserver.design.SequencePlugin.design` writes the design as signed
# binary Pulseq, prescans first, starting at ``sequence.seq``, and returns the
# paths. ``generate`` then converts and stores it
# (:doc:`/explanations/architecture`).
#

# %%
# .. _evaluating-a-protocol:
#
# Protocol evaluation
# -------------------
#
#
# :meth:`~pulserver.design.SequencePlugin.evaluate` takes the scanner limits
# and the requested :class:`~pulserver.design.Protocol`, in SI arguments, and
# returns an :class:`~pulserver.design.Evaluation`: the achieved protocol, the
# scan time in seconds, a note, and optionally the RF layout
# (:ref:`stating-the-rf-layout`) and display figures such as echo spacing, pixel
# bandwidth and frame time (:ref:`display-block`). ``None`` accepts the protocol;
# an exception rejects it:
#
# .. code-block:: pycon
#
#    >>> class Timed(PulseAcquire):
#    ...     def evaluate(self, system, protocol):
#    ...         if protocol[UIParam.TR] < 12e-3:
#    ...             raise ValueError("the TR is shorter than the pulse and the readout")
#    ...         scan_time = protocol[UIParam.NEX] * protocol[UIParam.TR]
#    ...         return Evaluation(protocol, scan_time, "256 samples per average")
#    >>> reply = Timed().validate(system, {"TR": 50000, "nex": 4})
#    >>> reply.valid, reply.duration, reply.info
#    (True, 0.2, '256 samples per average')
#    >>> reply = Timed().validate(system, {"TR": 10000})
#    >>> reply.valid, reply.info
#    (False, 'the TR is shorter than the pulse and the readout')
#
#
#
# The default evaluation does not call the sequence function, so an
# unrealizable protocol fails only at ``generate``. An ``evaluate`` that builds the
# design rejects it while the operator edits.
#
# The console waits for every evaluation. ``evaluate`` therefore designs one
# repetition, states the scan time and an RF upper bound, and leaves fits,
# optimizations and the whole scan to ``generate``.
#
# ``ValueError`` and ``AssertionError`` (raised by pypulseqpp and PyPulseq for
# unrealizable events or timing) reject the protocol with their message as
# ``info``. Any other exception rejects it naming only its type, such as
# ``TypeError in Timed.evaluate``, and is logged with its traceback. An undeclared
# entry or an option a choice does not offer is rejected too.
#
# An evaluation may return a representative ``sequence``: the repetitions with the
# largest gradients, such as the k-space edges. Nerve stimulation and slew rate
# are checked on it, and the slew rate lowered as ``generate`` does
# (:ref:`slew-rate-search`). With
# :attr:`~pulserver.design.SequencePlugin.strict_limits` set, a design past a
# limit is refused instead.
#
# :meth:`~pulserver.design.SequencePlugin.generate` calls the sequence function
# by default; override it to build the sequence another way. Do not override
# ``validate`` or ``design``.
#

# %%
# .. _stating-the-rf-layout:
#
# RF layout
# ---------
#
#
# An evaluation may state the RF instances of one TR, from which the scanner
# costs the RF before the design. :meth:`RfLayout.from_sequence <pulserver.design.RfLayout.from_sequence>`
# takes them from a one-TR sequence (:meth:`pypulseqpp.Sequence.rf_instances`).
# ``period`` is the TR in seconds, the sequence duration by default:
#
# .. code-block:: pycon
#
#    >>> from pulserver.design import RfLayout
#    >>> class Costed(PulseAcquire):
#    ...     def evaluate(self, system, protocol):
#    ...         one_tr = pulse_acquire(system, **(protocol.arguments | {"averages": 1}))
#    ...         layout = RfLayout.from_sequence(one_tr)
#    ...         scan_time = protocol[UIParam.NEX] * protocol[UIParam.TR]
#    ...         return Evaluation(protocol, scan_time, rf_layout=layout)
#    >>> reply = Costed().validate(system, {"nex": 4})
#    >>> reply.rf_layout.period
#    0.1
#    >>> reply.rf_layout.instances.definition.tolist()
#    [0]
#
#
#
# For a sequence shorter than the TR, pass it: ``RfLayout.from_sequence(seq, period=tr)``.
# The layout is optional; the scanner checks the stored design in any case.
#

# %%
# .. _stating-the-gradient-layout:
#
# Gradient layout
# ---------------
#
#
# An evaluation may state its gradients, from which the scanner costs heating
# before the design. A :class:`~pulserver.design.GradLayout` holds one
# :class:`~pulserver.design.GradRepetition` per subsequence: the repetition of
# most gradient energy, how often a period plays it, and the period. A period of
# ``groups`` groups of ``copies`` repetitions closed by a wait, such as 3D EPI
# shots, is costed per group.
# :meth:`GradRepetition.from_sequence <pulserver.design.GradRepetition.from_sequence>` finds the
# repetition in a designed sequence. The ``main`` repetition's period is the
# evaluated TR; others use the design's own period:
#
# .. code-block:: pycon
#
#    >>> from pulserver.design import GradLayout, GradRepetition
#    >>> class Heated(Gre2D):
#    ...     def evaluate(self, system, protocol):
#    ...         seq = gre2d(system, **protocol.arguments)
#    ...         tr = seq.definitions["TR"][0]
#    ...         main = GradRepetition.from_sequence(seq, "main", period=tr)
#    ...         return Evaluation(protocol.replace({UIParam.TR: tr}),
#    ...                           sequences.chain_duration(seq), grad_layout=GradLayout((main,)))
#    >>> reply = Heated().validate(system, {"nx": 96})
#    >>> (main,) = reply.grad_layout.repetitions
#    >>> main.name, round(main.period, 6), main.copies, main.groups
#    ('main', 0.25, 1, 1)
#
#
#
# Over the heating limit, the scanner raises the minimum TR for ``main``, or
# lowers ``design_max_grad`` for another repetition; the plugin needs no code for
# it (:ref:`scanner-limits`). The layout is optional; the scanner checks the
# stored design in any case.
#

# %%
# .. _exam-cache:
#
# Exam cache
# ----------
#
#
# An ``evaluate`` or ``generate`` with an ``exam`` argument receives the exam cache
# directory (``--exam``) and reads what the exam's reconstructions stored, such as
# ``b0_map``, ``b1_map`` or ``coil_sensitivities``, with
# :func:`~pulserver.design.load_exam`. Without an exam the argument is not
# passed:
#
# .. code-block:: python
#
#    from pulserver.design import Evaluation, SequencePlugin, load_exam
#
#
#    class Shimmed(SequencePlugin):
#        def evaluate(self, system, protocol, exam=None):
#            if exam is None:
#                return Evaluation(protocol, 0.0, "no B0 map")
#            b0_map = load_exam(exam)["b0_map"]
#            return Evaluation(protocol, 0.0, f"B0 map {tuple(b0_map.shape)}")
#
#
# A missing key raises ``KeyError``. Values are on the grid of the series that
# measured them. A new map yields a new design.

# %%

# %%
# Reported values and dummy repetitions
# -------------------------------------
#
# Most evaluations report the same four values of the repetition they design,
# read from the designed main sequence: TE and TR from its ``TE`` and ``TR``
# definitions, the receiver bandwidth from the dwell time of its first readout
# (:func:`~pulserver.tools.readout_bandwidth`), and the slice thickness. A 2D
# sequence records the slice thickness as its ``SliceThickness`` definition; the
# thickness of a 3D sequence is the ``z`` of its ``FOV`` definition over the ``z``
# of its ``Matrix``. The values go straight into ``protocol.replace``:
#
# .. code-block:: pycon
#
#    >>> from pulserver.tools import readout_bandwidth
#    >>> system = pp.Opts()
#    >>> main = pp.Sequence(system)
#    >>> main.set_definition("TE", [5e-3])
#    >>> main.set_definition("TR", [20e-3])
#    >>> _ = main.add_block(pp.make_adc(num_samples=128, dwell=4e-6, system=system))
#    >>> values = {
#    ...     UIParam.TE: main.definitions["TE"][0],
#    ...     UIParam.TR: main.definitions["TR"][0],
#    ...     UIParam.BANDWIDTH: readout_bandwidth(main),
#    ... }
#    >>> values[UIParam.TE], values[UIParam.TR], values[UIParam.BANDWIDTH]
#    (0.005, 0.02, 250000.0)
#
# The scan time counts the dummy repetitions played before acquisition.
# :func:`~pulserver.tools.dummy_count` returns the sequence function's
# ``n_dummy`` or, where that is ``None``, as many as bring the steady state
# within 1 % at the flip angle and TR:
#
# .. code-block:: pycon
#
#    >>> from pulserver.tools import dummy_count
#    >>> dummy_count({"n_dummy": 4}, 10e-3)
#    4
#    >>> dummy_count({"n_dummy": None, "flip_angle_deg": 15.0}, 5e-3) > 0
#    True

# %%
# Prescan periods, saturation bands and slice packets
# ---------------------------------------------------
#
# A prescan the console does not set, such as a field-map pair, repeats at a
# period of its own. A plugin states it in its evaluation as a
# :class:`~pulserver.design.DesignPeriod`. A scanner whose safety models find the
# prescan over a limit asks a longer period back, which
# :func:`~pulserver.design.design_period` reads from the limits:
#
# .. code-block:: pycon
#
#    >>> import pypulseqpp as pp
#    >>> from pulserver.design import DesignPeriod, design_period
#    >>> DesignPeriod("field_pair", (1, 2), 1.5)
#    DesignPeriod(name='field_pair', subsequences=(1, 2), period=1.5)
#    >>> design_period(pp.Opts(), "field_pair") is None
#    True
#
# The console's saturation bands are protocol entries any sequence may offer.
# :func:`~pulserver.tools.saturation_band_entries` returns them for a plugin's
# ``protocol``, and :func:`~pulserver.tools.saturation_band_arguments` turns the
# values into the ``sat<n>_*`` arguments of the sequence function:
#
# .. code-block:: pycon
#
#    >>> from pulserver.tools import saturation_band_arguments, saturation_band_entries
#    >>> entries = saturation_band_entries(2)
#    >>> entries[UIParam.EXSAT_MASK].range_max
#    3
#    >>> console = {"exsat_mask": 1, "exsat1_loc": 0.06, "exsat1_thickness": 0.03}
#    >>> console |= {"exsat1_normal_x": 0.0, "exsat1_normal_y": 0.0, "exsat1_normal_z": -1.0}
#    >>> band = saturation_band_arguments(console, 1)
#    >>> band["sat1_normal_z"], band["sat1_position"], band["sat1_thickness"]
#    (1.0, 0.06, 0.03)
#
# A 2D scan plays its slices in packets. ``pp.make_slice_packets(n_slices,
# per_packet)`` deals the slices round-robin into packets of at most
# ``per_packet`` slices, the number of slice shots one TR holds:
#
# .. code-block:: pycon
#
#    >>> [len(packet) for packet in pp.make_slice_packets(7, 4)]
#    [4, 3]

# %%
# Take-home
# ---------
#
# - ``evaluate()`` designs one TR and counts the rest.
# - Pick the TR that bounds the scan: same RF, largest gradients.
# - Return the achieved values, scan time and layouts; the scanner previews
#   SAR, peak B1, heating and nerve stimulation from them.
# - Build the TR with the scan's own functions, and test that ``evaluate()``
#   and ``generate()`` agree.
#
# Task statement
# --------------
#
# .. code-block:: text
#
#    Add evaluate() to the gre2d plugin of lesson 2. With
#    args = protocol.arguments, design one TR with gre2d itself, line 0 (the
#    largest phase encode) and no dummies. Return the TE and TR achieved, the
#    scan time counted as the noise scan plus (dummies + lines) x TR,
#    RfLayout.from_sequence(one_tr), GradLayout.from_sequence(one_tr, tr), and that TR as the sequence. Test that
#    evaluate and generate give the same TR and scan time for three
#    protocols, and time validate against design from 32 to 512 lines.
