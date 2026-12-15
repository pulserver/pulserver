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
    AveragesParam,
    FloatParam,
    GradRepetition,
    IntParam,
    RfLayout,
    SequencePlugin,
    TimeParam,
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
    app = gre2d
    protocol = {
        UIParam.FLIP: FloatParam("flip_deg", unit="deg", range_min=1.0, range_max=90.0),
        UIParam.TE: TimeParam(
            "te", range_min=1000, range_max=80_000, presets={TEPreset.MINIMUM: None}
        ),
        UIParam.TR: TimeParam(
            "tr",
            range_min=1000,
            range_max=5_000_000,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.NY: IntParam("n_lines", range_min=32, range_max=512, range_incr=2),
        UIParam.NX: IntParam("n_readout", range_min=32, range_max=512, range_incr=2),
        UIParam.FOV: FloatParam(
            "fov", unit="mm", scale=1e-3, range_min=100.0, range_max=400.0
        ),
        UIParam.BANDWIDTH: FloatParam(
            "readout_bandwidth_hz", unit="Hz", range_min=10e3, range_max=500e3
        ),
        UIParam.NEX: AveragesParam(),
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
            grad_layout=GradLayout.from_repetitions(  # gradient heating
                [GradRepetition.from_sequence(one_tr, "main", tr)]
            ),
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
#            UIParam.NX: IntParam("n_readout", range_min=64, range_max=256, range_incr=2),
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
#    RfLayout.from_sequence(one_tr), a GradLayout of one GradRepetition.from_sequence(one_tr) at
#    the TR, and that TR as the sequence. Test that
#    evaluate and generate give the same TR and scan time for three
#    protocols, and time validate against design from 32 to 512 lines.
