"""
================================
3. An evaluate() like a product
================================

In lesson 2 your plugin scanned, but the operator saw nothing while editing:
no TE, no TR, no scan time, and a TE the readout cannot reach was accepted
until *Scan*. A product sequence answers every edit, and it does it before
the operator lets go of the key. That is ``evaluate()``.

**Learning objectives**

- Write an ``evaluate()`` that designs one TR, not the scan.
- Report what the protocol achieves: TE, TR and the scan time, counted.
- Give the scanner what it needs to preview SAR, peak B1, gradient heating
  and nerve stimulation before the scan exists.
- Check that ``evaluate()`` and ``generate()`` agree, and measure how fast
  ``evaluate()`` answers.

Previous: :doc:`02_three_hooks`. Next: :doc:`04_scanner_representation`,
where you look at what pulserver makes of your sequence before the scanner
plays it.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

# validate logs a refused request with its traceback; the page prints the reply.
logging.disable(logging.WARNING)
# sphinx_gallery_end_ignore
# %%
# Your plugin of lesson 2
# -----------------------
#
# The sequence functions of lesson 2, unchanged: the events, one TR, the scan
# and the noise scan.
from types import SimpleNamespace

import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences import steady_state_dummies

from pulserver.design import FloatParam, IntParam, SequencePlugin, TimeParam
from pulserver.protocol import TEPreset, TRPreset, UIParam

system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")


def gre2d_events(system, fov, n_x, n_y, slice_thickness, flip_angle_deg, te, tr, dwell):
    rf, gz, gz_reph = pp.make_sinc_pulse(
        flip_angle=np.deg2rad(flip_angle_deg),
        duration=2e-3,
        slice_thickness=slice_thickness,
        apodization=0.42,
        time_bw_product=4,
        system=system,
        return_gz=True,
        use="excitation",
    )
    gx = pp.make_trapezoid(
        "x", flat_area=n_x / fov, flat_time=2 * n_x * dwell, system=system
    )
    adc = pp.make_adc(2 * n_x, dwell=dwell, delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, system=system)
    gy_pre = pp.make_trapezoid("y", area=n_y / 2 / fov, system=system)
    gx_spoil = pp.make_trapezoid("x", area=2 * n_x / fov, system=system)

    # Shortest TE: from the RF centre to the centre of the readout.
    raster = system.block_duration_raster
    prephaser = pp.calc_duration(gx_pre, gy_pre, gz_reph)
    te_min = (
        pp.calc_duration(gz)
        - rf.delay
        - pp.calc_rf_center(rf)[0]
        + prephaser
        + adc.delay
        + adc.num_samples / 2 * adc.dwell
    )
    te_min = raster * np.ceil(te_min / raster - 1e-6)
    te = te_min if te is None else te
    if te < te_min - 1e-9:
        raise ValueError(
            f"the requested TE of {te * 1e3:.3f} ms is shorter than the "
            f"{te_min * 1e3:.3f} ms this readout can achieve"
        )
    te_delay = pp.round_to_raster(te - te_min, raster)

    # Shortest TR: every block of one TR, back to back.
    tr_min = (
        pp.calc_duration(gz)
        + prephaser
        + te_delay
        + pp.calc_duration(gx)
        + pp.calc_duration(gx_spoil, gy_pre)
    )
    tr = tr_min if tr is None else tr
    if tr < tr_min - 1e-9:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{tr_min * 1e3:.3f} ms one TR takes at this TE"
        )
    tr_delay = pp.round_to_raster(tr - tr_min, raster)

    return SimpleNamespace(
        rf=rf,
        gz=gz,
        gz_reph=gz_reph,
        gx_pre=gx_pre,
        gy_pre=gy_pre,
        gx=gx,
        adc=adc,
        gx_spoil=gx_spoil,
        te=te,
        tr=tr,
        te_delay=te_delay,
        tr_delay=tr_delay,
    )


def add_tr(seq, events, ky, phase, line=None):
    events.rf.phase_offset = phase
    events.adc.phase_offset = phase
    seq.add_block(events.rf, events.gz)
    seq.add_block(events.gx_pre, pp.scale_grad(events.gy_pre, ky), events.gz_reph)
    if events.te_delay > 0:
        seq.add_block(pp.make_delay(events.te_delay))
    if line is None:
        seq.add_block(events.gx)
    else:
        label = pp.make_label(type="SET", label="LIN", value=line)
        seq.add_block(events.gx, events.adc, label)
    seq.add_block(events.gx_spoil, pp.scale_grad(events.gy_pre, -ky))
    if events.tr_delay > 0:
        seq.add_block(pp.make_delay(events.tr_delay))


def gre2d(
    system,
    *,
    fov=220e-3,
    n_x=128,
    n_y=128,
    slice_thickness=5e-3,
    flip_angle_deg=12.0,
    te=None,
    tr=None,
    dwell=10e-6,
    n_dummy=None,
):
    events = gre2d_events(
        system, fov, n_x, n_y, slice_thickness, flip_angle_deg, te, tr, dwell
    )
    if n_dummy is None:
        n_dummy = steady_state_dummies(events.tr, flip_angle_deg)

    seq = pp.Sequence(system)
    lines = [None] * n_dummy + list(range(n_y))
    phases = pp.make_rf_spoiling_schedule(len(lines), increment=np.deg2rad(117))
    for line, phase in zip(lines, phases, strict=True):
        ky = 0.0 if line is None else (line - n_y // 2) / (n_y / 2)
        add_tr(seq, events, ky, phase, line)

    seq.set_definition("FOV", [fov, fov, slice_thickness])
    seq.set_definition("Matrix", [n_x, n_y, 1])
    seq.set_definition("Name", "gre2d")
    seq.set_definition("TE", events.te)
    seq.set_definition("TR", events.tr)
    return seq


def noise_scan(system, n_readouts=32, n_samples=256, dwell=10e-6):
    seq = pp.Sequence(system)
    adc = pp.make_adc(n_samples, dwell=dwell, system=system)
    noise = pp.make_label(type="SET", label="NOISE", value=True)
    for _ in range(n_readouts):
        seq.add_block(adc, noise)
    seq.set_definition("Name", "noise")
    return seq


# %%
# Which TR to design
# ------------------
#
# ``evaluate()`` runs on every keystroke, and the operator waits for it: a
# few tens of milliseconds is the budget, whatever the protocol. This small
# 2D scan would design whole inside it, but the scan grows with every line,
# slice and partition the operator adds, and a 3D protocol has a hundred
# times as many TRs. So ``evaluate()`` designs one TR, and counts the rest.
# That holds for any protocol.
#
# Which one? Every TR of this scan plays the same RF, so any of them gives
# the RF the scanner needs for SAR and peak B1. The gradients differ only in
# the phase encoding, largest at the edge of k-space, :math:`k_y = -1`. That
# TR plays the strongest gradients of the scan, so the gradient heating and
# the nerve stimulation the scanner computes on it bound the whole scan.
# ``evaluate()`` designs that TR, from the same ``gre2d_events`` and
# ``add_tr`` the scan is made of, so the two cannot drift apart.
#
# The scan time is counted, not designed: the noise scan, then the dummies
# and one TR per line.
#
# Your evaluate
# -------------
#
# ``evaluate()`` receives the limits and the protocol, and returns an
# :class:`~pulserver.design.Evaluation`:
#
# - the protocol as your sequence will play it: here the TE and TR achieved,
#   so *Minimum* comes back as a number;
# - the scan time, in seconds;
# - ``rf_layout``, the RF of one TR, from which the scanner computes SAR and
#   peak B1. With ``scaled=True`` each excitation scales with the flip angle;
# - ``grad_layout``, the gradients of one TR and the period they repeat at,
#   from which the scanner computes gradient heating;
# - ``sequence``, the TR itself, on which pulserver checks nerve stimulation
#   and slew rate before the scan is designed.
#
# If the protocol is impossible, raise: the message is what the operator
# reads. Here ``gre2d_events`` already raises for a TE or TR too short.
#
# ``protocol.arguments`` holds only the entries the operator edits.
# :func:`pulserver.tools.arguments` adds your function's defaults for the
# rest (field of view, matrix, dwell time), so ``evaluate()`` sees what
# ``generate()`` will design with.
#
# The plugin of lesson 2 is unchanged but for ``evaluate()``, and the noise
# scan's size, now named once for both hooks.
from pulserver.design import Evaluation, GradLayout
from pulserver.tools import arguments, grad_repetition, rf_layout

NOISE = {"n_readouts": 32, "n_samples": 256, "dwell": 10e-6}


class Gre(SequencePlugin):
    app = gre2d
    protocol = {
        UIParam.FLIP: FloatParam(
            "flip_angle_deg", unit="deg", range_min=1, range_max=90
        ),
        UIParam.TE: TimeParam(
            "te", range_min=1000, range_max=80_000, presets={TEPreset.MINIMUM: None}
        ),
        UIParam.TR: TimeParam(
            "tr",
            range_min=1000,
            range_max=5_000_000,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.NY: IntParam("n_y", range_min=32, range_max=512, range_incr=2),
    }

    def generate(self, system, protocol):
        return [noise_scan(system, **NOISE), self.app(system, **protocol.arguments)]

    def evaluate(self, system, protocol):
        a = arguments(self, protocol)
        events = gre2d_events(
            system,
            a["fov"],
            a["n_x"],
            a["n_y"],
            a["slice_thickness"],
            a["flip_angle_deg"],
            a["te"],
            a["tr"],
            a["dwell"],
        )

        # One TR, at the edge of k-space.
        edge = pp.Sequence(system)
        add_tr(edge, events, ky=-1.0, phase=0.0, line=0)
        edge.set_definition("TR", events.tr)

        # The scan time, counted.
        n_dummy = a["n_dummy"]
        if n_dummy is None:
            n_dummy = steady_state_dummies(events.tr, a["flip_angle_deg"])
        noise_adc = pp.make_adc(NOISE["n_samples"], dwell=NOISE["dwell"], system=system)
        noise = NOISE["n_readouts"] * pp.calc_duration(noise_adc)
        duration = noise + (n_dummy + a["n_y"]) * events.tr

        return Evaluation(
            protocol.replace({UIParam.TE: events.te, UIParam.TR: events.tr}),
            duration,
            rf_layout=rf_layout(edge, scaled=True),
            grad_layout=GradLayout.of(
                [grad_repetition(edge, "main", events.tr, control=UIParam.TR)]
            ),
            sequence=edge,
        )


plugin = Gre()

# %%
# What the operator gets back
# ---------------------------
#
# The edits of lesson 2, now answered by your ``evaluate()``. A preset
# travels as a negative code (``TEPreset.MINIMUM.value``), which the scanner
# shows as *Minimum* in the menu.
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
# The 2 ms echo time is refused while the operator types it, with your
# function's own message. *Minimum* comes back as the TE the readout allows,
# and the TR as the shortest that TE allows. The scan time is on the console
# before anything is designed.
#
# What the scanner gets back
# --------------------------
#
# The operator never sees the layouts, but the scanner does. From the RF
# layout it computes SAR and peak B1 for this protocol, and from the gradient
# layout the heating of the gradient coil, the way a product sequence's
# timing calculation does. A protocol over a limit is then refused, or its TR
# stretched, before the operator presses *Scan*.
validation = plugin.validate(system, {UIParam.FLIP: 30})
rf = validation.rf_layout
print(f"RF layout: {len(rf.control)} pulse per TR of {rf.period * 1e3:.2f} ms")
print(f"  each scaled by: {[str(control) for control in rf.control]}")
for repetition in validation.grad_layout.repetitions:
    print(
        f"gradient layout: '{repetition.name}', one TR every "
        f"{repetition.period * 1e3:.2f} ms, period follows {repetition.control}"
    )

# %%
# One pulse per TR, whose amplitude follows the flip angle; one gradient
# repetition, whose period is the TR. That is all a scanner needs to cost any
# flip angle and TR, and it is why ``evaluate()`` never needs the scan.
#
# evaluate() and generate() agree
# -------------------------------
#
# What ``evaluate()`` reports is your plugin's responsibility: pulserver
# passes it on as it is. A preview that disagrees with the scan is worse than
# none. Check it the way pulserver's own tests check every shipped plugin:
# for a few protocols, evaluate, then generate, and compare the TE, the TR
# and the scan time of what was written.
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
# Same TR, same scan time, to the microsecond. Add a check like this to your
# plugin's tests: it fails the day someone changes the sequence and forgets
# ``evaluate()``.
#
# How fast
# --------
#
# Now time both hooks as the operator adds lines. ``plugin.validate`` is the
# whole round pulserver runs on an edit, ``evaluate()`` included;
# ``plugin.design`` is *Scan*.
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
# The edit costs the same however many lines are prescribed, because it
# designs one TR; *Scan* grows with the scan, and the operator pays it once.
# Here *Scan* is fast too, because pypulseqpp designs in C++ and this scan
# is a single slice; it is the shape of the two curves that carries over to
# a 3D scan, not the numbers, which depend on the machine that built this
# page.
#
# Designing one TR is the simplest way to report correct values, and for a
# gradient echo it is cheap. Not every sequence is that kind: when even one
# TR is too slow to design, ``evaluate()`` approximates, as the 3D fast spin
# echo of lesson 5 does.
#
# Your turn
# ---------
#
# Expose the readout matrix, ``UIParam.NX`` (``n_x``, 64 to 512, even), and
# ask for the *Minimum* TE at 128, 256 and 512. Why does the minimum TE grow,
# and why does ``evaluate()`` need no change?

# %%
# .. raw:: html
#
#    <details><summary>Solution</summary>
#
# .. code-block:: python
#
#    class GreNx(Gre):
#        protocol = Gre.protocol | {
#            UIParam.NX: IntParam("n_x", range_min=64, range_max=512, range_incr=2),
#        }
#
#    plugin = GreNx()
#    for n_x in (128, 256, 512):
#        validation = plugin.validate(
#            system, {UIParam.NX: n_x, UIParam.TE: TEPreset.MINIMUM.value}
#        )
#        print(n_x, validation.values[UIParam.TE] / 1e3, "ms")
#
# At a fixed dwell time, twice the matrix is twice the readout, and the echo
# sits at its centre: the minimum TE grows by half the extra readout.
# ``evaluate()`` already designs whatever ``n_x`` the operator typed, through
# ``gre2d_events``.
#
# .. raw:: html
#
#    </details>
#
# Take-home
# ---------
#
# - ``evaluate()`` runs on every edit: design one TR, count the rest.
# - Pick the TR that bounds the scan: the same RF, the largest gradients.
# - Return what the protocol achieves, the scan time, and the RF and gradient
#   layouts: the scanner previews SAR, peak B1, heating and nerve stimulation
#   from them, like a product.
# - Build the TR from the same functions the scan uses, and test that
#   ``evaluate()`` and ``generate()`` agree.
#
# As a spec
# ---------
#
# What this lesson built, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    Add evaluate() to the gre2d plugin of lesson 2. Design one TR at the
#    edge of k-space (ky = -1) with the same gre2d_events and add_tr the scan
#    uses, at the arguments pulserver.tools.arguments gives. Return the TE
#    and TR achieved, the scan time counted as the noise scan plus (dummies +
#    lines) x TR, rf_layout(edge, scaled=True), a GradLayout of one
#    grad_repetition at the TR, and the edge TR as the sequence. Test that
#    evaluate and generate give the same TR and scan time for three
#    protocols, and time validate against design from 32 to 512 lines.
