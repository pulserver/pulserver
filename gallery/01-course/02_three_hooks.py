"""
========================
2. Sequence plugin hooks
========================

In lesson 1 the operator edited the protocol of ``gre2d`` and scanned it. In
this lesson you write that plugin yourself, around a 2D gradient echo you
write yourself too.

A sequence plugin is your sequence function plus three hooks:

1. ``protocol``: which arguments of your function the operator edits, in
   which units and within which ranges.
2. ``generate()``: what the scanner plays when the operator presses *Scan*.
3. ``evaluate()``: what the operator sees while editing: TE, TR, scan time,
   and the refusal of a protocol your sequence cannot play.

pulserver does the rest. This lesson covers the first two and shows what is
missing without the third; lesson 3 writes ``evaluate()``.

**Learning objectives**

- Write a sequence function the way a scanner plays it: events built once,
  dummy TRs, then one phase-encoding line per TR.
- Expose its arguments to the scanner UI with ``protocol``.
- Put a noise prescan in front of it with ``generate()``.
- See what the operator gets with the default ``evaluate()``.

Previous: :doc:`01_protocol_to_image`. Next: :doc:`03_evaluate`, where your
plugin answers every edit like a product sequence.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

# validate logs a refused request with its traceback; the page prints the reply.
logging.disable(logging.WARNING)
# sphinx_gallery_end_ignore
# %%
# The sequence
# ------------
#
# A sequence is a Python function. It takes the scanner's limits and keyword
# arguments, in SI units, and returns a Pulseq sequence. The limits are a
# :class:`pypulseqpp.Opts`, the ``system`` object of Pulseq: field strength,
# gradient amplitude and slew rate, raster times. On a scanner pulserver
# builds it from what the scanner sends; here you build it yourself.
import pypulseqpp as pp

system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")

# %%
# Events: defined once, before the scan loop
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# A scanner plays a small set of waveforms many times, changing only their
# amplitude, the RF and ADC phase and the rotation. So every event is built
# once, before the loop: the RF pulse, the readout, the ADC, the prephaser,
# the spoiler and the phase encode, sized for line 0, the largest. Inside the
# loop a line only scales the phase encode, by 1 at line 0 down to nearly -1
# at the last line, and the rewinder plays the same encode reversed. Build an event inside the loop
# and the scanner holds one waveform per line.
#
# Dummy TRs come first, to bring the magnetization to its steady state: they
# play everything but the ADC. ``n_dummy=None`` plays as many as pypulseqpp's
# :func:`~pypulseqpp.sequences.steady_state_dummies` needs to get within 1 %
# of the steady state at this TR and flip angle. The RF spoiling phase is
# quadratic, 117° increments, counted over every TR, dummies included, and
# given to both the pulse and the receiver. Each line is labelled ``LIN``,
# which tells the reconstruction where the readout goes.
#
# The readout samples twice the matrix (2x oversampling along x). Its dwell
# time is the inverse of the receive bandwidth, rounded to the ADC raster of
# ``system``. ``te=None`` and ``tr=None`` mean *minimum*: the shortest the events allow. A TE or TR
# they cannot reach is refused with a ``ValueError``; its message is what the
# operator will read. The definitions at the end travel with the file: the
# field of view and the matrix tell the reconstruction what to build, TE and
# TR what was played.
import math

from pypulseqpp.sequences import steady_state_dummies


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


# %%
# Here is the start of a scan of 8 lines with 2 dummies, at the shortest TE
# and TR:
seq = gre2d(system, n_lines=8, n_dummy=2)
te, tr = seq.definitions["TE"][0], seq.definitions["TR"][0]
print(f"TE {te * 1e3:.2f} ms, TR {tr * 1e3:.2f} ms, scan {seq.duration()[0]:.3f} s")
seq.paper_plot(time_range=(0, 3 * tr))

# sphinx_gallery_start_ignore
from figure_style import MUTED, PAGE_WIDTH

ax = plt.gca()
ax.figure.set_size_inches(PAGE_WIDTH, 0.45 * PAGE_WIDTH)
for i, name in enumerate(("dummy", "dummy", "line 0")):
    ax.axvline(i * tr, color=MUTED, lw=0.6, ls=":")
    ax.text((i + 0.5) * tr, ax.get_ylim()[1], name, ha="center", va="bottom")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The two dummies play everything but the ADC. Your function is plain
# Pulseq: you can run it, plot it and write it to a ``.seq`` file without
# pulserver. The plugin is what puts it in front of the operator.
#
# Hook 1: ``protocol``
# --------------------
#
# A plugin is a class with your function as ``app`` and a ``protocol``
# dictionary that says which of its arguments the operator edits. Each item
# pairs:
#
# - a **key**, the button of the scanner UI, a member of
#   :class:`~pulserver.protocol.UIParam` such as ``UIParam.FLIP``. The set of
#   buttons is fixed: they are the parameters the scanner's interpreter knows
#   how to show;
# - a **value**, how the button drives your function: the argument it sets,
#   the unit and the range the operator may type. It is one of the
#   ``*Param`` classes of :mod:`pulserver.design`, by kind of number:
#   :class:`~pulserver.design.FloatParam`, :class:`~pulserver.design.IntParam`,
#   :class:`~pulserver.design.TimeParam` and a few more.
#
# Units are the scanner's on one side and your function's on the other. A
# ``TimeParam`` is in seconds in your function and in integer microseconds on
# the wire; the operator types milliseconds and the interpreter converts. So
# ``range_min=1000`` is 1 ms. A ``FloatParam`` takes a ``unit`` and a
# ``scale``, for example ``unit="mm", scale=1e-3`` for millimetres on the
# scanner and metres in your function.
#
# A *preset* adds a choice to the parameter's menu. ``TEPreset.MINIMUM``
# shows *Minimum* in the TE menu and passes ``None`` to your function, which
# ``gre2d`` reads as "as short as possible". TE and TR default to ``None``,
# so both offer it.
from pulserver.design import (
    AveragesParam,
    FloatParam,
    IntParam,
    SequencePlugin,
    TimeParam,
)
from pulserver.protocol import TEPreset, TRPreset, UIParam, format_listing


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


# sphinx_gallery_start_ignore
def ui(plugin):
    """Print the parameters the operator sees, as the scanner receives them."""
    listing = format_listing(plugin.listing())
    print("\n".join(line for line in listing.splitlines() if "|off|" not in line))


# sphinx_gallery_end_ignore

ui(Gre2D())

# %%
# This is what the scanner receives when the operator opens your sequence:
# one line per button, with its type, current value, range, step and unit.
# The current values are your function's defaults. ``nex``, the number of
# averages, is an :class:`~pulserver.design.AveragesParam`: it sets no
# argument of ``gre2d``, and pulserver plays the main sequence that many
# times and counts each in the scan time. A plugin that leaves it out offers
# no averages. Every other argument of ``gre2d`` keeps its default and is out
# of the operator's reach.
#
# Hook 2: ``generate()``
# ----------------------
#
# When the operator presses *Scan*, pulserver calls ``generate()`` with the
# limits and the protocol, and writes what it returns. The default is your
# function called with the protocol's arguments, so the plugin above already
# scans. ``protocol.arguments`` is what your function receives: one item per
# entry, in SI units, presets resolved; every other argument keeps its
# default.
#
# Override ``generate()`` when the scan is more than one call of your
# function. The common case is a prescan. ``generate()`` may return a list of
# sequences, a *chain*: the scanner plays them back to back as one scan, the
# prescans first and the main sequence last, and the raw data reach your
# reconstruction as one stream.
#
# Here the prescan is a noise scan: readouts with the RF off, labelled
# ``NOISE``. They sample the thermal noise of each receive channel, and the
# reconstruction uses them to decorrelate the channels before anything else
# (lesson 8). It samples at the readout's dwell time, so its noise is that of
# the imaging samples.


def noise_scan(system, readout_bandwidth_hz=100e3, n_readouts=32, n_samples=256):
    seq = pp.Sequence(system)
    dwell = receive_dwell(system, readout_bandwidth_hz)
    adc = pp.make_adc(n_samples, dwell=dwell, system=system)
    noise = pp.make_label(type="SET", label="NOISE", value=True)
    for _ in range(n_readouts):
        seq.add_block(adc, noise)
    seq.set_definition("Name", "noise")
    return seq


class Gre2D(SequencePlugin):
    app = gre2d
    protocol = Gre2D.protocol

    def generate(self, system, protocol):
        args = protocol.arguments  # the arguments of gre2d, in SI units
        return [
            noise_scan(system, args["readout_bandwidth_hz"]),
            gre2d(system, **args),
        ]


plugin = Gre2D()

# %%
# ``plugin.design`` is what pulserver runs on *Scan*: it evaluates the
# request, calls ``generate()``, and writes the chain. The request is in wire
# units, as the scanner sends it; entries it leaves out keep their current
# values. Here the operator asks for 64 lines:
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
validation, files = plugin.design(system, {UIParam.NY: 64}, folder)
for name in files:
    written = pp.Sequence()
    written.read(folder / name)
    duration = written.duration()[0]
    print(f"{Path(name).name}: {written.definitions['Name']}, {duration:.3f} s")

# %%
# Two files, noise first: the scanner plays them in that order. The noise
# scan takes less than a tenth of a second. Most of the main sequence is
# dummies: at a TR under 8 ms the longitudinal magnetization takes hundreds of TRs
# to settle, and only 64 TRs acquire.
#
# Hook 3: default ``evaluate()``
# ------------------------------
#
# Every time the operator changes a value, the scanner sends the protocol to
# pulserver, which calls ``plugin.validate``, and that calls ``evaluate()``.
# Your plugin has none yet, and the default accepts every protocol within the
# ranges, unchanged, with no scan time. Here the operator types a TE of
# 2 ms, which reaches pulserver as 2000 µs:
validation = plugin.validate(system, {UIParam.TE: 2000})
print(f"valid: {validation.valid}, scan time: {validation.duration}")

# %%
# Accepted, no scan time. The problem shows up only on *Scan*, when
# ``generate()`` runs your function:
try:
    plugin.design(system, {UIParam.TE: 2000}, Path(tempfile.mkdtemp()))
except ValueError as error:
    print(error)

# %%
# The readout cannot reach 2 ms, and the operator learns it after setting up
# the whole exam, with no idea of the scan time either. A product sequence
# answers while the value is typed. That is ``evaluate()``, in lesson 3.
#
# Exercise
# --------
#
# Expose the slice thickness to the operator, in millimetres, from 3 to
# 20 mm. Its button is ``UIParam.SLICE_THICKNESS``; your function takes
# metres. Below 3 mm the 1 ms pulse needs a slice-select gradient stronger
# than this scanner has, and ``gre2d`` refuses it.

# %%
# .. raw:: html
#
#    <details><summary>Solution</summary>
#
# .. code-block:: python
#
#    class GreThickness(Gre2D):
#        protocol = Gre2D.protocol | {
#            UIParam.SLICE_THICKNESS: FloatParam(
#                "slice_thickness", unit="mm", scale=1e-3, range_min=3, range_max=20
#            ),
#        }
#
# .. raw:: html
#
#    </details>
#
# Plugin file
# -----------
#
# On a scanner, a plugin is a ``.py`` file in a folder pulserver is pointed
# at, and its file name is the name the operator picks. Your functions and
# the class go in it, nothing else:
#
# .. code-block:: python
#
#    # sequences/my_gre.py
#    import pypulseqpp as pp
#
#    from pulserver.design import FloatParam, IntParam, SequencePlugin, TimeParam
#    from pulserver.protocol import TEPreset, TRPreset, UIParam
#
#    def receive_dwell(system, bandwidth_hz): ...
#
#    def gre2d(system, *, flip_deg=12.0, te=None, tr=None, n_lines=128, ...): ...
#    def noise_scan(system, ...): ...
#
#    class Gre2D(SequencePlugin):
#        app = gre2d
#        protocol = {...}
#
#        def generate(self, system, protocol): ...
#
# Take-home
# ---------
#
# - Your sequence is a plain Pulseq function: events built once, dummies,
#   one line per TR. pulserver never changes it.
# - ``protocol`` decides what the operator edits; units and ranges are
#   converted at the boundary.
# - ``generate()`` decides what plays on *Scan*; a list is a chain, prescans
#   first.
# - Without ``evaluate()`` the operator is flying blind: no scan time, and
#   impossible protocols accepted until *Scan*.
#
# Task statement
# --------------
#
# What this lesson built, as a task:
#
# .. code-block:: text
#
#    Write an RF-spoiled 2D gradient echo in pypulseqpp: events built once
#    before the loop, 2x readout oversampling, te/tr None = minimum (refuse a
#    shorter one with a ValueError), n_dummy None = steady_state_dummies,
#    117 deg quadratic RF spoiling, LIN labels, dwell = 1 / receive
#    bandwidth rounded to system.adc_raster_time. Wrap it in a pulserver
#    SequencePlugin exposing flip (1-90 deg), TE (1-80 ms) and TR (1 ms-5 s)
#    with Minimum presets, the phase-encoding lines and readout samples
#    (32-512, even), the FOV (100-400 mm), the receive bandwidth
#    (10-500 kHz) and the averages. In
#    generate(), play a noise scan of 32 NOISE-labelled readouts, sampled as
#    the readout is, before the main sequence.
