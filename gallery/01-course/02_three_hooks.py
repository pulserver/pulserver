"""
==================
2. The three hooks
==================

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
# Your sequence
# -------------
#
# A sequence is a Python function. It takes the scanner's limits and keyword
# arguments, in SI units, and returns a Pulseq sequence. The limits are a
# :class:`pypulseqpp.Opts`, the ``system`` object of Pulseq: field strength,
# gradient amplitude and slew rate, raster times. On a scanner pulserver
# builds it from what the scanner sends; here you build it yourself.
import numpy as np
import pypulseqpp as pp

system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")

# %%
# Events, built once
# ^^^^^^^^^^^^^^^^^^
#
# A scanner plays a small set of waveforms many times, changing only their
# amplitude, the RF and ADC phase and the rotation. So every RF pulse,
# gradient and ADC event is built once, before the scan loop. The phase
# encoding is one trapezoid, sized for the largest :math:`|k_y|`, that each
# line scales.
#
# The readout samples twice the matrix (2x oversampling along x), and the
# echo time and repetition time are the shortest the events allow unless you
# ask for longer: ``te=None`` and ``tr=None`` mean *minimum*. A TE or TR the
# events cannot reach is refused with a ``ValueError``; its message is what
# the operator will read.
from types import SimpleNamespace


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


# %%
# One TR
# ^^^^^^
#
# A TR excites the slice, encodes one line, reads it out and spoils. ``ky``
# scales the phase encoding, from -1 to 1, and ``line`` is the line number
# the ADC is labelled with (``LIN``), which tells the reconstruction where
# the readout goes. A dummy TR plays the same gradients without the ADC.
# ``phase`` is the RF spoiling phase of this TR, given to both the pulse and
# the receiver.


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


# %%
# The scan
# ^^^^^^^^
#
# Dummy TRs first, to bring the magnetization to its steady state, then one
# TR per line. ``n_dummy=None`` plays as many dummies as pypulseqpp's
# :func:`~pypulseqpp.sequences.steady_state_dummies` needs to get within 1 %
# of the steady state at this TR and flip angle. The RF spoiling phase is
# quadratic, 117° increments, counted over every TR, dummies included.
#
# The definitions at the end travel with the file: the field of view and the
# matrix tell the reconstruction what to build, TE and TR what was played.
from pypulseqpp.sequences import steady_state_dummies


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


# %%
# Here is the start of a scan of 8 lines with 2 dummies, at the shortest TE
# and TR:
seq = gre2d(system, n_y=8, n_dummy=2)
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
from pulserver.design import FloatParam, IntParam, SequencePlugin, TimeParam
from pulserver.protocol import TEPreset, TRPreset, UIParam, format_listing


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


# sphinx_gallery_start_ignore
def ui(plugin):
    """Print the parameters the operator sees, as the scanner receives them."""
    listing = format_listing(plugin.listing())
    print("\n".join(line for line in listing.splitlines() if "|off|" not in line))


# sphinx_gallery_end_ignore

ui(Gre())

# %%
# This is what the scanner receives when the operator opens your sequence:
# one line per button, with its type, current value, range, step and unit.
# The current values are your function's defaults. ``nex``, the number of
# averages, is added by pulserver, which plays the main sequence that many
# times. Every other argument of ``gre2d`` keeps its default and is out of
# the operator's reach.
#
# Hook 2: ``generate()``
# ----------------------
#
# When the operator presses *Scan*, pulserver calls ``generate()`` with the
# limits and the protocol, and writes what it returns. The default is your
# function called with the protocol's arguments,
# ``self.app(system, **protocol.arguments)``, so the plugin above already
# scans. ``protocol.arguments`` is what your function receives: one item per
# entry, in SI units, presets resolved.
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


def noise_scan(system, n_readouts=32, n_samples=256, dwell=10e-6):
    seq = pp.Sequence(system)
    adc = pp.make_adc(n_samples, dwell=dwell, system=system)
    noise = pp.make_label(type="SET", label="NOISE", value=True)
    for _ in range(n_readouts):
        seq.add_block(adc, noise)
    seq.set_definition("Name", "noise")
    return seq


class Gre(SequencePlugin):
    app = gre2d
    protocol = Gre.protocol

    def generate(self, system, protocol):
        return [noise_scan(system), self.app(system, **protocol.arguments)]


plugin = Gre()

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
# dummies: at a 6 ms TR the longitudinal magnetization takes hundreds of TRs
# to settle, and only 64 TRs acquire.
#
# Hook 3: ``evaluate()``, by default
# ----------------------------------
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
# Your turn
# ---------
#
# Expose the slice thickness to the operator, in millimetres, from 1 to
# 20 mm. Its button is ``UIParam.SLICE_THICKNESS``; your function takes
# metres.

# %%
# .. raw:: html
#
#    <details><summary>Solution</summary>
#
# .. code-block:: python
#
#    class GreThickness(Gre):
#        protocol = Gre.protocol | {
#            UIParam.SLICE_THICKNESS: FloatParam(
#                "slice_thickness", unit="mm", scale=1e-3, range_min=1, range_max=20
#            ),
#        }
#
# .. raw:: html
#
#    </details>
#
# In a file
# ---------
#
# On a scanner, a plugin is a ``.py`` file in a folder pulserver is pointed
# at, and its file name is the name the operator picks. Your functions and
# the class go in it, nothing else:
#
# .. code-block:: python
#
#    # sequences/my_gre.py
#    import numpy as np
#    import pypulseqpp as pp
#
#    from pulserver.design import FloatParam, IntParam, SequencePlugin, TimeParam
#    from pulserver.protocol import TEPreset, TRPreset, UIParam
#
#    def gre2d_events(...): ...
#    def add_tr(...): ...
#    def gre2d(system, ...): ...
#    def noise_scan(system, ...): ...
#
#    class Gre(SequencePlugin):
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
# As a spec
# ---------
#
# What this lesson built, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    Write an RF-spoiled 2D gradient echo in pypulseqpp: events built once
#    before the loop, 2x readout oversampling, te/tr None = minimum (refuse a
#    shorter one with a ValueError), n_dummy None = steady_state_dummies,
#    117 deg quadratic RF spoiling, LIN labels. Wrap it in a pulserver
#    SequencePlugin exposing flip (1-90 deg), TE (1-80 ms) and TR (1 ms-5 s)
#    with Minimum presets, and the phase-encoding lines (32-512, even). In
#    generate(), play a noise scan of 32 NOISE-labelled readouts at the
#    readout's dwell time before the main sequence.
