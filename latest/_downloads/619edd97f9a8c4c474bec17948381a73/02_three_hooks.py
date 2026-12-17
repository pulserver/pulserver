"""
========================
2. Sequence plugin hooks
========================

A sequence plugin exposes a Pulseq sequence function to the scanner through
a protocol and two hooks:

1. ``protocol`` defines the parameters available to the operator.
2. ``generate()`` returns the Pulseq sequence or sequence chain.
3. ``evaluate()`` resolves the requested protocol and estimates scan time,
   or rejects an infeasible request.

Implement the first two interfaces using a 2D gradient-echo sequence.
Lesson 3 introduces the evaluation hook.

**Learning objectives**

- Write a 2D gradient echo the way a scanner plays it.
- Check that it writes the same file as the shipped ``gre2d``.
- Expose its arguments to the operator with ``protocol``.
- Add the noise prescan in ``generate()``.
- See what happens when a plugin has no ``evaluate()``.

Previous: :doc:`01_protocol_to_image`. Next: :doc:`03_evaluate`.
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
# A sequence function takes the scanner limits and keyword arguments in SI
# units. It returns a Pulseq sequence.
#
# The limits are a :class:`pypulseqpp.Opts`. On a scanner, pulserver builds
# them from what the scanner sends. Here we write them out for a GE scanner.
# Its rasters are 2 µs for RF, 4 µs for gradients, 2 µs for the ADC and 4 µs
# for blocks.
import pypulseqpp as pp
from pypulseqpp import sequences

system = pp.Opts(
    max_grad=50,
    grad_unit="mT/m",
    max_slew=200,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)

# %%
# The function we write is one slice of the shipped ``gre2d``. The shipped
# function is :func:`pypulseqpp.sequences.gre2D_sequence`. Ours uses the same
# events, constants and block order. It leaves out slice packets, saturation
# bands, undersampling and partial Fourier.
#
# Events, built once
# ^^^^^^^^^^^^^^^^^^
#
# A scanner stores a few waveforms and plays them many times. Between
# repetitions it changes only gradient amplitudes and the RF and ADC phase
# and frequency. So we build every event once, before the loop.
#
# Two pypulseqpp modules build the events
# (:doc:`pypulseqpp:generated/gallery/01-course/09_sequence_modules`).
#
# - :class:`~pypulseqpp.sequences.SpatialSelectiveExcitation` builds the
#   slice-selective pulse. It is a 3 ms SLR pulse with time-bandwidth product
#   4. It comes with the slice-select gradient ``gz`` and its rephaser
#   ``gz_reph``.
# - :class:`~pypulseqpp.sequences.LineReadout2D` builds the readout. It holds
#   the read prephaser ``gx_pre``, the largest phase encode ``gy_pre``, the
#   readout gradient ``gx`` and its ``adc``. It also holds the spoiler
#   ``gx_spoil`` and the phase rewinder ``gy_rew``.
#
# ``LineReadout2D`` places the echo at ``te``. If ``te`` is longer than the
# shortest echo time, it adds a delay ``wait_te``. ``te=None`` gives the
# shortest echo time. If the events cannot reach ``te``, it raises a
# ``ValueError``. The operator reads that message.
#
# :func:`~pypulseqpp.cap_system` keeps the design under 80 mT/m and
# 200 T/m/s, whatever the scanner offers.
system_capped = pp.cap_system(system, max_grad=80.0, max_slew=200.0)
exc = sequences.SpatialSelectiveExcitation(
    system_capped, 12.0, 5e-3, duration_s=3e-3, time_bw_product=4.0
)
ro = sequences.LineReadout2D(
    system_capped,
    exc.rf,
    exc.gz,
    exc.gz_reph,
    fov=(0.22, 0.22),
    matrix=(64, 64),
    te=8e-3,
    oversampling=2.0,
    readout_bandwidth_hz=250e3,
    spoiling_cycles=4.0,
)
print(f"TE {ro.echo_time * 1e3:.2f} ms; the events take {ro.duration * 1e3:.3f} ms")
print(f"{ro.adc.num_samples} samples at {ro.adc.dwell * 1e6:.1f} us dwell")

# %%
# One TR
# ^^^^^^
#
# One TR plays six blocks, in this order.
#
# 1. The excitation.
# 2. The TE delay, with the slice rephaser.
# 3. The read prephaser, with the phase encode.
# 4. The readout.
# 5. The spoiler, with the phase rewinder.
# 6. The delay to the next TR.
#
# Each line scales the phase encode. Line ``k`` plays it at
# ``(k - n_y // 2) / (n_y / 2)``. The scale runs from -1 to almost +1. The
# rewinder uses the same scale.
#
# RF spoiling changes the pulse and receiver phase in every TR. The phases
# follow a quadratic schedule with a 117° increment
# (:func:`~pypulseqpp.make_rf_spoiling_schedule`). The pulse phase also
# includes the phase its frequency offset adds up to the pulse centre. For a
# slice at the isocentre, that phase is zero.
#
# Dummy TRs play without ADC. They bring the signal to steady state before
# the first line. With ``n_dummy=None``, the function plays as many as
# :func:`~pypulseqpp.sequences.steady_state_dummies` asks for. That number
# brings the signal within 1 % of steady state.
#
# Labels tell the reconstruction what each readout encodes. ``SLC`` is the
# slice and ``LIN`` is the line. ``ONCE`` is 1 on the dummies. When a scan
# repeats, pulserver plays those blocks only once.
# :class:`~pypulseqpp.sequences.Labels` writes only the labels that change.
import numpy as np

NAME = "gre_2d"


def gre2d(
    system,
    *,
    fov_x=220e-3,
    fov_y=220e-3,
    n_x=128,
    n_y=128,
    slice_thickness=5e-3,
    flip_angle_deg=12.0,
    te=8e-3,
    tr=250e-3,
    readout_bandwidth_hz=250e3,
    n_dummy=None,
    readout_oversampling=2.0,
):
    """RF-spoiled 2D Cartesian gradient echo, one slice at the isocentre.

    te, tr: s; None is the shortest the events allow.
    fov_x, fov_y, slice_thickness: m.
    readout_bandwidth_hz: receive bandwidth, 1 / dwell.
    n_dummy: TRs without ADC before the first line; None reaches the steady state.
    """
    system = pp.cap_system(system, max_grad=80.0, max_slew=200.0)

    # Events, built once
    exc = sequences.SpatialSelectiveExcitation(
        system,
        flip_angle_deg,
        slice_thickness,
        duration_s=3e-3,
        time_bw_product=4.0,
    )
    ro = sequences.LineReadout2D(
        system,
        exc.rf,
        exc.gz,
        exc.gz_reph,
        fov=(fov_x, fov_y),
        matrix=(n_x, n_y),
        te=te,
        oversampling=readout_oversampling,
        readout_bandwidth_hz=readout_bandwidth_hz,
        spoiling_cycles=4.0,
    )

    # TR: the events, then a delay of at least one block raster
    raster = system.block_duration_raster
    shot = ro.duration + raster  # the shortest TR
    if tr is None:
        tr = shot
    pad = pp.round_to_raster(tr - shot, raster) + raster
    if pad < raster:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{shot * 1e3:.3f} ms one slice takes"
        )
    tr = ro.duration + pad  # on the block raster
    if n_dummy is None:
        n_dummy = sequences.steady_state_dummies(tr, flip_angle_deg)

    seq, labels = pp.Sequence(system), sequences.Labels()
    played = [None] * n_dummy + list(range(n_y))  # None: a dummy TR
    phases = pp.make_rf_spoiling_schedule(len(played), increment=np.deg2rad(117.0))
    for line, phase in zip(played, phases, strict=True):
        exc.rf.freq_offset = 0.0  # one slice, at the isocentre
        exc.rf.phase_offset = phase - 2 * np.pi * exc.rf.freq_offset * exc.rf.center
        ro.adc.phase_offset = phase
        if line is None:
            ky, label_events = 0.0, labels(SLC=0, ONCE=1)
        else:
            ky = (line - n_y // 2) / (n_y / 2)
            label_events = labels(SLC=0, LIN=line, IMA=False, SEG=True, ONCE=0)

        seq.add_block(exc.rf, exc.gz, *label_events)
        wait_te = getattr(ro, "wait_te", None)
        if wait_te is not None:
            seq.add_block(wait_te, ro.gz_reph)
            seq.add_block(ro.gx_pre, pp.scale_grad(ro.gy_pre, ky))
        else:
            seq.add_block(ro.gx_pre, pp.scale_grad(ro.gy_pre, ky), ro.gz_reph)
        if line is None:
            seq.add_block(ro.gx)  # dummy: no ADC
        else:
            seq.add_block(ro.gx, ro.adc)
        seq.add_block(ro.gx_spoil, pp.scale_grad(ro.gy_rew, ky))
        seq.add_block(pp.make_delay(pad))

    # Definitions: what the reconstruction reads about the scan
    definitions = {
        "FOV": [fov_x, fov_y, slice_thickness],
        "Matrix": [n_x, n_y, 1],
        "Name": NAME,
        "TE": ro.echo_time,
        "TR": tr,
        "kSpaceCenterLine": n_y // 2,
        "kSpaceCenterSample": ro.center_sample,
        "SlicePositions": [0.0],
        "SliceThickness": exc.slice_thickness,
        "SliceGap": slice_thickness - exc.slice_thickness,
    }
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    seq.set_definition(
        key="NumGainCalibrationReadouts",
        value=sequences.gain_calibration_readouts(seq),
    )
    return seq


# %%
# Build a short scan and plot its start. It has 8 lines, 2 dummy TRs, and
# the shortest TE and TR.
seq = gre2d(system, n_x=64, n_y=8, te=None, tr=None, n_dummy=2)
te, tr = seq.definitions["TE"][0], seq.definitions["TR"][0]
print(
    f"TE {te * 1e3:.2f} ms, TR {tr * 1e3:.2f} ms, scan {seq.duration()[0] * 1e3:.1f} ms"
)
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
# Now compare with the shipped sequence. Run it with one slice and the same
# arguments. Both functions write the same ``.seq`` file.
import tempfile
from pathlib import Path


def file_bytes(sequence):
    path = Path(tempfile.mkdtemp()) / "gre.seq"
    return Path(pp.io.write(sequence, path)[0]).read_bytes()


shipped = sequences.gre2D_sequence(
    system, n_x=64, n_y=8, te=None, tr=None, n_dummy=2, n_slices=1
)
print("same .seq as the shipped gre2d:", file_bytes(seq) == file_bytes(shipped))

# %%
# The function is plain Pulseq. It runs, plots and writes a ``.seq`` file
# without pulserver.
#
# The ``protocol`` attribute
# --------------------------
#
# ``protocol`` is a dictionary on the plugin class. Each item is one
# parameter on the scanner console.
#
# The key is a scanner parameter, such as ``UIParam.FLIP``. The scanner fixes
# the set of keys in :class:`~pulserver.protocol.UIParam`.
#
# The value is an entry. Its class names the value it sets:
# :class:`~pulserver.design.Float` for a number, :class:`~pulserver.design.Int`
# for an integer. The entry names the function argument it sets. It also
# gives the default, the unit and the range.
#
# ``unit`` and ``scale`` convert the console value into the argument. For
# example, ``unit="mm", scale=1e-3`` shows millimetres on the console and
# passes metres to the function.
#
# The console shows a number as a field you can type in, plus up to five
# values to pick. ``options`` lists those values. A *preset* adds a named
# choice: ``TEPreset.MINIMUM`` shows *Minimum* and passes ``None``.
#
# Some arguments have no scanner parameter. They take a user entry, a key of
# :class:`~pulserver.protocol.UserKey`. ``description`` is the label the
# console shows beside it. ``automatic`` is the value that lets the sequence
# choose. Here -1 means "dummies until steady state".
#
# ``UIParam.IMAGING_MODE: ImagingMode.TWO_D`` fixes the scan as 2D. It sets
# no argument.
#
# The class below holds the shipped ``gre2d`` entries for the arguments of our
# function.
from pulserver.design import Float, Int, SequencePlugin
from pulserver.protocol import (
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
    UserKey,
    format_listing,
)


class Gre2D(SequencePlugin):
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.TWO_D,
        UIParam.FLIP: Float(
            "flip_angle_deg", default=12.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: Float(
            "te",
            default=8.0,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
            range_incr=0.01,
            options=(5.0, 8.0),
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: Float(
            "tr",
            default=250.0,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=5000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.BANDWIDTH: Float(
            "readout_bandwidth_hz",
            default=250000.0,
            unit="Hz",
            range_min=1e3,
            range_max=1e6,
        ),
        UIParam.FOV: Float(
            "fov_x",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.PHASE_FOV: Float(
            "fov_y",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.NX: Int("n_x", default=128, range_min=32, range_max=512, range_incr=2),
        UIParam.NY: Int("n_y", default=128, range_min=32, range_max=512, range_incr=2),
        UIParam.SLICE_THICKNESS: Float(
            "slice_thickness",
            default=5.0,
            unit="mm",
            scale=1e-3,
            range_min=1.0,
            range_max=20.0,
        ),
        UserKey.USER0: Int(
            "n_dummy",
            default=-1,
            range_min=-1,
            range_max=4096,
            automatic=-1,
            description="Dummy scans, -1 until steady state",
        ),
        UserKey.USER6: Float(
            "readout_oversampling",
            default=2.0,
            range_min=1.0,
            range_max=4.0,
            range_incr=0.1,
            description="Readout oversampling",
        ),
        UIParam.NEX: Int(range_min=1, range_max=16),
    }

    def generate(self, system, protocol):
        return gre2d(system, **protocol.arguments)


# sphinx_gallery_start_ignore
def ui(plugin):
    """Print the parameters the operator sees, as the scanner receives them."""
    listing = format_listing(plugin.listing())
    print("\n".join(line for line in listing.splitlines() if "|off|" not in line))


# sphinx_gallery_end_ignore

ui(Gre2D())

# %%
# The scanner receives one line per parameter. Each line holds the type,
# value, range, step and unit. The values are the defaults of the entries.
# Times travel as integer microseconds.
#
# ``nex`` sets no argument. Pulserver plays the main sequence ``nex`` times.
# Arguments missing from ``protocol`` keep the defaults of the function.
#
# The ``generate()`` hook
# -----------------------
#
# When the operator presses *Scan*, pulserver calls ``generate()``. It writes
# the sequences that ``generate()`` returns.
#
# ``protocol.arguments`` holds the edited values in SI units, with presets
# resolved. Our plugin passes them to ``gre2d``. That is enough to scan.
#
# ``generate()`` may return a list of sequences. The list is a *chain*. The
# scanner plays it back to back as one scan, and the reconstruction receives
# it as one stream. Prescans come first.
#
# The shipped ``gre2d`` starts with a noise prescan. The noise prescan plays
# readouts with the RF and gradients off
# (:func:`~pypulseqpp.sequences.noise_scan`). Its readouts use the dwell time
# and sample count of the imaging readout. The reconstruction uses them to
# whiten the receive channels in lesson 8.
#
# :func:`~pulserver.tools.imaging_readout` reads the sample count and dwell
# time from the main sequence. The class below has the shipped
# ``generate()``.
from pulserver.tools import imaging_readout


class Gre2D(SequencePlugin):
    protocol = Gre2D.protocol

    def generate(self, system, protocol):
        args = protocol.arguments
        main = gre2d(system, **args)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, main]


plugin = Gre2D()

# %%
# ``plugin.design`` is the call that runs on *Scan*. It evaluates the
# request, calls ``generate()`` and writes the chain. The request uses
# console units. Here the operator asks for 64 lines.
folder = Path(tempfile.mkdtemp())
validation, files = plugin.design(system, {UIParam.NY: 64}, folder)
for name in files:
    written = pp.Sequence()
    written.read(folder / name)
    duration = written.duration()[0]
    print(f"{Path(name).name}: {duration:.3f} s")

# %%
# The design writes two files. The noise prescan comes first. The gradient
# echo follows, with its dummies and 64 lines at a TR of 250 ms.
#
# The default ``evaluate()`` hook
# -------------------------------
#
# Every edit calls ``plugin.validate``, which calls ``evaluate()``. Our plugin
# has no ``evaluate()``, so it uses the default. The default accepts every
# value within range and reports no scan time.
#
# The operator types a TE of 2 ms, sent as 2000 µs.
validation = plugin.validate(system, {UIParam.TE: 2000})
print(f"valid: {validation.valid}, scan time: {validation.duration}")

# %%
# The edit is accepted. The error appears only on *Scan*.
try:
    plugin.design(system, {UIParam.TE: 2000}, Path(tempfile.mkdtemp()))
except ValueError as error:
    print(error)

# %%
# The operator finds out only after setting up the exam. A product sequence
# refuses the value as it is typed. Lesson 3 adds that check in
# ``evaluate()``.
#
# Exercise
# --------
#
# Add 100 ms and 250 ms to the TR menu, next to *Minimum*. Make *Minimum*
# the initial TR.

# %%
# .. raw:: html
#
#    <details><summary>Solution</summary>
#
# .. code-block:: python
#
#    class GreMinimumTR(Gre2D):
#        protocol = dict(Gre2D.protocol)
#        protocol[UIParam.TR] = Float(
#            "tr",
#            default=TRPreset.MINIMUM,
#            unit="ms",
#            scale=1e-3,
#            range_min=1.0,
#            range_max=5000.0,
#            options=(100.0, 250.0),
#            presets={TRPreset.MINIMUM: None},
#        )
#
# .. raw:: html
#
#    </details>
#
# Plugin file
# -----------
#
# On a scanner, a plugin is a ``.py`` file in a plugin folder. The file
# defines one ``SequencePlugin`` subclass. The operator picks the plugin by
# the file name.
#
# :func:`~pulserver.design.load_sequence_plugin` loads a plugin file the same
# way the scanner does. Write a small plugin file and load it.
plugin_file = Path(tempfile.mkdtemp()) / "my_gre.py"
plugin_file.write_text(
    """
from pypulseqpp import sequences

from pulserver.design import SequencePlugin, Int
from pulserver.protocol import UIParam


class MyGre(SequencePlugin):
    protocol = {
        UIParam.NY: Int("n_y", default=64, range_min=32, range_max=512),
        UIParam.NEX: Int(range_min=1, range_max=16),
    }

    def generate(self, system, protocol):
        return sequences.gre2D_sequence(system, **protocol.arguments)
"""
)
from pulserver.design import load_sequence_plugin

loaded = load_sequence_plugin(plugin_file)
print(type(loaded).__name__, loaded.protocol[UIParam.NY].default)

# %%
# Protocol entries
# ----------------
#
#
# The following compact plugin illustrates the common entry types. Use
# :class:`~pulserver.protocol.UIParam` for established console parameters;
# refer to :doc:`/api/protocol` for the complete set of keys.
#
# .. code-block:: pycon
#
#    >>> from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d
#    >>> from pulserver.design import Float, SequencePlugin, Int
#    >>> from pulserver.protocol import TEPreset, TRPreset, UIParam
#    >>> class Gre2D(SequencePlugin):
#    ...     protocol = {
#    ...         UIParam.TE: Float("te", default=8.0, unit="ms", scale=1e-3, range_min=1.0,
#    ...                                   range_max=80.0, range_incr=0.01,
#    ...                                   presets={TEPreset.MINIMUM: None}),
#    ...         UIParam.TR: Float("tr", default=250.0, unit="ms", scale=1e-3, range_min=1.0,
#    ...                                   range_max=5000.0, presets={TRPreset.MINIMUM: None}),
#    ...         UIParam.FOV: Float("fov_x", default=220.0, unit="mm", scale=1e-3,
#    ...                                  range_min=50.0, range_max=500.0),
#    ...         UIParam.NX: Int("n_x", default=128, range_min=32, range_max=512, range_incr=2),
#    ...         UIParam.NEX: Int(range_min=1, range_max=16),
#    ...     }
#    ...
#    ...     def generate(self, system, protocol):
#    ...         return gre2d(system, **protocol.arguments)
#
#
#
# .. list-table::
#    :header-rows: 1
#
#    * - Entry
#      - Console
#      - Argument
#    * - :class:`~pulserver.design.Float`
#      - a number in ``unit``, typed or picked from ``options``; presets at a time key
#      - the number times ``scale``
#    * - :class:`~pulserver.design.Int`
#      - an integer, typed or picked from ``options``
#      - integer
#    * - :class:`~pulserver.design.Choice`
#      - a setting, such as the excitation
#      - the chosen member of the ``StrEnum``
#    * - :class:`~pulserver.design.Flag`
#      - an on/off setting
#      - boolean
#    * - a ``StrEnum`` member, such as ``ImagingMode.THREE_D``
#      - fixed choice
#      - none; any other value is refused
#    * - an ``int``, at a ``ConfigKey``
#      - not shown
#      - none; a value the interpreter reads once
#
# Timing values are represented in integer microseconds on the scanner wire
# (see :doc:`/api/protocol`).
#
# An entry without an argument sets nothing in the function.
# ``UIParam.NEX: Int(range_min=1, range_max=16)`` sets the number of
# averages that pulserver plays.
#
# Some console settings take text options: preparation, trigger and
# excitation. The scanner maps them to its own controls. Bind them with
# ``Choice`` and the enum that lists the options. For example, ``UIParam.EXCITATION: Choice("excitation",
# Excitation)`` uses :class:`~pulserver.protocol.Excitation`. The sequence
# function receives the selected enumeration member (a string-valued enum).
#
# A plugin fixes the imaging mode rather than offering it. Our plugin does
# this with ``UIParam.IMAGING_MODE: ImagingMode.TWO_D``.
#
# A preset travels as a negative value in place of a time.
# ``{TEPreset.MINIMUM: None}`` passes ``None``, which means the shortest echo
# time.
#
# A default may itself be a timing preset: ``default=TEPreset.MINIMUM``
# lets the initial protocol resolve to a feasible TE on the current system.
#
# The plugin does not choose a reconstruction. The reconstruction client does
# (:ref:`offline-reconstruction`).
#

# %%
# .. _sequence-functions:
#
# Sequence functions
# ------------------
#
#
# A sequence function takes the scanner limits, a :class:`pypulseqpp.Opts`.
# It also takes one keyword argument per ``protocol`` entry. It returns a
# :class:`pypulseqpp.Sequence` or a list of them. In a list, prescans come
# first and the main sequence comes last.
#
# The plugin calls the function in
# :meth:`~pulserver.design.SequencePlugin.generate`. ``evaluate()`` calls it
# to design one repetition (:ref:`evaluating-a-protocol`).
#
# .. code-block:: pycon
#
#    >>> import numpy as np
#    >>> import pypulseqpp as pp
#    >>> def pulse_acquire(system, flip=90.0, tr=100e-3, averages=8):
#    ...     seq = pp.Sequence(system)
#    ...     rf = pp.make_block_pulse(np.deg2rad(flip), duration=1e-3, system=system)
#    ...     adc = pp.make_adc(256, duration=10e-3, system=system)
#    ...     for _ in range(averages):
#    ...         seq.add_block(rf)
#    ...         seq.add_block(adc)
#    ...         seq.add_block(pp.make_delay(tr - 11e-3))
#    ...     return seq
#    >>> class PulseAcquire(SequencePlugin):
#    ...     protocol = {
#    ...         UIParam.FLIP: Float("flip", default=90.0, unit="deg", range_min=1.0, range_max=180.0),
#    ...         UIParam.TR: Float("tr", default=100.0, unit="ms", scale=1e-3, range_min=20.0, range_max=5000.0),
#    ...         UIParam.NEX: Int("averages", default=8, range_min=1, range_max=64),
#    ...     }
#    ...
#    ...     def generate(self, system, protocol):
#    ...         return pulse_acquire(system, **protocol.arguments)
#    >>> listing = PulseAcquire().listing()
#    >>> {key.value: listing[key].value for key in PulseAcquire.protocol}
#    {'flip': 90.0, 'TR': 100000, 'nex': 8, 'swap_phase_freq': True}
#
#
#
# RF phases and frequencies use the units and sign convention of Pulseq
# (:ref:`transmit-phase-convention`).

# %%
# .. _plugin-options:
#
# Options and user entries
# ------------------------
#
# The console has *user entries*, ``UserKey.USER0`` to ``UserKey.USER45``.
# A plugin uses them for its own controls. A user entry is a ``Float``
# or a ``Int`` with a ``description``. The console shows the
# description beside the value.
#
# .. code-block:: python
#
#    UserKey.USER0: Int(
#        "n_dummy", range_min=-1, range_max=4096, automatic=-1,
#        description="Dummy scans, -1 until steady state",
#    ),
#
# Some choices change what the sequence is, not just a value. Such a choice
# is an *option*. An option is a user entry with ``reload=True``.
#
# The design call loads the plugin with the option of each request. So an
# option can change which entries the plugin lists. The hooks read options
# from ``self.options``. ``protocol_entries()`` returns the entries for the
# current options.
#
# For example, extend the PulseAcquire plugin above to let the operator
# choose whether the flip angle is adjustable. If it is not exposed,
# the sequence function retains its default flip angle of 90 degrees.
#
# .. code-block:: pycon
#
#    >>> from pulserver.protocol import UserKey
#    >>> class OptionalFlip(PulseAcquire):
#    ...     protocol = {
#    ...         UIParam.TR: PulseAcquire.protocol[UIParam.TR],
#    ...         UIParam.NEX: PulseAcquire.protocol[UIParam.NEX],
#    ...         UserKey.USER40: Int("adjust_flip", range_min=0, range_max=1,
#    ...                             default=0, reload=True,
#    ...                             description="Adjust flip angle: 0 off, 1 on"),
#    ...     }
#    ...
#    ...     def protocol_entries(self, options):
#    ...         entries = dict(self.protocol)
#    ...         if options["adjust_flip"]:
#    ...             entries[UIParam.FLIP] = PulseAcquire.protocol[UIParam.FLIP]
#    ...         return entries
#    >>> UIParam.FLIP in OptionalFlip({"adjust_flip": 0}).listing()
#    False
#    >>> UIParam.FLIP in OptionalFlip({"adjust_flip": 1}).listing()
#    True
#
# Dynamic entries must retain their meaning when shown. An option is
# available through ``self.options``, not as an argument in
# ``protocol.arguments``.
#
# :class:`~pulserver.protocol.Excitation` lists the options of the
# ``excitation`` setting.
#
# .. code-block:: pycon
#
#    >>> from pulserver.protocol import Excitation
#    >>> [f"{option}" for option in Excitation]
#    ['slab', 'spsp', 'nonselective']

# %%
# Take-home
# ---------
#
# - A sequence function creates a Pulseq sequence independently of the scanner UI.
# - ``protocol`` lists what the operator edits, with units and ranges.
# - ``generate()`` returns what the scanner plays. A list is a chain, with
#   prescans first.
# - Without ``evaluate()``, the console shows no scan time. Impossible
#   protocols pass until *Scan*.
#
# Task statement
# --------------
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
#    (32-512, even), the FOV (50-500 mm), the receive bandwidth
#    (1 kHz-1 MHz) and the averages. In
#    generate(), play a noise scan of 32 NOISE-labelled readouts, sampled as
#    the readout is, before the main sequence.

# %%
# API reference
# -------------
#
# - :class:`~pulserver.design.SequencePlugin` and :class:`~pulserver.design.Protocol`.
# - :doc:`/api/design` for entry types and dynamic options; :doc:`/api/protocol` for console keys and presets.
