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

- Design an RF-spoiled 2D gradient echo with reusable waveform events.
- Compare its Pulseq file with that of the shipped ``gre2d`` function.
- Expose its sequence function arguments as console parameters with ``protocol``.
- Include a noise prescan in ``generate()``.
- Inspect the default protocol evaluation when ``evaluate()`` is not overridden.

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
# A sequence function receives the scanner limits and keyword arguments
# in SI units, and returns a Pulseq sequence.
#
# Pulserver constructs the :class:`pypulseqpp.Opts` instance from the limits
# provided by the scanner. This example specifies those limits explicitly
# for a GE scanner: rasters of 2 µs for RF, 4 µs for gradients, 2 µs for ADC
# and 4 µs for blocks.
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
# This example implements one slice of the shipped
# :func:`pypulseqpp.sequences.gre2D_sequence` function, using the same events,
# constants and block order but excluding slice packets, saturation bands,
# undersampling and partial Fourier.
#
# Events, built once
# ^^^^^^^^^^^^^^^^^^
#
# The scanner reuses a small set of waveform definitions across repetitions.
# The gradient amplitudes and the RF and ADC phase and frequency offsets
# can vary between instances. Accordingly, the sequence function defines the
# events before the loop.
#
# Two pypulseqpp modules implement the pulse sequence events
# (:doc:`pypulseqpp:generated/gallery/01-course/09_sequence_modules`).
#
# - :class:`~pypulseqpp.sequences.SpatialSelectiveExcitation` constructs the
#   slice-selective RF pulse (a 3 ms SLR pulse with time-bandwidth product 4),
#   the slice-selection gradient ``gz`` and its rephaser ``gz_reph``.
# - :class:`~pypulseqpp.sequences.LineReadout2D` constructs the readout
#   prephaser ``gx_pre``, maximum phase-encoding gradient ``gy_pre``,
#   readout gradient ``gx`` and its ADC event ``adc``, spoiler
#   ``gx_spoil`` and phase-encoding rewinder ``gy_rew``.
#
# ``LineReadout2D`` sets the echo time to ``te`` by inserting the delay
# ``wait_te`` when required. Passing ``te=None`` selects the shortest
# achievable echo time. A requested TE shorter than that minimum raises a
# ``ValueError``, whose message is reported to the operator.
#
# :func:`~pypulseqpp.cap_system` constrains the design to at most 80 mT/m
# and 200 T/m/s, or the scanner's limits if lower.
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
# Each repetition contains six Pulseq blocks, in this order.
#
# 1. The excitation.
# 2. The TE delay, with the slice rephaser.
# 3. The read prephaser, with the phase encode.
# 4. The readout.
# 5. The spoiler, with the phase rewinder.
# 6. The delay to the next TR.
#
# Scale the phase-encoding gradient amplitude for each line. For line
# ``k``, the factor is ``(k - n_y // 2) / (n_y / 2)``, which increases
# from -1 to nearly +1. The phase-encoding rewinder uses the same factor.
#
# RF spoiling changes the transmit and receiver phase in each TR according
# to a quadratic schedule with a 117° increment
# (:func:`~pypulseqpp.make_rf_spoiling_schedule`). The RF phase also includes
# the phase accrued from the RF frequency offset up to the pulse centre.
# This additional phase is zero for a slice at isocentre.
#
# Dummy repetitions omit the ADC event to establish the steady state before
# the first acquired line. With ``n_dummy=None``, the number of dummy
# repetitions is selected by
# :func:`~pypulseqpp.sequences.steady_state_dummies` to bring the signal
# within 1 % of steady state.
#
# The labels specify the encoding counters for each readout: ``SLC`` is
# the slice and ``LIN`` the phase-encoding line. Dummy repetitions carry
# ``ONCE=1``, so they are executed once even when the main sequence repeats.
# :class:`~pypulseqpp.sequences.Labels` writes only changes to the labels.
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
# Generate a short sequence with 8 phase-encoding lines, 2 dummy
# repetitions and the shortest TE and TR; plot its first repetitions.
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
# For one slice and identical design arguments, the example and the shipped
# sequence function generate identical ``.seq`` files.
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
# The function generates, plots and writes a Pulseq sequence independently
# of pulserver.
#
# The ``protocol`` attribute
# --------------------------
#
# The class attribute ``protocol`` maps console parameters to entries
# describing the corresponding sequence function arguments.
#
# The dictionary key identifies a scanner parameter, such as
# ``UIParam.FLIP``. :class:`~pulserver.protocol.UIParam` defines the
# set of supported parameter identifiers.
#
# The entry's class determines the type of the value:
# :class:`~pulserver.design.Float` for a floating-point number and
# :class:`~pulserver.design.Int` for an integer. The entry specifies
# the sequence function argument name, default, unit and range.
#
# ``unit`` specifies the console unit; ``scale`` converts that value
# to the sequence function's unit. For example, ``unit="mm", scale=1e-3``
# displays millimetres on the console and passes the value in metres.
#
# Numeric parameters can be entered directly or selected from up to five
# predefined values in ``options``. A timing *preset* adds a named
# choice: ``TEPreset.MINIMUM`` displays *Minimum* and passes ``None``
# to the sequence function.
#
# Arguments without a predefined console parameter use a user entry
# identified by a :class:`~pulserver.protocol.UserKey`. ``description``
# provides its console label, and ``automatic`` specifies the value for
# automatic selection. In this example, a value of -1 selects enough
# dummy repetitions to reach steady state.
#
# ``UIParam.IMAGING_MODE: ImagingMode.TWO_D`` fixes the imaging mode
# to 2D without binding a sequence function argument.
#
# The class uses the shipped ``gre2d`` protocol entries corresponding to
# this one-slice sequence function.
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
# The protocol listing contains one line per parameter, specifying the
# type, default value, range, increment and unit. Time parameters use
# integer microseconds on the wire.
#
# The ``nex`` entry does not bind a function argument. Pulserver repeats
# the main sequence ``nex`` times. Function arguments without a
# corresponding protocol entry retain their defaults.
#
# The ``generate()`` hook
# -----------------------
#
# When the operator starts the scan, pulserver invokes ``generate()``
# and writes the resulting sequences.
#
# ``protocol.arguments`` contains the converted argument values in SI
# units, including the values associated with selected presets. The plugin
# passes this dictionary to ``gre2d``.
#
# ``generate()`` can also return a list of sequences forming a *chain*.
# The scanner executes the subsequences consecutively within one scan;
# the reconstruction receives a single stream. Prescans precede the
# main sequence.
#
# The shipped ``gre2d`` plugin includes a noise prescan generated by
# :func:`~pypulseqpp.sequences.noise_scan`. It acquires data with RF and
# gradients disabled, using the imaging readout's dwell time and sample
# count. These data are used for receiver prewhitening in lesson 8.
#
# :func:`~pulserver.tools.imaging_readout` obtains the sample count and
# dwell time from the main sequence. The implementation below follows the
# shipped ``generate()`` hook.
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
# The ``plugin.design`` operation corresponds to requesting the complete
# sequence from the scanner console. It evaluates the protocol, invokes
# ``generate()`` and writes the chain. Here the request specifies 64 lines
# in console units.
folder = Path(tempfile.mkdtemp())
validation, files = plugin.design(system, {UIParam.NY: 64}, folder)
for name in files:
    written = pp.Sequence()
    written.read(folder / name)
    duration = written.duration()[0]
    print(f"{Path(name).name}: {duration:.3f} s")

# %%
# The design contains two sequence files: the noise prescan followed by
# the gradient echo, including dummy repetitions and 64 acquired lines
# at a TR of 250 ms.
#
# The default ``evaluate()`` hook
# -------------------------------
#
# Each change to the protocol invokes ``plugin.validate``, which calls
# ``evaluate()``. Since this plugin does not override ``evaluate()``,
# the default implementation accepts all values within the declared ranges
# and provides no scan-time estimate.
#
# Consider a requested TE of 2 ms, represented as 2000 µs.
validation = plugin.validate(system, {UIParam.TE: 2000})
print(f"valid: {validation.valid}, scan time: {validation.duration}")

# %%
# The default evaluation accepts the requested TE; sequence generation fails.
try:
    plugin.design(system, {UIParam.TE: 2000}, Path(tempfile.mkdtemp()))
except ValueError as error:
    print(error)

# %%
# This delays detection of an infeasible echo time until scan initiation.
# By contrast, the evaluation of a product sequence rejects such a request
# at the console. Lesson 3 implements that check in ``evaluate()``.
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
# On a scanner, each sequence plugin is a ``.py`` file in a plugin
# directory. The file defines one ``SequencePlugin`` subclass, selected
# at the console by its file name.
#
# :func:`~pulserver.design.load_sequence_plugin` loads a plugin file through
# the same interface used on the scanner. The following example writes and
# loads a plugin file.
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
#      - numeric input in ``unit``, optionally selected from ``options``;
#        supports presets for time parameters
#      - value multiplied by ``scale``
#    * - :class:`~pulserver.design.Int`
#      - integer input, optionally selected from ``options``
#      - integer value
#    * - :class:`~pulserver.design.Choice`
#      - discrete selection, such as excitation type
#      - selected member of the ``StrEnum``
#    * - :class:`~pulserver.design.Flag`
#      - on/off setting
#      - boolean
#    * - a ``StrEnum`` member, such as ``ImagingMode.THREE_D``
#      - fixed choice
#      - none; other values are rejected
#    * - an ``int``, at a ``ConfigKey``
#      - not shown
#      - none; interpreter reads the configuration value once
#
# Timing values are represented in integer microseconds on the scanner wire
# (see :doc:`/api/protocol`).
#
# An entry without an argument name does not bind a sequence function
# argument. For example, with ``UIParam.NEX: Int(range_min=1, range_max=16)``,
# pulserver repeats the main sequence according to that number of averages.
#
# The scanner maps text options, such as preparation, trigger and excitation
# type, to its console controls. Bind these parameters using ``Choice``
# with the appropriate enumeration. For example,
# ``UIParam.EXCITATION: Choice("excitation", Excitation)`` uses
# :class:`~pulserver.protocol.Excitation`; the function receives the
# selected string-valued enumeration member.
#
# The imaging mode is fixed in the plugin rather than exposed as an editable
# parameter; for example, ``UIParam.IMAGING_MODE: ImagingMode.TWO_D``.
#
# A timing preset is represented on the wire by a negative code instead of
# a numeric time. ``{TEPreset.MINIMUM: None}`` maps the corresponding
# preset to ``None``, requesting the shortest echo time.
#
# A timing preset can be the default: ``default=TEPreset.MINIMUM`` requests
# the shortest achievable TE when the initial protocol is evaluated.
#
# The reconstruction client, rather than the sequence plugin, selects the
# reconstruction plugin (:ref:`offline-reconstruction`).
#

# %%
# .. _sequence-functions:
#
# Sequence functions
# ------------------
#
#
# A sequence function receives the scanner limits as a
# :class:`pypulseqpp.Opts` instance and the bound keyword arguments from
# the protocol. It returns a :class:`pypulseqpp.Sequence` or a list of
# sequences ordered with the prescans first and the main sequence last.
#
# The plugin invokes the function in
# :meth:`~pulserver.design.SequencePlugin.generate`. The ``evaluate()`` hook
# can use the same function to design a representative repetition
# (:ref:`evaluating-a-protocol`).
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
# User entries (``UserKey.USER0`` to ``UserKey.USER45``) define custom
# console parameters in addition to the predefined UI parameters. Each entry
# is a ``Float`` or an ``Int``, with a ``description`` displayed
# beside its value.
#
# .. code-block:: python
#
#    UserKey.USER0: Int(
#        "n_dummy", range_min=-1, range_max=4096, automatic=-1,
#        description="Dummy scans, -1 until steady state",
#    ),
#
# An *option* is a user entry with ``reload=True`` that can modify the
# available protocol parameters, rather than just their values.
#
# Each design call configures the plugin with the option values in the
# request. The ``protocol_entries()`` method returns the protocol entries
# for the selected configuration. The design hooks access option values
# through ``self.options``.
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
# The semantic meaning of dynamic entries must remain consistent whenever
# they are available. Option values are available through ``self.options``
# rather than ``protocol.arguments``.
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
# - A sequence function generates a Pulseq sequence independently of the scanner UI.
# - ``protocol`` defines the editable parameters, their units and ranges.
# - ``generate()`` returns the sequence or a chain with prescans preceding the main sequence.
# - The default evaluation does not estimate scan time or detect infeasible
#   timing before sequence generation.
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
