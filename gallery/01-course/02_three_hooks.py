"""
========================
2. Sequence plugin hooks
========================

You write the ``gre2d`` plugin of lesson 1 yourself, around your own 2D
gradient echo. A sequence plugin is a sequence function plus three hooks:

1. ``protocol``: the arguments the operator edits, with units and ranges.
2. ``generate()``: what the scanner plays on *Scan*.
3. ``evaluate()``: what the operator sees while editing: TE, TR, scan time,
   and refusals.

This lesson writes the first two; lesson 3 writes ``evaluate()``.

**Learning objectives**

- Write a sequence function as a scanner plays it: events built once, dummy
  TRs, one phase-encoding line per TR, labels and definitions.
- Check it against the shipped ``gre2d``: the same ``.seq`` file.
- Expose its arguments with ``protocol``, and load a plugin file.
- Chain the shipped noise prescan in ``generate()``.
- See what the default ``evaluate()`` gives the operator.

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
# A sequence is a Python function of the scanner limits, a
# :class:`pypulseqpp.Opts`, and keyword arguments in SI units. It returns a
# Pulseq sequence. On a scanner, pulserver builds the limits from what the
# scanner sends; here they are written out: a GE scanner's rasters (RF 2 µs,
# gradient 4 µs, ADC 2 µs, block 4 µs) and its gradient limits.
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
# The function written here is one slice of the ``gre2d`` pulserver ships
# (pypulseqpp's :func:`~pypulseqpp.sequences.gre2D_sequence`): the same events,
# constants and block order, without slice packets, saturation bands,
# undersampling or partial Fourier, which lesson 3 adds.
#
# Events, built once
# ^^^^^^^^^^^^^^^^^^
#
# A scanner prepares a few waveforms and plays them many times, changing only
# amplitudes and the RF and ADC phase and frequency. Every event is therefore
# built once, before the loop. Two pypulseqpp modules build them
# (:doc:`pypulseqpp:generated/gallery/01-course/09_sequence_modules`):
#
# - :class:`~pypulseqpp.sequences.SpatialSelectiveExcitation`: an SLR pulse,
#   3 ms, time-bandwidth product 4, with its slice-select gradient ``gz`` and
#   rephaser ``gz_reph``;
# - :class:`~pypulseqpp.sequences.LineReadout2D`: the read prephaser
#   ``gx_pre``, the largest phase encode ``gy_pre``, the readout ``gx`` and
#   its ``adc``, the spoiler ``gx_spoil`` (4 cycles per voxel along x) and the
#   phase rewinder ``gy_rew``. It places the echo at ``te``, through a delay
#   ``wait_te`` when ``te`` is longer than the shortest; ``te=None`` is the
#   shortest. A ``te`` the events cannot reach raises a ``ValueError``, whose
#   message the operator reads.
#
# The design is held under 80 mT/m and 200 T/m/s whatever the scanner offers
# (:func:`~pypulseqpp.cap_system`).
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
# One TR plays six blocks: excitation; TE delay with the slice rephaser;
# read prephaser with the phase encode; readout; spoiler with the phase
# rewinder; the delay to the next TR. Line ``k`` scales the phase encode by
# ``(k - n_y // 2) / (n_y / 2)``, from -1 to almost +1; the rewinder plays the
# same scale.
#
# RF spoiling sets the pulse and receiver phase of every TR from a quadratic
# schedule, 117° increment (:func:`~pypulseqpp.make_rf_spoiling_schedule`).
# The pulse's phase also carries the phase its frequency offset adds up to its
# centre, zero for a slice at the isocentre.
#
# Dummy TRs, without ADC, reach the steady state before the first line;
# ``n_dummy=None`` plays as many as
# :func:`~pypulseqpp.sequences.steady_state_dummies` needs to come within 1 %.
#
# Labels tell the reconstruction what each readout encodes: ``SLC`` the slice,
# ``LIN`` the line, ``ONCE`` 1 on the dummies, which pulserver plays only once
# when the scan repeats. :class:`~pypulseqpp.sequences.Labels` writes only the
# labels that change.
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
# The start of an 8-line scan with 2 dummies, at the shortest TE and TR:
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
# The shipped sequence at one slice, with no bands and every line, writes the
# same file:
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
# Your function is plain Pulseq: it runs, plots and writes a ``.seq`` file
# without pulserver.
#
# Hook 1: ``protocol``
# --------------------
#
# A plugin class states the console entries in its ``protocol``, which maps
#
# - a **key**, a scanner UI parameter from the fixed set
#   :class:`~pulserver.protocol.UIParam`, such as ``UIParam.FLIP``, to
# - a **value**, named by the console widget it is, stating the argument it
#   sets, its default, unit and range: :class:`~pulserver.design.TypeInFloat`,
#   :class:`~pulserver.design.DropdownFloat`,
#   :class:`~pulserver.design.TypeInInt` and a few more.
#
# ``unit`` and ``scale`` convert the console value to your argument:
# ``unit="mm", scale=1e-3`` for mm on the scanner, m in your function;
# ``unit="ms", scale=1e-3`` for a time in ms on the scanner, s in your function.
#
# A *preset* adds a menu choice: ``TEPreset.MINIMUM`` shows *Minimum* and
# passes ``None``. ``options`` lists the values a dropdown offers besides the
# presets. Arguments without a scanner parameter take a user entry,
# :class:`~pulserver.protocol.UserKey`, labelled by ``description``;
# ``automatic`` is the value that means "let the sequence choose", here -1
# for "dummies until steady state". ``UIParam.IMAGING_MODE`` states a 2D scan.
#
# These are the entries of the shipped ``gre2d`` that bind arguments of the
# function above.
from pulserver.design import DropdownFloat, SequencePlugin, TypeInFloat, TypeInInt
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
        UIParam.FLIP: TypeInFloat(
            "flip_angle_deg", default=12.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: DropdownFloat(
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
        UIParam.TR: DropdownFloat(
            "tr",
            default=250.0,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=5000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.BANDWIDTH: TypeInFloat(
            "readout_bandwidth_hz",
            default=250000.0,
            unit="Hz",
            range_min=1e3,
            range_max=1e6,
        ),
        UIParam.FOV: TypeInFloat(
            "fov_x",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.PHASE_FOV: TypeInFloat(
            "fov_y",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.NX: TypeInInt(
            "n_x", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NY: TypeInInt(
            "n_y", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.SLICE_THICKNESS: TypeInFloat(
            "slice_thickness",
            default=5.0,
            unit="mm",
            scale=1e-3,
            range_min=1.0,
            range_max=20.0,
        ),
        UserKey.USER0: TypeInInt(
            "n_dummy",
            default=-1,
            range_min=-1,
            range_max=4096,
            automatic=-1,
            description="Dummy scans, -1 until steady state",
        ),
        UserKey.USER6: TypeInFloat(
            "readout_oversampling",
            default=2.0,
            range_min=1.0,
            range_max=4.0,
            range_incr=0.1,
            description="Readout oversampling",
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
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
# The scanner receives one line per parameter: type, value, range, step and
# unit; values are the entries' defaults; times travel in integer µs. ``nex``
# binds no argument: pulserver plays the main sequence that many times. Arguments left out of ``protocol`` keep their defaults.
#
# Hook 2: ``generate()``
# ----------------------
#
# On *Scan*, pulserver calls ``generate()`` and writes what it returns. The
# plugin above calls your function with ``protocol.arguments`` (SI units,
# presets resolved), so it already scans.
#
# A prescan goes in ``generate()`` too. A list of sequences is a *chain*, played back to
# back as one scan, prescans first, and reconstructed as one stream.
#
# The shipped ``gre2d`` plays a noise prescan first: readouts with the RF and
# gradients off, at the dwell time and sample count of the imaging readout
# (:func:`~pypulseqpp.sequences.noise_scan`). The reconstruction whitens the
# receive channels with them (lesson 8).
# :func:`~pulserver.tools.imaging_readout` reads the sample count and dwell
# time of the main sequence's readout. This is the shipped ``generate()``:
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
# ``plugin.design`` runs on *Scan*: it evaluates the request (wire units),
# calls ``generate()`` and writes the chain. The operator asks for 64 lines:
folder = Path(tempfile.mkdtemp())
validation, files = plugin.design(system, {UIParam.NY: 64}, folder)
for name in files:
    written = pp.Sequence()
    written.read(folder / name)
    duration = written.duration()[0]
    print(f"{Path(name).name}: {duration:.3f} s")

# %%
# Two files, the noise prescan first, then the gradient echo: its dummies
# and 64 lines at a TR of 250 ms.
#
# Hook 3: default ``evaluate()``
# ------------------------------
#
# Every edit calls ``plugin.validate``, which calls ``evaluate()``. The
# default accepts any protocol within range, with no scan time. The operator
# types a TE of 2 ms (2000 µs):
validation = plugin.validate(system, {UIParam.TE: 2000})
print(f"valid: {validation.valid}, scan time: {validation.duration}")

# %%
# Accepted. The problem shows only on *Scan*:
try:
    plugin.design(system, {UIParam.TE: 2000}, Path(tempfile.mkdtemp()))
except ValueError as error:
    print(error)

# %%
# The operator learns it only after setting up the exam. A product sequence
# answers while the value is typed: that is ``evaluate()``, lesson 3.
#
# Exercise
# --------
#
# Offer TR values of 100 and 250 ms in the TR menu besides *Minimum*, and
# make *Minimum* the initial TR.

# %%
# .. raw:: html
#
#    <details><summary>Solution</summary>
#
# .. code-block:: python
#
#    class GreMinimumTR(Gre2D):
#        protocol = dict(Gre2D.protocol)
#        protocol[UIParam.TR] = DropdownFloat(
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
# A plugin is a ``.py`` file in a plugin folder that defines one
# ``SequencePlugin`` subclass; the file's name is the name the operator picks.
# :func:`~pulserver.design.load_sequence_plugin` loads it as the design calls
# do:
plugin_file = Path(tempfile.mkdtemp()) / "my_gre.py"
plugin_file.write_text(
    """
from pypulseqpp import sequences

from pulserver.design import SequencePlugin, TypeInInt
from pulserver.protocol import UIParam


class MyGre(SequencePlugin):
    protocol = {
        UIParam.NY: TypeInInt("n_y", default=64, range_min=32, range_max=512),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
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
# ``protocol`` maps scanner parameters (``ProtocolKey`` members;
# :class:`~pulserver.protocol.UIParam` for the UI controls) to entries, each
# naming the keyword argument it sets. A plain string is accepted; an unknown
# name is refused when the class is defined.
#
# .. code-block:: pycon
#
#    >>> from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d
#    >>> from pulserver.design import DropdownFloat, SequencePlugin, TypeInFloat, TypeInInt
#    >>> from pulserver.protocol import TEPreset, TRPreset, UIParam
#    >>> class Gre2D(SequencePlugin):
#    ...     protocol = {
#    ...         UIParam.TE: DropdownFloat("te", default=8.0, unit="ms", scale=1e-3, range_min=1.0,
#    ...                                   range_max=80.0, range_incr=0.01,
#    ...                                   presets={TEPreset.MINIMUM: None}),
#    ...         UIParam.TR: DropdownFloat("tr", default=250.0, unit="ms", scale=1e-3, range_min=1.0,
#    ...                                   range_max=5000.0, presets={TRPreset.MINIMUM: None}),
#    ...         UIParam.FOV: TypeInFloat("fov_x", default=220.0, unit="mm", scale=1e-3,
#    ...                                  range_min=50.0, range_max=500.0),
#    ...         UIParam.NX: TypeInInt("n_x", default=128, range_min=32, range_max=512, range_incr=2),
#    ...         UIParam.NEX: TypeInInt(range_min=1, range_max=16),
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
#    * - :class:`~pulserver.design.TypeInFloat`
#      - typed number, the argument divided by ``scale``, in ``unit``
#      - as the sequence function takes it
#    * - :class:`~pulserver.design.DropdownFloat`
#      - menu of up to five numbers, and presets at a time key
#      - as the sequence function takes it
#    * - :class:`~pulserver.design.TypeInInt`
#      - typed integer
#      - integer
#    * - :class:`~pulserver.design.DropdownInt`
#      - menu of up to five integers
#      - integer
#    * - :class:`~pulserver.design.Dropdown`
#      - menu of the members of a ``StrEnum``
#      - the chosen member
#    * - :class:`~pulserver.design.Checkbox`
#      - checkbox
#      - boolean
#    * - a ``StrEnum`` member, such as ``ImagingMode.THREE_D``
#      - fixed choice
#      - none; any other value is refused
#    * - an ``int``, at a ``ConfigKey``
#      - not shown
#      - none; a value the interpreter reads once
#
# The time keys (``TE``, ``TE2``, ``TR``, ``Trecovery``, ``prep_time``) travel
# as integer µs whatever the entry's unit. An entry without an argument binds
# nothing: ``UIParam.NEX: TypeInInt(range_min=1, range_max=16)`` is the
# number of averages pulserver plays.
#
# Console menus whose options are text (sequence type, preparation, trigger,
# excitation) bind with ``Dropdown`` and the enum that lists their options:
# ``UIParam.EXCITATION: Dropdown("excitation", Excitation)``, with
# :class:`~pulserver.protocol.Excitation`. The sequence function receives
# the chosen option as a string, such as ``"slab"``. A plugin pins the
# imaging mode instead of offering it: ``UIParam.IMAGING_MODE:
# ImagingMode.TWO_D`` above.
#
# A preset is a negative value sent in place of a time.
# ``{TEPreset.MINIMUM: None}`` passes ``None``: the shortest echo time. Every
# entry that sets an argument states its ``default``, the initial value in UI
# units; ``default=TEPreset.MINIMUM`` gives an initial protocol that weaker
# gradients can play.
#
# The plugin names no reconstruction; the reconstruction client does
# (:ref:`offline-reconstruction`).
#

# %%
# .. _sequence-functions:
#
# Sequence functions
# ------------------
#
#
# A sequence function takes the scanner limits, a :class:`pypulseqpp.Opts`,
# and one keyword argument per ``protocol`` entry, and returns a
# :class:`pypulseqpp.Sequence`, or a list of them: prescans first, main sequence
# last, chained by ``NextSequence``. The plugin calls it in
# :meth:`~pulserver.design.SequencePlugin.generate`, and in an evaluation that
# designs one repetition (:ref:`evaluating-a-protocol`).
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
#    ...         UIParam.FLIP: TypeInFloat("flip", default=90.0, unit="deg", range_min=1.0, range_max=180.0),
#    ...         UIParam.TR: TypeInFloat("tr", default=100.0, unit="ms", scale=1e-3, range_min=20.0, range_max=5000.0),
#    ...         UIParam.NEX: TypeInInt("averages", default=8, range_min=1, range_max=64),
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
# RF phases and frequencies keep Pulseq's units and sign convention
# (:ref:`transmit-phase-convention`).

# %%
# Options and user entries
# ------------------------
#
# The console's *user entries*, ``UserKey.USER0`` to ``UserKey.USER45``, take
# the plugin's own controls. A user entry is a ``TypeInFloat`` or ``TypeInInt``
# with a ``description``, the name the console shows beside it:
#
# .. code-block:: python
#
#    UserKey.USER0: TypeInInt(
#        "n_dummy", range_min=-1, range_max=4096, automatic=-1,
#        description="Dummy scans, -1 until steady state",
#    ),
#
# A choice that sets what a sequence is, rather than a value tuned from scan to
# scan, is an *option*: a user entry with ``reload=True``. The design call loads
# the plugin at the option its request holds, so an option can change which
# entries the plugin lists; a plain entry only sets an argument. The hooks read
# it from ``self.options``, and ``protocol_entries()`` returns the entries the
# plugin lists with it:
#
# .. code-block:: python
#
#    class Gre3D(SequencePlugin):
#        protocol = {
#            ...,
#            UserKey.USER37: TypeInInt(
#                "wave", range_min=0, range_max=1, default=0, reload=True,
#                description="Wave-CAIPI: 0 off, 1 on",
#            ),
#        }
#
#        def protocol_entries(self, options):
#            entries = dict(self.protocol)
#            if options["wave"]:
#                entries[UserKey.USER10] = TypeInFloat(
#                    "wave_amplitude", unit="mT/m", scale=1e-3, default=6.0,
#                    description="Wave amplitude",
#                )
#            return entries
#
# A sequence may also state a choice without binding an argument, such as
# ``imaging_mode`` of a 3D sequence: ``UIParam.IMAGING_MODE: ImagingMode.THREE_D``
# lists it among all the members of its enum, and the scanner reads it once at
# its start. :class:`~pulserver.protocol.Excitation` is the enum of the
# ``excitation`` choice:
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
# - Your sequence is a plain Pulseq function; pulserver never changes it.
# - ``protocol`` sets what the operator edits, with units and ranges.
# - ``generate()`` sets what plays; a list is a chain, prescans first.
# - Without ``evaluate()``, no scan time, and impossible protocols pass until
#   *Scan*.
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
#    (32-512, even), the FOV (100-400 mm), the receive bandwidth
#    (10-500 kHz) and the averages. In
#    generate(), play a noise scan of 32 NOISE-labelled readouts, sampled as
#    the readout is, before the main sequence.
