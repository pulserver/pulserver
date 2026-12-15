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
  TRs, one phase-encoding line per TR.
- Expose its arguments with ``protocol``.
- Add a noise prescan with ``generate()``.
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
# Pulseq sequence. On a scanner pulserver builds the limits; here you do.
import pypulseqpp as pp

system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")

# %%
# Events: defined once, before the scan loop
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# A scanner plays a few waveforms many times, changing only amplitude, phase
# and rotation. Build every event once, before the loop, the phase encode
# sized for line 0; each line only scales it, and the rewinder reverses it. An
# event built inside the loop costs the scanner one waveform per line.
#
# Dummy TRs, without ADC, reach the steady state. ``n_dummy=None`` plays as
# many as :func:`~pypulseqpp.sequences.steady_state_dummies` needs to get
# within 1 %. RF spoiling is quadratic, 117°, over every TR, on pulse and
# receiver. The ``LIN`` label places each readout.
#
# The readout is 2x oversampled; its dwell time is 1 / bandwidth on the ADC
# raster. ``te=None`` and ``tr=None`` mean *minimum*. An unreachable TE or TR
# raises a ``ValueError`` whose message the operator reads. The definitions
# tell the reconstruction the field of view, matrix, TE and TR.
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
# The start of an 8-line scan with 2 dummies, at minimum TE and TR:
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
# A *preset* adds a menu choice. ``TEPreset.MINIMUM`` shows *Minimum* and
# passes ``None``.
from pulserver.design import DropdownFloat, SequencePlugin, TypeInFloat, TypeInInt
from pulserver.protocol import TEPreset, TRPreset, UIParam, format_listing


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
# Here the prescan is a noise scan: ``NOISE``-labelled readouts with the RF
# off, at the readout's dwell time. The reconstruction uses them to whiten the
# channels (lesson 8).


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
    protocol = Gre2D.protocol

    def generate(self, system, protocol):
        args = protocol.arguments  # the arguments of gre2d, in SI units
        return [
            noise_scan(system, args["readout_bandwidth_hz"]),
            gre2d(system, **args),
        ]


plugin = Gre2D()

# %%
# ``plugin.design`` runs on *Scan*: it evaluates the request (wire units),
# calls ``generate()`` and writes the chain. The operator asks for 64 lines:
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
# Two files, noise first. Most of the main sequence is dummies: at a TR under
# 8 ms, steady state takes hundreds of TRs, and only 64 acquire.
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
# Expose the slice thickness, 3 to 20 mm (``UIParam.SLICE_THICKNESS``; your
# function takes metres). Below 3 mm the 1 ms pulse needs more gradient than
# this scanner has.

# %%
# .. raw:: html
#
#    <details><summary>Solution</summary>
#
# .. code-block:: python
#
#    class GreThickness(Gre2D):
#        protocol = dict(Gre2D.protocol)
#        protocol[UIParam.SLICE_THICKNESS] = TypeInFloat(
#            "slice_thickness", unit="mm", scale=1e-3, range_min=3, range_max=20
#        )
#
# .. raw:: html
#
#    </details>
#
# Plugin file
# -----------
#
# A plugin is a ``.py`` file in a plugin folder; its name is the name the
# operator picks:
#
# .. code-block:: python
#
#    # sequences/my_gre.py
#    import pypulseqpp as pp
#
#    from pulserver.design import DropdownFloat, SequencePlugin, TypeInFloat, TypeInInt
#    from pulserver.protocol import TEPreset, TRPreset, UIParam
#
#    def receive_dwell(system, bandwidth_hz): ...
#
#    def gre2d(system, *, flip_deg=12.0, te=None, tr=None, n_lines=128, ...): ...
#    def noise_scan(system, ...): ...
#
#    class Gre2D(SequencePlugin):
#        protocol = {...}
#
#        def generate(self, system, protocol): ...
#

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
# The four string-list parameters take
# :class:`~pulserver.protocol.SequenceType`,
# :class:`~pulserver.protocol.ImagingMode`,
# :class:`~pulserver.protocol.PreparationType` and
# :class:`~pulserver.protocol.TriggerType` as ``choices``:
# ``Dropdown("mode", ImagingMode)``. The argument receives the member, a ``str``.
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
