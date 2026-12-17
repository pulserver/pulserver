"""
=======================
3. Efficient evaluate()
=======================

The evaluation hook resolves the protocol and estimates scan time whenever
the operator edits a parameter. It can reject a request before the full
sequence is generated. This lesson builds an efficient evaluation of the
2D gradient-echo sequence, then compares it with the shipped plugin.

**Learning objectives**

- Extend the protocol of lesson 2 to the shipped one: slices, undersampling,
  partial Fourier and saturation bands.
- Write an ``evaluate()`` that designs one worst-case slice, not the scan.
- Count the scan time from slice packets, lines, dummies and the noise
  prescan.
- Report the achieved TE, TR, bandwidth and slice thickness.
- Give the scanner the RF and gradient layouts for SAR, peak B1, gradient
  heating and nerve stimulation.
- Check that ``evaluate()`` agrees with ``generate()`` and with the shipped
  plugin, and time it.

Previous: :doc:`02_three_hooks`. Next: :doc:`04_scanner_representation`.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

# validate logs a refused request with its traceback; the page prints the reply.
logging.disable(logging.WARNING)
# sphinx_gallery_end_ignore

# %%
# The shipped sequence and protocol
# ---------------------------------
#
# Lesson 2 showed that its function writes the same file as pypulseqpp's
# ``gre2d`` at one slice. From here the plugin calls the shipped function,
# which adds slices, saturation bands, undersampling and partial Fourier.
import numpy as np
import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d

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
# The protocol is lesson 2's, plus the slice count and spacing, the
# undersampling factor ``ry`` with its calibration lines, partial Fourier
# along both axes, and up to six saturation bands the console places.
# :func:`~pulserver.tools.saturation_band_entries` states the bands' entries
# and :func:`~pulserver.tools.saturation_band_arguments` turns them into the
# ``sat1_*`` to ``sat6_*`` arguments of ``gre2d``.
from pulserver.design import (
    Evaluation,
    Float,
    GradLayout,
    Int,
    RfLayout,
    SequencePlugin,
)
from pulserver.protocol import ImagingMode, TEPreset, TRPreset, UIParam, UserKey
from pulserver.tools import (
    dummy_count,
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
    saturation_band_arguments,
    saturation_band_entries,
)

#: Explicit saturation bands the console may place, each played while it is
#: placed; 0 offers none.
BANDS = 6


# %%
# ``evaluate()`` in five steps
# ----------------------------
#
# ``evaluate()`` runs on every edit and must answer in a few tens of
# milliseconds, whatever the protocol. It designs one slice and counts the
# rest, in five steps.
#
# 1. **The worst case.** Every TR plays the same RF; the gradients differ only
#    in the phase encode, largest at the edge of k-space. One slice designed
#    at its shortest TR, without dummies, calibration lines or partial
#    Fourier, and undersampled by ``ry = n_y // 2``, plays two lines: the
#    centre line and the edge line. This design, ``shot``, holds the largest
#    gradients and the echo, and states the time one slice takes. ``gre2d``
#    itself designs it, so the preview and the scan cannot drift apart.
# 2. **Slice packets.** The slices one TR cannot hold are dealt round-robin
#    into packets (:func:`~pypulseqpp.make_slice_packets`), played one after
#    another, as ``gre2d`` deals them. A typed TR shorter than one slice is
#    refused with a message the operator reads. *Minimum* puts every slice in
#    one packet.
# 3. **Scan time.** Each packet plays its dummies and all its lines, one TR
#    each. :func:`~pypulseqpp.make_cartesian_axis_sampling` gives the lines,
#    :func:`~pulserver.tools.dummy_count` the dummies the protocol asks for,
#    and the noise prescan, designed at the readout of ``shot``
#    (:func:`~pulserver.tools.imaging_readout`), adds its own duration.
# 4. **Reported values.** TE and slice thickness from the definitions of
#    ``shot``, the TR counted in step 2, and the achieved receive bandwidth
#    (:func:`~pulserver.tools.readout_bandwidth`).
# 5. **Layouts.** The scanner costs SAR, peak B1 and gradient heating from the
#    RF and gradient layouts before the scan exists
#    (:meth:`RfLayout.from_sequence <pulserver.design.RfLayout.from_sequence>`,
#    :meth:`GradLayout.from_sequence <pulserver.design.GradLayout.from_sequence>`):
#    the pulses and gradients of ``shot``, ``copies`` slices per TR. The
#    bands' pulses count only while placed (``banded``). ``sequence=shot`` is
#    the repetition pulserver checks nerve stimulation and slew rate on.
#
# ``evaluate()`` returns an :class:`~pulserver.design.Evaluation`: the
# achieved protocol (*Minimum* comes back as a number), the scan time in
# seconds, and the layouts. This is the shipped plugin:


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
        UIParam.NSLICES: Int("n_slices", default=1, range_min=1, range_max=64),
        UIParam.SLICE_SPACING: Float(
            "slice_spacing",
            default=0.0,
            unit="mm",
            scale=1e-3,
            range_min=0.0,
            range_max=100.0,
            range_incr=0.1,
        ),
        UIParam.SLICE_THICKNESS: Float(
            "slice_thickness",
            default=5.0,
            unit="mm",
            scale=1e-3,
            range_min=1.0,
            range_max=20.0,
        ),
        UIParam.RY: Int("ry", default=1, range_min=1, range_max=4),
        UserKey.USER0: Int(
            "n_dummy",
            default=-1,
            range_min=-1,
            range_max=4096,
            automatic=-1,
            description="Dummy scans, -1 until steady state",
        ),
        UserKey.USER1: Float(
            "partial_fourier_x",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial echo",
        ),
        UserKey.USER2: Float(
            "partial_fourier_y",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial Fourier y",
        ),
        UserKey.USER4: Int(
            "n_acs_y", default=24, range_min=0, range_max=128, description="ACS lines y"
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

    if BANDS:
        protocol.update(saturation_band_entries(BANDS))

    def evaluate(self, system, protocol):
        args = protocol.arguments
        if BANDS:
            args = saturation_band_arguments(args, BANDS)

        # Worst case: one slice at its shortest TR, playing the centre line and
        # the edge line of k-space (the largest phase encode), without dummy
        # scans, calibration lines or partial Fourier.
        one = dict(args)
        one["n_slices"] = 1
        one["n_dummy"] = 0
        one["tr"] = None
        one["ry"] = max(1, args["n_y"] // 2)
        one["n_acs_y"] = 0
        one["partial_fourier_y"] = 1.0
        shot = gre2d(system, **one)
        slice_time = shot.definitions["TR"][0]

        # The slices one TR cannot hold are dealt into packets; every packet
        # plays all its lines, each over one TR.
        tr = args["tr"]
        if tr is None:
            per_packet = args["n_slices"]
        elif pp.round_to_raster(tr - slice_time, system.block_duration_raster) < 0:
            raise ValueError(
                f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
                f"{slice_time * 1e3:.3f} ms one slice takes"
            )
        else:
            per_packet = max(1, int(tr / slice_time + 1e-9))
        packets = pp.make_slice_packets(args["n_slices"], per_packet)
        per_tr = max(len(packet) for packet in packets)
        if tr is None:
            tr = per_tr * slice_time
        tr = pp.round_to_raster(tr, system.block_duration_raster)

        calibrating, imaging = pp.make_cartesian_axis_sampling(
            args["n_y"],
            args["ry"],
            args["n_acs_y"],
            partial_fourier=args["partial_fourier_y"],
        )
        lines = len(calibrating) + len(imaging)
        scan_time = len(packets) * (dummy_count(args, tr) + lines) * tr

        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(shot)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        values = {
            UIParam.TE: shot.definitions["TE"][0],
            UIParam.TR: tr,
            UIParam.BANDWIDTH: readout_bandwidth(shot),
            UIParam.SLICE_THICKNESS: shot.definitions["SliceThickness"][0],
        }
        return Evaluation(
            protocol.replace(values),
            scan_time,
            rf_layout=RfLayout.from_sequence(
                shot, copies=per_tr, period=tr, banded=bool(BANDS)
            ),
            grad_layout=GradLayout.from_sequence(shot, tr, copies=per_tr),
            sequence=shot,
            pixel_bandwidth=pixel_bandwidth(shot),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        if BANDS:
            args = saturation_band_arguments(args, BANDS)
        main = gre2d(system, **args)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, main]


plugin = Gre2D()

# %%
# Same answers as the shipped plugin
# ----------------------------------
#
# The virtual console of lesson 1 serves the shipped ``gre2d``. Its replies
# to a few edits with typed TE and TR match this plugin's. (The console designs
# within the limits it derives for the prescription, so a *Minimum* it
# resolves can differ from one designed at the full limits of ``system``.)
from pulserver import virtual
from pulserver.protocol import format_values, parse_listing, parse_validation

limits = """[Limits]
B0: 3.0
max_grad: 50
grad_unit: mT/m
max_slew: 200
slew_unit: T/m/s
rf_raster_time: 2e-6
grad_raster_time: 4e-6
adc_raster_time: 2e-6
block_duration_raster: 4e-6
[Limits End]
"""
import tempfile
from pathlib import Path

console = virtual.Console(
    plugins=[], limits=limits, store=Path(tempfile.mkdtemp()), recon_plugins=[]
)
listing = console.design("list", "gre2d")["reply"]
entries = parse_listing(listing[listing.index("[Protocol]") :])
for edit in (
    {UIParam.NY: 64},
    {UIParam.NSLICES: 12, UIParam.TR: 100_000, UIParam.SLICE_SPACING: 1.0},
    {UIParam.NSLICES: 20, UIParam.TR: 50_000, UIParam.RY: 2},
):
    values = {key: entry.value for key, entry in entries.items()} | edit
    reply = console.design("validate", "gre2d", format_values(values, entries))
    shipped = parse_validation(reply["reply"], entries)
    ours = plugin.validate(system, edit)
    same = (
        ours.values == {k: shipped.values[k] for k in ours.values}
        and abs(ours.duration - shipped.duration) < 1e-6
    )
    described = ", ".join(f"{key.value} {value}" for key, value in edit.items())
    print(f"{described}: scan time {ours.duration:.2f} s, same as shipped: {same}")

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
# 2 ms is refused as it is typed, with the message of ``gre2d``. *Minimum*
# returns the shortest TE; the TR stays the typed 250 ms.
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
# Prescribe 12 slices at *Minimum* TR, then at a typed TR of 100 ms. How
# many slices does each TR hold, how many packets play, and why does the scan
# time change by the ratio it does?

# %%
# .. raw:: html
#
#    <details><summary>Solution</summary>
#
# .. code-block:: python
#
#    for tr in (TRPreset.MINIMUM.value, 100_000):
#        validation = plugin.validate(system, {UIParam.NSLICES: 12, UIParam.TR: tr})
#        print(validation.values[UIParam.TR] / 1e3, "ms", validation.duration, "s")
#
# *Minimum* puts the 12 slices in one packet, and the TR is 12 slice times.
# At 100 ms a TR holds as many slices as fit, ``int(tr / slice_time)``; the
# slices are dealt into ``ceil(12 / per_packet)`` packets, each playing its
# dummies and every line, so the scan time grows with the packet count.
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
# The scanner invokes these operations automatically. In a plugin test,
# :meth:`~pulserver.design.SequencePlugin.listing` and
# :meth:`~pulserver.design.SequencePlugin.validate` let you inspect the
# available parameters and the evaluated protocol without a scanner.
# The formatted listing below shows the wire representation:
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
# ``nex`` is the number of averages. With ``UIParam.NEX: Int(range_min=1,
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
# The normal scan workflow writes and prepares the sequence automatically.
# See :doc:`/explanations/architecture` for the design and conversion stages.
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
#            b0_map = load_exam(exam).get("b0_map")
#            if b0_map is None:
#                return Evaluation(protocol, 0.0, "no B0 map")
#            return Evaluation(protocol, 0.0, f"B0 map {tuple(b0_map.data.shape)}")
#
#
# Exam images use the grid of the series that measured them. Use
# :meth:`~pulserver.recon.ExamImage.resample` when the required grid differs.
# Lesson :doc:`08_receive` covers the reconstruction side of this interface.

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
# - ``evaluate()`` designs one worst-case slice and counts the rest.
# - The worst case plays the same RF and the largest gradients: the centre
#   and edge lines, at the shortest TR.
# - Slice packets, lines, dummies and the noise prescan give the scan time.
# - Return the achieved values, scan time and layouts; the scanner previews
#   SAR, peak B1, heating and nerve stimulation from them.
# - Design the worst case with the scan's own function, and test that
#   ``evaluate()`` and ``generate()`` agree.
#
# Task statement
# --------------
#
# .. code-block:: text
#
#    Add evaluate() to the gre2d plugin of lesson 2, calling pypulseqpp's
#    gre2d. With args = protocol.arguments, design one slice at TR None with
#    no dummies, no calibration lines, no partial Fourier and ry = n_y // 2.
#    Deal the slices into packets with pp.make_slice_packets, refuse a TR
#    shorter than one slice, and count the scan time as
#    packets x (dummies + lines) x TR plus the noise prescan. Return TE, TR,
#    bandwidth and slice thickness, RfLayout.from_sequence and
#    GradLayout.from_sequence of that slice with copies = slices per TR, and
#    the slice as the sequence. Test that evaluate and generate give the same
#    TR and scan time for three protocols, and time validate against design
#    from 32 to 512 lines.

# %%
# API reference
# -------------
#
# - :class:`~pulserver.design.Evaluation`, :class:`~pulserver.design.RfLayout` and :class:`~pulserver.design.GradLayout`.
# - :func:`~pulserver.design.load_exam` and :doc:`/api/design` for the remaining evaluation interfaces.
# - :doc:`/explanations/protocol` for the protocol resolution model.
