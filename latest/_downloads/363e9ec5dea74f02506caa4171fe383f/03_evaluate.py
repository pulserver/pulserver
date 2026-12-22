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
# Lesson 2 compared its single-slice sequence with the shipped pypulseqpp
# ``gre2d`` function. The following plugin uses the shipped function to
# support multiple slices, saturation bands, undersampling and partial Fourier.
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
# In addition to the protocol entries from lesson 2, the plugin exposes
# slice count and spacing, the undersampling factor ``ry`` and calibration
# lines, partial Fourier along both axes, and up to six saturation bands.
# :func:`~pulserver.tools.saturation_band_entries` defines the console
# entries for these bands, and :func:`~pulserver.tools.saturation_band_arguments`
# converts them to the ``sat1_*`` through ``sat6_*`` arguments of ``gre2d``.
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
# ``evaluate()`` is called for each console edit. Its target latency is a
# few tens of milliseconds, independent of the prescribed number of lines
# and slices. The following implementation designs one representative slice
# and derives the other quantities from it.
#
# 1. **Representative design.** In this sequence, the RF pulses are identical
#    in every TR, and the maximum phase-encoding gradient amplitude occurs at
#    the edge of k-space. Design one slice at the shortest TR, omitting dummy
#    repetitions, calibration lines and partial Fourier. An undersampling
#    factor of ``ry = n_y // 2`` samples the central and outermost phase-encoding
#    lines. The resulting ``shot`` contains the maximum gradient amplitudes
#    and determines the echo time and single-slice acquisition duration.
#    Using the same ``gre2d`` function for evaluation and generation avoids
#    duplicating the timing calculations.
# 2. **Slice packets.** Distribute slices that cannot fit within a single TR
#    into sequentially acquired packets in round-robin order
#    (:func:`~pypulseqpp.make_slice_packets`), as in ``gre2d``. A numeric
#    TR shorter than the duration of one slice acquisition is rejected,
#    with a diagnostic for the operator. The *Minimum* preset places all
#    slices in one packet.
# 3. **Scan time.** Each packet includes its dummy repetitions and all
#    acquired lines, each taking one TR.
#    :func:`~pypulseqpp.make_cartesian_axis_sampling` determines the
#    line count, and :func:`~pulserver.tools.dummy_count` the dummy count.
#    Add the noise prescan duration calculated from the imaging readout
#    characteristics of ``shot`` (:func:`~pulserver.tools.imaging_readout`).
# 4. **Resolved values.** Use TE and slice thickness from the definitions of
#    ``shot``, TR from step 2, and the achieved receiver bandwidth
#    (:func:`~pulserver.tools.readout_bandwidth`).
# 5. **Layouts.** The scanner uses RF and gradient layouts to estimate SAR,
#    peak B1 and gradient heating before generation of the complete sequence
#    (:meth:`RfLayout.from_sequence <pulserver.design.RfLayout.from_sequence>`,
#    :meth:`GradLayout.from_sequence <pulserver.design.GradLayout.from_sequence>`).
#    Specify the pulses and gradients of ``shot`` and the number of slices
#    per TR (``copies``). With ``banded=True``, saturation-pulse definitions
#    are numbered after the other RF definitions, preserving their numbering
#    when bands are added or removed. Set ``sequence=shot`` for
#    pulserver's preliminary checks of nerve stimulation and slew rate.
#
# ``evaluate()`` returns an :class:`~pulserver.design.Evaluation` containing
# the resolved protocol (with timing presets replaced by numeric values),
# scan time in seconds and the layouts. The implementation follows the
# shipped plugin:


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
# Comparison with the built-in plugin
# -----------------------------------
#
# Call the host design service directly with the shipped ``gre2d`` plugin,
# as the console from Lesson 1 does. For the following numeric TE and TR
# settings, its evaluation results agree with those of this plugin. The
# service derives design limits for the prescribed geometry, so a resolved
# minimum timing may differ from one calculated using the full limits of
# ``system``. A virtual acquisition is not required for this comparison.
from pulserver.host import answer_design_call
from pulserver.protocol import format_values, parse_listing, parse_validation

limits = {
    "B0": 3.0,
    "max_grad": 50,
    "grad_unit": "mT/m",
    "max_slew": 200,
    "slew_unit": "T/m/s",
    "rf_raster_time": 2e-6,
    "grad_raster_time": 4e-6,
    "adc_raster_time": 2e-6,
    "block_duration_raster": 4e-6,
}
status, listing = answer_design_call("list", plugins=[], plugin="gre2d")
if status:
    raise RuntimeError(listing)
entries = parse_listing(listing[listing.index("[Protocol]") :])
for edit in (
    {UIParam.NY: 64},
    {UIParam.NSLICES: 12, UIParam.TR: 100_000, UIParam.SLICE_SPACING: 1.0},
    {UIParam.NSLICES: 20, UIParam.TR: 50_000, UIParam.RY: 2},
):
    values = {key: entry.value for key, entry in entries.items()} | edit
    status, reply = answer_design_call(
        "validate",
        plugins=[],
        plugin="gre2d",
        limits=limits,
        block=format_values(values, entries),
    )
    if status:
        raise RuntimeError(reply)
    shipped = parse_validation(reply, entries)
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
# The following requests repeat the edits from lesson 2 with the new
# evaluation hook. A timing preset is represented by a negative code on
# the wire (``TEPreset.MINIMUM.value``).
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
# The requested TE of 2 ms is rejected during protocol evaluation, with the
# diagnostic from ``gre2d``. The *Minimum* preset resolves to the shortest
# achievable echo time; TR remains 250 ms.
#
# RF and gradient layouts
# -----------------------
#
# The scanner uses these layouts to estimate SAR, peak B1 and gradient heating,
# as in the timing calculations of a product sequence. It can reject the
# protocol or increase its TR before scan initiation.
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
# In this one-slice example, the layout describes one RF pulse per TR and
# one gradient repetition with period TR.
#
# The name of a gradient repetition identifies the period to increase
# when the estimated heating exceeds the limit:
#
# - ``"main"``: the prescribed TR. With the *Minimum* preset, the scanner
#   repeats validation at the increased TR and updates the console.
# - Any other name: a subsequence's own period, such as a prescan period.
#   The scanner increases that period or reduces the gradients at download.
#
# System limits
# -------------
#
# ``evaluate()`` does not calculate SAR, heating or nerve stimulation itself.
# It supplies representative waveforms and timing parameters for the estimates
# computed by pulserver and the scanner, using the specified system limits.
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
#      - reduces design slew rate when the nerve stimulation check fails
#      - derates gradient amplitude and peak B1
#    * - Nerve stimulation
#      - ``sequence``: representative repetition with the maximum gradient amplitudes
#      - checks the representative design and reevaluates at a lower slew rate
#        as required; checks the full scan before download
#      - provides the nerve stimulation model
#    * - Mechanical resonance
#      - uses the forbidden bands in ``system``; EPI, spectral-spatial and
#        arbitrary-gradient modules avoid these bands;
#        ``design_clear_of_forbidden_bands`` increases minimum TR beyond a band
#      - rejects ``sequence`` if a forbidden-band limit is exceeded;
#        checks the full scan before download
#      - provides forbidden bands
#    * - Gradient heating
#      - ``grad_layout``: highest-gradient-energy repetition per subsequence
#      - checks that the ``"main"`` period equals TR
#      - increases minimum TR or rejects the protocol; increases a subsequence's
#        period or reduces its gradient amplitudes
#    * - SAR, RF amplifier
#      - ``rf_layout``: RF pulses of one TR
#      - transmits layout to scanner
#      - uses corresponding limits to increase timing or reject the protocol
#    * - TE, TR, scan time
#      - returns achieved values or raises an exception if the design is infeasible
#      - transmits values to scanner
#      - displays values
#
# Consequently, the displayed TR can exceed the initially designed TR.
# A numeric TR within a forbidden resonance band is rejected rather than
# increased. The representative design for preliminary checks must account
# for the most demanding repetition: otherwise the complete design may fail
# a check despite an accepted protocol. Lesson 5 addresses this for an echo train.
#
# ``evaluate()`` against ``generate()``
# -------------------------------------
#
# Pulserver returns the results of ``evaluate()`` to the console. To test
# their accuracy, compare the evaluated TR and scan time with the values
# recorded in the generated sequences for several protocols.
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
# The evaluated and generated timing values agree. Include this comparison in your plugin tests.
#
# Latency
# -------
#
# Compare the latency of protocol evaluation (``plugin.validate``) and
# full scan generation (``plugin.design``) as the number of acquired lines increases.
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
# In this experiment, evaluation latency remains nearly independent of
# the number of lines, whereas sequence generation latency increases with
# scan size. The same strategy applies to 3D encoding, but the measured
# latencies depend on the hardware. When designing one TR is itself too
# expensive, an evaluation can use appropriate approximations, as in lesson 5.
#
# Exercise
# --------
#
# Prescribe 12 slices at *Minimum* TR, then at a numeric TR of 100 ms.
# Determine the number of slices per TR and the number of slice packets in
# each case, and relate the packet counts to the respective scan times.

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
# The *Minimum* preset places all 12 slices in one packet, with TR equal
# to 12 times the single-slice duration. At 100 ms, the number of slices per
# TR is ``int(tr / slice_time)``. The resulting
# ``ceil(12 / per_packet)`` packets each require all dummy repetitions and
# phase-encoding lines; the scan time depends on this packet count and TR (plus
# the noise prescan duration).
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
# The last twelve entries encode the spatial prescription provided by the
# interpreter: the field-of-view offset in mm and the logical-to-physical
# rotation (:doc:`/explanations/protocol`). The plugin cannot bind these
# parameters.
#
# ``nex`` is the number of averages. With ``UIParam.NEX: Int(range_min=1,
# range_max=16)``, the number of averages is not bound to a sequence function
# argument. Pulserver repeats the main sequence that number of times, labels
# each average with ``AVG`` and includes its duration in the scan time.
# When ``nex`` is bound to an argument, as in ``PulseAcquire``, the
# sequence function generates its own averages.
#
# ``swap_phase_freq`` is included in every plugin's listing and specifies
# whether the phase- and frequency-encoding directions are interchanged.
# It contributes to the prescription rotation, while the sequence design
# remains in its logical frame. The plugin cannot bind this parameter.
#
# :meth:`~pulserver.design.SequencePlugin.validate` evaluates the requested
# protocol and returns the resolved values. Omitted entries retain their
# defaults. The default evaluation accepts the request unchanged, including
# any presets, without a scan-time estimate:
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
# An evaluation that generates a sequence can return the achieved values.
# The ``TE`` and ``TR`` definitions record the achieved timing;
# ``pypulseqpp.sequences.chain_duration`` sums the subsequence durations:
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
# The preset resolves to the minimum achievable echo time. Resolved values
# are rounded to console precision so that reevaluating them yields the same
# values. A rejected request returns an invalid protocol and an ``info`` diagnostic:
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
# :meth:`~pulserver.design.SequencePlugin.evaluate` receives the scanner limits
# and requested :class:`~pulserver.design.Protocol`, whose arguments are in SI
# units. The returned :class:`~pulserver.design.Evaluation` contains the
# resolved protocol, scan-time estimate in seconds, a diagnostic note and,
# optionally, the RF layout (:ref:`stating-the-rf-layout`) and display figures
# such as echo spacing, pixel bandwidth and frame time (:ref:`display-block`).
# Returning ``None`` accepts the protocol; raising an exception rejects it:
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
# The default evaluation does not call the sequence function. As a result,
# an infeasible request may remain undetected until ``generate``. An
# evaluation that generates a representative design can detect infeasible
# timing during interactive editing.
#
# To reduce latency, design one representative repetition, calculate the
# scan time and specify a conservative RF estimate. Perform expensive fits,
# optimizations and full-sequence generation in ``generate``.
#
# ``ValueError`` and ``AssertionError`` (raised by pypulseqpp and PyPulseq for
# infeasible events or timing) reject the protocol and return the exception
# message in ``info``. Other exceptions also reject the protocol, but the
# reply identifies only the exception type and hook (for example
# ``TypeError in Timed.evaluate``); the traceback is logged. Requests for
# undeclared entries or unavailable choice values are also rejected.
#
# An evaluation can return a representative ``sequence``, such as the
# repetitions with maximum phase-encoding gradient amplitudes at the edges
# of k-space. Pulserver checks its estimated nerve stimulation and slew rate
# and, if needed, reduces the design slew rate as in generation
# (:ref:`slew-rate-search`). When
# :attr:`~pulserver.design.SequencePlugin.strict_limits` is set, a design
# that exceeds a limit is rejected instead.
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
# An evaluation can supply the RF instances of a TR for the scanner's
# preliminary RF estimates. The method
# :meth:`RfLayout.from_sequence <pulserver.design.RfLayout.from_sequence>`
# extracts them from a representative one-TR sequence
# (:meth:`pypulseqpp.Sequence.rf_instances`). ``period`` specifies TR in
# seconds and defaults to the sequence duration:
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
# For a representative sequence shorter than the TR, specify the period:
# ``RfLayout.from_sequence(seq, period=tr)``.
# The layout is optional; the scanner performs its checks on the complete design
# regardless of whether the preliminary layout is supplied.
#

# %%
# .. _stating-the-gradient-layout:
#
# Gradient layout
# ---------------
#
#
# The gradient layout supports preliminary estimation of gradient heating.
# A :class:`~pulserver.design.GradLayout` contains one
# :class:`~pulserver.design.GradRepetition` per subsequence, describing the
# repetition of highest gradient energy, the number of occurrences within a
# period and the period itself. For a period organized into ``groups`` groups
# of ``copies`` repetitions followed by a delay, such as 3D EPI shots, heating
# is estimated per group.
# :meth:`GradRepetition.from_sequence <pulserver.design.GradRepetition.from_sequence>`
# identifies the repetition in a designed sequence. The period of the ``main``
# repetition is the evaluated TR; other repetitions retain their own periods:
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
# When estimated heating exceeds the limit, the scanner may increase the
# minimum TR for ``main`` or reduce ``design_max_grad`` for another
# repetition. The plugin needs no additional code for this operation
# (:ref:`scanner-limits`). The layout is optional; the scanner checks the
# complete design regardless.
#

# %%
# .. _exam-cache:
#
# Exam cache
# ----------
#
#
# An ``evaluate`` or ``generate`` hook that declares an ``exam`` argument
# receives the exam cache directory (``--exam``). It can access calibration
# results stored by the exam's reconstruction plugins, such as ``b0_map``,
# ``b1_map`` or ``coil_sensitivities``, using
# :func:`~pulserver.design.load_exam`. If no exam cache is available, the
# argument is omitted:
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
# Exam images are defined on the grid of the series in which they were
# measured. Use :meth:`~pulserver.recon.ExamImage.resample` when a different
# grid is required. Lesson :doc:`08_receive` covers the reconstruction side
# of this interface.

# %%

# %%
# Reported values and dummy repetitions
# -------------------------------------
#
# Typical evaluations obtain four resolved values from the representative
# main sequence: TE and TR from the corresponding definitions, receiver
# bandwidth from the dwell time of the first imaging readout
# (:func:`~pulserver.tools.readout_bandwidth`), and slice thickness. For 2D
# encoding, use the ``SliceThickness`` definition. For 3D encoding, divide
# the z component of ``FOV`` by the z component of ``Matrix``. Supply these
# values to ``protocol.replace``:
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
# The scan time includes the dummy repetitions preceding data acquisition.
# :func:`~pulserver.tools.dummy_count` returns the sequence function's
# ``n_dummy`` value, or, if that value is ``None``, the number of dummy
# repetitions required for the signal to approach steady state within 1 %
# at the prescribed flip angle and TR:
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
# A prescan without an editable console period, such as a field-map pair,
# can repeat with a separate period. The plugin reports this period in a
# :class:`~pulserver.design.DesignPeriod` during evaluation. If a scanner's
# estimates for the prescan exceed a limit, it can request an increased
# period, obtained from the supplied limits using
# :func:`~pulserver.design.design_period`:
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
# Any sequence plugin can expose saturation-band controls on the console.
# :func:`~pulserver.tools.saturation_band_entries` supplies the band's
# protocol entries, and :func:`~pulserver.tools.saturation_band_arguments`
# converts their values to the sequence function's ``sat<n>_*`` arguments:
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
# A multislice 2D sequence acquires slices in packets.
# ``pp.make_slice_packets(n_slices, per_packet)`` assigns slices in
# round-robin order to packets containing at most ``per_packet`` slices,
# the number of single-slice acquisitions that fit within one TR:
#
# .. code-block:: pycon
#
#    >>> [len(packet) for packet in pp.make_slice_packets(7, 4)]
#    [4, 3]

# %%
# Take-home
# ---------
#
# - ``evaluate()`` designs a representative slice and derives the full
#   scan duration analytically.
# - The representative design samples central and edge lines at the minimum
#   TR to account for the RF pulses and maximum phase-encoding amplitudes.
# - Calculate scan time from the slice packets, acquired lines, dummy
#   repetitions and noise prescan.
# - Return the resolved values, scan time and RF and gradient layouts for
#   preliminary hardware estimates and checks.
# - Use the same sequence function for both hooks and test agreement between
#   evaluated and generated values.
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
