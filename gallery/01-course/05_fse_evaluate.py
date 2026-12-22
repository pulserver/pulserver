"""
========================================
5. 3D FSE with an approximate evaluate()
========================================

Lesson 3 evaluated a gradient-echo protocol from a representative
repetition. In 3D fast spin echo with variable refocusing angles, a
repetition contains an entire echo train, and optimizing its refocusing
angles for every protocol edit is computationally expensive.

Instead, construct an efficient evaluation that preserves timing and other
quantities exactly where possible, and supplies conservative bounds for
hardware estimates when exact values are unavailable.

**Learning objectives**

- Measure the cost of generating one fitted echo train.
- Identify the waveform and signal properties required to estimate timing,
  gradient response, RF energy and effective TE.
- Construct inexpensive representative designs that preserve these
  properties exactly or provide conservative bounds.
- Check the approximations against the generated scan.

Previous: :doc:`04_scanner_representation`. Next:
:doc:`06_reconstruction_plugin`, where you follow the raw data on their way
back.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

logging.disable(logging.WARNING)
# sphinx_gallery_end_ignore

# %%
# The sequence
# ------------
#
# The pypulseqpp ``fse3d`` sequence acquires a 3D fast spin echo with
# one echo train per TR and one :math:`(k_y, k_z)` view per acquired echo.
# This example uses Busse refocusing angle modulation (Busse et al., MRM
# 2006). After the startup echoes, refocusing angles decrease from the
# maximum to a minimum and then increase towards the centre angle. This
# maintains a relatively uniform signal through the train and limits
# point-spread-function broadening, with reduced SAR compared with a train
# of 180° pulses. Pypulseqpp determines the angles with an inverse
# extended-phase-graph (EPG) calculation and refines them using blochsim's
# differentiable EPG simulation.
#
# The system uses the same GE scanner limits as lesson 1. Sampling, the
# calibration region and the number of Busse startup echoes are fixed at the
# shipped plugin's defaults rather than exposed as editable parameters.
import functools
import time

import numpy as np
import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.fse3D_sequence import fse3d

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

SAMPLING = {"ry": 1, "rz": 1, "n_acs_y": 24, "n_acs_z": 16}
STARTUP_ECHOES = 6
CRUSHER_CYCLES = 0.5  # read-axis crusher area, in cycles across a voxel

busse = functools.partial(
    fse3d,
    te=None,
    flip_modulation="busse",
    busse_optimize=True,
    busse_startup_echoes=STARTUP_ECHOES,
    crusher_cycles=CRUSHER_CYCLES,
    **SAMPLING,
)

# %%
# Measure the generation latency for a single fitted echo train, as in
# ``generate()``. The default protocol prescribes a 1 mm isotropic brain
# volume and 45 acquired echoes per train; only one train's views are retained.
start = time.perf_counter()
train = busse(system, n_dummy=0, ry=240, rz=240, n_acs_y=0, n_acs_z=0)
seconds = time.perf_counter() - start
angles = np.asarray(train.definitions["RefocusingFlipAngles"])
print(f"one fitted train: {seconds:.1f} s, {angles.size} refocusing pulses")

# sphinx_gallery_start_ignore
from figure_style import PAGE_WIDTH, SERIES

fig, ax = plt.subplots(figsize=(0.75 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(np.arange(1, angles.size + 1), angles, "o-", ms=3, color=SERIES[0])
ax.set_xlabel("refocusing pulse")
ax.set_ylabel("angle (°)")
ax.set_ylim(0, 180)
plt.show()
# sphinx_gallery_end_ignore


# %%
# Generating even one fitted echo train takes seconds in this example,
# substantially longer than the target evaluation latency of tens of
# milliseconds. Designing one representative TR, as in lesson 3, is too slow.
#
# Reported values
# ---------------
#
# The parameters reported by an evaluation depend on different waveform and signal properties:
#
# .. list-table::
#    :header-rows: 1
#
#    * - Reported
#      - Depends on
#    * - TR, scan time, echo spacing
#      - pulse and gradient durations, not the refocusing angles
#    * - nerve stimulation, slew rate
#      - the maximum gradient amplitudes at the edges of k-space
#    * - gradient heating
#      - gradient energy within a train, which depends on its views
#    * - SAR, peak B1
#      - RF pulse energy and maximum refocusing angle
#    * - effective TE
#      - the refocusing angles
#
# Only RF energy, peak B1 and effective TE depend on the refocusing angles
# here, and none requires the expensive fit:
#
# 1. **Timing and gradients: constant refocusing angle.** Construct a train
#    at the maximum refocusing angle, with the same number, shape and
#    duration of pulses as in the Busse train. It preserves the timing and
#    gradient waveforms. The central and outermost k-space views include the
#    maximum encoding gradient amplitudes; use this design for preliminary
#    nerve stimulation and slew-rate checks.
# 2. **Effective TE and RF energy: EPG solution without fitting.** The
#    inverse EPG solution estimates the contrast-equivalent TE and determines
#    the refocusing angles. For the same pulse shape and duration, the sum
#    of squared angles is proportional to the RF energy of the train; the
#    root-mean-square angle represents that energy for a fixed train length.
#    The subsequent optimization refines the signal profile within that energy.
# 3. **Gradient heating: highest-energy gradient train.** Gradient heating
#    depends on the energy of the entire train. Rescale the encoding
#    gradients in a copy of the train from step 1 according to the views of
#    the highest-gradient-energy train from the sequence function's
#    sampling and ordering algorithms. The shipped ``fse3d`` and
#    ``mprage3d`` plugin tests verify the gradient energy against the
#    highest-gradient-energy train in the generated scan.
#
# Scan time follows from the number of acquired views and the number of
# views per train, including dummy repetitions and the prescan, as in lesson 3.
#
# ``evaluate()``
# --------------
#
# The plugin exposes common 3D FSE parameters: the effective TE, TR,
# echo train length, matrix size, number of partitions and Busse maximum
# refocusing angle (as the console flip angle). The representative designs
# use the same sequence function with different arguments.
#
# For the constant-angle train, select the central and outermost views
# along the phase- and partition-encoding axes by setting ``ry`` and ``rz``
# to half their respective matrix sizes, excluding calibration lines and
# partial Fourier. Rescale the encoding gradients with
# :func:`~pulserver.tools.heaviest_encoding`
# (:doc:`pulserver.tools </api/tools>`) to estimate the maximum
# gradient energy. Construct the RF layout from the constant-angle train using
# ``RfLayout.from_sequence``, rescaling refocusing pulses to the RMS angle
# of the Busse train while retaining one pulse at the maximum angle.
#
# Gradient heating of the heaviest train
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# A train limited to central views underestimates the maximum gradient
# energy in the scan, since the outer partitions require larger phase- and
# partition-encoding gradient amplitudes.
# :func:`~pulserver.tools.heaviest_encoding` determines the
# highest-gradient-energy train among the full scan's views. It rescales
# the y and z encoding events in a copy of the representative train,
# without generating the complete scan. This copy supplies the gradient
# layout.
#
# The full view ordering is determined by the same pypulseqpp functions as
# ``fse3d``: Cartesian plane sampling
# (:func:`pypulseqpp.make_cartesian_plane_sampling`), followed by
# pseudo-centric ordering around the Busse centre echo
# (:func:`pypulseqpp.make_view_trains`). Startup echoes have no spatial
# encoding and precede the acquired views.
def train_views(args, centre_echo):
    n_y, n_z, etl = args["n_y"], args["n_z"], args["etl"]
    calibrating, imaging = pp.make_cartesian_plane_sampling(
        (n_y, n_z),
        (SAMPLING["ry"], SAMPLING["rz"]),
        (SAMPLING["n_acs_y"], SAMPLING["n_acs_z"]),
        elliptical=True,
        train_length=etl,
    )
    sampled = sorted({*calibrating, *imaging})
    trains = pp.make_view_trains(
        sampled, (n_y, n_z), etl, "pclo", center_echo=centre_echo, pad=True
    )
    startup = [None] * STARTUP_ECHOES
    return [startup + train for train in trains]


from pulserver.design import (
    Evaluation,
    Float,
    GradLayout,
    Int,
    RfLayout,
    SequencePlugin,
)
from pulserver.protocol import ConfigKey, TEPreset, UIParam
from pulserver.tools import dummy_count, heaviest_encoding, imaging_readout


class Fse3D(SequencePlugin):
    protocol = {
        # Costed under the SAR burst limits, as a product 3D FSE asks to be.
        ConfigKey.ENABLE_SAR_BURST_MODE: 1,
        UIParam.TE: Float(
            "busse_effective_te",
            default=TEPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=2.0,
            range_max=500.0,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: Float(
            "tr",
            default=1800.0,
            unit="ms",
            scale=1e-3,
            range_min=10.0,
            range_max=10000.0,
        ),
        UIParam.FLIP: Float(
            "busse_maximum_angle_deg",
            default=120.0,
            unit="deg",
            range_min=60,
            range_max=179,
        ),
        UIParam.ETL: Int("etl", default=45, range_min=8, range_max=256),
        UIParam.NY: Int("n_y", default=240, range_min=32, range_max=512, range_incr=2),
        UIParam.NSLICES: Int("n_z", default=240, range_min=8, range_max=256),
    }

    def evaluate(self, system, protocol):
        args = protocol.arguments  # TE, TR, angle, etl, n_y, n_z: arguments of fse3d
        etl, n_y, n_z = args["etl"], args["n_y"], args["n_z"]

        # 1. Timing, PNS and slew: a constant train at the maximum angle, as
        #    many pulses as the Busse train, at the centre and edge views
        #    (the largest phase encodes), without calibration lines or
        #    partial Fourier.
        bounding = dict(args)
        bounding["n_dummy"] = 0
        bounding["busse_optimize"] = False
        bounding["ry"] = max(1, n_y // 2)
        bounding["n_acs_y"] = 0
        bounding["partial_fourier_y"] = 1.0
        bounding["rz"] = max(1, n_z // 2)
        bounding["n_acs_z"] = 0
        bounding["partial_fourier_z"] = 1.0
        bounding["flip_modulation"] = "constant"
        bounding["refocusing_angle_deg"] = args["busse_maximum_angle_deg"]
        bounding["etl"] = etl + STARTUP_ECHOES
        bounding["busse_effective_te"] = None
        bound = busse(system, **bounding)
        tr = bound.definitions["TR"][0]

        # 2. Effective TE and RF energy: the Busse solve, without the fit, on
        #    the centre view alone.
        centre = dict(args)
        centre["n_dummy"] = 0
        centre["busse_optimize"] = False
        centre["ry"] = n_y
        centre["rz"] = n_z
        centre["n_acs_y"] = 0
        centre["n_acs_z"] = 0
        solved = busse(system, **centre)
        te = solved.definitions["EffectiveEchoTime"][0]
        rms = np.sqrt(np.mean(np.square(solved.definitions["RefocusingFlipAngles"])))

        # 3. Gradient heating: a copy of that train, its phase encodes
        #    rescaled to the views of the scan's heaviest train.
        centre_echo = int(solved.definitions["BusseCentreEcho"][0])
        heaviest = heaviest_encoding(
            bound,
            lambda: train_views(args, centre_echo),
            n_y,
            n_z,
            encodes=(-1, 1, 2),  # blocks around each echo that hold its encodes
            # What the views depend on: a warm design server works the
            # heaviest train out once per key and keeps it.
            key=repr((n_y, n_z, etl, centre_echo, STARTUP_ECHOES, SAMPLING)),
        )

        # 4. SAR: the RF of one TR of the bounding train, its refocusing pulses
        #    at the Busse train's RMS angle, which carries the train's energy.
        #    The second keeps the maximum angle, so the layout also states the
        #    largest angle the train plays.
        instances = RfLayout.from_sequence(bound, period=tr).instances
        definitions, played = instances.definitions, instances.definition
        amplitude = np.array(instances.amplitude, dtype=float)
        refocusing = [
            i for i, d in enumerate(played) if definitions[d].use == "refocusing"
        ]
        for i in refocusing[:1] + refocusing[2:]:
            amplitude[i] = rms / definitions[played[i]].flip_deg
        rf_layout = RfLayout(pp.RfInstances(definitions, played, amplitude), tr)

        # Scan time: whole trains of views, plus dummies, plus the noise
        # prescan that plays first.
        calibrating, imaging = pp.count_cartesian_plane_sampling(
            (n_y, n_z),
            (SAMPLING["ry"], SAMPLING["rz"]),
            (SAMPLING["n_acs_y"], SAMPLING["n_acs_z"]),
            elliptical=True,
            train_length=etl,
        )
        trains = -(-(calibrating + imaging) // etl)
        scan_time = (dummy_count(args, tr) + trains) * tr
        n_samples, dwell = imaging_readout(bound)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        return Evaluation(  # the reply to the console
            protocol.replace({UIParam.TE: te, UIParam.TR: tr}),  # Minimum -> ms
            scan_time,  # on the console
            rf_layout=rf_layout,  # SAR
            grad_layout=GradLayout.from_sequence(heaviest, tr),  # gradient heating
            sequence=bound,  # PNS and slew, checked before generate()
            echo_spacing=bound.definitions["EchoSpacing"][0],
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        # The fit runs on the CPU, whatever card the scanner host carries.
        main = busse(system, **args)
        main.set_definition(key="EnableSarBurstMode", value=1)
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, main]


plugin = Fse3D()

# %%
# Comparison with the built-in plugin
# -----------------------------------
#
# The shipped ``fse3d`` plugin exposes additional parameters for resolution,
# acceleration, partial Fourier, Busse angles, view ordering and wave-CAIPI.
# Compare the host design service replies with this example for the
# parameters shared by both plugins, as the console from lesson 1 does.
# No virtual acquisition is required. The shipped plugin specifies
# partition thickness rather than count; the edits retain
# the 160 mm slab. TR and scan time agree exactly. Effective TE differs by a
# millisecond or two because the design service derives gradient limits
# for the spatial prescription, increasing the echo spacing used in the Busse
# solution relative to the full limits of ``system`` used here.
import tempfile
from pathlib import Path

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
status, listing = answer_design_call("list", plugins=[], plugin="fse3d")
if status:
    raise RuntimeError(listing)
entries = parse_listing(listing[listing.index("[Protocol]") :])
for edit in (
    {UIParam.TE: 90_000},
    {UIParam.TR: 2_500_000, UIParam.FLIP: 140.0},
    {UIParam.NY: 96, UIParam.NSLICES: 64, UIParam.ETL: 32, UIParam.TE: 45_000},
):
    values = {key: entry.value for key, entry in entries.items()}
    values.update(edit)
    values[UIParam.SLICE_THICKNESS] = 160 / values[UIParam.NSLICES]
    status, reply = answer_design_call(
        "validate",
        plugins=[],
        plugin="fse3d",
        limits=limits,
        block=format_values(values, entries),
    )
    if status:
        raise RuntimeError(reply)
    shipped = parse_validation(reply, entries)
    ours = plugin.validate(system, edit)
    same = (
        ours.values[UIParam.TR] == shipped.values[UIParam.TR]
        and abs(ours.duration - shipped.duration) < 1e-6
    )
    described = ", ".join(f"{key.value} {value}" for key, value in edit.items())
    print(
        f"{described}: TR and scan time same as shipped: {same}; "
        f"TE {ours.values[UIParam.TE] / 1e3:.1f} ms, "
        f"shipped {shipped.values[UIParam.TE] / 1e3:.1f} ms"
    )

# %%
# Latency
# -------
#
# Measure the latency of protocol evaluation for a change in effective TE:
start = time.perf_counter()
validation = plugin.validate(system, {UIParam.TE: TEPreset.MINIMUM.value})
milliseconds = 1e3 * (time.perf_counter() - start)
print(f"validate: {milliseconds:.0f} ms, valid: {validation.valid}")
print(
    f"TE {validation.values[UIParam.TE] / 1e3:.1f} ms, "
    f"TR {validation.values[UIParam.TR] / 1e3:.0f} ms, "
    f"echo spacing {validation.display.echo_spacing * 1e3:.2f} ms, "
    f"scan time {validation.duration / 60:.1f} min"
)

# %%
# Evaluation requires only a fraction of the time needed to generate the fitted train,
# even for a scan lasting over half an hour. Its main operations are two
# short representative designs and calculations over the view ordering.
# The first call is dominated by determining the train of maximum gradient
# energy. The warm design server caches that train while the relevant
# sampling, train length and ordering parameters remain unchanged.
# Subsequent compatible evaluations avoid recomputing the train selection.
# The shipped ``fse3d`` plugin similarly caches the Busse solution using
# :func:`pulserver.tools.memoized`, since the refocusing angles are independent
# of TR.
#
# Optional values for the console report
# --------------------------------------
#
# In addition to the resolved protocol, estimated scan time and layouts,
# :class:`~pulserver.design.Evaluation` accepts optional display values.
# They provide additional protocol information at the console without
# modifying sequence generation:
#
# - ``echo_spacing``, in s: the spacing of the echoes of a train (FSE, EPI);
# - ``pixel_bandwidth``, in Hz: the receive bandwidth across one pixel, for a
#   readout the console cannot divide by the matrix, such as an oversampled
#   one;
# - ``frame_time``, in s: the time of one frame of a series, such as the
#   volume TR of an fMRI run;
# - ``info``: a note shown with a valid protocol.
#
# Omitted values are not displayed. This plugin obtains echo spacing from
# the ``EchoSpacing`` definition of the representative train, whose timing
# matches the complete design. The three numerical fields appear in
# ``validation.display``; the note appears in ``validation.info``:
print(f"echo spacing on the console: {validation.display.echo_spacing * 1e3:.2f} ms")

# %%
# Evaluation against the generated design
# ---------------------------------------
#
# Check each approximation against the sequence from ``generate()``.
# Timing estimates should be accurate, and the inputs used for hardware
# estimates should be conservative. A reduced protocol limits the generation
# time of this example to 96 by 64 views with 32 acquired echoes per train.
request = {
    UIParam.NY: 96,
    UIParam.NSLICES: 64,
    UIParam.ETL: 32,
    UIParam.TE: TEPreset.MINIMUM.value,
}
folder = Path(tempfile.mkdtemp())
validation, files = plugin.design(system, request, folder)
noise, scan = pp.Sequence(), pp.Sequence()
noise.read(folder / files[0])
scan.read(folder / files[-1])

played = np.asarray(scan.definitions["RefocusingFlipAngles"])
chain = noise.duration()[0] + scan.duration()[0]
print(f"scan time: evaluate {validation.duration:.2f} s, scan {chain:.2f} s")
print(
    f"TR:        evaluate {validation.values[UIParam.TR] / 1e3:.1f} ms, "
    f"scan {scan.definitions['TR'][0] * 1e3:.1f} ms"
)
print(
    f"TE:        evaluate {validation.values[UIParam.TE] / 1e3:.2f} ms, "
    f"scan {scan.definitions['EffectiveEchoTime'][0] * 1e3:.2f} ms"
)

# %%
# TR and scan time agree because the constant-angle and Busse trains have the
# same duration and both calculations include the same noise prescan.
# Effective TE agrees to within a fraction of a millisecond: the optimization
# refines the signal profile along the train while approximately preserving
# the contrast-equivalent TE of the EPG solution.
#
# The RF layout is constructed conservatively. Compare the RMS angle of the
# unfitted solution with that of the fitted train; for the same pulse shape,
# duration and count, their squared RMS angles are proportional to the
# refocusing RF energy:
centre = {"ry": 96, "rz": 64, "n_acs_y": 0, "n_acs_z": 0}
solve = busse(system, n_y=96, n_z=64, etl=32, n_dummy=0, busse_optimize=False, **centre)
unfitted = np.asarray(solve.definitions["RefocusingFlipAngles"])
for name, train_angles in (("preview (solve)", unfitted), ("scan (fitted)", played)):
    rms = np.sqrt(np.mean(np.square(train_angles)))
    print(f"RMS refocusing angle, {name}: {rms:.1f}°")

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.75 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
pulses = np.arange(1, played.size + 1)
ax.plot(pulses, unfitted, "o-", ms=3, color=SERIES[1], label="preview (solve)")
ax.plot(pulses, played, "o-", ms=3, color=SERIES[0], label="scan (fitted)")
ax.set_xlabel("refocusing pulse")
ax.set_ylabel("angle (°)")
ax.set_ylim(0, 180)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
plt.show()
# sphinx_gallery_end_ignore

# %%
# In this comparison, the fitted RMS refocusing angle does not exceed that of
# the unfitted solution, and both use the same prescribed maximum angle.
# The evaluation layout is intended to provide a conservative RF estimate;
# the scanner still checks the generated design.
#

# %%
# Exercise
# --------
#
# Generate a second constant-angle train with the full sampling factors
# (``ry``, ``rz``) and calibration lines. Use ``seq.waveforms()`` to
# compare the maximum gradient amplitudes with those of the representative
# train. Relate the comparison to the preliminary nerve stimulation check.
#

# %%
# Options
# -------
#
# A sequence may offer dynamic controls that affect which parameters the
# operator can edit. Lesson 2 introduces these in :ref:`plugin-options`.
# The option values are part of the design identity; requests for unavailable
# entries are rejected.
#
# %%
# Diffusion tables in the sequence
# --------------------------------
#
#
# A diffusion sequence can obtain its b-values and gradient directions
# from a diffusion table. The console sends the table number
# (``UIParam.DIFFUSION_TABLE``), maximum b-value
# (``UIParam.DIFFUSION_BVALUES``) and number of directions
# (``UIParam.DIFFUSION_DIRECTIONS``). The sequence function maps the table
# number to a file path using site-specific constants and records that file
# through :func:`pypulseqpp.io.set_diffusion_table`. The proxy reads the
# same file during MRD enrichment (:ref:`offline-reconstruction`).
#
# .. code-block:: python
#
#    import os
#
#    import pypulseqpp as pp
#    from pulserver.design import SequencePlugin, Float, Int, UIParam
#
#    TENSOR_DIRECTORY = "/data/diffusion"
#    TENSOR_PREFIX = "tensor"
#    TENSOR_SUFFIX = ".dat"
#
#
#    def dwi(system, table=1, b_value=1000.0, directions=30):
#        seq = pp.Sequence(system)
#        name = f"{TENSOR_PREFIX}{table}{TENSOR_SUFFIX}"
#        path = os.path.join(TENSOR_DIRECTORY, name)
#        b, g = pp.io.set_diffusion_table(seq, path, b_value, directions)
#        for volume, (b_volume, direction) in enumerate(zip(b, g)):
#            ...  # one volume, its REP label set to `volume`
#        return seq
#
#
#    class Dwi(SequencePlugin):
#        protocol = {
#            UIParam.DIFFUSION_TABLE: Int("table", default=1, range_min=1),
#            UIParam.DIFFUSION_BVALUES: Float("b_value", default=1000.0, unit="s/mm²"),
#            UIParam.DIFFUSION_DIRECTIONS: Int("directions", default=6, range_min=1),
#        }
#
#        def generate(self, system, protocol):
#            return dwi(system, **protocol.arguments)
#
#
# This schematic example shows the diffusion metadata interface rather than
# a complete diffusion-weighted sequence. Directions are expressed in the
# logical gradient frame and rotate with the spatial prescription.

# %%
# Configuration keys
# ------------------
#
# Configuration keys pass settings to the interpreter without an editable
# console parameter. The interpreter reads them during setup and does not
# return them in subsequent protocol requests. A
# :class:`~pulserver.protocol.ConfigKey` entry contains a literal integer value.
# For example, the 3D FSE plugin requests SAR burst mode:
#
# .. code-block:: pycon
#
#    >>> from pulserver.protocol import ConfigKey
#    >>> entries = {ConfigKey.ENABLE_SAR_BURST_MODE: 1}
#    >>> f"{ConfigKey.ENABLE_SAR_BURST_MODE}"
#    'enable_sar_burst_mode'

# %%
# Take-home
# ---------
#
# - If generating one TR is too expensive, identify the waveform and signal
#   properties needed for each evaluated quantity.
# - When timing and gradient waveforms are independent of strongly
#   computationally intensive optimization, use a representative design
#   that preserves those quantities.
# - For quantities that depend on the optimization (here effective TE and RF
#   energy), use the preliminary computation and verify its accuracy or
#   the conservativeness of the bound.
# - Compare evaluated quantities with ``generate()`` in plugin tests.
#
# Task statement
# --------------
#
# .. code-block:: text
#
#    Under the GE limits of lesson 1, write a pulserver plugin for
#    pypulseqpp's fse3d with a fitted Busse train (flip_modulation="busse",
#    busse_optimize=True), the noise prescan first in generate(). Expose TE
#    (effective, Minimum preset), TR, the Busse maximum angle as FLIP, ETL,
#    ny and the partitions, and ask for the SAR burst limits. In evaluate(), never fit: design a constant train at the
#    Busse maximum angle with etl + startup echoes, at the centre and edge
#    views (ry and rz of half the matrix, no calibration lines, no partial
#    Fourier), for TR, echo spacing and the
#    representative sequence; rescale the phase encodes of a copy of it to
#    the heaviest train of the scan (pulserver.tools.heaviest_encoding, views
#    from make_cartesian_plane_sampling and make_view_trains) for the
#    gradient layout; take the effective TE and the RMS refocusing angle
#    from the unfitted solve on the centre view; count the
#    scan time from count_cartesian_plane_sampling, plus the noise prescan.
#    Check TR and scan time
#    against generate() exactly, the effective TE to a fraction of a
#    millisecond, and that the scan's RMS angle does not exceed the preview's.

# %%
# API reference
# -------------
#
# - :class:`~pulserver.design.Evaluation`, :class:`~pulserver.design.RfLayout`, :class:`~pulserver.design.GradLayout` and :class:`~pulserver.design.GradRepetition`.
# - :doc:`/api/design` for sequence plugin hooks and timing interfaces; :class:`~pulserver.protocol.ConfigKey` for interpreter configuration.
