"""
========================================
5. 3D FSE with an approximate evaluate()
========================================

In lesson 3 ``evaluate()`` designed one TR of a gradient echo and counted
the rest. A 3D fast spin echo with a variable refocusing train, the kind of
scan a product calls CUBE, SPACE or VISTA, has a TR of one whole echo train,
and the train's flip angles come from an optimization that takes seconds,
too long for every edit of the protocol.

So ``evaluate()`` approximates: each value the operator and the scanner need
from the train is taken from the cheapest design that gives it exactly, or
from a safe bound.

**Learning objectives**

- See why one fitted echo train is too slow for ``evaluate()``.
- Split what an evaluation reports into what each piece needs: timing,
  gradients, RF energy, effective TE.
- Replace the train by cheaper designs that give each piece exactly, or
  bound it from above.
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
# The sequence function is pypulseqpp's ``fse3d``: a 3D fast spin echo, one
# echo train per TR, each echo one :math:`(k_y, k_z)` view. Here it plays a
# Busse train (Busse et al., MRM 2006): after a few startup echoes, the
# refocusing angles drop from the maximum to a minimum and rise towards a
# centre angle, so the signal along the train stays flat and the
# point-spread function stays narrow over long trains, at a fraction of the
# SAR of 180° pulses. pypulseqpp finds the angles with an inverse
# extended-phase-graph solve, then refines them with a fit through blochsim's
# differentiable EPG simulation.
#
# The system is lesson 1's GE limits. The plugin fixes what the operator does
# not edit, by name: full sampling, its calibration region, and the startup
# echoes of the Busse train, at the shipped plugin's defaults.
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
# One echo train, as ``generate()`` designs it: the default protocol, a
# 1 mm isotropic brain volume with 45 acquired echoes per train, reduced to
# the views of a single train.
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
# That is one TR, and it takes seconds: far over the few tens of
# milliseconds an edit may take. Lesson 3's recipe, design one TR, does not
# fit here.
#
# Reported values
# ---------------
#
# Take apart what ``evaluate()`` reports, and what each piece depends on:
#
# .. list-table::
#    :header-rows: 1
#
#    * - Reported
#      - Depends on
#    * - TR, scan time, echo spacing
#      - the durations of the pulses and gradients, not the angles
#    * - nerve stimulation, slew rate
#      - the largest single gradients, at the edges of k-space
#    * - gradient heating
#      - the gradient energy of a train, which depends on its views
#    * - SAR, peak B1
#      - the RF energy of a train, and its largest angle
#    * - effective TE
#      - the angles
#
# Only the last two need the angles, and neither needs the fit:
#
# 1. **Timing and gradients: a constant train at the maximum angle.** It has
#    as many pulses as the Busse train, of the same shape and duration, so it
#    lasts as long and plays the same gradients. Designed at the centre and
#    edge views only, its gradients are the largest of the scan: they bound nerve stimulation and slew rate.
# 2. **Effective TE and RF energy: the solve, without the fit.** The
#    inverse EPG solve alone gives the contrast-equivalent TE and the angles,
#    whose root mean square is the RF energy of a train. The fit only refines
#    the signal's shape within that energy.
# 3. **Gradient heating: the heaviest train.** Heating follows the gradient
#    energy of a whole train. A copy of the train of point 1 has its phase
#    encodes rescaled to the views of the scan's heaviest train, taken from
#    the pypulseqpp sampling and ordering functions the scan is dealt with.
#    pulserver's tests check, for the shipped ``fse3d`` and ``mprage3d``
#    plugins, that this train carries the gradient energy of the heaviest
#    train of the generated scan.
#
# The scan time is counted from the views, as in lesson 3: whole trains,
# plus dummies.
#
# ``evaluate()``
# --------------
#
# The plugin exposes the parameters an operator expects of a 3D FSE: TE (the
# effective TE), TR, echo train length, the matrix and the partitions, and the
# Busse maximum angle as the flip angle. The approximations are calls of the
# same function with different arguments.
#
# The train is designed at the centre and edge views of the phase- and
# partition-encoding axes only: ``ry`` and ``rz`` of half the matrix, no
# calibration lines and no partial Fourier. ``heaviest_encoding`` from
# :doc:`pulserver.tools </api/tools>` rescales the phase encodes of a designed
# train to the views of the heaviest train of the scan.
# The RF layout is ``RfLayout.from_sequence`` the bounding train, its refocusing pulses
# rescaled to the Busse train's RMS angle.
#
# Gradient heating of the heaviest train
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The evaluation designs one train, at the centre partition. Its phase and
# partition encodes are the smallest of the scan, so a gradient layout taken
# from it underestimates the gradient heating of the full scan, whose edge
# partitions play the largest encodes.
# :func:`~pulserver.tools.heaviest_encoding` fixes this without designing more
# trains: it takes a copy of the designed train and rescales its y and z encode
# events to the views of the scan's heaviest train, the one with the most
# gradient energy. The gradient layout of that copy matches the full scan. The
# plugin calls it in one commented line, below.
#
# The views of every train come from pypulseqpp's own sampling and ordering
# functions, the ones ``fse3d`` deals the scan with: the Cartesian sampling
# of the plane (:func:`pypulseqpp.make_cartesian_plane_sampling`), then the
# views dealt into trains in pseudo-centric order around the Busse centre
# echo (:func:`pypulseqpp.make_view_trains`), after the startup echoes,
# which encode nothing.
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


from blochsim.sequence import execution_device

from pulserver.design import (
    DropdownFloat,
    Evaluation,
    GradLayout,
    RfLayout,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
)
from pulserver.protocol import ConfigKey, TEPreset, UIParam
from pulserver.tools import dummy_count, heaviest_encoding, imaging_readout


class Fse3D(SequencePlugin):
    protocol = {
        # Costed under the SAR burst limits, as a product 3D FSE asks to be.
        ConfigKey.ENABLE_SAR_BURST_MODE: 1,
        UIParam.TE: DropdownFloat(
            "busse_effective_te",
            default=TEPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=2.0,
            range_max=500.0,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: TypeInFloat(
            "tr",
            default=1800.0,
            unit="ms",
            scale=1e-3,
            range_min=10.0,
            range_max=10000.0,
        ),
        UIParam.FLIP: TypeInFloat(
            "busse_maximum_angle_deg",
            default=120.0,
            unit="deg",
            range_min=60,
            range_max=179,
        ),
        UIParam.ETL: TypeInInt("etl", default=45, range_min=8, range_max=256),
        UIParam.NY: TypeInInt(
            "n_y", default=240, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NSLICES: TypeInInt("n_z", default=240, range_min=8, range_max=256),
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
        with execution_device("cpu"):
            main = busse(system, **args)
        main.set_definition(key="EnableSarBurstMode", value=1)
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, main]


plugin = Fse3D()

# %%
# Same answers as the shipped plugin
# ----------------------------------
#
# The shipped ``fse3d`` plugin is this one with more entries (resolution,
# acceleration, partial Fourier, Busse angles, view orders, wave-CAIPI). Its
# replies on the virtual console of lesson 1 match this plugin's for the
# entries both have; the shipped plugin states the partitions by their
# thickness, so the edits keep the 160 mm slab of ``fse3d``. TR and scan
# time agree exactly. The effective TE differs by a millisecond or two: the
# console designs within the gradient limits it derives for the
# prescription, which lengthen the echo spacing the Busse solve works with,
# while this page designs at the full limits of ``system``.
import tempfile
from pathlib import Path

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
console = virtual.Console(
    plugins=[], limits=limits, store=Path(tempfile.mkdtemp()), recon_plugins=[]
)
listing = console.design("list", "fse3d")["reply"]
entries = parse_listing(listing[listing.index("[Protocol]") :])
for edit in (
    {UIParam.TE: 90_000},
    {UIParam.TR: 2_500_000, UIParam.FLIP: 140.0},
    {UIParam.NY: 96, UIParam.NSLICES: 64, UIParam.ETL: 32, UIParam.TE: 45_000},
):
    values = {key: entry.value for key, entry in entries.items()}
    values.update(edit)
    values[UIParam.SLICE_THICKNESS] = 160 / values[UIParam.NSLICES]
    reply = console.design("validate", "fse3d", format_values(values, entries))
    shipped = parse_validation(reply["reply"], entries)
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
# An edit of the TE, as the operator makes it:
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
# A fraction of the fitted train's time, for a protocol whose scan lasts
# more than half an hour: two short designs and some arithmetic. The
# largest share of a first call is dealing every train's views to find the
# heaviest; the scanner's warm design server keeps that train for the edits
# after it, as long as matrix, train length and sampling stay the same, so a
# TE or TR edit pays only the designs. The shipped ``fse3d`` plugin keeps the
# solve the same way, with :func:`pulserver.tools.memoized`: its angles depend
# on no TR, so one solve serves every TR the operator tries.
#
# Optional values for the console report
# --------------------------------------
#
# Besides the protocol, the scan time and the layouts, an
# :class:`~pulserver.design.Evaluation` takes a few optional values that the
# console only displays, next to the protocol, as a product sequence reports
# them. None of them changes the scan:
#
# - ``echo_spacing``, in s: the spacing of the echoes of a train (FSE, EPI);
# - ``pixel_bandwidth``, in Hz: the receive bandwidth across one pixel, for a
#   readout the console cannot divide by the matrix, such as an oversampled
#   one;
# - ``frame_time``, in s: the time of one frame of a series, such as the
#   volume TR of an fMRI run;
# - ``info``: a note shown with a valid protocol.
#
# Left out, they are not shown. This plugin reports the echo spacing, read
# from the ``EchoSpacing`` definition of the bounding train, whose timing is
# the scan's. The reply carries the first three in ``validation.display``,
# the note in ``validation.info``:
print(f"echo spacing on the console: {validation.display.echo_spacing * 1e3:.2f} ms")

# %%
# Evaluation against the generated design
# ---------------------------------------
#
# An approximate evaluation is valid only if it is exact or errs on the
# safe side. Check each piece against the scan ``generate()`` writes. A
# smaller protocol keeps the full design short enough for this page: 96 by
# 64 views, 32 echoes per train.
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
# Scan time and TR are exact: the constant train lasts as long as the Busse
# train, and the noise prescan is the one ``generate()`` writes. The effective TE agrees to a fraction of a millisecond: the fit
# reshapes the signal along the train but keeps its contrast-equivalent TE
# where the solve put it.
#
# The RF is a bound. The scanner computes SAR from the RF layout's energy,
# its pulses at the solve's RMS angle; the fitted angles the scan plays
# carry no more:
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
# The fit lowers the angles and keeps their energy within the solve's, so the
# SAR the scanner previews is never below what plays. The largest angle is the maximum the operator typed in both.
#

# %%
# Exercise
# --------
#
# The constant train is designed at the centre and edge views only. Design
# it again at the views of a full train (``ry`` and ``rz`` of the sampling, with its calibration lines) and compare the
# largest gradient of the two with ``seq.waveforms()``. Which one bounds the
# scan's nerve stimulation, and why is the cheaper one enough?
#

# %%
# .. _plugin-options:
#
# Options
# -------
#
#
# An option sets what a sequence is, not a value tuned per scan. It is a user
# entry declared with ``reload=True``, holding the index of the choice (0 or 1
# for a flag) and naming the codes in its ``description``. The plugin is loaded
# at the options of each request, and the console lists it again when an option
# changes. The hooks read it from ``self.options``; ``protocol_entries()``
# shows or hides the user entries it brings, never changing their meaning.
#
# .. code-block:: python
#
#    from pulserver.design import SequencePlugin, TypeInFloat, TypeInInt
#    from pulserver.protocol import UserKey
#
#
#    class Spiral(SequencePlugin):
#        protocol = {
#            ...,
#            UserKey.USER42: TypeInInt(
#                "variable_density", range_min=0, range_max=1, default=0, reload=True,
#                description="Variable density: 0 off, 1 on",
#            ),
#        }
#
#        def protocol_entries(self, options):
#            entries = dict(self.protocol)
#            if options["variable_density"]:
#                entries[UserKey.USER12] = TypeInFloat(
#                    "undersampling", default=2.0, range_min=1.0,
#                    description="Periphery undersampling",
#                )
#            return entries
#
#        def generate(self, system, protocol):
#            return spiral(system, **protocol.arguments)
#
#
# A request with an option out of its range,
# or stating an entry its options hide, is refused. Options are part of the
# design's identity.
#
#

# %%
# Diffusion tables in the sequence
# --------------------------------
#
#
# A diffusion sequence plays a table of b-values and directions from a file.
# The console sends the table number (``UIParam.DIFFUSION_TABLE``), the largest
# b-value (``UIParam.DIFFUSION_BVALUES``) and the number of directions
# (``UIParam.DIFFUSION_DIRECTIONS``). The sequence function maps the number to a
# path with site constants and records it with
# :func:`pypulseqpp.io.set_diffusion_table`; the proxy reads the same file for
# the reconstruction (:ref:`offline-reconstruction`).
#
# .. code-block:: python
#
#    import os
#
#    import pypulseqpp as pp
#    from pulserver.design import SequencePlugin, TypeInFloat, TypeInInt, UIParam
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
#            UIParam.DIFFUSION_TABLE: TypeInInt("table", default=1, range_min=1),
#            UIParam.DIFFUSION_BVALUES: TypeInFloat("b_value", default=1000.0, unit="s/mm²"),
#            UIParam.DIFFUSION_DIRECTIONS: TypeInInt("directions", default=6, range_min=1),
#        }
#
#        def generate(self, system, protocol):
#            return dwi(system, **protocol.arguments)
#
#
# Directions are in the logical gradient frame and turn with the prescription.

# %%
# Configuration keys
# ------------------
#
# Some settings go to the interpreter without a console widget: it reads them
# once while setting the scan up and never sends them back. They are
# :class:`~pulserver.protocol.ConfigKey` entries whose value is the ``int``
# itself. A 3D FSE asks for SAR burst limits this way:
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
# - When one TR is too slow to design, do not design it: split what
#   ``evaluate()`` reports by what each piece depends on.
# - Durations and gradients rarely depend on the expensive part (here the
#   angles): design a cheaper stand-in with the same timing and gradients.
# - What does depend on it (TE, RF energy): take the fast part of the
#   computation, and make sure it is exact or bounds the scan from above.
# - Check every approximation against ``generate()``, in a test.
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
