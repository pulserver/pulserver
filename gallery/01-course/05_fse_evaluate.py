"""
==================================
5. When one TR is too slow: 3D FSE
==================================

In lesson 3 ``evaluate()`` designed one TR of a gradient echo and counted
the rest. A 3D fast spin echo with a variable refocusing train, the kind of
scan a product calls CUBE, SPACE or VISTA, breaks that recipe: its TR is a
whole echo train, and the train's flip angles come out of an optimization
that takes seconds. The operator cannot wait seconds on every keystroke.

So ``evaluate()`` approximates. The trick is to ask what the operator and the
scanner actually need from the train, and to get each piece the cheapest
way that is still exact, or a safe bound.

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
import functools
import time

import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences.sequence.fse3D_sequence import fse3d

system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")

busse = functools.partial(fse3d, te=None, flip_modulation="busse", busse_optimize=True)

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
# What the operator and the scanner need
# --------------------------------------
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
#    * - gradient heating, nerve stimulation
#      - the gradients, largest at the edges of k-space, not the angles
#    * - SAR, peak B1
#      - the RF energy of a train, and its largest angle
#    * - effective TE
#      - the angles
#
# Only the last two need the angles, and neither needs the fit:
#
# 1. **Timing and gradients: a constant train at the maximum angle.** It has
#    as many pulses as the Busse train, of the same shape and duration, and
#    the same gradients, so it lasts as long and plays the same gradients.
#    Designed at the centre and edge views only, its gradients are the
#    largest of the scan.
# 2. **Effective TE and RF energy: the solve, without the fit.** The
#    inverse EPG solve alone is fast. It gives the contrast-equivalent TE and
#    the angles, whose root mean square gives the energy of a train. The fit
#    only refines the shape of the signal, and keeps the train's RF energy
#    within the solve's, so the solve's energy bounds what the scan plays.
#
# The scan time is counted from the views, as in lesson 3: whole trains,
# plus dummies.
#
# Your evaluate
# -------------
#
# The plugin exposes the parameters an operator expects of a 3D FSE: TE (the
# effective TE), TR, echo train length, the matrix and the partitions, and the
# Busse maximum angle as the flip angle. The two approximations are two
# calls of the same function with different arguments.
#
# Three tools of :mod:`pulserver.tools` keep it short: ``arguments`` (lesson
# 3), ``extremes``, the arguments that design only the centre and edge views
# of the phase- and partition-encoding axes, and ``echo_train_layout``, the
# RF layout of an echo train with its refocusing pulses at a given RMS angle.
from pulserver.design import (
    Evaluation,
    FloatParam,
    GradLayout,
    IntParam,
    SequencePlugin,
    TimeParam,
)
from pulserver.protocol import TEPreset, UIParam
from pulserver.tools import arguments, echo_train_layout, extremes, grad_repetition


class Fse3D(SequencePlugin):
    app = busse
    protocol = {
        UIParam.TE: TimeParam(
            "busse_effective_te",
            range_min=2000,
            range_max=500_000,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: TimeParam("tr", range_min=10_000, range_max=10_000_000),
        UIParam.FLIP: FloatParam(
            "busse_maximum_angle_deg", unit="deg", range_min=60, range_max=179
        ),
        UIParam.ETL: IntParam("etl", range_min=8, range_max=256),
        UIParam.NY: IntParam("n_y", range_min=32, range_max=512, range_incr=2),
        UIParam.NSLICES: IntParam("n_z", range_min=8, range_max=256),
    }

    def evaluate(self, system, protocol):
        a = arguments(self, protocol)
        one_train = {"n_dummy": 0, "busse_optimize": False}

        # 1. Timing and gradients: a constant train at the maximum angle, as
        #    many pulses as the Busse train, at the centre and edge views.
        bounding = self.app(
            system,
            **protocol.arguments
            | one_train
            | extremes(a, "y", "z")
            | {
                "flip_modulation": "constant",
                "refocusing_angle_deg": a["busse_maximum_angle_deg"],
                "etl": a["etl"] + a["busse_startup_echoes"],
                "busse_effective_te": None,
            },
        )
        tr = bounding.definitions["TR"][0]

        # 2. Effective TE and RF energy: the Busse solve, without the fit, on
        #    the centre view alone.
        centre = {"ry": a["n_y"], "rz": a["n_z"], "n_acs_y": 0, "n_acs_z": 0}
        solved = self.app(system, **protocol.arguments | one_train | centre)
        te = solved.definitions["EffectiveEchoTime"][0]
        rms = np.sqrt(np.mean(np.square(solved.definitions["RefocusingFlipAngles"])))

        # The scan time, counted: whole trains of views, plus dummies.
        calibrating, imaging = pp.count_cartesian_plane_sampling(
            (a["n_y"], a["n_z"]),
            (a["ry"], a["rz"]),
            (a["n_acs_y"], a["n_acs_z"]),
            elliptical=True,
            train_length=a["etl"],
        )
        trains = -(-(calibrating + imaging) // a["etl"])
        dummies = pp.sequences.steady_state_dummies(tr, 90.0)

        return Evaluation(
            protocol.replace({UIParam.TE: te, UIParam.TR: tr}),
            (dummies + trains) * tr,
            rf_layout=echo_train_layout(bounding, [a["etl"]], [tr], rms_deg=[rms]),
            grad_layout=GradLayout.of(
                [grad_repetition(bounding, "train", tr, control=UIParam.TR)]
            ),
            sequence=bounding,
            echo_spacing=bounding.definitions["EchoSpacing"][0],
        )


plugin = Fse3D()

# %%
# How fast
# --------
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
# Tens of milliseconds instead of seconds, for a protocol whose scan lasts
# more than half an hour: two short designs and some arithmetic, where the
# fitted train took seconds and the scan would take far longer.
#
# Are the approximations right?
# -----------------------------
#
# Approximating is only allowed if the preview tells the truth, or errs on
# the safe side. Check each piece against the scan ``generate()`` writes. A
# smaller protocol keeps the full design short enough for this page: 96 by
# 64 views, 32 echoes per train.
import tempfile
from pathlib import Path

request = {
    UIParam.NY: 96,
    UIParam.NSLICES: 64,
    UIParam.ETL: 32,
    UIParam.TE: TEPreset.MINIMUM.value,
}
folder = Path(tempfile.mkdtemp())
validation, files = plugin.design(system, request, folder)
scan = pp.Sequence()
scan.read(folder / files[-1])

played = np.asarray(scan.definitions["RefocusingFlipAngles"])
print(
    f"scan time: evaluate {validation.duration:.2f} s, scan {scan.duration()[0]:.2f} s"
)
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
# train. The effective TE is where the approximation shows: the fit reshapes
# the signal along the train, and moves the contrast-equivalent TE by a few
# milliseconds. The operator sees the solve's. That is the price of a fast
# preview here; to show the fitted TE, ``evaluate()`` would have to fit, or
# fetch the fitted train from a cache a warm design server keeps.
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
# The fit moves the angles a little and keeps their energy within the
# solve's, so the SAR the scanner previews is never below what plays. The
# largest angle is the maximum the operator typed in both.
#
# %%
# Your turn
# ---------
#
# The constant train is designed at the centre and edge views only. Design
# it again at the views of a full train (drop ``extremes``) and compare the
# largest gradient of the two with ``seq.waveforms()``. Which one bounds the
# scan's nerve stimulation, and why is the cheaper one enough?
#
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
# As a spec
# ---------
#
# .. code-block:: text
#
#    Write a pulserver plugin for pypulseqpp's fse3d with a fitted Busse train
#    (flip_modulation="busse", busse_optimize=True). Expose TE (effective,
#    Minimum preset), TR, the Busse maximum angle as FLIP, ETL, ny and the
#    partitions. In evaluate(), never fit: design a constant train at the
#    Busse maximum angle with etl + startup echoes, at the centre and edge
#    views (pulserver.tools.extremes), for TR, echo spacing, gradient layout
#    and the representative sequence; take the effective TE and the RMS
#    refocusing angle from the unfitted solve on the centre view; count the
#    scan time from count_cartesian_plane_sampling. Check TR and scan time
#    against generate() exactly, and that the scan's RMS angle does not
#    exceed the preview's.
