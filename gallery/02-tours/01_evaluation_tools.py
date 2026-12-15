"""
==========================================
Evaluation tools on a 3D gradient echo
==========================================

This tour writes the ``evaluate()`` of a 3D gradient echo with the tools of
:mod:`pulserver.tools` and the layout constructors of :mod:`pulserver.design`,
and checks each value against the design of the whole scan.

**Prerequisites:** lessons 2 and 3 of the :doc:`course </examples/course>`.

The sequence is pypulseqpp's ``gre3d``, one phase- and partition-encode view
per TR. ``evaluate()`` designs the centre and edge views of both encoding
axes; the TR, TE, bandwidth, RF and gradient layouts of the scan follow from
that design, and the scan time from a count of the views.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# sphinx_gallery_end_ignore
import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre3D_sequence import gre3d

system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
args = {
    "flip_angle_deg": 12.0,
    "n_x": 128,
    "n_y": 64,
    "n_z": 32,
    "fov_z": 0.064,
    "ry": 1,
    "rz": 1,
    "n_acs_y": 0,
    "n_acs_z": 0,
    "elliptical_sampling": False,
}

# %%
# Edge views
# ----------
#
# :func:`~pulserver.tools.edge_arguments` returns the arguments that make the
# sequence function sample, on each listed encoding axis, the centre line and
# the outermost line: an undersampling factor of half the matrix, no
# calibration lines and no partial Fourier. Merged over the prescription, they
# design a few TRs that hold every timing of the scan and its largest
# encodes.
from pulserver.tools import edge_arguments

one = {"n_dummy": 0} | edge_arguments(args, "y", "z")
print(one)

edges = gre3d(system, **(args | one))
full = gre3d(system, **(args | {"n_dummy": 0}))
print(f"edge views: {len(edges.block_events)} blocks")
print(f"whole scan: {len(full.block_events)} blocks")

# %%
# Achieved values
# ---------------
#
# :func:`~pulserver.tools.achieved` reads back, from the designed sequence,
# the TE, TR, bandwidth and slice thickness a plugin declares;
# :func:`~pulserver.tools.pixel_bandwidth` is the inverse of the first
# readout's ADC window. Both are properties of one TR, so the edge design
# gives the values of the whole scan.
from pulserver.tools import pixel_bandwidth

for name, seq in (("edge views", edges), ("whole scan", full)):
    te, tr = seq.definitions["TE"][0], seq.definitions["TR"][0]
    print(
        f"{name}: TE {te * 1e3:.3f} ms, TR {tr * 1e3:.3f} ms, "
        f"pixel bandwidth {pixel_bandwidth(seq):.1f} Hz"
    )

# %%
# RF layout
# ---------
#
# :meth:`RfLayout.of <pulserver.design.RfLayout.of>` takes the pulses of one
# TR, the window of the sequence's ``TR`` definition from its start, and the
# TR as the period. Every TR of this sequence plays the same pulse at the same
# amplitude, so the layout of the edge design is the layout of the scan.
from pulserver.design import RfLayout

for name, seq in (("edge views", edges), ("whole scan", full)):
    layout = RfLayout.of(seq)
    print(
        f"{name}: {len(layout.instances.definition)} pulse per "
        f"{layout.period * 1e3:.3f} ms, amplitude {layout.instances.amplitude.tolist()}"
    )

# %%
# Gradient layout
# ---------------
#
# :meth:`GradRepetition.of <pulserver.design.GradRepetition.of>` picks, among
# the repetitions of a sequence, the one of most gradient energy, and states
# it with its period. The scan's heaviest TR plays the largest phase and
# partition encodes, which are those of the edge views; the edge design
# finds the same repetition without designing the others.
from pulserver.design import GradRepetition

tr = edges.definitions["TR"][0]
heaviest = {
    name: GradRepetition.of(seq, "main", tr)
    for name, seq in (("edge views", edges), ("whole scan", full))
}
for name, repetition in heaviest.items():
    peak = np.abs(repetition.shape.gradient).max(axis=0) / system.gamma * 1e3
    print(f"{name}: peak |G| x, y, z = {np.round(peak, 2).tolist()} mT/m")

# sphinx_gallery_start_ignore
from figure_style import PAGE_WIDTH, SERIES

fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 0.3 * PAGE_WIDTH), sharey=True)
for (name, repetition), color in zip(heaviest.items(), SERIES, strict=False):
    shape = repetition.shape
    for axis, ax in zip("xyz", axes, strict=True):
        index = "xyz".index(axis)
        ax.plot(
            shape.time * 1e3,
            shape.gradient[:, index] / system.gamma * 1e3,
            color=color,
            label=name,
            ls="-" if name == "edge views" else "--",
        )
        ax.set_title(f"G{axis}")
        ax.set_xlabel("time (ms)")
axes[0].set_ylabel("mT/m")
axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
plt.show()
# sphinx_gallery_end_ignore

# %%
# Scan time
# ---------
#
# The scan plays the dummies, then one TR per view.
# :func:`~pulserver.tools.dummies` is the number of dummy TRs the sequence
# function plays before acquiring, at this TR and flip angle; the views come
# from pypulseqpp's sampling count, the function ``gre3d`` samples with.
# ``dummies`` reads ``n_dummy`` and ``flip_angle_deg`` from the arguments, so
# they hold the flip angle the scan plays.
from pulserver.tools import dummies

calibrating, imaging = pp.count_cartesian_plane_sampling(
    (args["n_y"], args["n_z"]),
    (args["ry"], args["rz"]),
    (args["n_acs_y"], args["n_acs_z"]),
    elliptical=args["elliptical_sampling"],
)
scan_time = (dummies(args, tr) + calibrating + imaging) * tr
designed = gre3d(system, **args).duration()[0]
print(f"counted {scan_time:.3f} s, designed {designed:.3f} s")
