"""
==========================================
Evaluation tools on a 3D gradient echo
==========================================

This tour writes the ``evaluate()`` of a 3D gradient echo with
:doc:`pulserver.tools </api/tools>` and the layouts of :doc:`pulserver.design </api/design>`, and checks
each value against the whole scan.

**Learning objectives**

- Design only the centre and edge views of a 3D encoding.
- Read the achieved TE, TR, bandwidth and slice thickness from that design.
- State the RF and gradient layouts of the scan from one repetition.
- Count the scan time without designing the scan.

**Prerequisites:** lessons 2 and 3 of the :doc:`course </examples/course>`.

The sequence is pypulseqpp's ``gre3d``, one view per TR. ``evaluate()``
designs the centre and edge views of both encoding axes; the timings and
layouts follow from them, the scan time from a count.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# sphinx_gallery_end_ignore
import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre3D_sequence import gre3d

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
# The sequence samples only the centre and outermost lines of each encoding
# axis where ``ry`` is half the matrix, with no calibration lines and no partial
# Fourier. The design plays a few TRs with every timing and the largest
# encodes.
one = dict(args)
one["n_dummy"] = 0
one["ry"] = max(1, args["n_y"] // 2)
one["n_acs_y"] = 0
one["partial_fourier_y"] = 1.0
one["rz"] = max(1, args["n_z"] // 2)
one["n_acs_z"] = 0
one["partial_fourier_z"] = 1.0
print({key: one[key] for key in ("ry", "rz", "n_acs_y", "n_acs_z")})

whole = dict(args)
whole["n_dummy"] = 0
edges = gre3d(system, **one)
full = gre3d(system, **whole)
print(f"edge views: {len(edges.block_events)} blocks")
print(f"whole scan: {len(full.block_events)} blocks")

# %%
# Achieved values
# ---------------
#
# TE and TR are the ``TE`` and ``TR`` definitions of the design. The receiver
# bandwidth is :func:`~pulserver.tools.readout_bandwidth`, the inverse of the
# dwell time of the first ADC event, and :func:`~pulserver.tools.pixel_bandwidth`
# the inverse of its window. The slice thickness of a 3D sequence is the ``z``
# of its ``FOV`` over the ``z`` of its ``Matrix``. All hold for every TR.
from pulserver.tools import pixel_bandwidth, readout_bandwidth

for name, seq in (("edge views", edges), ("whole scan", full)):
    te, tr = seq.definitions["TE"][0], seq.definitions["TR"][0]
    thickness = seq.definitions["FOV"][2] / seq.definitions["Matrix"][2]
    print(
        f"{name}: TE {te * 1e3:.3f} ms, TR {tr * 1e3:.3f} ms, "
        f"bandwidth {readout_bandwidth(seq):.0f} Hz, "
        f"pixel bandwidth {pixel_bandwidth(seq):.1f} Hz, "
        f"slice thickness {thickness * 1e3:.2f} mm"
    )

# %%
# RF layout
# ---------
#
# :meth:`RfLayout.from_sequence <pulserver.design.RfLayout.from_sequence>` takes the pulses of the
# first TR. Every TR plays the same pulse, so this is the scan's layout.
from pulserver.design import RfLayout

for name, seq in (("edge views", edges), ("whole scan", full)):
    layout = RfLayout.from_sequence(seq)
    print(
        f"{name}: {len(layout.instances.definition)} pulse per "
        f"{layout.period * 1e3:.3f} ms, amplitude {layout.instances.amplitude.tolist()}"
    )

# %%
# Gradient layout
# ---------------
#
# :meth:`GradRepetition.from_sequence <pulserver.design.GradRepetition.from_sequence>` picks the
# repetition of most gradient energy. The edge views play the largest
# encodes, so the edge design finds the scan's heaviest TR.
from pulserver.design import GradRepetition

tr = edges.definitions["TR"][0]
heaviest = {
    name: GradRepetition.from_sequence(seq, "main", tr)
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
# Dummies, then one TR per view. :func:`~pulserver.tools.dummy_count` gives the
# dummy count at this TR and flip angle; the view count comes from
# pypulseqpp's sampling function, as in ``gre3d``.
from pulserver.tools import dummy_count

calibrating, imaging = pp.count_cartesian_plane_sampling(
    (args["n_y"], args["n_z"]),
    (args["ry"], args["rz"]),
    (args["n_acs_y"], args["n_acs_z"]),
    elliptical=args["elliptical_sampling"],
)
scan_time = (dummy_count(args, tr) + calibrating + imaging) * tr
designed = gre3d(system, **args).duration()[0]
print(f"counted {scan_time:.3f} s, designed {designed:.3f} s")
