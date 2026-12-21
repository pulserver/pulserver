"""
====================================
1. First scan on the virtual scanner
====================================

Run an acquisition and reconstruction on a digital phantom using the shipped
``gre2d`` sequence and ``pics`` reconstruction plugins. The same sequence
design and reconstruction interfaces are used on a physical scanner. In
subsequent lessons, you will implement the plugins that supply these steps.

**Learning objectives**

- Inspect and edit a scanner protocol, distinguishing requested and achieved values.
- Generate a design and reconstruct the simulated raw data.
- Identify the acquisition and reconstruction steps implemented by plugins.

Next: :doc:`02_three_hooks`, where you write the sequence plugin yourself.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

# The vials exam has no noise scan; the reconstruction's note about it is not
# part of the lesson.
logging.disable(logging.WARNING)
# sphinx_gallery_end_ignore

# %%
# The virtual scanner
# -------------------
#
# The :class:`~pulserver.virtual.Console` exposes the scanner workflow in
# Python. Calling each operation explicitly clarifies the role of the
# sequence and reconstruction plugins. On a physical scanner, the interpreter
# coordinates these operations automatically.
#
# The scanner limits specify the magnetic field strength, gradient amplitude
# and slew rate, and the RF, gradient, ADC and block rasters (respectively
# 2, 4, 2 and 4 µs for this GE scanner). These are the parameters of
# :class:`pypulseqpp.Opts` provided by the interpreter
# (:doc:`/user-guide/scanner-limits`). The design store contains the
# generated sequence designs.
import tempfile
from pathlib import Path

import numpy as np

from pulserver import virtual

system = """[Limits]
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
store = Path(tempfile.mkdtemp())
console = virtual.Console(plugins=[], limits=system, store=store, recon_plugins=[])

# %%
# 1. Protocol
# -----------
#
# When a sequence is selected, the console obtains its protocol listing:
# one line per parameter, with the type, value, range and unit.
from pulserver.protocol import UIParam, format_values, parse_listing, parse_validation

listing = console.design("list", "gre2d")["reply"]
block = listing[listing.index("[Protocol]") :]
print("\n".join(block.splitlines()[:12]) + "\n...")

# %%
# 2. Editing a value
# ------------------
#
# The operator prescribes a 64 x 64 matrix. The validation reply reports
# whether the protocol was accepted, the estimated scan time and the resolved
# values of any parameters that changed during evaluation. In this example,
# the receiver bandwidth changes.
entries = parse_listing(block)
values = {key: entry.value for key, entry in entries.items()}
values.update({UIParam.NX: 64, UIParam.NY: 64})
request = format_values(values, entries)

validation = parse_validation(
    console.design("validate", "gre2d", request)["reply"], entries
)
print(f"valid: {validation.valid}, scan time {validation.duration:.1f} s")
for key, value in validation.values.items():
    if value != values[key]:
        print(f"{key}: requested {values[key]}, achieved {value}")

# %%
# 3. Sequence design
# ------------------
#
# When the operator starts the scan, pulserver generates and checks the
# sequence, converts it to the scanner's IR representation and stores the
# Pulseq sequence and IR cache.
generated = console.design("generate", "gre2d", request)
scan, design = generated["scan"], generated["design"]
print(generated["reply"])
print(sorted(path.name for path in (store / scan / design).iterdir()))

# %%
# 4 to 6. Scan and reconstruction
# -------------------------------
#
# This exam uses a phantom with seven water vials and one fat vial, acquired
# with the body coil. A localizer depicts the vial positions.
#
# The virtual interpreter executes the design; pulserver enriches the raw
# data, and the ``pics`` plugin reconstructs them. The output images are
# returned as DICOM.
import base64
import io

import pydicom

localizer = [
    pydicom.dcmread(io.BytesIO(f)) for f in console.start_exam("vials", coil="body")
]

received = []
status = console.scan(
    design,
    rotation=np.eye(3),
    centre_mm=(0.0, 0.0, 0.0),
    emit=received.append,
    recon="pics",
)
images = [
    pydicom.dcmread(io.BytesIO(base64.b64decode(item["dicom"])))
    for item in received
    if "dicom" in item
]
print(f"status {status}, {len(images)} image of {images[0].pixel_array.shape}")

# sphinx_gallery_start_ignore
from figure_style import MUTED, PAGE_WIDTH, SERIES

fig, axes = plt.subplots(1, 2, figsize=(0.8 * PAGE_WIDTH, 0.42 * PAGE_WIDTH))
for ax, image, title in zip(
    axes,
    (localizer[0], images[0]),
    ("the phantom (localizer)", "your scan: gre2d + pics"),
    strict=True,
):
    # Both drawn in millimetres from the image position, so the two fields of
    # view line up.
    x0, y0 = (float(v) for v in image.ImagePositionPatient[:2])
    dy, dx = (float(v) for v in image.PixelSpacing)
    extent = (x0, x0 + image.Columns * dx, y0 + image.Rows * dy, y0)
    ax.imshow(image.pixel_array, cmap="gray", extent=extent)
    ax.set_xlim(-128, 128)
    ax.set_ylim(128, -128)
    ax.set_title(title)
    ax.set_axis_off()
plt.show()
# sphinx_gallery_end_ignore

# %%
# The image reconstructed from simulated raw data has a 64 x 64 matrix and
# the prescribed 220 mm field of view. The localizer has a wider field of view.
#
# Summary
# -------
#
# The later lessons develop the individual acquisition and reconstruction steps:

# sphinx_gallery_start_ignore
from matplotlib.patches import FancyBboxPatch

steps = [
    ("1. protocol", "list", "lesson 2"),
    ("2. edit", "validate", "lesson 3"),
    ("3. checks +\nconversion", "generate", "lesson 4"),
    ("4. scanner\nplays", "scan", "lesson 4"),
    ("5. raw data\nlabelled", "scan", "lesson 6"),
    ("6. recon", "scan", "lesson 7"),
]
fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 1.9))
ax.set_xlim(0, 6 * 17)
ax.set_ylim(0, 22)
ax.set_axis_off()
for i, (title, call, lesson) in enumerate(steps):
    x = i * 17 + 1
    colour = SERIES[0] if i < 3 else SERIES[2]
    ax.add_patch(
        FancyBboxPatch(
            (x, 6),
            14,
            13,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            fc=colour + "1f",
            ec=colour,
            lw=1.2,
        )
    )
    ax.text(x + 7, 15.5, title, ha="center", va="top", fontsize=10, color=colour)
    ax.text(x + 7, 8, call, ha="center", fontsize=8.5, color=MUTED, family="monospace")
    ax.text(x + 7, 1.5, lesson, ha="center", fontsize=9.5, color=MUTED, style="italic")
    if i < 5:
        ax.annotate(
            "",
            (x + 16.3, 12.5),
            (x + 14.7, 12.5),
            arrowprops={"arrowstyle": "-|>", "color": MUTED},
        )
plt.show()
# sphinx_gallery_end_ignore

# %%
# - Lessons 2 and 3: implement a sequence plugin and its protocol evaluation (steps 1 and 2).
# - Lesson 4: inspect the IR cache and the sequence executed by the scanner (steps 3 and 4).
# - Lessons 6 to 8: process the raw data and implement a reconstruction plugin (steps 5 and 6).
#
# Task statement
# --------------
#
# .. code-block:: text
#
#    Repeat the acquisition with weaker gradients (40 mT/m, 150 T/m/s) on
#    the 3 T virtual scanner: list the
#    shipped gre2d protocol, set a 64 x 64 matrix, generate the design, and
#    scan it on the vials phantom in the body coil with the pics
#    reconstruction. Show the localizer next to the image.

# %%
# API reference
# -------------
#
# - :doc:`/api/virtual` for the virtual scanner, phantom and coils.
# - :doc:`/api/design` and :doc:`/api/protocol` for the plugin and protocol interfaces developed in the next lessons.
