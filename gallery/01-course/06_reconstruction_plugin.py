"""
=================================
6. MRD data received by the recon
=================================

The scanner sends raw data as an ISMRMRD (MRD) stream: a header, then one
*acquisition* per readout. It knows little about your sequence, so pulserver
fills in the rest from the design before your recon plugin sees a readout.
You write a plugin that only shows what arrives; lesson 7 reconstructs.

**Learning objectives**

- Read an MRD stream as the scanner sends it.
- See what pulserver fills in: the header's encoding, and each readout's
  counters and flags.
- Write a plugin that processes each readout and receives sorted k-space per
  slice.
- Map Gadgetron's pieces to pulserver's.

Previous: :doc:`05_fse_evaluate`. Next: :doc:`07_recon_plugin`.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

# The series has no noise scan; the plugin's note about it is not part of the
# lesson.
logging.disable(logging.WARNING)
# sphinx_gallery_end_ignore

# %%
# Simulated series
# ----------------
#
# ``gre2d`` at 64 x 64, played by :func:`~pulserver.virtual.simulate` on two
# ellipses and four coils. :func:`~pulserver.virtual.write_series` writes what the
# scanner sends: an MRD file naming the design.
import tempfile
from pathlib import Path

import ismrmrd
import numpy as np

from pulserver import virtual
from pulserver.protocol import UIParam, format_values, parse_listing

system = """[Limits]
B0: 3.0
max_grad: 40
grad_unit: mT/m
max_slew: 150
slew_unit: T/m/s
[Limits End]
"""
store = Path(tempfile.mkdtemp())
console = virtual.Console(plugins=[], limits=system, store=store)
listing = console.design("list", "gre2d")["reply"]
entries = parse_listing(listing[listing.index("[Protocol]") :])
values = {key: entry.value for key, entry in entries.items()}
values.update({UIParam.NX: 64, UIParam.NY: 64})
generated = console.design("generate", "gre2d", format_values(values, entries))
scan, design = generated["scan"], generated["design"]
sequence = store / scan / design / "sequence.seq"

phantom = virtual.Phantom(
    [
        virtual.Ellipse((0.0, 0.0, 0.0), (0.08, 0.06), t1=0.8, t2=0.08),
        virtual.Ellipse(
            (0.03, 0.01, 0.0), (0.015, 0.015), intensity=-0.5, t1=0.8, t2=0.08
        ),
    ],
    coils=4,
)
series = store / "series.h5"
readouts = virtual.simulate(sequence, phantom.tissue(2e-3))
print(virtual.write_series(series, scan, design, readouts), "readouts")

# %%
# Raw data
# --------
#
# Opened with ``ismrmrd``, as Gadgetron sees it:
dataset = ismrmrd.Dataset(str(series), "dataset")
header = ismrmrd.xsd.CreateFromDocument(dataset.read_xml_header())
received = [
    dataset.read_acquisition(i) for i in range(dataset.number_of_acquisitions())
]
dataset.close()


# sphinx_gallery_start_ignore
def describe(acquisition):
    """The fields of an acquisition header a reconstruction sorts by."""
    flags = [
        name.removeprefix("ACQ_")
        for name in dir(ismrmrd)
        if name.startswith("ACQ_") and acquisition.isFlagSet(getattr(ismrmrd, name))
    ]
    return (
        f"line {acquisition.idx.kspace_encode_step_1}, "
        f"slice {acquisition.idx.slice}, "
        f"echo sample {acquisition.center_sample}, flags {flags}"
    )


# sphinx_gallery_end_ignore

matrix = header.encoding[0].encodedSpace.matrixSize
print(f"header: encoded matrix {matrix.x} x {matrix.y}")
print("readout 1: ", describe(received[0]))
print("readout 64:", describe(received[-1]))

# %%
# No matrix, and every readout is line 0 of slice 0: they cannot be sorted.
#
# Header enrichment
# -----------------
#
# The sequence's labels (``LIN``, ``SLC``, ...) say what each readout
# encodes, and its definitions give matrix and field of view. The proxy copies
# them into the stream from the design. The same functions, run here:
from pulserver.proxy import SequenceTable, enrich_acquisition, enrich_header

table = SequenceTable.read(sequence)
enrich_header(header, table)
for row, acquisition in enumerate(received):
    enrich_acquisition(acquisition, table, row)

matrix = header.encoding[0].encodedSpace.matrixSize
print(f"header: encoded matrix {matrix.x} x {matrix.y}")
print("readout 1: ", describe(received[0]))
print("readout 64:", describe(received[-1]))

# %%
# The header holds the matrix, 128 samples (2x oversampled) by 64 lines; each
# readout its line, echo sample and flags. The last-in-slice flag closes the
# slice.
#
# Line order before and after:

# sphinx_gallery_start_ignore
from figure_style import MUTED, PAGE_WIDTH, SERIES

before = np.zeros(len(received))
after = [acquisition.idx.kspace_encode_step_1 for acquisition in received]
fig, axes = plt.subplots(
    1, 2, figsize=(PAGE_WIDTH, 0.38 * PAGE_WIDTH), sharex=True, sharey=True
)
for ax, lines, title in zip(
    axes, (before, after), ("as the scanner sends it", "after pulserver"), strict=True
):
    ax.plot(lines, ".", ms=4, color=SERIES[0])
    ax.set_title(title)
    ax.set_xlabel("readout, in arrival order")
axes[0].set_ylabel("k-space line")
axes[1].annotate(
    "LAST_IN_SLICE",
    (len(after) - 1, after[-1]),
    (len(after) * 0.35, 58),
    color=MUTED,
    arrowprops={"arrowstyle": "->", "color": MUTED},
)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Any acquisition order, interleaved slices included, is sorted by the
# counters.
#
# An empty recon plugin
# ---------------------
#
# A recon plugin works like a Gadgetron chain:
#
# 1. Each readout passes through the **gadgets**, per-readout steps such as
#    prewhitening. A gadget returns the samples to keep, or ``None``.
# 2. pulserver places the readout in k-space by its counters. When the
#    ``triggers`` flag arrives, here ``LAST_IN_SLICE``, it calls ``recon``
#    with the slice's k-space.
#
# This plugin's gadget collects the lines seen; its ``recon`` prints what it
# receives. Each stream runs on a fresh copy of the plugin, so results are
# kept outside it, in ``kept``:
from pulserver import recon
from pulserver.mrd import AcquisitionFlag

kept = []


class CountLines(recon.Gadget):
    def __init__(self):
        self.lines = set()

    def __call__(self, acquisition, data):
        self.lines.add(acquisition.idx.kspace_encode_step_1)
        return data  # the samples, unchanged


class ShowWhatArrives(recon.ReconPlugin):
    def __init__(self):
        super().__init__(
            gadgets=[CountLines()],
            triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
        )

    def recon(self, context, branch, data):  # noqa: ARG002
        buffer = data.data
        print(f"branch {branch!r}: {len(self.gadgets[0].lines)} lines seen")
        print(f"k-space: {buffer.kspace.shape}, axes {buffer.axes}")
        print(f"image to return: {buffer.image_shape}")
        kept.append(buffer.kspace)
        return None


# %%
# :meth:`~pulserver.recon.ReconPlugin.reconstruct_file` runs a recorded series through the
# plugin, enriching it from the ``store`` as the proxy does:
plugin = ShowWhatArrives()
outputs = plugin.reconstruct_file(str(series), store=str(store))

# %%
# ``recon`` ran once, at the 64th readout: k-space as coils, lines, samples,
# and a 64 x 64 image matrix. One panel per coil:

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 4, figsize=(PAGE_WIDTH, 0.3 * PAGE_WIDTH))
for coil, ax in enumerate(axes):
    ax.imshow(np.log1p(np.abs(kept[0][coil]) * 1e3), cmap="gray", aspect="auto")
    ax.set_title(f"coil {coil + 1}")
    ax.set_axis_off()
plt.show()
# sphinx_gallery_end_ignore

# %%
# Comparison with Gadgetron
# -------------------------
#
# The pieces map one to one:
#
# .. list-table::
#    :header-rows: 1
#
#    * - Gadgetron
#      - pulserver
#    * - A Python gadget looping over ``connection``
#      - A :class:`~pulserver.recon.Gadget` in ``gadgets``, called per readout
#    * - ``AcquisitionAccumulateTriggerGadget``, ``trigger_dimension``
#      - ``triggers={branch: flag}``
#    * - ``BucketToBufferGadget``, ``N_dimension`` and ``S_dimension``
#      - ``axes`` and ``merge``
#    * - ``buffer.data``, ``buffer.ref``
#      - ``data.data``, ``data.ref``
#    * - The XML chain
#      - The plugin's constructor
#    * - ``connection.send(image)``
#      - ``return recon.ReconResult(image)``
#    * - ``gadgetron_ismrmrd_client``
#      - ``plugin.reconstruct_file(...)`` here, the proxy on a scanner
#
# In Gadgetron the scanner's sequence writes the counters; here pulserver
# writes them from your Pulseq labels.
#
# Task statement
# --------------
#
# .. code-block:: text
#
#    Record a 64 x 64 gre2d series on pulserver's virtual scanner with a
#    four-coil phantom. Print the MRD header's encoded matrix and the line,
#    slice, echo sample and flags of the first and last readout, before and
#    after enrichment from the design. Then write a pulserver ReconPlugin
#    triggered on LAST_IN_SLICE, with a gadget that collects the lines seen,
#    whose recon prints the k-space shape, axes and image shape it receives
#    and returns nothing; run it on the series with the design store.
