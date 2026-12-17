"""
=================================
6. MRD data received by the recon
=================================

The scanner sends raw data as an ISMRMRD (MRD) stream: a header followed by one
*acquisition* per readout. Pulserver enriches this stream with information from
the Pulseq sequence before it reaches your reconstruction plugin. In this lesson,
you inspect the stream and learn how to group readouts into reconstruction units.
Lesson 7 uses these units to reconstruct images.

**Learning objectives**

- Read an MRD stream as the scanner sends it.
- See what pulserver fills in: the header's encoding, and each readout's
  counters and flags.
- Write a plugin that processes each readout and receives sorted k-space per
  slice.
- Control which readouts belong to the same reconstruction unit using ``axes`` and ``merge``.
- Run a reconstruction plugin offline on a recorded series.

Previous: :doc:`05_fse_evaluate`. Next: :doc:`07_recon_plugin`.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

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
from pypulseqpp import sequences

from pulserver import virtual
from pulserver.protocol import UIParam, format_values, parse_listing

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

# The noise prescan's readouts lead the stream; the first line follows them.
first_line = sequences.NOISE_READOUTS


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
for index in (0, first_line, len(received) - 1):
    print(f"readout {index + 1}:", describe(received[index]))

# %%
# The stream holds the noise prescan's readouts, then the 64 lines. No
# matrix, and every readout is line 0 of slice 0: they cannot be sorted.
#
# Header enrichment
# -----------------
#
# The sequence's labels (``LIN``, ``SLC``, ...) say what each readout
# encodes, and its definitions give matrix and field of view. The proxy copies
# them into the stream from the design. For illustration, we call the proxy's
# low-level enrichment functions directly to compare the original and enriched
# streams. In practice this is automatic: a reconstruction plugin receives
# the enriched stream and should not call these functions itself.
from pulserver.proxy import SequenceTable, enrich_acquisition, enrich_header

table = SequenceTable.read(sequence)
enrich_header(header, table)
for row, acquisition in enumerate(received):
    enrich_acquisition(acquisition, table, row)

matrix = header.encoding[0].encodedSpace.matrixSize
print(f"header: encoded matrix {matrix.x} x {matrix.y}")
for index in (0, first_line, len(received) - 1):
    print(f"readout {index + 1}:", describe(received[index]))

# %%
# The header holds the matrix, 128 samples (2x oversampled) by 64 lines; each
# readout its line, echo sample and flags. The noise prescan's readouts are
# flagged as noise measurements. The last-in-slice flag closes the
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
# The encoding counters determine where a readout is placed in k-space,
# independently of its arrival order.
#
# Inspecting a reconstruction unit
# ---------------------
#
# A reconstruction plugin can be organized as a chain of processing steps:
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

# %%
# Plugin file
# -----------
#
# To use a reconstruction plugin on the scanner, save its class and imports in
# a Python file, for example ``recon/show_data.py``, and add a module-level instance:
#
# .. code-block:: python
#
#    PLUGIN = ShowWhatArrives()
#
# The proxy loads the plugin selected by name, independently of the sequence
# plugin. Additional dependencies go in the :ref:`site-packages` directory.
# See :doc:`/user-guide/running` for starting the proxy.
#

# %%
# Reconstruction units
# --------------------
#
#
# A reconstruction unit is a group of readouts processed together by the
# ``recon`` hook (:doc:`/explanations/reconstruction`). By default, different
# values of image counters, such as slice, contrast and repetition, belong to
# separate units. Use ``axes`` to retain a counter as a dimension of one unit,
# or ``merge`` to place readouts with different values of that counter in the
# same k-space. A unit closes when its branch's trigger flag has arrived at
# every required position along these counters (:ref:`reconstruction-units`).
# Open units are also processed at the end of the stream.
#
# With ``recon_in_worker = True``, ``recon`` runs in a worker thread, one unit at a
# time in closing order, while later readouts keep arriving. At most
# ``RECON_BACKLOG`` closed units wait. An exception in ``recon`` stops the stream
# there and drops the units behind it.
#
# .. list-table::
#    :header-rows: 1
#
#    * - Argument
#      - Sets
#    * - ``gadgets``
#      - :class:`~pulserver.recon.Gadget` steps run over each readout before it is placed
#    * - ``triggers``
#      - ``{branch: flag}``: the :class:`~pulserver.mrd.AcquisitionFlag` closing a unit, combined with ``\|``. The first branch receives every readout not routed elsewhere. ``{"imaging": LAST_IN_MEASUREMENT}`` by default
#    * - ``axes``
#      - Counters that become axes of a unit instead of separating units
#    * - ``merge``
#      - Counters whose readouts fill one k-space, such as the echo-train position (``contrast``, ``ECO``); the unit waits for its flag at each value
#    * - ``require_flags``, ``reject_flags``
#      - Flags an acquisition must all carry; flags any one of which excludes it
#    * - ``buffered``
#      - ``False``: readouts are not placed; read ``data.acquisitions``; a unit closes at its first flag
#
#
# ``recon`` receives the unit as a :class:`~pulserver.recon.ReconData`:
#
# .. list-table::
#    :header-rows: 1
#
#    * - Attribute
#      - Holds
#    * - ``data``
#      - Imaging k-space, a :class:`~pulserver.recon.ReconBuffer`, or ``None``
#    * - ``ref``
#      - Calibration k-space, laid out as ``data`` but only over the lines it covers, from ``ref.origin`` on the grid of ``data``; or ``None``
#    * - ``counters``
#      - Image counters not in ``axes``, by MRD name
#    * - ``waveforms``
#      - Waveforms received since the previous unit closed
#    * - ``acquisitions``
#      - Every readout of the unit, in arrival order
#
#
# ``IS_PARALLEL_CALIBRATION`` readouts go to ``ref``,
# ``IS_PARALLEL_CALIBRATION_AND_IMAGING`` to both, ``IS_PHASECORR_DATA`` to neither
# unless also calibration.
#

# %%
# For example, suppose four Cartesian readouts encode distinct phase-encoding
# lines, acquired at alternating echo positions. The MRD ``contrast`` counter
# identifies the echo position. This small artificial bucket lets us compare
# the grouping options without simulating another scan. It has no trigger
# flags, so all open units are processed at the end.
from types import SimpleNamespace

from pulserver.mrd import AcquisitionBucket

matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
echo_header = SimpleNamespace(
    encoding=[
        SimpleNamespace(
            encodedSpace=matrix,
            reconSpace=matrix,
            trajectory="cartesian",
            encodingLimits=SimpleNamespace(
                contrast=SimpleNamespace(minimum=0, maximum=1, center=1)
            ),
        )
    ],
    acquisitionSystemInformation=SimpleNamespace(receiverChannels=2),
)
echo_bucket = AcquisitionBucket.from_arrays(
    np.ones((4, 2, 8), dtype=np.complex64),
    labels={"kspace_encode_step_1": np.arange(4), "contrast": [0, 1, 0, 1]},
)


class InspectUnits(recon.ReconPlugin):
    def recon(self, context, branch, data):  # noqa: ARG002
        buffer = data.data
        filled = int(buffer.mask.any(axis=-1).sum())
        print(f"shape {buffer.kspace.shape}, acquired lines {filled}")


for grouping in ({}, {"axes": ("contrast",)}, {"merge": ("contrast",)}):
    print(grouping)
    InspectUnits(**grouping)(echo_bucket, recon.ReconContext.offline(echo_header))

# %%
# Without either option, the two echo positions yield two separate k-space
# arrays, each with two acquired lines. With ``axes``, the echo positions form
# an additional dimension of one array: this is useful for joint reconstruction.
# With ``merge``, they instead fill a single k-space with all four lines, as
# in an echo train whose different echoes sample different lines. Merging
# does not average data: a readout placed over another overwrites it.
#
# %%
# Plugin hooks
# ------------
#
#
# The runtime calls three hooks over one stream:
#
# .. list-table::
#    :header-rows: 1
#
#    * - Hook
#      - Called
#    * - :meth:`~pulserver.recon.ReconPlugin.startup`
#      - once, before any acquisition
#    * - :meth:`~pulserver.recon.ReconPlugin.recon`
#      - for each unit, as it closes
#    * - :meth:`~pulserver.recon.ReconPlugin.finish`
#      - once, after the last unit
#
#
# Only ``recon`` is required. :meth:`~pulserver.recon.ReconPlugin.receive`, not
# overridden, filters each acquisition by flags, runs the gadgets, adds it to
# the unit of the branch :meth:`~pulserver.recon.ReconPlugin.branch_for` names,
# and calls ``recon`` on closed units. Noise readouts get no branch; navigators
# get none unless ``triggers`` declares ``"navigator"``; the rest go to the first
# branch.
#
# .. code-block:: pycon
#
#    >>> import numpy as np
#    >>> import bartorch as bt
#    >>> import torch
#    >>> import pulserver.mrd as mrd
#    >>> import pulserver.recon as recon
#    >>> class DropNoise(recon.Gadget):
#    ...     def __call__(self, acquisition, data):
#    ...         noise = mrd.has_acquisition_flag(acquisition, "ACQ_IS_NOISE_MEASUREMENT")
#    ...         return None if noise else data
#    >>> class RootSumOfSquares(recon.ReconPlugin):
#    ...     def __init__(self):
#    ...         super().__init__(
#    ...             gadgets=[DropNoise()],
#    ...             triggers={"imaging": mrd.AcquisitionFlag.LAST_IN_SLICE},
#    ...         )
#    ...     def recon(self, context, branch, data):
#    ...         kspace = torch.from_numpy(data.data.kspace)
#    ...         image = bt.ifft(kspace, axes=(-2, -1))
#    ...         return recon.ReconResult(bt.rss(image, axes=0))
#    >>> PLUGIN = RootSumOfSquares()
#
#
#
# A :class:`~pulserver.recon.ReconResult` becomes an MRD image; the plugin
# builds no header. The field of view is the unit's encoding space; position,
# orientation and physiology stamps come from ``data.data.reference``, the
# readout nearest the k-space centre; the time stamp is the unit's earliest.
# ``reference=<acquisition>`` overrides the geometry source. The array is stored as
# returned, ``float32`` or ``complex64``, unscaled. ``dicom=True`` sends DICOM
# (:ref:`dicom-pixel-values`).
#
# Each series runs its own copy of ``PLUGIN``
# (:meth:`~pulserver.recon.ReconPlugin.spawn`); hooks reach gadgets through
# ``self.gadget(kind)``. ``context.exam``, an :class:`~pulserver.recon.ExamCache`,
# is shared across an exam; values reach the next series pickled, without their
# ``cleanup``. ``context.device`` is the series' GPU, such as ``"cuda:0"``, or ``None``.
# A child process started with ``spawn`` can run only functions from importable
# modules, not from the plugin file.
#

# %%
# .. _offline-reconstruction:
#
# Offline reconstruction
# ----------------------
#
#
# :meth:`~pulserver.recon.ReconPlugin.reconstruct_file` reconstructs an ISMRMRD HDF5 file
# in the calling process. A file saved by ``--save-data`` is already enriched. A
# raw file, such as ``pulserver scan --mrd raw.h5`` writes, is enriched first from
# its design, found in a store or given as its sequence file:
#
# .. code-block:: python
#
#    images = PLUGIN.reconstruct_file("raw.h5", store="designs")
#    images = PLUGIN.reconstruct_file("raw.h5", design="designs/scan/9c74a8aa28527cf231/sequence.seq")
#
#
# ``pulserver replay`` does the same from the command line
# (:ref:`series-replay`).
#
# Calling the plugin on an :class:`~pulserver.mrd.AcquisitionBucket` runs all
# hooks and returns the last output. The header needs only the encoded space and
# the receiver channels:
#
# .. code-block:: pycon
#
#    >>> from types import SimpleNamespace
#    >>> matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
#    >>> header = SimpleNamespace(
#    ...     encoding=[SimpleNamespace(encodedSpace=matrix, reconSpace=matrix)],
#    ...     acquisitionSystemInformation=SimpleNamespace(receiverChannels=2),
#    ... )
#    >>> bucket = mrd.AcquisitionBucket.from_arrays(
#    ...     np.ones((4, 2, 8), dtype=np.complex64),
#    ...     labels={"kspace_encode_step_1": np.arange(4)},
#    ... )
#    >>> result = PLUGIN(bucket, recon.ReconContext.offline(header))
#    >>> tuple(result.data.shape)
#    (4, 8)
#
#
#

# %%
# Further virtual scanner options
# -------------------------------
#
# The same recorded readouts can be sent to a running proxy using
# :func:`~pulserver.virtual.send_series`. The client names the scan, design and
# reconstruction plugin. To test a prescription in the physical coordinate
# system, give the phantom and simulator the same position and rotation used
# for design generation, and pass the prescription to the client.
#
# The :doc:`/user-guide/virtual-scanner` describes virtual acquisition, including
# oblique prescriptions, motion, gradient response, field offsets and water/fat
# phantoms. See :func:`~pulserver.virtual.simulate` and
# :class:`~pulserver.virtual.Phantom` for the simulation API.
#
# A :class:`~pulserver.virtual.Scan` can also release readouts in real time
# and generate gradient sound. For the phantom and sequence above:
#
# .. code-block:: python
#
#    import wave
#
#    virtual_scan = virtual.Scan(sequence, phantom.tissue(2e-3))
#    sample_rate = 44100
#    with wave.open("scan.wav", "wb") as audio:
#        audio.setnchannels(2)
#        audio.setsampwidth(2)
#        audio.setframerate(sample_rate)
#        for chunk in virtual_scan.chunks(speed=1.0, sample_rate=sample_rate):
#            audio.writeframes(np.round(32767 * chunk.sound.T).astype("<i2").tobytes())
#
# Without ``speed``, readouts are released as fast as they are simulated.
#

# %%
# Phantoms from BrainWeb and physiological field changes
# ------------------------------------------------------
#
# :class:`~pulserver.virtual.BrainWeb` is a head phantom: BrainWeb's normal
# brain, with in vivo relaxation times at the field strength, received by one
# coil or several. The model is downloaded on first use. Pass it to the scan as
# the phantom in place of the cubes above. A
# :class:`~pulserver.virtual.PhysiologicalField` adds a field offset common to
# the object, a sum of sinusoids of time such as respiration and the cardiac
# cycle, so each shot's image moves along its phase encode as the field moves it:
#
# .. code-block:: pycon
#
#    >>> from pulserver.virtual import BrainWeb, PhysiologicalField
#    >>> brain = BrainWeb(coils=2)
#    >>> brain.coils, brain.susceptibility
#    (2, True)
#    >>> field = PhysiologicalField([1.5, 0.5], [4.0, 1.0], phases_rad=[0.0, 0.0])
#    >>> round(float(field(1.0)), 3)
#    1.5

# %%
# Further reading
# ---------------
#
# - :doc:`/api/recon` — reconstruction plugins, gadgets and buffers.
# - :doc:`/api/mrd` — MRD counters, flags and offline data containers.
# - :doc:`/api/virtual` — phantoms and virtual acquisition.
#
# %%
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
