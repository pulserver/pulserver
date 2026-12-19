"""
=================================
6. MRD data received by the recon
=================================

The scanner sends raw data as an MRD stream consisting of a header and one
*acquisition* per readout. Pulserver enriches this stream using the Pulseq
design before the reconstruction plugin receives it. This lesson examines
the MRD metadata and the grouping of readouts into reconstruction units.
Lesson 7 uses these units to reconstruct images.

**Learning objectives**

- Inspect the MRD stream sent by the scanner.
- Identify enriched metadata: the header's encoding and acquisition
  counters and flags.
- Implement a plugin that processes individual acquisitions and receives
  organized k-space data for each slice.
- Group readouts into reconstruction units using ``axes`` and ``merge``.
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
# Simulate a 64 x 64 ``gre2d`` acquisition of two ellipses with four coils
# using :func:`~pulserver.virtual.simulate`.
# :func:`~pulserver.virtual.write_series` writes an MRD file in the form
# sent by the scanner, including the design identifier.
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
# Inspect the unmodified MRD file with ``ismrmrd``, as received by Gadgetron:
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
# The stream contains the noise prescan acquisitions followed by 64 imaging
# readouts. The encoding matrix is absent. The phase-encoding and slice
# counters are both zero for each acquisition, so the readouts cannot yet
# be arranged into k-space.
#
# Header enrichment
# -----------------
#
# The Pulseq labels (``LIN``, ``SLC``, ...) identify the encoding counters
# for each readout, while the definitions specify the matrix size and field
# of view. The proxy uses this information to enrich the MRD stream.
# The following calls to the low-level enrichment functions illustrate the
# metadata before and after enrichment. In practice, the proxy performs this
# operation automatically before forwarding data to the reconstruction plugin.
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
# The enriched header specifies the matrix: 128 readout samples (2x
# oversampling) and 64 phase-encoding lines. Each acquisition specifies its
# encoding counters, echo sample and flags. Noise acquisitions are identified
# by the noise measurement flag; the last-in-slice flag identifies completion
# of the slice.
#
# Compare the phase-encoding order in the original and enriched data:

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
# --------------------------------
#
# A reconstruction plugin can organize processing in two stages:
#
# 1. Each acquisition passes through the **gadgets** for per-readout
#    processing, such as prewhitening. A gadget returns the processed samples
#    or ``None`` to consume the acquisition.
# 2. Pulserver buffers the data at the positions identified by their encoding
#    counters. In this example, receipt of the trigger flag ``LAST_IN_SLICE``
#    completes the slice's k-space and invokes the ``recon`` hook.
#
# The gadget below records the phase-encoding lines, and the ``recon``
# hook prints the resulting buffer geometry. Each series uses a separate
# plugin instance, so this example records results in the external ``kept``
# list for inspection:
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
# The :meth:`~pulserver.recon.ReconPlugin.reconstruct_file` method processes
# the recorded series with the plugin, enriching it from the supplied
# ``store`` as the proxy does:
plugin = ShowWhatArrives()
outputs = plugin.reconstruct_file(str(series), store=str(store))

# %%
# The ``recon`` hook ran once, after the 64 imaging readouts. Its buffer
# has axes (coil, phase-encoding line, readout sample) and specifies a
# 64 x 64 reconstructed image matrix. Each panel represents one receive coil:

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
# The following table relates the corresponding configuration and processing interfaces:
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
# In a conventional Gadgetron workflow, the scanner sequence populates the MRD
# encoding counters. Pulserver obtains those counters from the Pulseq labels.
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
# With ``recon_in_worker = True``, a worker thread invokes ``recon`` for
# units in their order of completion while additional readouts are received.
# At most ``RECON_BACKLOG`` completed units can remain queued. An exception
# in ``recon`` stops stream processing and discards the queued units.
#
# .. list-table::
#    :header-rows: 1
#
#    * - Argument
#      - Sets
#    * - ``gadgets``
#      - :class:`~pulserver.recon.Gadget` operations applied to each acquisition before buffering
#    * - ``triggers``
#      - Mapping ``{branch: flag}`` of completion flags
#        (:class:`~pulserver.mrd.AcquisitionFlag`), combined with ``\|``.
#        The first branch receives acquisitions not routed to another branch.
#        Default: ``{"imaging": LAST_IN_MEASUREMENT}``
#    * - ``axes``
#      - Image counters represented as additional buffer dimensions rather than separate units
#    * - ``merge``
#      - Image counters combined in one k-space buffer, such as echo position
#        (``contrast``, ``ECO``); completion requires the trigger for each value
#    * - ``require_flags``, ``reject_flags``
#      - All required flags and any flag that excludes an acquisition, respectively
#    * - ``buffered``
#      - With ``False``, acquisitions are accessible in ``data.acquisitions``
#        rather than a k-space buffer; the first trigger completes the unit
#
#
# ``recon`` receives the unit as a :class:`~pulserver.recon.ReconData`:
#
# .. list-table::
#    :header-rows: 1
#
#    * - Attribute
#      - Description
#    * - ``data``
#      - Imaging k-space as a :class:`~pulserver.recon.ReconBuffer`, or ``None``
#    * - ``ref``
#      - Calibration k-space with the same axis conventions as ``data`` but
#        cropped to its acquired lines; ``ref.origin`` locates this region
#        on the ``data`` grid. May be ``None``.
#    * - ``counters``
#      - Image counters not in ``axes``, identified by their MRD names
#    * - ``waveforms``
#      - Waveforms received since completion of the preceding unit
#    * - ``acquisitions``
#      - Acquisitions of the unit in arrival order
#
#
# Acquisitions flagged ``IS_PARALLEL_CALIBRATION`` populate ``ref``.
# Those flagged ``IS_PARALLEL_CALIBRATION_AND_IMAGING`` populate both
# buffers; ``IS_PHASECORR_DATA`` acquisitions populate neither unless
# also flagged for calibration.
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
# Only ``recon`` is required. The inherited
# :meth:`~pulserver.recon.ReconPlugin.receive` method filters acquisitions
# according to their flags, applies the gadgets and adds each acquisition
# to the unit assigned by :meth:`~pulserver.recon.ReconPlugin.branch_for`.
# Completed units are then submitted to ``recon``. Noise acquisitions
# are not assigned to a branch. Navigators require a ``"navigator"``
# branch in ``triggers``; other acquisitions are assigned to the first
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
# Pulserver converts a :class:`~pulserver.recon.ReconResult` to an MRD image
# and constructs its header. The field of view is obtained from the unit's
# encoding space. Position, orientation and physiological timestamps are
# obtained from ``data.data.reference``, the acquisition nearest the
# k-space centre, and the acquisition timestamp is the earliest in the
# unit. The ``reference=<acquisition>`` argument overrides the geometry
# source. Floating-point image arrays are stored without rescaling as
# ``float32`` or ``complex64``. Set ``dicom=True`` to send DICOM
# (:ref:`dicom-pixel-values`).
#
# The runtime creates one copy of ``PLUGIN`` per series
# (:meth:`~pulserver.recon.ReconPlugin.spawn`); the hooks access that
# instance's gadgets using ``self.gadget(kind)``.
# ``context.exam`` is an :class:`~pulserver.recon.ExamCache` shared across
# an exam. Cached values serialized with pickle are available to later
# series without their ``cleanup`` callbacks. ``context.device`` is
# the GPU assigned to the series (for example ``"cuda:0"``) or ``None``.
# Child processes created using ``spawn`` require functions from importable
# modules, not from the plugin file.
#

# %%
# .. _offline-reconstruction:
#
# Offline reconstruction
# ----------------------
#
#
# The :meth:`~pulserver.recon.ReconPlugin.reconstruct_file` method reconstructs
# an ISMRMRD HDF5 file in the calling process. Files saved with
# ``--save-data`` are already enriched. Raw files, such as those written by
# ``pulserver scan --mrd raw.h5``, require enrichment from the corresponding
# design in a design store or specified by its Pulseq file:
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
# Calling the plugin on an :class:`~pulserver.mrd.AcquisitionBucket` runs each
# processing hook and returns the last output. The required header entries
# are the encoded space and the receiver channel count:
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
# The :class:`~pulserver.virtual.BrainWeb` phantom uses a normal BrainWeb
# brain with in vivo relaxation times at the specified field strength
# and one or more receive coils. The phantom is downloaded on first use
# and can be supplied instead of the geometric phantom in this lesson.
# :class:`~pulserver.virtual.PhysiologicalField` models a spatially uniform,
# time-varying field offset as a sum of sinusoids (for example respiratory
# and cardiac contributions). Changes in this offset produce
# shot-dependent image displacement along the phase-encoding direction:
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
