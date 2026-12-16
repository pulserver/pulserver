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
# them into the stream from the design. The same functions, run here:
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

# %%
# Plugin file
# -----------
#
#
# A recon plugin is a file, ``<name>.py`` in a proxy ``--plugins`` directory,
# holding a :class:`~pulserver.recon.ReconPlugin` subclass and a module-level
# ``PLUGIN`` instance. This one runs ``pics`` on ESPIRiT maps:
#
# .. code-block:: python
#
#    # recon/gre.py
#    import bartorch.tools as bt
#    import torch
#
#    from bartorch import apps, priors
#    from pulserver import recon
#
#
#    class Pics(recon.ReconPlugin):
#        def recon(self, context, branch, data):
#            kspace = torch.from_numpy(data.data.kspace)  # (coils, y, x)
#            maps = bt.ecalib(kspace, maps=1)
#            image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
#            return recon.ReconResult(image.abs().numpy())
#
#
#    PLUGIN = Pics()
#
#
# ``data`` is one reconstruction unit, a :class:`~pulserver.recon.ReconData`.
# ``data.data.kspace`` is ``(coils, ..., readout)``, with axes named by
# ``data.data.axes``. Readouts are placed by their echo and their encoding
# counters (:ref:`reconstruction-placement`), which a sequence sets with
# :class:`pypulseqpp.sequences.Labels` or ``pp.make_label``. A readout placed over
# another raises a warning.
#
# The proxy runs the plugin in one worker per series, on an enriched stream
# (:doc:`/explanations/reconstruction-session`). The client's config names the
# plugin, independently of the sequence plugin. Extra packages go in the
# :ref:`site-packages`.
#

# %%
# Reconstruction units
# --------------------
#
#
# A unit is the readouts reconstructed together
# (:doc:`/explanations/reconstruction`). It closes when its branch's ``triggers``
# flag has arrived at every position along its ``axes`` and ``merge`` counters;
# ``recon`` is then called once (:ref:`reconstruction-units`).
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
# Design generation
# -----------------
#
#
# Generate the design with a field-of-view offset, under the limits file
# ``system.txt`` (:ref:`scanner-limits`):
#
# .. code-block:: bash
#
#    printf '[Protocol]\nTE: 5000\nnx: 64\nny: 64\nfov_offset_x: 20.0\n[Protocol End]\n' \
#      | pulserver design generate --plugins sequences --plugin gre2d --limits system.txt \
#        --store designs --scan scan1
#
#
# The reply is ``GENERATED <id>``. Start a proxy on the same store
# (:doc:`/user-guide/running`):
#
# .. code-block:: bash
#
#    pulserver proxy --store designs --port 9002 --plugins recon
#
#

# %%
# Acquisition
# -----------
#
#
# .. code-block:: python
#
#    from pulserver import virtual
#
#    design = "..."  # the identifier the generation replied
#    sequence = f"designs/scan1/{design}/sequence.seq"
#    phantom = virtual.Phantom(
#        [
#            virtual.Ellipse((0.02, 0.0, 0.0), (0.08, 0.06), t1=0.9, t2=0.07),
#            virtual.Ellipse((0.02, 0.02, 0.0), (0.02, 0.015), t1=1.8, t2=0.25),
#        ],
#        coils=4,
#    )
#    readouts = virtual.simulate(sequence, phantom.tissue(1e-3))
#    received = virtual.send_series(
#        ("127.0.0.1", 9002),
#        "scan1",
#        design,
#        readouts,
#        position_mm=(20.0, 0.0, 0.0),
#        config="pics",
#    )
#
#
# :meth:`~pulserver.virtual.Phantom.tissue` samples the phantom as cubes of
# uniform magnetization, here 1 mm wide. Positions, semi-axes and spacing are in
# m; T1, T2 and T2* in s. The spacing sets how closely cubes follow edges, not
# the image resolution.
#
# :func:`~pulserver.virtual.simulate` returns one ``(coils, samples)`` array per
# readout, in play order, demodulated. It runs on CUDA when blochsim and
# bartorch both can (``pip install 'blochsim[cu12]' 'bartorch[cu12]'``, ``cu13``
# for CUDA 13), otherwise on the CPU with a warning; ``device`` overrides.
# ``motion`` takes a :class:`~pulserver.virtual.RigidMotion`, at rest until its
# ``start`` (seconds, or ``"imaging"`` for the first imaging excitation); ``girf`` a
# :class:`~pulserver.virtual.Girf`. A tissue with ``diffusion`` loses :math:`e^{-bD}`.
#
# ``config`` names the recon plugin, here the shipped ``pics``; a series naming none
# is refused.
#
# The phantom lies in the physical frame. The object above is centred on the
# prescribed field of view, so it appears at the image centre. ``position_mm``
# becomes each acquisition's ``position``. ``received`` holds the returned images,
# DICOM datasets and texts; a text beginning ``pulserver:`` reports a refused or
# failed series.
#

# %%
# Water and fat
# -------------
#
#
# A fat ellipse carries its chemical shift, resolved at ``field_t`` in T;
# ``off_resonance_hz`` adds a global offset:
#
# .. code-block:: python
#
#    water = virtual.Ellipse((0.02, 0.0, 0.0), (0.06, 0.05), t1=1.2, t2=0.08)
#    fat = virtual.Ellipse(
#        (0.02, 0.07, 0.0), (0.04, 0.01), shift_ppm=-3.45, t1=0.35, t2=0.07
#    )
#    tissue = virtual.Phantom([water, fat], coils=4).tissue(1e-3, field_t=3.0)
#    readouts = virtual.simulate(sequence, tissue)
#
#
# A chemical shift without ``field_t`` is refused. Generate the design under the
# same ``B0``, at which its ppm offsets are resolved.
#

# %%
# Real-time scan and sound
# ------------------------
#
#
# A :class:`~pulserver.virtual.Scan` releases each readout at its acquisition
# time, with the sound of the gradients:
#
# .. code-block:: python
#
#    import wave
#    import numpy as np
#
#    scan = virtual.Scan(sequence, tissue)
#    with wave.open("scan.wav", "wb") as audio:
#        audio.setnchannels(2)
#        audio.setsampwidth(2)
#        audio.setframerate(int(virtual.SAMPLE_RATE))
#
#        def acquired():
#            for chunk in scan.chunks(speed=1.0):
#                print(f"{chunk.stop:6.2f} s of {scan.duration:.2f} s")
#                audio.writeframes(np.round(32767 * chunk.sound.T).astype("<i2").tobytes())
#                yield from chunk.readouts
#
#        received = virtual.send_series(
#            ("127.0.0.1", 9002), "scan1", design, acquired(), config="pics"
#        )
#
#
# At ``speed=1.0`` the clock starts once the simulation will stay ahead, so the
# scan lasts as long as on a scanner; ``preparing`` receives the wait. Without
# ``speed``, readouts come as fast as they are simulated.
#

# %%
# Oblique prescription
# --------------------
#
#
# Add the nine ``fov_rotation_ij`` entries of the logical-to-physical rotation
# :math:`R` to the protocol block (:doc:`/explanations/protocol`), and derate
# ``design_max_grad`` and ``design_max_slew`` for :math:`R` (:ref:`scanner-limits`). Give
# the acquisition and the client the same :math:`R`, and :math:`R` times the offset as the
# centre:
#
# .. code-block:: python
#
#    import numpy as np
#
#    rotation = np.array([[0.866025, -0.5, 0.0], [0.5, 0.866025, 0.0], [0.0, 0.0, 1.0]])
#    centre = rotation @ (0.02, 0.0, 0.0)
#    phantom = virtual.Phantom(
#        [virtual.Ellipse((0.0, 0.0, 0.0), (0.08, 0.06))],
#        coils=4,
#        rotation=rotation,
#        position=centre,
#    )
#    readouts = virtual.simulate(sequence, phantom.tissue(1e-3), rotation=rotation)
#    received = virtual.send_series(
#        ("127.0.0.1", 9002),
#        "scan1",
#        design,
#        readouts,
#        position_mm=1e3 * centre,
#        rotation=rotation,
#        config="pics",
#    )
#
#
# The phantom appears at the image centre, and the images carry the columns
# of :math:`R` as read, phase and slice directions.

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
