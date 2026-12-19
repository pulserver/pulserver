"""
======================================
8. Per-readout processing with gadgets
======================================

Noise prewhitening, coil compression and readout conditioning can operate on
each acquisition before it enters the reconstruction buffer. A Pulserver
reconstruction plugin specifies these operations as a chain of *gadgets*.
This lesson reconstructs a simulated acquisition with a 32-channel head coil,
then demonstrates how plugins share calibration between series of an exam.

**Learning objectives**

- Prewhiten readouts using noise measurements acquired in a prescan.
- Reduce 32 receiver channels to 6 virtual channels before buffering.
- Write a gadget and inspect the data passed between stages.
- Reuse coil sensitivity maps estimated in a calibration series.

Previous: :doc:`07_recon_plugin`. Last lesson; the
:doc:`tours </examples/tours>` follow.
"""

# sphinx_gallery_start_ignore
import logging
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pulserver import virtual
from pulserver.protocol import UIParam, format_values, parse_listing

logging.disable(logging.WARNING)

work = Path(tempfile.mkdtemp())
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
store = work / "designs"
console = virtual.Console(plugins=[], limits=system, store=store)
listing = console.design("list", "gre2d")["reply"]
entries = parse_listing(listing[listing.index("[Protocol]") :])
values = {key: entry.value for key, entry in entries.items()}
values[UIParam.NY] = 64
generated = console.design("generate", "gre2d", format_values(values, entries))
scan, design = generated["scan"], generated["design"]

phantom = virtual.Phantom(
    [
        virtual.Ellipse((0.0, 0.0, 0.0), (0.08, 0.065), t1=0.8, t2=0.08),
        virtual.Ellipse(
            (0.03, 0.01, 0.0), (0.015, 0.015), intensity=-0.5, t1=0.8, t2=0.08
        ),
        virtual.Ellipse(
            (-0.035, -0.015, 0.0), (0.01, 0.02), intensity=0.6, t1=1.5, t2=0.2
        ),
    ]
)
tissue = phantom.tissue(2e-3, field_t=3.0, coil=virtual.COILS["head8/head32"])
noise = virtual.ReceiveNoise.from_tissue(tissue, std=2e-6)
readouts = virtual.simulate(store / scan / design / "sequence.seq", tissue, noise=noise)
series = work / "series.h5"
virtual.write_series(series, scan, design, readouts)
# sphinx_gallery_end_ignore

# %%
# Simulated series
# ----------------
#
# Simulate the ``gre2d`` sequence from lesson 3 with 64 phase-encoding
# lines, using a 32-channel head array and correlated receiver noise.
# The noise prescan precedes the imaging readouts.
import ismrmrd

dataset = ismrmrd.Dataset(str(series), "dataset", create_if_needed=False)
first = dataset.read_acquisition(0)
print(f"{dataset.number_of_acquisitions()} readouts")
print(f"each: {first.data.shape[0]} channels x {first.data.shape[1]} samples")
dataset.close()

# %%
# Gadget chain
# ------------
#
# The plugin uses the following gadgets from the shipped ``pics``
# reconstruction, in the indicated order:
#
# 1. :class:`~pulserver.recon.Prewhiten` consumes the noise readouts and
#    estimates the whitening matrix :math:`W` from the noise covariance
#    :math:`\Psi`, so that :math:`W \Psi W^H = I` using
#    ``bartorch.tools.NoiseWhitening``. It applies the matrix to subsequent
#    non-noise readouts.
# 2. :class:`~pulserver.recon.CompressChannels` projects data onto 6 virtual
#    channels using ``bartorch.tools.CoilCompression`` and a basis estimated from the
#    readouts through the centre of k-space.
# 3. :class:`~pulserver.recon.ZeroFillAsymmetricEcho` extends a partial
#    echo to a symmetric echo by zero-filling. Readouts in this sequence
#    already contain the complete echo.
# 4. :class:`~pulserver.recon.RemoveReadoutOversampling` removes
#    oversampling and reduces each readout to 128 samples.
#
# Whitening precedes compression so the compression basis is estimated in the
# prewhitened channel space.
#
# A custom gadget
# ---------------
#
# Implement the :class:`~pulserver.recon.Gadget` hook
# ``__call__(acquisition, data)`` to transform the samples or return ``None``
# to consume a readout. The following gadget records the shape of the data
# without modifying it:
from pulserver import recon
from pulserver.mrd import AcquisitionFlag

seen = {}


class Watch(recon.Gadget):
    def __init__(self, stage):
        self.stage = stage

    def __call__(self, acquisition, data):  # noqa: ARG002
        shapes = seen.setdefault(self.stage, [])
        shapes.append(data.shape)
        return data


# %%
# The recon plugin
# ----------------
#
# The plugin estimates coil sensitivity maps and reconstructs the image using
# the bartorch routines introduced in :doc:`07_recon_plugin`. Each of its
# reconstruction units now has 6 virtual channels.
import time

import torch
from bartorch import apps, priors

timing = {}


class Pics(recon.ReconPlugin):
    def __init__(self):
        super().__init__(
            gadgets=[
                Watch("arrived"),
                recon.Prewhiten(required=True),
                Watch("whitened"),
                recon.CompressChannels(6),
                Watch("compressed"),
                recon.ZeroFillAsymmetricEcho(),
                recon.RemoveReadoutOversampling(),
                Watch("cropped"),
            ],
            triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
        )

    def recon(self, context, branch, data):  # noqa: ARG002
        start = time.perf_counter()
        kspace = torch.from_numpy(data.data.kspace)[:, None]  # (coils, z, y, x)
        maps = apps.nlinv_maps(kspace, size=48, radius=24, phase_pole=6)
        wavelet = priors.Wavelet((-1, -2), 0.005)
        image = apps.pics(kspace, maps, regularizers=wavelet, maxiter=30)
        timing["recon"] = time.perf_counter() - start
        timing["buffer"] = data.data.kspace.shape, data.data.kspace.nbytes
        return recon.ReconResult(image.abs().squeeze(0).numpy())


outputs = Pics().reconstruct_file(str(series), store=str(store))
image = np.squeeze(
    next(output for output in outputs if isinstance(output, ismrmrd.Image)).data
)

for stage, shapes in seen.items():
    channels, samples = shapes[-1]
    print(f"{stage:>10}: {len(shapes):3d} readouts, {channels} x {samples}")

# %%
# The 96 input acquisitions contain 32 receiver channels each. The 32 noise
# acquisitions are consumed by the prewhitening gadget. After the complete gadget
# chain, the 64 imaging readouts contain 6 virtual channels and 128 samples each.
shape, size = timing["buffer"]
print(f"buffer recon receives: {shape}, {size / 1e6:.2f} MB")
print(f"recon after the last line: {timing['recon']:.2f} s")

# sphinx_gallery_start_ignore
from figure_style import PAGE_WIDTH

from pulserver.mrd import has_acquisition_flag


def correlation(samples):
    """Magnitude of the channel correlation coefficients, for display."""
    covariance = samples @ samples.conj().T / samples.shape[1]
    scale = np.sqrt(np.real(np.diag(covariance)))
    return np.abs(covariance / np.outer(scale, scale))


noise_samples = []
whitening = {}


class KeepNoise(recon.Gadget):
    def __call__(self, acquisition, data):
        if has_acquisition_flag(acquisition, "ACQ_IS_NOISE_MEASUREMENT"):
            noise_samples.append(np.array(data))
        return data


class KeepW(recon.ReconPlugin):
    def __init__(self):
        super().__init__(
            gadgets=[KeepNoise(), recon.Prewhiten()],
            triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
        )

    def recon(self, context, branch, data):  # noqa: ARG002
        whitening["W"] = context.noise.matrix
        return None


KeepW().reconstruct_file(str(series), store=str(store))
raw = np.concatenate(noise_samples, axis=1)
whitened = whitening["W"] @ raw

fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 0.36 * PAGE_WIDTH))
for ax, matrix, title in (
    (axes[0], correlation(raw), "noise, as received"),
    (axes[1], correlation(whitened), "noise, whitened"),
):
    ax.imshow(matrix, vmin=0, vmax=1, cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("channel")
axes[0].set_ylabel("channel")
axes[2].imshow(
    image, cmap="gray", aspect=2
)  # 64 lines over the same FOV as 128 samples
axes[2].set_title("image, 6 virtual channels")
axes[2].set_axis_off()
plt.show()
# sphinx_gallery_end_ignore

# %%
# Left: noise correlations between receiver channels. Middle: after applying
# :math:`W`. Right: the reconstructed image.
#
# Each imaging readout entering the reconstruction buffer has 6 channels
# and 128 samples instead of 32 and 256. The noise readouts have already
# been consumed. This reduces the size of the active buffers.
#
# Exercise
# --------
#
# Move ``RemoveReadoutOversampling`` to the front of the chain. Compare
# the intermediate readout shapes with those of the original chain. Explain
# why readout-oversampling removal normally follows the other gadgets.
#

# %%
# Readout gadgets
# ---------------
#
#
# The echo-conditioning gadgets prepare readouts for the reconstruction matrix.
# :class:`~pulserver.recon.ZeroFillAsymmetricEcho` zero-fills an asymmetric
# echo to produce a symmetric readout about ``center_sample`` and records
# which samples were padded in the discard fields.
# :class:`~pulserver.recon.RemoveReadoutOversampling` then crops the image
# along the readout direction to the prescribed field of view. A gadget
# updates ``center_sample``, ``discard_pre`` and ``discard_post`` in
# its copy of the acquisition:
#
# .. code-block:: pycon
#
#    >>> import ismrmrd
#    >>> import numpy as np
#    >>> from pulserver import recon
#    >>> acquisition = ismrmrd.Acquisition()
#    >>> acquisition.resize(5, 2)
#    >>> acquisition.center_sample = 1
#    >>> full = recon.ZeroFillAsymmetricEcho()(acquisition, np.ones((2, 5), dtype=np.complex64))
#    >>> full.shape[-1], acquisition.discard_pre, acquisition.center_sample
#    (8, 3, 4)
#
#
#

# %%
# Calibration within a series
# ---------------------------
#
# In the example above, we estimated coil sensitivity maps directly from
# the imaging data. A series may instead contain dedicated calibration
# readouts. :func:`~pulserver.recon.coil_maps` estimates maps from these
# readouts and keeps them for later reconstruction units of the series. The
# estimation routine is supplied by the plugin.
#
# Channel compression can also be performed on completed reconstruction
# units rather than on individual readouts, using
# :class:`~pulserver.recon.CoilCompression`. If we choose this approach,
# we remove ``CompressChannels`` from the gadget chain and compress the
# unit before requesting maps:
#
# .. code-block:: python
#
#    # In the plugin's __init__:
#    self.compression = recon.CoilCompression(6)
#
#    # Reconstruction hook:
#    def recon(self, context, branch, data):
#        data = self.compression(context, data)
#        maps = recon.coil_maps(context, data, estimate=apps.nlinv_maps)
#        if data.data is None:
#            return None  # calibration-only unit
#        kspace = torch.from_numpy(data.data.kspace)
#        image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
#        return recon.ReconResult(image.abs().numpy())
#
# For other computations that can be shared by reconstruction units, such as
# density compensation or the spectral norm of an encoding operator, use
# :meth:`~pulserver.recon.ReconContext.memoized`. Its key must identify all
# the inputs the cached value depends on. For instance, if geometry and
# encoding are fixed within a series, a slice-specific computation can use
# its slice counter as part of the key.
#
# Use ``context.device`` when allocating tensors or constructing
# device-aware reconstruction operators for the GPU assigned to the series.

# %%
# Calibration across series
# -------------------------
#
# A calibration series can publish its results to the exam cache, so that
# subsequent series can reuse them. In contrast with ``context.coil_maps``
# and ``context.memoized``, this cache is not limited to one series.
#
# Consider two series with compatible acquisition geometry and receiver
# channels. The first contains calibration readouts; the second contains
# imaging readouts only. We first prepare two synthetic reconstruction
# units on the same small Cartesian grid.

# sphinx_gallery_start_ignore
from types import SimpleNamespace as NS

from pulserver import mrd

xyz = lambda x, y, z: NS(x=x, y=y, z=z)  # noqa: E731
space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
header = NS(
    encoding=[NS(encodedSpace=space, reconSpace=space)],
    acquisitionSystemInformation=NS(receiverChannels=2),
)
bucket = mrd.AcquisitionBucket.from_arrays(
    np.ones((4, 2, 8), dtype=np.complex64),
    labels={"kspace_encode_step_1": np.arange(4)},
)
buffer = recon.ReconBuffer(mrd.EncodingSpace.all_from_header(header)[0])
for acquisition in bucket.acquisitions:
    buffer.add(acquisition)
calibration_unit = recon.ReconData("imaging", ref=buffer)
imaging_unit = recon.ReconData("imaging", data=buffer)
# sphinx_gallery_end_ignore


# %%
# The calibration plugin estimates a unit's maps and publishes the complete
# sensitivity-map object, including its geometry and receiver-channel
# metadata. To focus on data sharing rather than map estimation, we use
# synthetic unit-valued maps here; a real plugin would use an estimator
# such as ``bartorch.apps.nlinv_maps``.
class Calibrate(recon.ReconPlugin):
    def recon(self, context, branch, data):  # noqa: ARG002
        recon.coil_maps(context, data, estimate=torch.ones_like)
        location = data.counters.get("slice", 0)
        context.coil_sensitivities = context.coil_maps[location]


class ReuseMaps(recon.ReconPlugin):
    def recon(self, context, branch, data):  # noqa: ARG002
        # This series has no calibration readouts of its own.
        maps = recon.coil_maps(context, data, estimate=None)
        print(f"Reused maps: {tuple(maps.shape)}")
        torch.testing.assert_close(maps, maps.new_ones((2, 4, 8)))
        # A real plugin would use the maps in its image reconstruction.
        return None


# %%
# The reconstruction runtime supplies each hook with its series context.
# Offline, separate contexts can reference the same exam cache to reproduce
# this exchange. The second series requests the cached sensitivity maps
# without supplying a map estimator.
exam = recon.ExamCache("calibration-demo", work / "exam-cache")
first_context = recon.ReconContext(header=header, exam=exam)
Calibrate().recon(first_context, "imaging", calibration_unit)

later_context = recon.ReconContext(header=header, exam=exam)
ReuseMaps().recon(later_context, "imaging", imaging_unit)
exam.close()

# %%
# Reuse is not based on the slice number alone: the receiver-channel
# configuration, prewhitening, frame of reference and table position must
# agree. Pulserver can reslice maps onto a new prescribed grid when their
# geometry is known and the calibration volume covers the target grid.
# It can also project uncompressed maps onto the active channel compression
# basis. If no compatible maps are available,
# :class:`~pulserver.recon.MissingCalibration` describes why each source
# failed (``required=False`` returns ``None`` instead).
#
# Similarly, a noise-only series can publish its whitening information
# by calling ``self.gadget(recon.Prewhiten).publish()`` from its
# ``finish(context)`` hook. A subsequent series using
# :class:`~pulserver.recon.Prewhiten` can then share the noise covariance.
# With ``required=True``, the gadget raises if no noise information is
# available rather than passing unwhitened data.
#
# Other calibration images, such as B0 or B1 maps, can be stored as
# :class:`~pulserver.recon.ExamImage` objects. For example, a later series
# can use ``context.b1_map.resample_to_unit(context, data)`` to resample a
# published B1 map using the recorded geometries.
#
# See :doc:`/technical-reference/calibration` for the rules governing
# calibration reuse, map resampling and compatibility.

# %%
# Encoding spaces and labels
# --------------------------
#
# The :class:`~pulserver.mrd.EncodingSpace` class describes the buffer layout
# of one encoding space in the MRD header.
# :func:`~pulserver.mrd.acquisition_label` retrieves an acquisition's
# encoding counter by its MRD field name, as a gadget can do:
#
# .. code-block:: pycon
#
#    >>> import pulserver.mrd as mrd
#    >>> space = mrd.EncodingSpace(
#    ...     index=0, coils=4, readout=64, phase_encodes=32, partitions=1,
#    ...     loops=("slice",), loop_sizes=(2,), recon_matrix=(32, 32),
#    ... )
#    >>> space.shape
#    (4, 2, 32, 64)

# %%
# Take-home
# ---------
#
# - Gadgets operate before buffering, reducing the data that the reconstruction
#   hook must handle.
# - Use noise measurements from the series or exam for prewhitening.
# - Compress before estimating coil sensitivity maps, so the maps and data
#   occupy the same channel space.
# - Keep per-series computations on the context; share calibration between
#   series in the exam cache.
#
# API reference
# -------------
#
# - :class:`~pulserver.recon.Gadget` and :class:`~pulserver.recon.ReconPlugin`
# - :class:`~pulserver.recon.Prewhiten`, :class:`~pulserver.recon.CompressChannels`,
#   :class:`~pulserver.recon.ZeroFillAsymmetricEcho` and
#   :class:`~pulserver.recon.RemoveReadoutOversampling`
# - :func:`~pulserver.recon.coil_maps`, :class:`~pulserver.recon.CoilCompression`
#   and :class:`~pulserver.recon.ReconContext`
# - :class:`~pulserver.recon.ExamImage` and :class:`~pulserver.recon.ExamCache`
#
# Task statement
# --------------
#
# .. code-block:: text
#
#    Write a pulserver recon plugin for the gre2d plugin of lesson 3 with
#    gadgets, in order: Prewhiten(required=True) on the noise prescan,
#    CompressChannels(6), ZeroFillAsymmetricEcho(),
#    RemoveReadoutOversampling(); trigger on LAST_IN_SLICE. In recon, estimate
#    maps with bartorch.apps.nlinv_maps(size=48, radius=24, phase_pole=6) and
#    solve with bartorch.apps.pics, a wavelet prior of 0.005 and 30 iterations. Show the shape after
#    each gadget with a pass-through gadget, the channel noise correlation
#    before and after whitening, and the size of the buffer recon receives.
