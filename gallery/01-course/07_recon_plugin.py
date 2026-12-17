"""
===============
7. Recon plugin
===============

In this lesson, you write a reconstruction plugin that returns an image. You
start with the inverse FFT and then replace the reconstruction hook with a
regularized reconstruction from undersampled k-space, using bartorch. The
same plugin interface can be used for non-Cartesian data.

**Learning objectives**

- Return an image from ``recon``; pulserver writes its header and DICOM.
- Remove readout oversampling with a shipped gadget.
- Remove the aliasing of an undersampled scan with ``pics``.
- Design a reconstruction for non-Cartesian data.
- Pass reconstruction parameters from the sequence to the reconstruction plugin.
- Put the plugin in a file the scanner loads.

Previous: :doc:`06_reconstruction_plugin`. Next: :doc:`08_receive`.
"""

# sphinx_gallery_start_ignore
import logging

import matplotlib.pyplot as plt

# The series have no noise scan; the plugin's note about it is not part of the
# lesson.
logging.disable(logging.WARNING)
# sphinx_gallery_end_ignore

# %%
# Fully sampled and undersampled series
# -------------------------------------
#
# Two ``gre2d`` series at 64 x 64 on four coils: ``full``, and
# ``undersampled`` at ``Ry`` 2 with 24 central calibration lines.

# sphinx_gallery_start_ignore
import tempfile
from pathlib import Path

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
phantom = virtual.Phantom(
    [
        virtual.Ellipse((0.0, 0.0, 0.0), (0.08, 0.06), t1=0.8, t2=0.08),
        virtual.Ellipse(
            (0.03, 0.01, 0.0), (0.015, 0.015), intensity=-0.5, t1=0.8, t2=0.08
        ),
    ],
    coils=4,
)


def record(ry):
    """Generate gre2d at 64 x 64 with undersampling ry, and record a series of it."""
    values = {key: entry.value for key, entry in entries.items()}
    values.update({UIParam.NX: 64, UIParam.NY: 64, UIParam.RY: ry})
    request = format_values(values, entries)
    generated = console.design("generate", "gre2d", request)
    scan, design = generated["scan"], generated["design"]
    readouts = virtual.simulate(
        store / scan / design / "sequence.seq", phantom.tissue(2e-3)
    )
    series = store / f"series_ry{ry}.h5"
    virtual.write_series(series, scan, design, readouts)
    return series


full = record(1)
undersampled = record(2)
# sphinx_gallery_end_ignore

# %%
# FFT recon
# ---------
#
# The plugin of lesson 6, with two changes:
#
# - :class:`~pulserver.recon.RemoveReadoutOversampling` crops each readout
#   to 64 samples (``bartorch.remove_readout_oversampling``).
# - ``recon`` applies ``bartorch.ifft``, combines coils with
#   ``bartorch.rss``, and returns a :class:`~pulserver.recon.ReconResult`.
#
# You return pixels only; pulserver writes geometry, numbering and DICOM.
import bartorch
import ismrmrd
import numpy as np
import torch

from pulserver import recon
from pulserver.mrd import AcquisitionFlag


class FFT(recon.ReconPlugin):
    def __init__(self):
        super().__init__(
            gadgets=[recon.RemoveReadoutOversampling()],
            triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
        )

    def recon(self, context, branch, data):  # noqa: ARG002
        kspace = torch.from_numpy(data.data.kspace)  # (coils, lines, samples)
        coils = bartorch.ifft(kspace, axes=(-2, -1))
        image = bartorch.rss(coils, axes=0)
        return recon.ReconResult(image.abs().numpy())


def reconstruct(plugin, series):
    """Run a plugin on a series and return the first image it emits."""
    outputs = plugin.reconstruct_file(str(series), store=str(store))
    images = [output for output in outputs if isinstance(output, ismrmrd.Image)]
    return np.squeeze(images[0].data)


fft_full = reconstruct(FFT(), full)
fft_undersampled = reconstruct(FFT(), undersampled)

# %%
# PICS recon
# ----------
#
# With undersampling, the FFT image exhibits aliasing. Here, we estimate
# coil sensitivity maps from the central region of k-space and use
# ``bartorch.apps.pics`` for a wavelet-regularized parallel imaging and
# compressed sensing reconstruction. We use a regularization weight of
# 0.005 and at most 30 solver iterations, as in the shipped reconstruction.
#
# The bartorch functions expect an array with axes coil, z, y, x, so we add
# a singleton z dimension. Subclassing ``FFT`` retains its gadget and trigger:
from bartorch import apps, priors


class Pics(FFT):
    def recon(self, context, branch, data):  # noqa: ARG002
        kspace = torch.from_numpy(data.data.kspace)[:, None]  # (coils, z, y, x)
        maps = apps.nlinv_maps(kspace, size=48, radius=24, phase_pole=6)
        wavelet = priors.Wavelet((-1, -2), 0.005)
        image = apps.pics(kspace, maps, regularizers=wavelet, maxiter=30)
        return recon.ReconResult(image.abs().squeeze(0).numpy())


pics_undersampled = reconstruct(Pics(), undersampled)

# sphinx_gallery_start_ignore
from figure_style import PAGE_WIDTH

fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 0.37 * PAGE_WIDTH))
for ax, image, title in zip(
    axes,
    (fft_full, fft_undersampled, pics_undersampled),
    ("FFT, fully sampled", "FFT, every second line", "Pics, every second line"),
    strict=True,
):
    ax.imshow(image, cmap="gray")
    ax.set_title(title)
    ax.set_axis_off()
plt.show()
# sphinx_gallery_end_ignore

# %%
# Here the regularized reconstruction reduces aliasing substantially.
# Pulserver does not require a particular numerical reconstruction library;
# you can implement the ``recon`` hook with any suitable tools.
#
# Plugin file
# -----------
#
# A recon plugin is a ``.py`` file in the proxy's plugin folder, with a
# module-level ``PLUGIN``. The reconstruction is chosen by file name,
# independently of the sequence.
#
# .. code-block:: python
#
#    # recon/my_pics.py
#    import torch
#
#    from bartorch import apps, priors
#    from pulserver import recon
#    from pulserver.mrd import AcquisitionFlag
#
#
#    class Pics(recon.ReconPlugin):
#        def __init__(self):
#            super().__init__(
#                gadgets=[recon.RemoveReadoutOversampling()],
#                triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
#            )
#
#        def recon(self, context, branch, data):
#            kspace = torch.from_numpy(data.data.kspace)[:, None]  # (coils, z, y, x)
#            maps = apps.nlinv_maps(kspace, size=48, radius=24, phase_pole=6)
#            wavelet = priors.Wavelet((-1, -2), 0.005)
#            image = apps.pics(kspace, maps, regularizers=wavelet, maxiter=30)
#            return recon.ReconResult(image.abs().squeeze(0).numpy())
#
#
#    PLUGIN = Pics()
#
# The shipped ``pics`` of lesson 1 adds prewhitening, partial Fourier,
# asymmetric echoes and exam-wide coil maps.
#
# :func:`~pulserver.recon.load_recon_plugin` loads a file as the proxy does
# and returns its ``PLUGIN``:
#
# .. code-block:: python
#
#    from pulserver.recon import load_recon_plugin
#
#    plugin = load_recon_plugin("recon/my_pics.py")
#

# %%
# Non-Cartesian data
# ------------------
#
# For non-Cartesian acquisitions, the buffer contains both the samples and
# the corresponding k-space trajectory, expressed along the logical axes
# in inverse metres. :meth:`~pulserver.recon.ReconBuffer.grid_trajectory`
# scales the trajectory by the reconstructed field of view to obtain the
# grid coordinates used by ``bartorch.linop.NUFFT``. Coil is a batch axis.
#
# For example, a 2D radial gradient-echo series can be reconstructed by applying
# the adjoint NUFFT to the data and combining the channels. Keep the trajectory
# and samples together: the Cartesian readout-oversampling gadget used above
# is not appropriate for a radial readout.
#
from types import SimpleNamespace

from bartorch.linop import NUFFT

from pulserver.mrd import AcquisitionBucket


class RadialAdjoint(recon.ReconPlugin):
    def __init__(self):
        super().__init__(triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE})

    def recon(self, context, branch, data):  # noqa: ARG002
        buffer = data.data
        nufft = NUFFT(
            torch.from_numpy(buffer.grid_trajectory()),
            image_shape=(buffer.coils, *buffer.image_shape),
        )
        coils = nufft.adjoint(torch.from_numpy(buffer.kspace))
        return recon.ReconResult(bartorch.rss(coils, axes=0).abs().numpy())


# %%
# We test the plugin on synthetic radial samples of a point at the centre of
# a 220 mm field of view. There are 12 spokes, 16 samples per spoke and two
# identical receive channels. As in lesson 6, the bucket is an offline input.
n = 16
nspokes = 12
fov_mm = 220.0
angles = np.pi * np.arange(nspokes) / nspokes
radius = (np.arange(n) - n // 2) / (1e-3 * fov_mm)
trajectory = (
    radius[None, :, None]
    * np.stack((np.cos(angles), np.sin(angles)), axis=-1)[:, None, :]
)
radial_bucket = AcquisitionBucket.from_arrays(
    np.ones((nspokes, 2, n), dtype=np.complex64),
    trajectory=trajectory.astype(np.float32),
    labels={"kspace_encode_step_1": np.arange(nspokes)},
)
space = SimpleNamespace(
    matrixSize=SimpleNamespace(x=n, y=n, z=1),
    fieldOfView_mm=SimpleNamespace(x=fov_mm, y=fov_mm, z=5.0),
)
radial_header = SimpleNamespace(
    encoding=[
        SimpleNamespace(
            encodedSpace=space,
            reconSpace=space,
            trajectory="radial",
            encodingLimits=SimpleNamespace(
                kspace_encoding_step_1=SimpleNamespace(
                    minimum=0, maximum=nspokes - 1, center=0
                )
            ),
        )
    ],
    acquisitionSystemInformation=SimpleNamespace(receiverChannels=2),
)
radial_image = RadialAdjoint()(radial_bucket, recon.ReconContext.offline(radial_header))
print(radial_image.data.shape)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.45 * PAGE_WIDTH, 0.45 * PAGE_WIDTH))
ax.imshow(radial_image.data, cmap="gray")
ax.set_title("Radial adjoint reconstruction")
ax.set_axis_off()
plt.show()
# sphinx_gallery_end_ignore

# %%
# For a recorded radial series, use the same plugin's ``reconstruct_file``
# method with its design store, as in the Cartesian examples.
#
# The adjoint alone is not an inverse of non-uniform Fourier sampling.
# A practical radial reconstruction requires density compensation or an
# appropriate inverse problem; the shipped ``pics_noncart`` performs a
# regularized solve using the non-Cartesian encoding operator. Stacks of
# spokes or spirals also use the partition counter to identify Cartesian
# kz encodes, in addition to the non-Cartesian in-plane trajectory.
#

# %%
# DICOM output
# ------------
#
#
# ``dicom=True`` stores pixels as 16-bit integers under one rescale per series,
# set with ``RescaleSlope`` and ``RescaleIntercept`` (:ref:`dicom-pixel-values`):
#
# .. code-block:: python
#
#    return recon.ReconResult(
#        image,
#        dicom=True,
#        attributes={"RescaleSlope": 1e-4, "RescaleIntercept": 0.0},
#    )
#
#
# A matplotlib figure can be returned as an RGB secondary capture, with its
# pixels in a ``(y, x, 3)`` array of unsigned 8-bit values:
#
# .. code-block:: python
#
#    from matplotlib.backends.backend_agg import FigureCanvasAgg
#
#    canvas = FigureCanvasAgg(figure)
#    canvas.draw()
#    rgb = np.asarray(canvas.buffer_rgba())[..., :3].copy()
#    return recon.ReconResult(
#        rgb,
#        image_type="rgb",
#        series_index=10,
#        dicom=True,
#        attributes={"SeriesDescription": "T1 fit"},
#    )
#
#

# %%
# Recon parameters
# ----------------
#
#
# A sequence plugin may need to pass reconstruction-specific settings that
# are not part of the standard MRD header. Set them on the Pulseq sequence
# before returning it from the sequence plugin's ``generate`` hook. For
# example, to request an anatomical image from a QSM reconstruction:
#
# .. code-block:: python
#
#    from pulserver.design import set_recon_parameters
#
#    set_recon_parameters(sequence, QsmAnatomy=1)
#
# The proxy copies the named sequence definitions into MRD user parameter
# strings. In the reconstruction plugin's ``recon`` hook (or ``startup``
# hook, for a setting shared by all units), read the value with the same name:
#
# .. code-block:: python
#
#    from pulserver import mrd
#
#    anatomy = int(float(mrd.user_parameter(context.header, "QsmAnatomy", 0)))
#
# Here, 0 is the default when the sequence does not specify the parameter.
# Choose the names and defaults together when developing a sequence and its
# reconstruction. See :func:`~pulserver.design.set_recon_parameters` and
# :func:`~pulserver.mrd.user_parameter`.
#

# %%
# Diffusion tables in the reconstruction
# --------------------------------------
#
#
# :func:`pulserver.mrd.diffusion_table` returns the design's table from the
# header: per volume, the b-value in s/mm² and the unit direction along the
# logical readout, phase and slice axes (zero at b = 0). Row ``i`` is
# ``repetition`` ``i``:
#
# .. code-block:: python
#
#    from pulserver import mrd
#
#    b, g = mrd.diffusion_table(context.header)
#
#
# For diffusion-weighted DICOM results, use the corresponding diffusion
# attributes, including gradient orientation in the patient frame. The
# shipped EPI reconstructions also return trace-weighted images and ADC maps.

# %%
# Corrections
# -----------
#
# :class:`~pulserver.recon.Corrections` is an optional helper for the image
# corrections used by shipped reconstructions: Fermi filtering, gradient
# nonlinearity unwarping and receive-field intensity correction. The header's
# reconstruction parameters or constructor arguments control which corrections
# are enabled; ``applied()`` lists the history entries of those applied:
#
# .. code-block:: pycon
#
#    >>> import numpy as np
#    >>> from types import SimpleNamespace as NS
#    >>> import pulserver.recon as recon
#    >>> corrections = recon.Corrections(
#    ...     NS(encoding=[]), gradient_unwarp=False, intensity_correction=False
#    ... )
#    >>> corrections.filtered(np.ones((16, 16), dtype=np.complex64)).shape
#    (16, 16)
#    >>> corrections.applied()
#    ['FERMI']

# %%
# Further reading
# ---------------
#
# - :doc:`/api/recon` — reconstruction plugins, buffer and image results.
# - :doc:`/api/design` — passing reconstruction parameters from a sequence.
# - :doc:`/api/mrd` — reading reconstruction parameters and diffusion metadata.
#
# %%
# Task statement
# --------------
#
# .. code-block:: text
#
#    Write a pulserver ReconPlugin for 2D Cartesian data that removes the
#    readout oversampling with recon.RemoveReadoutOversampling and is
#    triggered on LAST_IN_SLICE. Its recon estimates one set of coil maps
#    with bartorch.apps.nlinv_maps and reconstructs with bartorch.apps.pics and
#    a wavelet regularizer of 0.005 over the two image axes, returning the
#    magnitude in a ReconResult. Save it as recon/my_pics.py with a
#    module-level PLUGIN. Compare it with a root-sum-of-squares FFT on a
#    gre2d series at Ry = 2 from the virtual scanner.
