"""
===============
7. Recon plugin
===============

Your plugin now returns an image: first by FFT, then by bartorch's
compressed sensing. Only ``recon`` changes between the two.

**Learning objectives**

- Return an image from ``recon``; pulserver writes its header and DICOM.
- Remove readout oversampling with a shipped gadget.
- Remove the aliasing of an undersampled scan with ``pics``.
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
# With half the lines missing, the FFT image folds. ``pics`` fills them in
# from coil sensitivities and a sparsity prior, with the settings of the
# shipped ``pics`` reconstruction:
#
# - coil maps by ``bartorch.apps.nlinv_maps`` (``bart nlinv``) fitted to the
#   central 48 lines, the phase poles the maps share moved into the image
#   after Gauss-Newton step 6;
# - a wavelet-regularized solve, weight 0.005 relative to the data scaling,
#   30 iterations.
#
# bartorch takes coils, z, y, x, so a 2D slice gets ``[:, None]``.
# Subclassing ``FFT`` keeps its gadget and trigger:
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
# With calibration lines, only the fold's edges remain as ripples; ``pics``
# removes them. Any engine can work inside ``recon``.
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
#
# A buffer holds the trajectory beside the k-space: k along the logical x, y
# and z axes, in 1/m. :meth:`~pulserver.recon.ReconBuffer.grid_trajectory`
# returns it in the grid units ``bartorch.linop.NUFFT`` takes, coils as a batch
# axis:
#
# .. code-block:: python
#
#    import torch
#
#    from bartorch.linop import NUFFT
#
#    buffer = data.data
#    nufft = NUFFT(
#        torch.from_numpy(buffer.grid_trajectory()),
#        image_shape=(buffer.coils, *buffer.image_shape),
#    )
#    coil_images = nufft.adjoint(torch.from_numpy(buffer.kspace))
#
#
# Partitions of a stack of spokes or spirals are placed by
# ``kspace_encode_step_2`` and carry no kz. Partition ``p`` of ``n`` is kz encode
# ``p - n // 2``. With that kz the stack is one 3D encoding that
# ``bartorch.linop.NoncartesianSense`` solves at once when the partitions share
# the in-plane trajectory, as ``pics_noncart`` does.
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
# A plot reaches the scanner as an RGB secondary capture, a ``(y, x, 3)`` array
# of 0 to 255, drawn from a matplotlib figure by ``figure_rgb``:
#
# .. code-block:: python
#
#    return recon.ReconResult(
#        recon.figure_rgb(figure),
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
# A sequence passes values to its reconstruction with
# :func:`pulserver.design.set_recon_parameters`. The proxy copies each into the MRD
# header as a user parameter string of the same name:
#
# .. code-block:: python
#
#    from pulserver import mrd
#
#    anatomy = int(float(mrd.user_parameter(context.header, "QsmAnatomy", 0)))
#
#
# The shipped reconstructions read ``QsmAnatomy`` (``qsm``), ``KSpaceFilter``,
# ``GradientUnwarp``, ``IntensityCorrection`` and ``IntensityCorrectionLevels``
# (:ref:`shipped-reconstructions`).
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
# DICOM results state ``DiffusionBValue``, ``DiffusionGradientOrientation`` (in
# the patient frame) and ``DiffusionDirectionality``, which dcm2niix turns into
# ``.bval`` and ``.bvec`` and MRtrix reads directly.
#
# ``epi_2d`` and ``epi_3d`` also send, per slice, a trace-weighted image of each
# shell above b = 0, the geometric mean of its directions (series
# ``TRACE_SERIES``), and the ADC map of a log-linear fit (series ``ADC_SERIES``, in
# ``ADC_UNIT`` mm²/s).

# %%
# Corrections
# -----------
#
# The shipped reconstructions correct each image in three steps: a Fermi filter
# of its k-space, gradient nonlinearity unwarping and receive-field intensity
# correction. :class:`~pulserver.recon.Corrections` applies them to the images
# of one stream; the header's recon parameters, or its arguments, turn a step
# off, and ``applied()`` lists the history entries of the steps made:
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
