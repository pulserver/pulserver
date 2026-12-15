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
# from coil sensitivities and a sparsity prior: coil maps by
# ``bartorch.apps.nlinv_maps``, then a wavelet-regularized solve. bartorch
# takes coils, z, y, x, so a 2D slice gets ``[:, None]``. Subclassing ``FFT``
# keeps its gadget and trigger:
from bartorch import apps, priors


class Pics(FFT):
    def recon(self, context, branch, data):  # noqa: ARG002
        kspace = torch.from_numpy(data.data.kspace)[:, None]  # (coils, z, y, x)
        maps = apps.nlinv_maps(kspace)
        image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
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
#            maps = apps.nlinv_maps(kspace)
#            image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
#            return recon.ReconResult(image.abs().squeeze(0).numpy())
#
#
#    PLUGIN = Pics()
#
# The shipped ``pics`` of lesson 1 adds prewhitening, partial Fourier,
# asymmetric echoes and exam-wide coil maps.
#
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
