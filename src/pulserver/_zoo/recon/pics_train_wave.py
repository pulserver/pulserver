"""Apply ``pics_train`` with the wave-CAIPI reconstruction of ``pics_wave``.

Reconstruct one image from the readouts of an echo train; supports both
wave-encoded and Cartesian acquisitions.
"""

from pulserver.recon.handlers.pics_train_wave import PLUGIN  # noqa: F401
