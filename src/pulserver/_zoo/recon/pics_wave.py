"""Apply ``pics`` with support for wave-CAIPI reconstruction.

For wave-encoded volumes, estimate the wave encoding from the wave-free
calibration data and reconstruct using the corresponding point-spread
function. Cartesian units are reconstructed as in ``pics``. Return one
image per slice and loop position.
"""

from pulserver.recon.handlers.pics_wave import PLUGIN  # noqa: F401
