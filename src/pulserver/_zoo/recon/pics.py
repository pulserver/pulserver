"""Reconstruct Cartesian data with wavelet-regularized PICS.

Estimate coil sensitivities by nonlinear inversion and reconstruct with
bartorch (corresponding BART commands: ``bart nlinv --phase-pole 6`` and ``bart pics``).
Return one image per slice and loop position.
"""

from pulserver.recon.handlers.pics import PLUGIN  # noqa: F401
