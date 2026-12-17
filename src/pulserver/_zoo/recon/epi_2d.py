"""Reconstruct 2D EPI using per-readout ramp-sampling and odd/even phase correction.

GRAPPA or SENSE is applied to each slice or multiband group.
"""

from pulserver.recon.handlers.epi2d import PLUGIN  # noqa: F401
