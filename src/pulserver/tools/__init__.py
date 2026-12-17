"""Sequence-evaluation utilities and explicit saturation-band prescription."""

from ._bands import design_clear_of_forbidden_bands
from ._evaluation import (
    dummy_count,
    heaviest_encoding,
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
)
from ._kept import memoized
from ._saturation import saturation_band_arguments, saturation_band_entries

__all__ = [
    "design_clear_of_forbidden_bands",
    "dummy_count",
    "heaviest_encoding",
    "imaging_readout",
    "memoized",
    "pixel_bandwidth",
    "readout_bandwidth",
    "saturation_band_arguments",
    "saturation_band_entries",
]
