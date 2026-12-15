"""Measures a sequence plugin's evaluation reads off one designed repetition, and the saturation bands a console prescribes."""

from ._bands import band_clear_design
from ._evaluation import (
    achieved,
    dummies,
    edge_arguments,
    heaviest_encoding,
    pixel_bandwidth,
    slice_packets,
)
from ._kept import memoized
from ._saturation import band_arguments, band_entries

__all__ = [
    "achieved",
    "band_arguments",
    "band_clear_design",
    "band_entries",
    "dummies",
    "edge_arguments",
    "heaviest_encoding",
    "memoized",
    "pixel_bandwidth",
    "slice_packets",
]
