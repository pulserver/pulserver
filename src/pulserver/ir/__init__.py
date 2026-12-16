"""Conversion of a Pulseq sequence into the scanner's segmented binary IR."""

from ._checks import CheckLimits, check_limits
from ._convert import (
    Grouping,
    SequencerTiming,
    VendorProfile,
    WaveBudget,
    chain_files,
    convert,
    played_blocks,
    segmentation,
)
from ._playout import playout
from ._vendor import read_vendor
from ._waves import plan_waves

__all__ = [
    "CheckLimits",
    "Grouping",
    "SequencerTiming",
    "VendorProfile",
    "WaveBudget",
    "chain_files",
    "check_limits",
    "convert",
    "plan_waves",
    "played_blocks",
    "playout",
    "read_vendor",
    "segmentation",
]
