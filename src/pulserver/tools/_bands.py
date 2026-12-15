"""A repetition time stepped out of the scanner's forbidden bands."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import pypulseqpp as pp
from pypulseqpp import safety

from pulserver.ir._checks import RESONANCE_FLOOR, RESONANCE_WINDOW, played_over

#: Harmonics of a repetition's fundamental, ``1 / TR``, kept out of the bands:
#: a balanced repetition's lobes carry the low ones strongly.
_HARMONICS = (1, 2, 3)
#: Times the TR is stepped before the design is left to the validation's refusal.
_STEPS = 3


def band_clear_design(
    app: Callable[..., Any], system: pp.Opts, args: Mapping[str, Any]
) -> Any:
    """Design ``app(system, **args)``, its shortest TR lengthened until its gradients drive no forbidden band.

    Applies where ``args["tr"]`` is ``None`` (the shortest) and the system
    carries ``forbidden_bands``. The main sequence's first blocks, repeated
    over two resonance windows, are checked as the validation's resonance
    check reads them, against every band on every axis, which holds under any
    prescription rotation; a band they drive moves ``1 / TR`` below it, and the
    design is made again at that TR, rounded up to the block raster. A
    prescribed TR is designed as given and left to the validation's resonance
    check.
    """
    designed = app(system, **args)
    bands = tuple(getattr(system, "forbidden_bands", ()))
    if args.get("tr") is not None or not bands:
        return designed
    every_axis = [band._replace(axis=axis) for band in bands for axis in "xyz"]
    for _ in range(_STEPS):
        main = designed[-1] if isinstance(designed, (list, tuple)) else designed
        _, found = safety.check_mech_resonance(
            played_over(main, 2.0 * RESONANCE_WINDOW),
            every_axis,
            window_width=RESONANCE_WINDOW,
            min_threshold=RESONANCE_FLOOR,
            tolerance_limits="gradient",
            system=system,
        )
        driven = [band for band in found.bands if band.violations]
        if not driven:
            break
        tr = float(main.definitions["TR"][0])
        allowed = safety.allowed_frequency(1.0 / tr, driven, harmonics=_HARMONICS)
        raster = system.block_duration_raster
        longer = math.ceil((1.0 / allowed) / raster - 1e-9) * raster
        designed = app(system, **{**args, "tr": longer})
    return designed
