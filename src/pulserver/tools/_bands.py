"""A shortest repetition time stepped out of the gradient coil's forbidden bands."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import pypulseqpp as pp
from pypulseqpp import safety

#: Harmonics of a repetition's fundamental, ``1 / TR``, kept out of the bands:
#: a balanced repetition's lobes carry the low ones strongly.
_HARMONICS = (1, 2, 3)
#: Times the TR is stepped before the design is left to the validation's refusal.
_STEPS = 3


def design_clear_of_forbidden_bands(
    app: Callable[..., Any], system: pp.Opts, args: Mapping[str, Any]
) -> Any:
    """Design ``app(system, **args)`` at its shortest TR, lengthened until its gradients drive no forbidden band.

    Applies where ``args["tr"]`` is ``None`` (the shortest TR) and the system
    carries ``forbidden_bands``, the mechanical resonances of the gradient
    coil. A prescribed TR is designed as given and left to the validation's
    resonance check.

    Parameters
    ----------
    app : callable
        The sequence function, ``app(system, **args)``; its main sequence,
        the last of a chain, states a ``TR`` definition.
    system : pypulseqpp.Opts
        The design limits.
    args : mapping
        The sequence function's arguments, ``tr`` among them.

    Returns
    -------
    pypulseqpp.Sequence or list of pypulseqpp.Sequence
        What ``app`` returns.

    Notes
    -----
    - The main sequence's first blocks, repeated over two resonance windows, are
      checked as the validation's resonance check reads them, against every band
      on every axis, so the result holds under any prescription rotation. A band
      they drive moves the fundamental ``1 / TR`` below it, and the design is made
      again at that TR, rounded up to the block raster, at most three times.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.tools import design_clear_of_forbidden_bands
    >>> def app(system, tr=None):
    ...     seq = pp.Sequence(system)
    ...     _ = seq.add_block(pp.make_delay(tr or 5e-3))
    ...     seq.set_definition("TR", [tr or 5e-3])
    ...     return seq
    >>> design_clear_of_forbidden_bands(app, pp.Opts(), {"tr": None}).definitions["TR"]
    [0.005]
    """
    from ..ir._checks import RESONANCE_FLOOR, RESONANCE_WINDOW, played_over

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
