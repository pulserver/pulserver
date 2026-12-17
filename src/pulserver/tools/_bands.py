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
    """Generate a sequence with TR adjusted for mechanical resonance limits.

    When ``args["tr"]`` is ``None`` and the system specifies forbidden
    gradient frequency bands, begin at the minimum TR and increase it where
    required. A prescribed TR is unchanged; the sequence remains subject to
    the subsequent mechanical-resonance check.

    Parameters
    ----------
    app : callable
        Sequence function, called as ``app(system, **args)``. Its main
        sequence (last in a chain) must define ``TR``.
    system : pypulseqpp.Opts
        Design limits.
    args : mapping
        Sequence-function arguments including ``tr``.

    Returns
    -------
    pypulseqpp.Sequence or list of pypulseqpp.Sequence
        Result of the sequence function.

    Notes
    -----
    - The initial blocks of the main sequence are repeated over two resonance
      windows and checked against every band on every axis. This accounts
      for arbitrary prescription rotations. The fundamental frequency
      ``1 / TR`` is adjusted when forbidden bands are excited; TR is rounded
      up to the block raster and the sequence redesigned, at most three times.
      The returned sequence still requires full sequence checks.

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
