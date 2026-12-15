"""The explicit saturation bands a console prescribes, as the arguments of a sequence function that plays them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..design import ConfigParam, FloatParam, IntParam
from ..design._entries import Entry
from ..protocol import UIParam
from ..protocol._keys import ProtocolKey

#: The normal each band starts with, along the physical axes, before the console turns it.
_NORMALS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)) * 2

#: A band's starting position and thickness, in mm: outside a head's field of
#: view, so a band the operator has not yet placed saturates nothing imaged.
_POSITION_MM, _THICKNESS_MM = 150.0, 40.0


def band_entries(count: int) -> dict[ProtocolKey, Entry]:
    """Return the entries of ``count`` explicit saturation bands, 1 to 6, none of them on.

    ``exsat_mask`` has bit ``n - 1`` set for each band ``n`` the operator
    places on the console's graphic Rx, up to ``count``. Each band has its
    normal along the physical axes, its centre's distance from the isocentre
    along it and its thickness, in mm.
    """
    entries: dict[ProtocolKey, Entry] = {
        UIParam.ENABLE_SATURATION_UI: ConfigParam(1),
        UIParam.EXSAT_MASK: IntParam(
            "exsat_mask", range_min=0, range_max=2**count - 1, default=0
        ),
    }
    for n in range(1, count + 1):
        for key, component in zip(
            UIParam.exsat_normal(n), _NORMALS[n - 1], strict=True
        ):
            entries[key] = FloatParam(
                key.value,
                range_min=-1.0,
                range_max=1.0,
                range_incr=1e-3,
                default=component,
            )
        entries[UIParam.exsat_loc(n)] = FloatParam(
            f"exsat{n}_loc",
            unit="mm",
            scale=1e-3,
            range_min=-500.0,
            range_max=500.0,
            default=_POSITION_MM,
        )
        entries[UIParam.exsat_thickness(n)] = FloatParam(
            f"exsat{n}_thickness",
            unit="mm",
            scale=1e-3,
            range_min=5.0,
            range_max=200.0,
            default=_THICKNESS_MM,
        )
    return entries


def band_arguments(args: Mapping[str, Any], count: int) -> dict[str, Any]:
    """Return ``args`` with the console's ``count`` bands, ``exsat<n>_*`` and ``exsat_mask``, as the ``sat<n>_*`` a sequence function plays.

    A band is in the physical frame, as the console prescribes it and as the
    sequence function plays it: its normal along the physical axes, its
    position from the isocentre and its thickness, in metres. The position
    runs along the band's axis in the direction its largest normal component
    is positive, whichever way the console's normal points. The bands
    ``exsat_mask`` sets are played and the others are passed at zero
    thickness, which the function leaves off.

    Raises
    ------
    ValueError
        If the mask sets a band past ``count``.
    """
    values = dict(args)
    mask = int(values.pop("exsat_mask"))
    if mask >> count:
        raise ValueError(
            f"the console places explicit saturation bands past band {count}, "
            f"the last this sequence plays (mask {mask})"
        )
    for n in range(1, count + 1):
        on = bool(mask >> (n - 1) & 1)
        normal = [values.pop(f"exsat{n}_normal_{axis}") for axis in "xyz"]
        # The console's location runs along the band's axis whatever way its
        # normal points: a band whose normal points down its axis (a superior
        # band with normal -S) is turned to point up it, so the location keeps
        # its side.
        dominant = max(range(3), key=lambda axis: abs(normal[axis]))
        if normal[dominant] < 0:
            normal = [-component for component in normal]
        for axis, component in zip("xyz", normal, strict=True):
            values[f"sat{n}_normal_{axis}"] = component
        values[f"sat{n}_position"] = values.pop(f"exsat{n}_loc")
        thickness = values.pop(f"exsat{n}_thickness")
        values[f"sat{n}_thickness"] = thickness if on else 0.0
    return values
