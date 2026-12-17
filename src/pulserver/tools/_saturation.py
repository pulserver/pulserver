"""The explicit saturation bands a console prescribes, and the arguments of a sequence function that plays them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..design import Float, Int
from ..design._entries import Entry
from ..protocol import UIParam
from ..protocol._keys import ProtocolKey

#: The normal each band starts with, along the physical axes, before the console turns it.
_NORMALS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)) * 2

#: A band's starting position and thickness, in mm: outside a head's field of
#: view, so a band the operator has not yet placed saturates nothing imaged.
_POSITION_MM, _THICKNESS_MM = 150.0, 40.0


def saturation_band_entries(count: int) -> dict[ProtocolKey, Entry]:
    """Return protocol entries for explicit saturation bands, initially disabled.

    In the console's graphical prescription, bit ``n - 1`` of
    ``exsat_mask`` enables band ``n``. Each band is defined by a normal
    in the physical frame, centre position relative to isocentre along the
    normal and thickness (position and thickness in mm at the console). The
    default position is outside a typical head FOV.
    :func:`saturation_band_arguments` converts these entries to
    sequence-function arguments.

    Parameters
    ----------
    count : int
        Number of available bands, 1 to 6.

    Returns
    -------
    dict
        Entry definitions by protocol key, for inclusion in the plugin protocol.

    Examples
    --------
    >>> from pulserver.protocol import UIParam
    >>> from pulserver.tools import saturation_band_entries
    >>> entries = saturation_band_entries(2)
    >>> entries[UIParam.EXSAT_MASK].range_max
    3
    >>> entries[UIParam.exsat_thickness(2)].unit
    'mm'
    """
    entries: dict[ProtocolKey, Entry] = {
        UIParam.ENABLE_SATURATION_UI: 1,
        UIParam.EXSAT_MASK: Int(
            "exsat_mask", range_min=0, range_max=2**count - 1, default=0
        ),
    }
    for n in range(1, count + 1):
        for key, component in zip(
            UIParam.exsat_normal(n), _NORMALS[n - 1], strict=True
        ):
            entries[key] = Float(
                key.value,
                range_min=-1.0,
                range_max=1.0,
                range_incr=1e-3,
                default=component,
            )
        entries[UIParam.exsat_loc(n)] = Float(
            f"exsat{n}_loc",
            unit="mm",
            scale=1e-3,
            range_min=-500.0,
            range_max=500.0,
            default=_POSITION_MM,
        )
        entries[UIParam.exsat_thickness(n)] = Float(
            f"exsat{n}_thickness",
            unit="mm",
            scale=1e-3,
            range_min=5.0,
            range_max=200.0,
            default=_THICKNESS_MM,
        )
    return entries


def saturation_band_arguments(args: Mapping[str, Any], count: int) -> dict[str, Any]:
    """Convert console saturation-band arguments to sequence-function arguments.

    Replace the console mask and ``exsat<n>_normal_<axis>``,
    ``exsat<n>_loc`` and ``exsat<n>_thickness`` entries (from
    :func:`saturation_band_entries``) with ``sat<n>_normal_<axis>``,
    ``sat<n>_position`` and ``sat<n>_thickness``. Normals are expressed in
    the physical frame; position and thickness are in metres. Disabled
    bands receive zero thickness and are omitted by the sequence function.

    Parameters
    ----------
    args : mapping
        Protocol arguments containing the entries for all available bands.
    count : int
        Number of bands provided by the plugin.

    Returns
    -------
    dict
        Arguments with the saturation-band entries replaced.

    Raises
    ------
    ValueError
        If the mask enables a band beyond ``count``.

    Notes
    -----
    - The normal is oriented so its component of largest absolute magnitude is
      positive; the band's position therefore retains its side of isocentre
      regardless of the console's normal orientation.

    Examples
    --------
    >>> from pulserver.tools import saturation_band_arguments
    >>> console = {"exsat_mask": 1, "exsat1_loc": 0.06, "exsat1_thickness": 0.03}
    >>> console |= {"exsat1_normal_x": 0.0, "exsat1_normal_y": 0.0, "exsat1_normal_z": -1.0}
    >>> band = saturation_band_arguments(console, 1)
    >>> band["sat1_normal_z"], band["sat1_position"], band["sat1_thickness"]
    (1.0, 0.06, 0.03)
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
