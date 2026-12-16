"""The explicit saturation bands a console prescribes, and the arguments of a sequence function that plays them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..design import TypeInFloat, TypeInInt
from ..design._entries import Entry
from ..protocol import UIParam
from ..protocol._keys import ProtocolKey

#: The normal each band starts with, along the physical axes, before the console turns it.
_NORMALS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)) * 2

#: A band's starting position and thickness, in mm: outside a head's field of
#: view, so a band the operator has not yet placed saturates nothing imaged.
_POSITION_MM, _THICKNESS_MM = 150.0, 40.0


def saturation_band_entries(count: int) -> dict[ProtocolKey, Entry]:
    """Return the protocol entries of ``count`` explicit saturation bands, none of them on.

    ``exsat_mask`` has bit ``n - 1`` set for each band ``n`` the operator
    places on the console's graphic Rx. Each band has its normal along the
    physical axes, its centre's distance from the isocentre along it and its
    thickness, in mm on the console. A band starts outside a head's field of
    view, so one the operator has not placed saturates nothing imaged.
    :func:`saturation_band_arguments` turns the values into a sequence function's.

    Parameters
    ----------
    count : int
        Bands offered, 1 to 6.

    Returns
    -------
    dict
        Entry by protocol key, to be merged into a plugin's ``protocol``.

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
        UIParam.EXSAT_MASK: TypeInInt(
            "exsat_mask", range_min=0, range_max=2**count - 1, default=0
        ),
    }
    for n in range(1, count + 1):
        for key, component in zip(
            UIParam.exsat_normal(n), _NORMALS[n - 1], strict=True
        ):
            entries[key] = TypeInFloat(
                key.value,
                range_min=-1.0,
                range_max=1.0,
                range_incr=1e-3,
                default=component,
            )
        entries[UIParam.exsat_loc(n)] = TypeInFloat(
            f"exsat{n}_loc",
            unit="mm",
            scale=1e-3,
            range_min=-500.0,
            range_max=500.0,
            default=_POSITION_MM,
        )
        entries[UIParam.exsat_thickness(n)] = TypeInFloat(
            f"exsat{n}_thickness",
            unit="mm",
            scale=1e-3,
            range_min=5.0,
            range_max=200.0,
            default=_THICKNESS_MM,
        )
    return entries


def saturation_band_arguments(args: Mapping[str, Any], count: int) -> dict[str, Any]:
    """Return ``args`` with the console's bands as the ``sat<n>_*`` arguments a sequence function plays.

    The console's ``exsat_mask`` and ``exsat<n>_normal_<axis>``,
    ``exsat<n>_loc`` and ``exsat<n>_thickness`` (:func:`saturation_band_entries`)
    are replaced by ``sat<n>_normal_<axis>``, ``sat<n>_position`` and
    ``sat<n>_thickness``. A band is in the physical frame, as the console
    prescribes it: its normal along the physical axes, its position from the
    isocentre and its thickness, in metres. A band the mask leaves off is passed
    at zero thickness, which the sequence function leaves out.

    Parameters
    ----------
    args : mapping
        The protocol's arguments, holding the entries of ``count`` bands.
    count : int
        Bands the plugin offers.

    Returns
    -------
    dict
        ``args`` with the console's band entries replaced.

    Raises
    ------
    ValueError
        If the mask sets a band past ``count``.

    Notes
    -----
    - The normal is turned to point up its largest component, so the position keeps
      its side whichever way the console's normal points.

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
