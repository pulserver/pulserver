"""A virtual scanner: an IR cache played on a phantom's tissue by the Fourier engine, the series sent as the scanner sends it."""

from . import _coils
from ._brainweb import BrainWeb
from ._client import send_series, write_series
from ._coils import Coil
from ._console import Console
from ._girf import Girf
from ._localizer import localizer
from ._motion import RigidMotion
from ._noise import ReceiveNoise
from ._phantom import Ellipse, Phantom
from ._physiology import PhysiologicalField
from ._stream import Scan

#: The virtual scanner's coils, by name, ``transmit/receive``: the body coil
#: both ways, the body coil transmitting to a 48-channel receive head array,
#: and an 8-channel head coil for parallel transmission with a 32-channel
#: receive head array.
COILS = _coils.COILS

__all__ = [
    "COILS",
    "BrainWeb",
    "Coil",
    "Console",
    "Ellipse",
    "Girf",
    "Phantom",
    "PhysiologicalField",
    "ReceiveNoise",
    "RigidMotion",
    "Scan",
    "localizer",
    "send_series",
    "simulate",
    "write_series",
]


def __getattr__(name: str):
    """Import the Fourier engine, and torch with it, the first time it is named."""
    if name == "simulate":
        from . import _fourier

        return getattr(_fourier, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
