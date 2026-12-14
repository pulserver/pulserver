"""The CUDA device the simulation and reconstruction libraries can run on.

torch seeing a card does not make it usable: blochsim runs its kernels on one
only with its CUDA build (``blochsim[cu12]``), and bartorch only with its own
(``bartorch[cu12]``), and bartorch only where the NVIDIA driver runs the CUDA
runtime it was built with, which one small transform on the card shows. Each
library is asked through its own query. Where
blochsim cannot, its execution policy keeps work on host tensors on the host.
"""

from __future__ import annotations

__all__ = [
    "RECONSTRUCTION",
    "SIMULATION",
    "simulation_device",
    "unusable_cuda",
]

import functools
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_log = logging.getLogger(__name__)

#: The libraries a virtual-scanner scan runs on its device.
SIMULATION = ("blochsim", "bartorch")
#: The library the shipped reconstructions run on their device.
RECONSTRUCTION = ("bartorch",)


def _extra() -> str:
    """Return the pip extra of torch's CUDA major version, such as ``cu12``."""
    import torch

    return f"cu{(torch.version.cuda or '12').split('.')[0]}"


def _blochsim() -> str | None:
    # It raises an ImportError naming the build to install where the
    # installed one is for another CUDA major version or release.
    try:
        import blochsim

        if blochsim.cuda_available():
            return None
    except ImportError as error:
        return str(error)
    return f"blochsim has no CUDA kernels: pip install 'blochsim[{_extra()}]'"


def _bartorch_transform_on_device() -> str | None:
    """Run one small BART transform on the first CUDA device; the error where it fails.

    A library compiled with CUDA and a device torch sees do not make BART able
    to use it: a driver older than the CUDA runtime BART was built with lets
    torch count the card and BART refuse it.
    """
    import bartorch
    import torch

    try:
        bartorch.fft(torch.zeros((4, 4), dtype=torch.complex64, device="cuda"), (0, 1))
        torch.cuda.synchronize()
    except Exception as error:
        return (
            f"bartorch failed on the CUDA device ({error}); torch is built for "
            f"CUDA {torch.version.cuda}, which may need a newer NVIDIA driver than "
            "this computer has"
        )
    return None


def _bartorch() -> str | None:
    try:
        import bartorch

        if bartorch.cuda_available():
            return _bartorch_transform_on_device()
    except (ImportError, OSError) as error:
        return f"bartorch did not load ({error})"
    return f"bartorch cannot run on a CUDA device: pip install 'bartorch[{_extra()}]'"


_QUERIES: dict[str, Callable[[], str | None]] = {
    "blochsim": _blochsim,
    "bartorch": _bartorch,
}


@functools.cache
def unusable_cuda(libraries: tuple[str, ...] = SIMULATION) -> str | None:
    """Return why ``libraries`` cannot run on a CUDA device here; ``None`` where they can.

    The reason names the package that would let each run on one. Found once
    per process.
    """
    import torch

    if not torch.cuda.is_available():
        return "torch sees no CUDA device"
    reasons = [reason for name in libraries if (reason := _QUERIES[name]()) is not None]
    return "; ".join(reasons) or None


@functools.cache
def _warn(reason: str) -> None:
    _log.warning("simulating on the CPU, not the CUDA device torch sees: %s", reason)


def simulation_device(device: torch.device | str | None = None) -> torch.device:
    """Return the device a scan is simulated on.

    Without ``device``, a CUDA device where torch sees one and blochsim and
    bartorch can both run on it, and the CPU otherwise, with a warning where
    only the libraries stand in the way.

    Raises
    ------
    RuntimeError
        ``device`` is a CUDA device they cannot run on; the message names the
        package to install.
    """
    import torch

    if device is None:
        reason = unusable_cuda(SIMULATION)
        if reason is None:
            return torch.device("cuda")
        if torch.cuda.is_available():
            _warn(reason)
        return torch.device("cpu")
    device = torch.device(device)
    if device.type == "cuda" and (reason := unusable_cuda(SIMULATION)) is not None:
        raise RuntimeError(f"cannot simulate on {device}: {reason}")
    return device
