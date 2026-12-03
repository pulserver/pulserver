"""The CUDA device the simulation and reconstruction libraries can run on.

torch seeing a card does not make it usable: blochsim runs its kernels on one
only with its CUDA build (``blochsim[cu12]``), and bartorch only with its own
(``bartorch[cu12]``). Each library is asked through its own query.
"""

from __future__ import annotations

__all__ = [
    "RECONSTRUCTION",
    "SIMULATION",
    "blochsim_held_to",
    "simulation_device",
    "unusable_cuda",
]

import contextlib
import functools
import logging
from collections.abc import Callable, Iterator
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
    # The query blochsim's fused EPG kernels are loaded by; it raises an
    # ImportError (CudaBuildMismatch) naming the build to install where the
    # installed one is for another CUDA major version or release.
    try:
        from blochsim import _gpu_launch

        if _gpu_launch.available():
            return None
    except ImportError as error:
        return str(error)
    return f"blochsim has no CUDA kernels: pip install 'blochsim[{_extra()}]'"


def _bartorch() -> str | None:
    try:
        import bartorch

        if bartorch.cuda_available():
            return None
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


@contextlib.contextmanager
def blochsim_held_to(device: torch.device) -> Iterator[None]:
    """Keep blochsim's per-voxel work inside the block on the host where ``device`` is the CPU.

    blochsim's default policy deals a large problem to every CUDA device
    torch sees, wherever its tensors are and whether or not blochsim's CUDA
    kernels are installed. On a CUDA ``device`` the policy is left as it is.
    """
    if device.type != "cpu":
        yield
        return
    from blochsim._execution import execution

    with execution("cpu"):
        yield
