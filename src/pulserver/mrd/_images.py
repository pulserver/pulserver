"""Image-space operations on reconstruction outputs, for NumPy and Torch arrays."""

from __future__ import annotations

__all__ = ["as_numpy"]

from typing import Any


def as_numpy(array: Any) -> Any:
    """Return an array as NumPy on the host; Torch tensors are detached first."""
    import numpy as np

    detach = getattr(array, "detach", None)
    if callable(detach):
        array = detach()
    return array.cpu().numpy() if hasattr(array, "cpu") else np.asarray(array)
