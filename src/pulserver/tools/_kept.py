"""A value an evaluation works out once for every call of a warm design server."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..host import _memo


def memoized(kind: str, key: str, compute: Callable[[], Any]) -> Any:
    """Return ``compute()``, kept for the later calls of a warm design server under ``kind`` and ``key``.

    A warm design server answers each call in a child process that ends with
    it; a value kept here is read back by every later call of that server,
    and by none after it stops. Outside a server, ``compute`` runs on every
    call. ``key`` names everything the value depends on, the design limits
    among them, and ``kind`` keeps one plugin's entries apart from
    another's.

    Parameters
    ----------
    kind : str
        The kind of entry, one per quantity a plugin keeps.
    key : str
        What the value depends on.
    compute : callable
        Returns the value, which JSON holds: a value read back is the
        JSON round trip of the one computed, tuples as lists.

    Returns
    -------
    object
        The value kept under ``key``, else that of ``compute()``.

    Examples
    --------
    >>> from pulserver.tools import memoized
    >>> memoized("fse-train", "etl=8", lambda: {"te": 0.1})
    {'te': 0.1}
    """
    found, kept = _memo.read(kind, key)
    if found:
        return kept
    value = compute()
    _memo.write(kind, key, value)
    return value
